//! GV100 Cold-POST / VBIOS Devinit on PMU (`_nv031121rm`, `_nv037435rm`,
//! `_nv000287rm`, `_nv000288rm`, `_nv000286rm` → `_nv052043rm`).
//!
//! If `read32(0x2240c) & 2 != 0` (already POSTed, e.g., warm bare-metal boot),
//! this is a strict no-op. If bit 1 is clear (cold PCIe FLR on VFIO attach),
//! reads 256 KiB of PROM (`0x300000`), extracts the signed Devinit HS IMEM +
//! DMEM/tables/scripts, packs them into two 32 KiB coherent DMA buffers, and
//! executes them on the PMU Falcon via `acr_unload::launch_hs` (`_nv052043rm`).
use core::{ffi::c_void, mem, ptr::NonNull, slice};
use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::vbios_pmu;
use nv_rs_core::{
    dma::{Backend, BackendError, Backing, DeviceMapping},
    gpu::{
        acr_load::{self, DescriptorRequest},
        acr_unload, acr_wpr_region, bus_stage, clock_gating, clock_gating_providers as providers,
        firmware_unpack::Workspace,
        nvdec_hs_inputs as constructed,
        nvdec_hs_run::{self as flcn, GpuFlags},
        registers::RegisterIo,
        rom,
        vbios_devinit::{self, GV100_DEVINIT_PROM_BYTES},
    },
};

use crate::gpu::DevinitProgress;
use crate::{dma::LinuxDma, firmware_pack::LoadedPack, gpu::LockedGpuRegisters};

unsafe extern "C" {
    fn nv_rs_bringup_note(pci: *mut c_void, code: u32, value: u32);
    fn nv_rs_os_busy_us(microseconds: u32);
    fn nv_rs_clock_store_alloc(bytes: usize) -> *mut c_void;
    fn nv_rs_clock_store_free(pointer: *mut c_void) -> i32;
    fn nv_rs_pci_bus_master(pci: *mut c_void, enabled: bool) -> i32;
}

const NOTE_STAGE: u32 = 0x4449_0001;
const NOTE_POST_REG: u32 = 0x4449_0002;
const NOTE_FB_RANGE: u32 = 0x4449_0003;
const NOTE_STATUS: u32 = 0x4449_0004;

const DMA_BUF_BYTES: usize = 0x8000;
const SCRATCH_BYTES: usize = 0x2000;
const MAX_IMEM_WORDS: u32 = 0x4000;
const TIMEOUT_POLLS: u64 = 1_000_000;
const PCI_COMMAND: u32 = 0x8_8004;

pub(crate) struct HeapBuf {
    ptr: NonNull<u8>,
    len: usize,
}

impl HeapBuf {
    pub(crate) fn alloc(len: usize) -> Option<Self> {
        let p = unsafe { nv_rs_clock_store_alloc(len) } as *mut u8;
        let ptr = NonNull::new(p)?;
        let mut buf = Self { ptr, len };
        for b in buf.as_mut_slice().iter_mut() {
            *b = core::hint::black_box(0);
        }
        Some(buf)
    }
    pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
    pub(crate) fn as_slice(&self) -> &[u8] {
        unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for HeapBuf {
    fn drop(&mut self) {
        let _ = unsafe { nv_rs_clock_store_free(self.ptr.as_ptr() as *mut c_void) };
    }
}

struct DevinitIo<'a> {
    guard: &'a mut LockedGpuRegisters,
    monotonic_timeout: bool,
}

impl RegisterIo for DevinitIo<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.guard.read(offset).map_err(|_| NvStatus(0xffff))
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.guard
            .write(offset, value)
            .map_err(|_| NvStatus(0xffff))
    }
}

impl clock_gating::Services for DevinitIo<'_> {
    fn feature_state(&mut self, _feature: u32, _descriptor: u32) -> Result<u32, NvStatus> {
        Ok(0)
    }
    fn record_feature(
        &mut self,
        _feature: u32,
        _descriptor: u32,
        _flag: bool,
    ) -> Result<(), NvStatus> {
        Ok(())
    }
    fn graphics_select(&mut self) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn graphics_write32(&mut self, _: u32, _: u32) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn nv042890(&mut self) -> Result<bool, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn nv042924(&mut self) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn nv042925(&mut self) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn child_slot_118(&mut self, _: bool) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn child_slot_178(&mut self, _: u32) -> Result<bool, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn graphics_slot_c78(&mut self) -> Result<u32, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn graphics_slot_1038(&mut self) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
}

impl flcn::Io for DevinitIo<'_> {
    type Timeout = u64;
    fn delay_us(&mut self, microseconds: u32) -> Result<(), NvStatus> {
        unsafe { nv_rs_os_busy_us(microseconds) };
        Ok(())
    }
    fn timeout_reset(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn timeout_start(&mut self, microseconds: u32, _flags: u32) -> Result<u64, NvStatus> {
        if !self.monotonic_timeout {
            return Ok(0);
        }
        let mut clock = crate::clock::LinuxClock;
        // Default pre-compute Linux timeout from _nv049687.
        let duration = if microseconds == 0 {
            4_000_000_000
        } else {
            u64::from(microseconds) * 1000 + clock.tick_resolution_ns()
        };
        Ok(clock.monotonic_ns().saturating_add(duration))
    }
    fn timeout_check(&mut self, token: &mut u64, _line: u32) -> Result<NvStatus, NvStatus> {
        if self.monotonic_timeout {
            return Ok(if crate::clock::LinuxClock.monotonic_ns() >= *token {
                flcn::TIMEOUT
            } else {
                NvStatus::OK
            });
        }
        *token = token.saturating_add(1);
        unsafe { nv_rs_os_busy_us(1) };
        if *token >= TIMEOUT_POLLS {
            Ok(flcn::TIMEOUT)
        } else {
            Ok(NvStatus::OK)
        }
    }
    fn fifo_lookup(&mut self, _: u32, _: u32, _: u32) -> Result<Result<u32, NvStatus>, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn gpu_section(&mut self, _: bool) -> Result<(), NvStatus> {
        Ok(())
    }
    fn lsfm_manages_falcon(&mut self) -> Result<bool, NvStatus> {
        Ok(false)
    }
    fn vbios_slot_270(&mut self) -> Result<bool, NvStatus> {
        Ok(constructed::GV100_VBIOS_SLOT_270)
    }
    fn fuse_register_67c(&mut self) -> Result<u32, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn gpu_slot_3b8(&mut self) -> Result<bool, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
}

impl acr_wpr_region::Services for DevinitIo<'_> {
    fn nv031156(&mut self) -> Result<NvStatus, NvStatus> {
        Ok(NvStatus::OK)
    }
    fn log_region(&mut self, _: u32, _: u32, _: u32) -> Result<(), NvStatus> {
        Ok(())
    }
}

impl acr_load::Services for DevinitIo<'_> {
    type Descriptor = usize;
    fn descriptor_create(
        &mut self,
        _: DescriptorRequest,
    ) -> Result<Result<usize, NvStatus>, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn descriptor_allocate(&mut self, _: usize, _: u32) -> Result<Result<u64, NvStatus>, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn descriptor_free(&mut self, _: usize) -> Result<(), NvStatus> {
        Ok(())
    }
    fn descriptor_destroy(&mut self, _: usize) -> Result<(), NvStatus> {
        Ok(())
    }
    fn map(&mut self, _: usize, _: u32) -> Result<bool, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn unmap(&mut self, _: usize, _: u32) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn transfer_begin(&mut self, _: usize, _: u32) -> Result<bool, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn transfer_end(&mut self, _: usize, _: u32) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn copy_to(&mut self, _: usize, _: u64, _: &[u8]) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn store_words(&mut self, _: usize, _: u64, _: &[u8]) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn copy_from(&mut self, _: usize, _: u64, _: &mut [u8]) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn fill(&mut self, _: usize, _: u8) -> Result<NvStatus, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn os_flush(&mut self, _: usize, _: u64) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn copy_buffer(&mut self, _: u64) -> Result<bool, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn bus_flush(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn address_space_create(&mut self, _: u64, _: u64, _: u64) -> Result<NvStatus, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn address_space_pin(&mut self) -> Result<NvStatus, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn instance_block_init(&mut self, _: usize) -> Result<NvStatus, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn page_size(&mut self, _: usize) -> Result<NvStatus, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn address_space_map(&mut self, _: usize, _: u64) -> Result<Result<u64, NvStatus>, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn address_space_unmap(&mut self, _: u64, _: usize) -> Result<(), NvStatus> {
        Ok(())
    }
    fn address_space_unpin(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn address_space_destroy(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn gpu_1e70_slot_100(&mut self) -> Result<bool, NvStatus> {
        Ok(false)
    }
    fn lpwr_slot_178(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn vbios_slot_238(&mut self, _: u32) -> Result<u32, NvStatus> {
        Ok(0)
    }
    fn vbios_slot_240(&mut self, _: u32, _: u32) -> Result<(), NvStatus> {
        Ok(())
    }
    fn pmu_slot_508(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn pmu_slot_2f8_status(&mut self, _: NvStatus) -> Result<(), NvStatus> {
        Ok(())
    }
    fn gpu_check(&mut self) -> Result<NvStatus, NvStatus> {
        Ok(NvStatus::OK)
    }
}

impl acr_unload::Services for DevinitIo<'_> {
    fn power_slot_160(&mut self) -> Result<NvStatus, NvStatus> {
        Ok(NvStatus::OK)
    }
    fn interrupt_service(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn memory_slot_f10(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
    fn vbios_slot_1b8(&mut self) -> Result<(), NvStatus> {
        Ok(())
    }
}

fn gp104_devinit_inputs() -> acr_unload::Inputs {
    acr_unload::Inputs {
        acr: acr_unload::AcrBytes::GV100,
        gpu: GpuFlags {
            byte_915: true,
            byte_917: false,
            byte_918: false,
            byte_919: false,
            byte_926: false,
        },
        gpu_91d: false,
        gpu_69e4: 0,
        gpu_22c0_1eb: false,
        gpu_914: false,
        gpu_252c: 0,
        // _nv028520rm skips ICD halt when byte_3b6 is set and Devinit is not
        // yet complete (0x2240c bit 1 == 0), which is always true here.
        gpu_97c: false,
        gpu_4de4: false,
        gpu_e00: 0,
        gpu_997: false,
        mc_present: true,
        pmu_9a2: false,
        pmu_state: 0,
        gpu_1e70_108: false,
        lpwr_234: true,
        memory_8ccf: false,
        vbios_2d8: false,
        clock: clock_gating::Inputs {
            gpu_22c8: Some(clock_gating::Object22c8 {
                ptr_11c0: false,
                byte_269: false,
                byte_280: false,
                child_11d8: None,
            }),
            gpu_6d41: false,
        },
        stale: [0; 5],
        max_imem_words: MAX_IMEM_WORDS,
    }
}

#[inline(never)]
pub(crate) fn cold_post_if_needed(
    guard: &mut LockedGpuRegisters,
    firmware: Option<&Result<LoadedPack, crate::firmware_pack::Error>>,
) {
    let pci = guard.pci_token();
    let Ok(post_reg) = guard.read(vbios_devinit::REG_DEVINIT_COMPLETED) else {
        return;
    };
    // Only launch cold-POST Devinit when `0x2240c` is a valid non-PRI-error word with bit 1 clear.
    if vbios_devinit::decode_devinit_posted_word(post_reg) != Some(false) {
        return;
    }
    unsafe { nv_rs_bringup_note(pci, NOTE_STAGE, 1) };
    let Some(Ok(loaded)) = firmware else {
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_0001) };
        return;
    };
    let Ok(pack) = loaded.pack() else {
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_0001) };
        return;
    };

    let Some(mut rom_buf) = HeapBuf::alloc(GV100_DEVINIT_PROM_BYTES) else {
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_0002) };
        return;
    };
    let Some(mut code_stage) = HeapBuf::alloc(DMA_BUF_BYTES) else {
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_0003) };
        return;
    };
    let Some(mut data_stage) = HeapBuf::alloc(DMA_BUF_BYTES) else {
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_0004) };
        return;
    };
    let Some(mut scratch) = HeapBuf::alloc(SCRATCH_BYTES) else {
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_0005) };
        return;
    };
    let Some(ws_buf) = HeapBuf::alloc(mem::size_of::<Workspace>()) else {
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_0006) };
        return;
    };

    // Read 256 KiB of PROM (0x300000..0x340000)
    let rom_slice = rom_buf.as_mut_slice();
    for (idx, chunk) in rom_slice.chunks_exact_mut(4).enumerate() {
        let Ok(w) = guard.read(rom::PROM_BASE + (idx as u32) * 4) else {
            unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_0007) };
            return;
        };
        chunk.copy_from_slice(&w.to_le_bytes());
    }

    let img = match vbios_devinit::parse_devinit_from_rom(rom_buf.as_slice()) {
        Ok(v) => v,
        Err(_) => {
            unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_0008) };
            return;
        }
    };
    let packed = match vbios_devinit::pack_devinit_buffers(
        rom_buf.as_slice(),
        &img,
        code_stage.as_mut_slice(),
        data_stage.as_mut_slice(),
    ) {
        Ok(v) => v,
        Err(_) => {
            unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_0009) };
            return;
        }
    };
    let code_size = packed.code_buf_size as usize;
    let data_size = packed.data_buf_size as usize;
    if code_size == 0 || code_size > DMA_BUF_BYTES || data_size == 0 || data_size > DMA_BUF_BYTES {
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_0009) };
        return;
    }
    unsafe { nv_rs_bringup_note(pci, NOTE_STAGE, 2) };

    let Ok(mut dma) = (unsafe { LinuxDma::from_owned_pci(pci, 32) }) else {
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_000a) };
        return;
    };
    let Ok(code_backing) = dma.allocate(packed.code_buf_size as u64, 0x1000) else {
        let _ = dma.close();
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_000b) };
        return;
    };
    let Ok(code_map) = dma.map(&code_backing) else {
        let _ = dma.release(&code_backing);
        let _ = dma.close();
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_000c) };
        return;
    };
    let Ok(data_backing) = dma.allocate(packed.data_buf_size as u64, 0x1000) else {
        let _ = dma.unmap(&code_backing, &code_map);
        let _ = dma.release(&code_backing);
        let _ = dma.close();
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_000d) };
        return;
    };
    let Ok(data_map) = dma.map(&data_backing) else {
        let _ = dma.release(&data_backing);
        let _ = dma.unmap(&code_backing, &code_map);
        let _ = dma.release(&code_backing);
        let _ = dma.close();
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_000e) };
        return;
    };

    let dma_ready = unsafe {
        dma.write_backing(&code_backing, 0, &code_stage.as_slice()[..code_size])
            .is_ok()
    } && dma
        .sync_for_device(&code_backing, &code_map, 0, packed.code_buf_size as u64)
        .is_ok()
        && unsafe {
            dma.write_backing(&data_backing, 0, &data_stage.as_slice()[..data_size])
                .is_ok()
        }
        && dma
            .sync_for_device(&data_backing, &data_map, 0, packed.data_buf_size as u64)
            .is_ok();
    if !dma_ready {
        let _ = dma.unmap(&data_backing, &data_map);
        let _ = dma.release(&data_backing);
        let _ = dma.unmap(&code_backing, &code_map);
        let _ = dma.release(&code_backing);
        let _ = dma.close();
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_000f) };
        return;
    }

    let desc = vbios_devinit::build_pmu_bl_desc(&packed, code_map.address, data_map.address);

    // Stock nv_pci_probe enables PCI bus mastering before any Falcon DMA.
    // On a cold-reset VFIO device, PCI_COMMAND_MASTER is still 0 here.
    let pci_cmd = guard.read(PCI_COMMAND).unwrap_or(u32::MAX);
    if pci_cmd == u32::MAX {
        let _ = dma.unmap(&data_backing, &data_map);
        let _ = dma.release(&data_backing);
        let _ = dma.unmap(&code_backing, &code_map);
        let _ = dma.release(&code_backing);
        let _ = dma.close();
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_0010) };
        return;
    }
    let master_was_on = pci_cmd & 4 != 0;
    if !master_was_on && unsafe { nv_rs_pci_bus_master(pci, true) } != 0 {
        let _ = dma.unmap(&data_backing, &data_map);
        let _ = dma.release(&data_backing);
        let _ = dma.unmap(&code_backing, &code_map);
        let _ = dma.release(&code_backing);
        let _ = dma.close();
        unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x8000_0011) };
        return;
    }
    // _nv031068rm (GPU+0x780, called in _nv000283rm right before _nv000286rm).
    let _ = guard.write(0x1100, 0xe);
    let _ = guard.write(0x9084, 0);

    // _nv051954rm (PMU+0x310) -> _nv052402rm (PMU+0x2f0): on a cold-reset GV100,
    // PREOS runs in Level-3 HS mode on PMU until NV_PBUS_VBIOS_SCRATCH(1) (0x1584)
    // bit 9 (0x200) is set and PMU halts (CPUCTL 0x10a100 bit 4).
    let s5 = (guard.read(0x1594).unwrap_or(0) >> 12) & 0xf;
    let s6 = (guard.read(0x1598).unwrap_or(0) >> 12) & 0xf;
    let pmu_cpuctl = guard.read(0x10_a100).unwrap_or(u32::MAX);
    if (s5 == 5 || s5 == 8) && s6 == 1 && pmu_cpuctl != u32::MAX && (pmu_cpuctl & 0x10) == 0 {
        let s1 = guard.read(0x1584).unwrap_or(u32::MAX);
        if s1 != u32::MAX {
            let _ = guard.write(0x1584, s1 | 0x200);
            for _ in 0..50_000u32 {
                let ctl = guard.read(0x10_a100).unwrap_or(u32::MAX);
                if ctl == u32::MAX || (ctl & 0x10) != 0 {
                    break;
                }
                unsafe { nv_rs_os_busy_us(1) };
            }
        }
    }

    let inputs = acr_unload::Inputs {
        acr: acr_unload::AcrBytes::GV100,
        gpu: GpuFlags {
            byte_915: true,
            byte_917: false,
            byte_918: false,
            byte_919: false,
            byte_926: false,
        },
        gpu_91d: false,
        gpu_69e4: 0,
        gpu_22c0_1eb: false,
        gpu_914: false,
        gpu_252c: 0,
        // _nv028520rm skips ICD halt when byte_3b6 is set and Devinit is not
        // yet complete (0x2240c bit 1 == 0), which is always true here.
        gpu_97c: true,
        gpu_4de4: false,
        gpu_e00: 0,
        gpu_997: false,
        mc_present: true,
        pmu_9a2: false,
        pmu_state: 0,
        gpu_1e70_108: false,
        lpwr_234: false,
        memory_8ccf: false,
        vbios_2d8: false,
        clock: clock_gating::Inputs {
            gpu_22c8: Some(providers::GV100_OBJECT_22C8),
            gpu_6d41: false,
        },
        stale: [0; 5],
        max_imem_words: MAX_IMEM_WORDS,
    };
    let mut flcn_state = acr_unload::PmuFalcon {
        byte_3a7: false,
        byte_3aa: false,
        byte_3af: false,
        byte_3b6: false,
        byte_3bb: false,
        byte_3be: false,
        byte_28c4: false,
    };
    let mut pmu_state = acr_unload::PmuState {
        saved_mailbox: None,
        byte_42f: false,
        word_f60: acr_unload::NO_IMAGE,
    };
    let ws = unsafe { &mut *(ws_buf.ptr.as_ptr() as *mut Workspace) };
    let mut io = DevinitIo {
        guard,
        monotonic_timeout: false,
    };
    let res = acr_unload::launch_hs(
        &mut io,
        &pack,
        ws,
        scratch.as_mut_slice(),
        &mut flcn_state,
        &mut pmu_state,
        &inputs,
        &desc,
    );
    let st = match res {
        Ok(s) => s.0,
        Err(_) => 0x8000_00ff,
    };
    let post_after = io
        .guard
        .read(vbios_devinit::REG_DEVINIT_COMPLETED)
        .unwrap_or(0);
    let fb_after = io.guard.read(0x10_0ce0).unwrap_or(0);
    unsafe {
        nv_rs_bringup_note(pci, NOTE_STATUS, st);
        nv_rs_bringup_note(pci, NOTE_POST_REG, post_after);
        nv_rs_bringup_note(pci, NOTE_FB_RANGE, fb_after);
    }

    let _ = dma.unmap(&data_backing, &data_map);
    let _ = dma.release(&data_backing);
    let _ = dma.unmap(&code_backing, &code_map);
    let _ = dma.release(&code_backing);
    let _ = dma.close();
}

fn stage_devinit_dma(
    dma: &mut LinuxDma,
    bytes: &[u8],
) -> Result<(Backing, DeviceMapping), BackendError> {
    let length = bytes.len() as u64;
    let backing = dma.allocate(length, 0x1000)?;
    let mapping = match dma.map(&backing) {
        Ok(mapping) => mapping,
        Err(error) => {
            dma.release(&backing)?;
            return Err(error);
        }
    };
    let result = unsafe { dma.write_backing(&backing, 0, bytes) }
        .and_then(|()| dma.sync_for_device(&backing, &mapping, 0, length));
    if let Err(error) = result {
        dma.unmap(&backing, &mapping)?;
        dma.release(&backing)?;
        return Err(error);
    }
    Ok((backing, mapping))
}

#[inline(never)]
fn run_gp104_devinit(
    guard: &mut LockedGpuRegisters,
    pack: &nv_rs_core::gpu::firmware_pack::Pack<'_>,
    workspace: &mut Workspace,
    scratch: &mut [u8],
    descriptor: &[u8; 0x54],
) -> Result<(), i32> {
    let pci = guard.pci_token();
    let mut io = DevinitIo {
        guard,
        monotonic_timeout: true,
    };
    io.guard.devinit_progress().set(DevinitProgress::LaunchIncomplete);
    if vbios_devinit::gp104_prepare_devinit(&mut io, false).is_err() {
        return Err(-5);
    }
    let mut falcon = acr_unload::PmuFalcon {
        byte_3b6: true,
        byte_3bb: true,
        ..acr_unload::PmuFalcon::default()
    };
    let mut pmu = acr_unload::PmuState {
        word_f60: acr_unload::NO_IMAGE,
        ..acr_unload::PmuState::default()
    };
    let inputs = gp104_devinit_inputs();
    let result = acr_unload::gp104_devinit_on_pmu(
        &mut io,
        pack,
        workspace,
        scratch,
        &mut falcon,
        &mut pmu,
        &inputs,
        descriptor,
    );
    let halted = io
        .guard
        .read(acr_load::PMU_BASE + flcn::CPUCTL)
        .is_ok_and(|word| {
            word != u32::MAX && word >> 20 != 0xbad && word & flcn::CPUCTL_HALTED != 0
        });
    let status = result.as_ref().map_or(0x8000_00ff, |status| status.0);
    unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, status) };
    if !halted {
        io.guard.devinit_progress().set(DevinitProgress::DmaRetained);
        return Err(-5);
    }

    if status == 0 {
        io.guard.devinit_progress().set(DevinitProgress::BusPending);
    }
    let bus = finish_gp104_bus(io.guard);
    if status == 0 && bus.is_ok() {
        io.guard.devinit_progress().set(DevinitProgress::Idle);
        Ok(())
    } else {
        Err(-5)
    }
}

fn finish_gp104_bus(guard: &mut LockedGpuRegisters) -> Result<(), i32> {
    let pci = guard.pci_token();
    let mut mask = bus_stage::INTERRUPT_MASK_AT_CONSTRUCT;
    bus_stage::gp104_finish_devinit(
        &mut crate::adapter_start::McReset(guard),
        &mut mask,
        |location, address, detail| unsafe {
            for value in [location, address, detail] {
                nv_rs_bringup_note(pci, 0x4449_00d0, value);
            }
        },
    )
    .map_err(|_| -5)
}

fn reconcile_gp104_bus(guard: &mut LockedGpuRegisters) -> Result<(), i32> {
    match guard.devinit_progress().get() {
        DevinitProgress::Fresh => {
            if !bus_stage::gp104_devinit_bus_ready(guard).map_err(|_| -5)? {
                finish_gp104_bus(guard)?;
            }
        }
        DevinitProgress::BusPending => finish_gp104_bus(guard)?,
        DevinitProgress::Idle => return Ok(()),
        _ => return Err(-5),
    }
    guard.devinit_progress().set(DevinitProgress::Idle);
    Ok(())
}

#[inline(never)]
fn capture_gp104_prom(guard: &mut LockedGpuRegisters) -> Result<HeapBuf, i32> {
    let mut prom = HeapBuf::alloc(GV100_DEVINIT_PROM_BYTES).ok_or(-12)?;
    for (index, word) in prom.as_mut_slice().chunks_exact_mut(4).enumerate() {
        let value = guard.read(rom::PROM_BASE + index as u32 * 4)?;
        word.copy_from_slice(&value.to_le_bytes());
    }
    Ok(prom)
}

/// The discrete GP104 first-open Devinit path verified on Tesla P4.
#[inline(never)]
fn gp104_cold_post(
    guard: &mut LockedGpuRegisters,
    firmware: &LoadedPack,
    prom: &[u8],
) -> Result<(), i32> {
    let pci = guard.pci_token();
    // The Pascal startup path has already enabled bus mastering.
    let command = guard.read(PCI_COMMAND)?;
    if command == u32::MAX || command >> 20 == 0xbad || command & 4 == 0 {
        return Err(-5);
    }
    let pack = firmware.pack().map_err(|_| -22)?;
    let image = vbios_devinit::parse_devinit_from_rom(prom).map_err(|_| -22)?;
    let mut code = HeapBuf::alloc(vbios_devinit::MAX_DEVINIT_DMA_BYTES).ok_or(-12)?;
    let mut data = HeapBuf::alloc(vbios_devinit::MAX_DEVINIT_DMA_BYTES).ok_or(-12)?;
    let packed =
        vbios_devinit::pack_devinit_buffers(prom, &image, code.as_mut_slice(), data.as_mut_slice())
            .map_err(|_| -22)?;
    let scratch_bytes = acr_unload::loader_scratch_bytes(&pack).map_err(|_| -22)?;
    let mut scratch = HeapBuf::alloc(scratch_bytes).ok_or(-12)?;
    let workspace = HeapBuf::alloc(mem::size_of::<Workspace>()).ok_or(-12)?;
    let workspace = unsafe { &mut *workspace.ptr.as_ptr().cast::<Workspace>() };
    unsafe { nv_rs_bringup_note(pci, NOTE_STAGE, 2) };

    let code_bytes = code
        .as_slice()
        .get(..packed.code_buf_size as usize)
        .ok_or(-22)?;
    let data_bytes = data
        .as_slice()
        .get(..packed.data_buf_size as usize)
        .ok_or(-22)?;
    let mut dma = unsafe { LinuxDma::from_owned_pci(pci, 32) }.map_err(|error| error.0)?;
    let mut code_dma = None;
    let mut data_dma = None;
    let result = (|| {
        code_dma = Some(stage_devinit_dma(&mut dma, code_bytes).map_err(|error| error.0)?);
        data_dma = Some(stage_devinit_dma(&mut dma, data_bytes).map_err(|error| error.0)?);
        let descriptor = vbios_devinit::build_pmu_bl_desc(
            &packed,
            code_dma.as_ref().ok_or(-5)?.1.address,
            data_dma.as_ref().ok_or(-5)?.1.address,
        );
        run_gp104_devinit(guard, &pack, workspace, scratch.as_mut_slice(), &descriptor)
    })();
    if guard.devinit_progress().get() != DevinitProgress::DmaRetained {
        for (backing, mapping) in [data_dma, code_dma].into_iter().flatten() {
            if dma.unmap(&backing, &mapping).is_ok() {
                let _ = dma.release(&backing);
            }
        }
        if dma.close_in_place().is_ok() {
            return result;
        }
    }
    guard.retain_devinit_dma(dma);
    unsafe { nv_rs_bringup_note(pci, NOTE_STAGE, 0x8000_0003) };
    Err(-5)
}

/// Run GP104 Devinit before Pascal runtime or framebuffer discovery.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) fn gp104_runtime_vram(
    guard: &mut LockedGpuRegisters,
    device: u16,
    firmware: &Result<LoadedPack, crate::firmware_pack::Error>,
) -> Result<Option<u64>, i32> {
    const TESLA_P4: u16 = 0x1bb3;
    const GTX_1070: u16 = 0x1b81;
    if !matches!(device, TESLA_P4 | GTX_1070) {
        return Ok(None);
    }
    let progress = guard.devinit_progress().get();
    if progress == DevinitProgress::DmaRetained {
        return Err(-5);
    }
    if matches!(progress, DevinitProgress::Fresh | DevinitProgress::Idle) && device == GTX_1070 {
        // A firmware-initialized 1070 can already report usable memory.
        let raw = guard.read(nv_rs_core::mmu::vram::LOCAL_MEMORY_RANGE)?;
        if raw == u32::MAX || raw >> 20 == 0xbad {
            return Err(-5);
        }
        if let Some(bytes) = nv_rs_core::mmu::vram::read_vram_bytes_for_family(
            nv_rs_core::gpu::chip_arch::ArchFamily::Pascal,
            |_| Some(raw),
        ) {
            reconcile_gp104_bus(guard)?;
            return Ok(Some(bytes));
        }
    }
    let posted = vbios_devinit::gp104_posted(guard).ok_or(-5)?;
    if !posted || progress == DevinitProgress::LaunchIncomplete {
        let firmware = firmware.as_ref().map_err(|e| match e {
            crate::firmware_pack::Error::Request(status) => *status,
            crate::firmware_pack::Error::Format(_) => -22,
        })?;
        let prom = capture_gp104_prom(guard)?;
        gp104_cold_post(guard, firmware, prom.as_slice())?;
    } else {
        reconcile_gp104_bus(guard)?;
    }
    vbios_devinit::gp104_posted_vram_bytes(guard).map(Some).ok_or(-5)
}

// --- GM204 ROM devinit, ported from nvidia-git (proven in-kernel on 0x13c2) ---

#[cfg(not(nv_rs_edu_guest))]
pub fn pmc_sweep_control(guard: &mut LockedGpuRegisters) {
    let pci = guard.pci_token();
    let mut io = DevinitIo {
        guard,
        monotonic_timeout: true,
    };
    let before = vbios_pmu::peek_device(&mut io, 0x200).unwrap_or(0xffff_ffff);
    unsafe { nv_rs_bringup_note(pci, 0x4449_0068, before) };
    for (index, bit) in [0x200u32, 0x400, 0x800, 0x2000, 0x8000, 0x10000]
        .iter()
        .enumerate()
    {
        let (enable, reset) =
            vbios_pmu::try_pmc_bit(&mut io, *bit).unwrap_or((0xffff_ffff, 0xffff_ffff));
        unsafe {
            nv_rs_bringup_note(pci, 0x4449_0069 + index as u32 * 2, enable);
            nv_rs_bringup_note(pci, 0x4449_006a + index as u32 * 2, reset);
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
fn gm204_vram_bytes(guard: &mut LockedGpuRegisters) -> Option<u64> {
    // Maxwell2 sizes VRAM from the FBPA geometry (`VramSizing::MaxwellFbpa { gm20x: true }`).
    // The previous body passed `|_| Some(raw)` as the register reader, so every FBPA/CSTATUS
    // read returned the single value from `0x100ce0`; `num_fbpas` then decoded to 0 and the
    // capacity always came back `None`, even after Devinit completed.
    let fbpa = {
        let mut read32 = |reg: u32| guard.read(reg).ok();
        nv_rs_core::mmu::vram::read_maxwell_fb_bytes(true, &mut read32)
    };
    if fbpa.is_some() {
        return fbpa;
    }
    // RM programs `0x100ce0` later, so it is only a fallback here.
    let raw = guard.read(nv_rs_core::mmu::vram::LOCAL_MEMORY_RANGE).ok()?;
    if raw == u32::MAX || raw >> 20 == 0xbad {
        return None;
    }
    Some(nv_rs_core::mmu::vram::maxwell_local_memory_range_bytes(raw))
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub fn gm204_runtime_vram(
    guard: &mut LockedGpuRegisters,
) -> Result<Option<u64>, i32> {
    let progress = guard.devinit_progress().get();
    if vbios_devinit::gp104_posted(guard).ok_or(-5)? && progress != DevinitProgress::LaunchIncomplete
    {
        reconcile_gp104_bus(guard)?;
        match gm204_vram_bytes(guard) {
            Some(bytes) => return Ok(Some(bytes)),
            // Posted, but the geometry decode is unusable (on GM204 `0x100ce0` reads 0,
            // so `read_vram_bytes_for_family` rejects it). FB is not actually up yet:
            // fall through to the ROM Devinit instead of reporting no capacity.
            None => unsafe {
                nv_rs_bringup_note(guard.pci_token(), 0x4c47_0155, 0xdead_0001)
            },
        }
    }
    let prom = capture_gp104_prom(guard)?;
    unsafe { nv_rs_bringup_note(guard.pci_token(), 0x4c47_0156, 1) };
    gm204_rom_devinit(guard, prom.as_slice())
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn gm204_rom_devinit(
    guard: &mut LockedGpuRegisters,
    prom: &[u8],
) -> Result<Option<u64>, i32> {
    let pci = guard.pci_token();
    let mut io = DevinitIo {
        guard,
        monotonic_timeout: true,
    };
    io.guard
        .devinit_progress()
        .set(DevinitProgress::LaunchIncomplete);
    // The userspace runner that reaches Devinit completion (`0x2240c` bit 1,
    // FB CSTATUS 0x400) never calls this preparation: it resets the PMU
    // through `PMC_ENABLE` and uploads. On GM204 the preparation writes the
    // PBUS/FB interrupt and timeout registers the application does not expect,
    // so it is skipped here. Set true to restore the Pascal sequence.
    const PREPARE_DEVINIT: bool = false;
    if PREPARE_DEVINIT && vbios_devinit::gp104_prepare_devinit(&mut io, false).is_err() {
        return Err(-5);
    }
    // PMU page state after our devinit preparation, before the PMU is touched.
    let pci = io.guard.pci_token();
    for (note, offset) in [
        (0x4449_0064u32, vbios_pmu::ITFEN),
        (0x4449_0065, vbios_pmu::ICD_COMMAND),
        (0x4449_0066, 0x100u32),
        (0x4449_0067, 0x1700u32),
    ] {
        let raw = if offset == 0x1700 {
            io.guard.read(offset).unwrap_or(0xffff_ffff)
        } else {
            io.guard.read(0x10_a000 + offset).unwrap_or(0xffff_ffff)
        };
        unsafe { nv_rs_bringup_note(pci, note, raw) };
    }
    let rom = vbios_pmu::Rom::new(prom);
    let reset_state = vbios_pmu::reset_state(&mut io).unwrap_or(0xffff_ffff);
    unsafe { nv_rs_bringup_note(pci, 0x4449_0018, reset_state) };
    // ICD instrumentation: baseline before the halt path runs.
    unsafe {
        nv_rs_bringup_note(pci, 0x4449_0068, vbios_pmu::peek(&mut io, vbios_pmu::ITFEN).unwrap_or(0xffff_ffff));
        nv_rs_bringup_note(pci, 0x4449_0069, vbios_pmu::peek(&mut io, vbios_pmu::ICD_COMMAND).unwrap_or(0xffff_ffff));
        nv_rs_bringup_note(pci, 0x4449_006a, vbios_pmu::peek(&mut io, 0x100).unwrap_or(0xffff_ffff));
    }
    // GM204 reset before the upload: clear and set the PMU bit of PMC_ENABLE,
    // which is what `gf100_pmu_reset` does on this chip. The ICD halt proved
    // one-way (notes 00f0-00f5) and `RESET` does not exist here.
    match vbios_pmu::pmc_reset(&mut io) {
        Ok((before, cleared, enabled)) => unsafe {
            nv_rs_bringup_note(pci, 0x4449_00f6, before);
            nv_rs_bringup_note(pci, 0x4449_00f7, cleared);
            nv_rs_bringup_note(pci, 0x4449_00f8, enabled);
            nv_rs_bringup_note(pci, 0x4449_00f9, vbios_pmu::cpuctl(&mut io).unwrap_or(0xffff_ffff));
        },
        Err(_) => unsafe { nv_rs_bringup_note(pci, 0x4449_00f6, 0xffff_ffff) },
    }
    let application = match vbios_pmu::load(&mut io, &rom) {
        Ok(application) => application,
        Err(error) => {
            let code = error.errno();
            unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, code as u32) };
            unsafe { nv_rs_bringup_note(pci, 0x4449_0013, error.kind()) };
            unsafe { nv_rs_bringup_note(pci, 0x4449_0014, prom.len() as u32) };
            unsafe { nv_rs_bringup_note(pci, 0x4449_0015, rom.word(0x1d0).unwrap_or(0xffff_ffff)) };
            unsafe { nv_rs_bringup_note(pci, 0x4449_0016, rom.word(0x1d4).unwrap_or(0xffff_ffff)) };
            unsafe { nv_rs_bringup_note(pci, 0x4449_0017, rom.word(0x36c).unwrap_or(0xffff_ffff)) };
            return Err(code);
        }
    };
    // Run 8: did the data image reach DMEM, and does the kick survive?
    unsafe {
        // Did the ICD halt latch, and where did it leave the core?
        nv_rs_bringup_note(pci, 0x4449_006b, vbios_pmu::peek(&mut io, vbios_pmu::ITFEN).unwrap_or(0xffff_ffff));
        nv_rs_bringup_note(pci, 0x4449_006c, vbios_pmu::peek(&mut io, vbios_pmu::ICD_COMMAND).unwrap_or(0xffff_ffff));
        nv_rs_bringup_note(pci, 0x4449_006d, vbios_pmu::peek(&mut io, 0x100).unwrap_or(0xffff_ffff));
        nv_rs_bringup_note(pci, 0x4449_0022, vbios_pmu::peek_dmem(&mut io, 0).unwrap_or(0xffff_ffff));
        nv_rs_bringup_note(pci, 0x4449_0023, vbios_pmu::peek_dmem(&mut io, 4).unwrap_or(0xffff_ffff));
        // Where did the argument block say the tables and scripts go, and what
        // is in DMEM before the core is started?
        nv_rs_bringup_note(pci, 0x4449_00fa, vbios_pmu::argument(&mut io, application.args_addr.wrapping_add(8), 8).unwrap_or(0xffff_ffff));
        nv_rs_bringup_note(pci, 0x4449_00fb, vbios_pmu::argument(&mut io, application.args_addr.wrapping_add(8), 0x10).unwrap_or(0xffff_ffff));
        nv_rs_bringup_note(pci, 0x4449_00fc, vbios_pmu::peek_dmem(&mut io, 0x10c).unwrap_or(0xffff_ffff));
        nv_rs_bringup_note(pci, 0x4449_00fd, vbios_pmu::peek_dmem(&mut io, 0x114).unwrap_or(0xffff_ffff));
        // Did the IMEM images land? Boot sits at 0, code at 0x100.
        nv_rs_bringup_note(pci, 0x4449_0100, vbios_pmu::peek_imem(&mut io, 0).unwrap_or(0xffff_ffff));
        nv_rs_bringup_note(pci, 0x4449_0101, vbios_pmu::peek_imem(&mut io, 4).unwrap_or(0xffff_ffff));
        nv_rs_bringup_note(pci, 0x4449_0102, vbios_pmu::peek_imem(&mut io, 0x100).unwrap_or(0xffff_ffff));
        nv_rs_bringup_note(pci, 0x4449_0103, vbios_pmu::peek_imem(&mut io, 0x104).unwrap_or(0xffff_ffff));
        // Read-only page probes; every write here is a side effect that can
        // disturb the running application (the userspace runner reproduces
        // Devinit completion with none of them).
        nv_rs_bringup_note(pci, 0x4449_002f, vbios_pmu::peek(&mut io, vbios_pmu::RESET_REGISTER).unwrap_or(0xffff_ffff));
        nv_rs_bringup_note(pci, 0x4449_0030, vbios_pmu::peek(&mut io, vbios_pmu::IDLE_REGISTER).unwrap_or(0xffff_ffff));
        nv_rs_bringup_note(pci, 0x4449_0032, vbios_pmu::peek_device(&mut io, 0x200).unwrap_or(0xffff_ffff));
        nv_rs_bringup_note(pci, 0x4449_0033, vbios_pmu::peek_device(&mut io, 0x80).unwrap_or(0xffff_ffff));
        nv_rs_bringup_note(pci, 0x4449_0034, vbios_pmu::peek_device(&mut io, 0x20c).unwrap_or(0xffff_ffff));
        nv_rs_bringup_note(pci, 0x4449_0024, vbios_pmu::kick(&mut io).unwrap_or(0xffff_ffff));
        nv_rs_bringup_note(pci, 0x4449_0025, vbios_pmu::status(&mut io).unwrap_or(0xffff_ffff));
    }
    let executed = vbios_pmu::execute(&mut io, application.init_addr);
    unsafe { nv_rs_bringup_note(pci, 0x4449_0026, u32::from(executed.is_err())) };
    unsafe {
        nv_rs_bringup_note(pci, 0x4449_00f4, vbios_pmu::peek(&mut io, vbios_pmu::ICD_COMMAND).unwrap_or(0xffff_ffff));
        nv_rs_bringup_note(pci, 0x4449_00f5, vbios_pmu::cpuctl(&mut io).unwrap_or(0xffff_ffff));
    }
    // gm200_devinit_post waits 2000 ms, one millisecond per read.
    let mut waited = 0u32;
    // Run 7 diagnostics: what the start left behind, and the argument block
    // the application reads its VBIOS table pointers from.
    unsafe {
        nv_rs_bringup_note(pci, 0x4449_0019, vbios_pmu::status(&mut io).unwrap_or(0xffff_ffff));
        nv_rs_bringup_note(pci, 0x4449_001a, vbios_pmu::cpuctl(&mut io).unwrap_or(0xffff_ffff));
        nv_rs_bringup_note(pci, 0x4449_001b, vbios_pmu::boot_vector(&mut io).unwrap_or(0xffff_ffff));
        for (index, address) in [0x10cu32, 0x114, 0x11c, 0x124].into_iter().enumerate() {
            let word = vbios_pmu::peek_dmem(&mut io, address).unwrap_or(0xffff_ffff);
            nv_rs_bringup_note(pci, 0x4449_001c + index as u32, word);
        }
    }
    while !vbios_pmu::started(&mut io).map_err(|_| -5)? {
        if waited == 1 {
            unsafe {
                nv_rs_bringup_note(pci, 0x4449_0020, vbios_pmu::status(&mut io).unwrap_or(0xffff_ffff));
                nv_rs_bringup_note(pci, 0x4449_0021, vbios_pmu::cpuctl(&mut io).unwrap_or(0xffff_ffff));
            }
        }
        if waited >= 2000 {
            let cpuctl = vbios_pmu::cpuctl(&mut io).unwrap_or(0);
            unsafe { nv_rs_bringup_note(pci, NOTE_STATUS, 0x65) };
            unsafe { nv_rs_bringup_note(pci, 0x4449_000b, cpuctl) };
            // The 0x10a040 status word is not a usable oracle on GM204 (it
            // reads zero even while the core is running), so a timeout here
            // says nothing about whether Devinit ran. Record the device-level
            // state and let the caller find out from the FB instead.
            unsafe {
                nv_rs_bringup_note(pci, 0x4449_00e0, io.guard.read(0x2_240c).unwrap_or(0xffff_ffff));
                nv_rs_bringup_note(pci, 0x4449_00e1, io.guard.read(0x1_00ce0).unwrap_or(0xffff_ffff));
                nv_rs_bringup_note(pci, 0x4449_00e2, io.guard.read(0x11_020c).unwrap_or(0xffff_ffff));
                // Did the application write anything into DMEM?
                nv_rs_bringup_note(pci, 0x4449_00fe, vbios_pmu::peek_dmem(&mut io, 0x10c).unwrap_or(0xffff_ffff));
                nv_rs_bringup_note(pci, 0x4449_00ff, vbios_pmu::peek_dmem(&mut io, 0x114).unwrap_or(0xffff_ffff));
            }
            break;
        }
        if flcn::Io::delay_us(&mut io, 1_000).is_err() {
            return Err(-5);
        }
        waited += 1;
    }
    io.guard.devinit_progress().set(DevinitProgress::BusPending);
    finish_gp104_bus(io.guard)?;
    // Devinit has finished, so the engines it initialised can be enabled: stock
    // sets `PMC_ENABLE` bit 12 (GR) here, and until it is set every FECS/GR
    // aperture read faults with `0xbadf****` and `gr_bringup` refuses with
    // -95. Enable it only when the application actually completed.
    let post = io.guard.read(0x0002_240c).unwrap_or(0);
    let pmc = io.guard.read(0x0000_0200).unwrap_or(0xffff_ffff);
    unsafe {
        nv_rs_bringup_note(pci, 0x4c47_0130, pmc);
        nv_rs_bringup_note(pci, 0x4c47_0131, post);
    }
    if post & 2 != 0 && pmc != 0xffff_ffff && pmc & 0x1000 == 0 {
        let _ = io.guard.write(0x0000_0200, pmc | 0x1000);
        let after = io.guard.read(0x0000_0200).unwrap_or(0xffff_ffff);
        unsafe { nv_rs_bringup_note(pci, 0x4c47_0132, after) };
    }
    io.guard.devinit_progress().set(DevinitProgress::Idle);
    Ok(gm204_vram_bytes(io.guard))
}
