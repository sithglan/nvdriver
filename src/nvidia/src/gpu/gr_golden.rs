//! GV100 FECS golden context initialization: `_nv031734rm` (ctxsw reset),
//! `_nv031605rm` (FECS bind instance block), `_nv033275rm` (netlist `sw_ctx_load`,
//! `sw_bundle_init`, `sw_veid_bundle_init`, `sw_method_init` replay), and
//! `_nv013582rm` mode 2 (FECS WFI golden save).
//!
//! Every register offset, bitmask, mailbox clear register (`0x409840` via
//! `_nv031679rm`), instance operand encoding (`0x8000_0000 | (phys >> 12)` via
//! `_nv033352rm`), and method class filter (`_nv041172rm`) is verified against
//! `nv-kernel.o_binary` (580.178.04) and physical GV100 transcript lines
//! 169469-177468.
use crate::mmu::ramin::Aperture;
use nv_rs_abi::NvStatus;

pub const GR_STATUS: u32 = 0x40_0700;
pub const GR_ACTIVITY_PENDING: u32 = 0x40_060c;
pub const GR_CUR_CTX: u32 = 0x40_9b00;
pub const PMC_ENABLE: u32 = 0x200;
pub const PMC_ENABLE_GR: u32 = 1 << 12;

pub const FE_CTXSW_USER_STATE: u32 = 0x40_4170;
pub const FE_CTXSW_HALT_REG: u32 = 0x40_4154;
pub const FE_BUNDLE_ADDR: u32 = 0x40_0200;
pub const FE_BUNDLE_DATA: u32 = 0x40_0204;
pub const FE_BUNDLE_CONFIG: u32 = 0x40_0208;
pub const FE_METHOD_ADDR: u32 = 0x40_4488;
pub const FE_METHOD_DATA: u32 = 0x40_448c;
pub const GR_CLK_GATE_CTRL: u32 = 0x40_0088;

pub const FECS_METHOD_DATA: u32 = 0x40_9500;
pub const FECS_METHOD_PUSH: u32 = 0x40_9504;
pub const FECS_CTXSW_RESET_CTL: u32 = 0x40_9614;
pub const FECS_MAILBOX0: u32 = 0x40_9800;
pub const FECS_MAILBOX0_CLEAR: u32 = 0x40_9840;
pub const FECS_FORCE_CLK: u32 = 0x40_988c;
pub const GPCCS_FORCE_CLK: u32 = 0x41_a88c;
pub const BE_FORCE_CLK: u32 = 0x40_8a14;

pub const FECS_METHOD_SAVE: u32 = 0x01;
pub const FECS_METHOD_BIND: u32 = 0x03;
pub const FECS_METHOD_GOLDEN_SAVE: u32 = 0x09;

pub const CWD_GPC_TPC_ID_BASE: u32 = 0x40_5870;
pub const PD_GPC_TPC_ID_BASE: u32 = 0x40_6028;
pub const CWD_FS: u32 = 0x40_5b00;
pub const CWD_SM_ID_BASE: u32 = 0x40_5b60;
pub const CWD_GPC_TPC_SM_ID_BASE: u32 = 0x40_5ba0;
pub const GPC_UNICAST_BASE: u32 = 0x50_0000;
pub const GPC_STRIDE: u32 = 0x8000;
pub const TPC_IN_GPC_BASE: u32 = 0x4000;
pub const TPC_STRIDE: u32 = 0x800;
pub const PPC_IN_GPC_BASE: u32 = 0x3000;
pub const PPC_STRIDE: u32 = 0x200;
pub const GV100_MAX_SUBCTX: u32 = 64;

pub const SCC_RM_BUNDLE_CB_BASE: u32 = 0x40_8004;
pub const SCC_RM_BUNDLE_CB_SIZE: u32 = 0x40_8008;
/// `gf100_grctx_generate`: "Init SCC RAM" (`0x40802c = 1`), written inside the context-switch
/// reset window immediately before the context allocation and the FECS bind.
pub const SCC_RAM_INIT: u32 = 0x40_802c;
pub const SCC_RM_PAGEPOOL_BASE: u32 = 0x40_800c;
pub const SCC_RM_PAGEPOOL: u32 = 0x40_8010;
pub const GPCS_SWDX_RM_BUNDLE_CB_BASE: u32 = 0x41_8e24;
pub const GPCS_SWDX_RM_BUNDLE_CB_SIZE: u32 = 0x41_8e28;
pub const GPCS_GCC_RM_PAGEPOOL_BASE: u32 = 0x41_9004;
pub const GPCS_GCC_RM_PAGEPOOL: u32 = 0x41_9008;
pub const GPCS_ATTRIB_CB_BASE: u32 = 0x41_9e00;
pub const GPCS_ATTRIB_CB_SIZE: u32 = 0x41_9e04;

/// GPU virtual addresses and sizes of the GV100 global GR circular buffers
/// programmed directly to registers by `_nv033774rm(..., 0)` (Row 9 of `_nv033275rm`).
#[derive(Clone, Copy, Debug, Default)]
pub struct GlobalCtxBuffers {
    /// `BUNDLE_CB` GPU VA (e.g. `0x1_0000_6000`), size `0x3000`.
    pub bundle_cb_va: u64,
    pub bundle_cb_size: u32,
    /// `PAGEPOOL` GPU VA (e.g. `0x1_0020_0000`), size `0x2_0000`.
    pub pagepool_va: u64,
    /// `ATTRIBUTE_CB` GPU VA (e.g. `0x1_0100_0000`), size `0x98_2c00`.
    pub attrib_cb_va: u64,
    pub attrib_cb_size: u32,
}

use core::sync::atomic::{AtomicU32, Ordering};

pub const TIMEOUT: NvStatus = NvStatus(0x65);

/// `fecs_bind` mailbox handshake probes, read out by the kernel bringup notes.
pub static BIND_MB_FIRST: AtomicU32 = AtomicU32::new(0);
pub static BIND_MB_LAST: AtomicU32 = AtomicU32::new(0);
pub static BIND_POLLS: AtomicU32 = AtomicU32::new(0);
/// Falcon MAILBOX0 (`base + 0x040`). `FECS_MAILBOX0` (0x409800) is inside the DMEM aperture,
/// so on Maxwell2 the status may be deposited here instead.
pub static BIND_ALT_FIRST: AtomicU32 = AtomicU32::new(0);
pub static BIND_ALT_LAST: AtomicU32 = AtomicU32::new(0);
/// `0x409804` and `0x40981c` right after the bind push and at the end of the poll window, so a
/// reply latched in the `ctrl_ctxsw` mailbox or a ctxsw trace word is not mistaken for silence.
pub static BIND_CTXSW_FIRST: AtomicU32 = AtomicU32::new(0);
pub static BIND_CTXSW_LAST: AtomicU32 = AtomicU32::new(0);
pub static BIND_TRACE_FIRST: AtomicU32 = AtomicU32::new(0);
pub static BIND_TRACE_LAST: AtomicU32 = AtomicU32::new(0);
/// FECS `CPUCTL` (`0x409100`) sampled between the sub-steps of `ctxsw_reset`. The ACR leaves
/// it at `0x60` (alias-enable plus one status bit); after the reset pulse it reads `0x40`, so
/// these samples locate which write deasserts that status bit.
pub static CTXSW_CPUCTL_ENTER: AtomicU32 = AtomicU32::new(0);
pub static CTXSW_CPUCTL_CLOCKS: AtomicU32 = AtomicU32::new(0);
pub static CTXSW_CPUCTL_PULSE: AtomicU32 = AtomicU32::new(0);
pub static CTXSW_CPUCTL_EXIT: AtomicU32 = AtomicU32::new(0);
/// FECS interrupt/error status (`0x409c18`) sampled between the golden sub-steps. The ACR
/// leaves it clear (`474f0026 = 0`) and the probe does not set it (`474f0027 = 0`), so a
/// non-zero value here names the first sub-step that faults the ucode.
pub static GOLDEN_ISR_RESET: AtomicU32 = AtomicU32::new(0);
pub static GOLDEN_ISR_BIND: AtomicU32 = AtomicU32::new(0);
pub static GOLDEN_ISR_REPLAY: AtomicU32 = AtomicU32::new(0);
pub static GOLDEN_ISR_SAVE: AtomicU32 = AtomicU32::new(0);
pub static GOLDEN_ISR_UNLOAD: AtomicU32 = AtomicU32::new(0);
pub const GENERIC: NvStatus = NvStatus(0xffff);

pub(crate) const MAX_POLLS: u32 = 2_000_000; // 2000 ms at 1 us per poll, as nouveau

/// Netlist regions and floorsweep geometry replayed by `_nv033275rm` + `_nv033195rm`.
#[derive(Clone, Copy, Debug, Default)]
pub struct GoldenRegions<'a> {
    /// Netlist region 4: 8-byte `(addr, data)` pairs (`GRinfo + 0x68/0x70`).
    pub sw_bundle_init: &'a [u8],
    /// Netlist region 5: 12-byte `(addr, index, value)` triples (`GRinfo + 0x180/0x188`).
    pub sw_ctx_load: &'a [u8],
    /// Netlist region 7: 8-byte `(addr, data)` pairs (`GRinfo + 0x98/0xa0`).
    pub sw_method_init: &'a [u8],
    /// Netlist region 0x1c: 8-byte `(addr, data)` pairs (`GRinfo + 0x78/0x80`).
    pub sw_veid_bundle_init: &'a [u8],
    /// Per-GPC TPC counts (up to 32 GPCs; unused entries are 0) for `_nv033195rm`.
    pub gpc_tpc_counts: [u8; 32],
    /// Active GPC count (`Graphics+c78`) for `CWD_FS` (`0x405b00`).
    pub gpc_count: u8,
    /// Total active TPC count (`Graphics+c90`) for `CWD_FS` (`0x405b00`).
    pub tpc_count: u8,
}

/// Register and delay provider for golden context creation.
pub trait Io {
    fn read32(&mut self, offset: u32) -> u32;
    fn write32(&mut self, offset: u32, value: u32);
    fn delay_us(&mut self, microseconds: u32);
}

/// Instance-block target field (bits 29:28) of the FECS operand; same
/// encoding as the RAMIN PDB aperture (`VID_MEM` 0, `SYS_MEM_COH` 2, `SYS_MEM_NCOH` 3).
const fn aperture_target(aperture: Aperture) -> u32 {
    match aperture {
        Aperture::Video => 0,
        Aperture::SystemCoherent => 2,
        Aperture::SystemNoncoherent => 3,
    }
}

/// `_nv033352rm(gpu, gr, phys_addr, 1)`: FECS instance operand
/// `0x8000_0000 | (target << 28) | ((phys_addr >> 12) & 0x0fff_ffff)`.
#[inline]
pub const fn inst_block_word(phys_addr: u64, aperture: Aperture) -> u32 {
    0x8000_0000 | (aperture_target(aperture) << 28) | (((phys_addr >> 12) as u32) & 0x0fff_ffff)
}

/// `inst_block_word` for `ADDR_FBMEM` (VID_MEM, target = 0).
#[inline]
pub const fn inst_block_word_vidmem(phys_addr: u64) -> u32 {
    inst_block_word(phys_addr, Aperture::Video)
}

/// `_nv041172rm(class_id)`: maps a method-init class ID to its GR class kind:
/// `0` = 3D, `1` = 2D (`0x902d`), `2` = I2M (`0xa140`/`0xcd40`), `3` = Compute, `4` = unknown.
pub const fn method_class_kind(class_id: u16) -> u32 {
    match class_id {
        0xb097 | 0xb197 | 0xc097 | 0xc197 | 0xc397 | 0xc597 | 0xc697 | 0xc797 | 0xc997 | 0xcb97
        | 0xcd97 | 0xce97 => 0,
        0x902d => 1,
        0xa140 | 0xcd40 => 2,
        0xb0c0 | 0xb1c0 | 0xc0c0 | 0xc1c0 | 0xc3c0 | 0xc5c0 | 0xc6c0 | 0xc7c0 | 0xc9c0 | 0xcbc0
        | 0xcdc0 | 0xcec0 => 3,
        _ => 4,
    }
}

pub(crate) use super::bar0_poll::is_pri_fault_word as is_pri_error;

/// Polls GR until idle (`_nv033729rm` core check: `0x400700`, `0x409b00`, `0x200`, `0x40060c`).
pub fn wait_gr_idle<I: Io>(io: &mut I) -> NvStatus {
    for _ in 0..MAX_POLLS {
        let status = io.read32(GR_STATUS);
        let cur = io.read32(GR_CUR_CTX);
        let pmc = io.read32(PMC_ENABLE);
        if is_pri_error(status) || is_pri_error(cur) || is_pri_error(pmc) {
            return TIMEOUT;
        }
        let enabled = (pmc & PMC_ENABLE_GR) != 0;
        if (cur & 0x8000_0000) == 0 || !enabled {
            return NvStatus::OK;
        }
        let pending = io.read32(GR_ACTIVITY_PENDING);
        if is_pri_error(pending) {
            return TIMEOUT;
        }
        if (pending & 1) == 0 {
            return NvStatus::OK;
        }
        io.delay_us(1);
    }
    TIMEOUT
}

/// `_nv031734rm` (slot `+0xf70`): halt FE ctxsw, force FECS/GPCCS/BE clocks,
/// assert & release ctxsw reset (`0x409614 = 0x70` -> `0x770`), restore clocks, unhalt FE.
pub fn ctxsw_reset<I: Io>(io: &mut I) -> NvStatus {
    CTXSW_CPUCTL_ENTER.store(io.read32(FECS_CPUCTL), Ordering::Relaxed);
    io.write32(FE_CTXSW_USER_STATE, 0x12);
    let mut halted = false;
    for _ in 0..MAX_POLLS {
        let state = io.read32(FE_CTXSW_USER_STATE);
        if is_pri_error(state) {
            io.write32(FE_CTXSW_USER_STATE, 0x10);
            return TIMEOUT;
        }
        if (state & 0x10) == 0 {
            halted = true;
            break;
        }
        io.delay_us(1);
    }
    if !halted {
        io.write32(FE_CTXSW_USER_STATE, 0x10);
        return TIMEOUT;
    }

    // Slot +0x1240(1) (_nv031731rm): force FECS/GPCCS/BE clocks on + readback.
    // FE is halted from here until FE_CTXSW_USER_STATE = 0x10; every error exit
    // must issue a best-effort FE unhalt so context switching is not left stopped.
    let fecs_clk = io.read32(FECS_FORCE_CLK);
    if is_pri_error(fecs_clk) {
        io.write32(FE_CTXSW_USER_STATE, 0x10);
        return TIMEOUT;
    }
    io.write32(FECS_FORCE_CLK, fecs_clk | 0x10);
    let _ = io.read32(FECS_FORCE_CLK);
    let gpccs_clk = io.read32(GPCCS_FORCE_CLK);
    if is_pri_error(gpccs_clk) {
        io.write32(FECS_FORCE_CLK, fecs_clk & !0x10);
        let _ = io.read32(FECS_FORCE_CLK);
        io.write32(FE_CTXSW_USER_STATE, 0x10);
        return TIMEOUT;
    }
    io.write32(GPCCS_FORCE_CLK, gpccs_clk | 0x10);
    let _ = io.read32(GPCCS_FORCE_CLK);
    let be_clk = io.read32(BE_FORCE_CLK);
    if is_pri_error(be_clk) {
        io.write32(GPCCS_FORCE_CLK, gpccs_clk & !0x10);
        let _ = io.read32(GPCCS_FORCE_CLK);
        io.write32(FECS_FORCE_CLK, fecs_clk & !0x10);
        let _ = io.read32(FECS_FORCE_CLK);
        io.write32(FE_CTXSW_USER_STATE, 0x10);
        return TIMEOUT;
    }
    io.write32(BE_FORCE_CLK, be_clk | 0x10);
    let _ = io.read32(BE_FORCE_CLK);

    // Slot +0x11a0 (_nv033330rm): ctxsw reset pulse (3 us + readback each).
    CTXSW_CPUCTL_CLOCKS.store(io.read32(FECS_CPUCTL), Ordering::Relaxed);
    io.write32(FECS_CTXSW_RESET_CTL, 0x70);
    io.delay_us(3);
    let _ = io.read32(FECS_CTXSW_RESET_CTL);
    io.write32(FECS_CTXSW_RESET_CTL, 0x770);
    io.delay_us(3);
    let _ = io.read32(FECS_CTXSW_RESET_CTL);
    CTXSW_CPUCTL_PULSE.store(io.read32(FECS_CPUCTL), Ordering::Relaxed);

    // Slot +0x1240(0) (_nv031731rm): clear force-clock bit 4 + readback.
    let mut cleanup_ok = true;
    for (reg, prev) in [
        (FECS_FORCE_CLK, fecs_clk),
        (GPCCS_FORCE_CLK, gpccs_clk),
        (BE_FORCE_CLK, be_clk),
    ] {
        let v = io.read32(reg);
        if is_pri_error(v) {
            cleanup_ok = false;
            io.write32(reg, prev & !0x10);
        } else {
            io.write32(reg, v & !0x10);
        }
        let _ = io.read32(reg);
    }
    if !cleanup_ok {
        io.write32(FE_CTXSW_USER_STATE, 0x10);
        return TIMEOUT;
    }

    io.write32(FE_CTXSW_USER_STATE, 0x10);
    for _ in 0..MAX_POLLS {
        let state = io.read32(FE_CTXSW_USER_STATE);
        if is_pri_error(state) {
            return TIMEOUT;
        }
        if (state & 0x10) == 0 {
            CTXSW_CPUCTL_EXIT.store(io.read32(FECS_CPUCTL), Ordering::Relaxed);
            return NvStatus::OK;
        }
        io.delay_us(1);
    }
    TIMEOUT
}

/// `_nv031605rm` for a video-memory instance block.
pub fn fecs_bind<I: Io>(io: &mut I, inst_block_phys: u64) -> NvStatus {
    fecs_bind_with_aperture(io, inst_block_phys, Aperture::Video)
}

fn bind_tail<I: Io>(io: &mut I) {
    BIND_CTXSW_LAST.store(io.read32(FECS_CTXSW_STATUS), Ordering::Relaxed);
    BIND_TRACE_LAST.store(io.read32(FECS_CTXSW_TRACE), Ordering::Relaxed);
}

/// `_nv031605rm`: clears `0x409840 = 0x30`, submits FECS method `0x03` with
/// `inst_block_word(inst_block_phys, aperture)`, polls `0x409800` for `0x10` (ok) or `0x21` (fail).
pub fn fecs_bind_with_aperture<I: Io>(
    io: &mut I,
    inst_block_phys: u64,
    aperture: Aperture,
) -> NvStatus {
    let inst_word = inst_block_word(inst_block_phys, aperture);
    // nouveau `gf100_gr_fecs_bind_pointer`: clear status bits 4:5 of 0x409800 itself; the old
    // code wrote 0x30 to a different register (0x409840) and then compared for equality.
    let stat = io.read32(FECS_MAILBOX0);
    io.write32(FECS_MAILBOX0, stat & !0x30);
    // Diagnostic only, not in the original: `probe_fecs_state` leaves `0x409804` at the `0x39`
    // ctxsw ack, so a bind ack deposited in that register would be indistinguishable from it.
    // Clearing it makes "did bind reply at all, and where" observable. `0` is the idle value
    // `gf100_gr_fecs_ctrl_ctxsw` itself writes before a push.
    io.write32(FECS_CTXSW_STATUS, 0);
    io.write32(FECS_METHOD_DATA, inst_word);
    io.write32(FECS_METHOD_PUSH, FECS_METHOD_BIND);
    // Independent observation channels: the `ctrl_ctxsw` mailbox (`0x409804`) and the ctxsw
    // trace word (`0x40981c`). Sampled once after the push and again when the window closes.
    let ctxsw = io.read32(FECS_CTXSW_STATUS);
    let trace = io.read32(FECS_CTXSW_TRACE);
    BIND_CTXSW_FIRST.store(ctxsw, Ordering::Relaxed);
    BIND_CTXSW_LAST.store(ctxsw, Ordering::Relaxed);
    BIND_TRACE_FIRST.store(trace, Ordering::Relaxed);
    BIND_TRACE_LAST.store(trace, Ordering::Relaxed);
    let mut first = true;
    let mut alt_first = true;
    for _ in 0..MAX_POLLS {
        let mb0 = io.read32(FECS_MAILBOX0);
        if first {
            BIND_MB_FIRST.store(mb0, Ordering::Relaxed);
            first = false;
        }
        BIND_MB_LAST.store(mb0, Ordering::Relaxed);
        BIND_POLLS.fetch_add(1, Ordering::Relaxed);
        let alt = io.read32(0x40_9040);
        if alt_first {
            BIND_ALT_FIRST.store(alt, Ordering::Relaxed);
            alt_first = false;
        }
        BIND_ALT_LAST.store(alt, Ordering::Relaxed);
        // `0x409040` is sampled for diagnostics only: on GM204 it stayed 0 for the whole window,
        // so it must not decide the verdict (the status register is `0x409800`).
        if mb0 == u32::MAX {
            bind_tail(io);
            return TIMEOUT;
        }
        if is_pri_error(mb0) {
            bind_tail(io);
            return TIMEOUT;
        }
        if mb0 & 0x20 != 0 {
            return GENERIC;
        }
        if mb0 & 0x10 != 0 {
            return NvStatus::OK;
        }
        io.delay_us(1);
    }
    bind_tail(io);
    TIMEOUT
}

/// `_nv013582rm` for a video-memory instance block.
pub fn fecs_save<I: Io>(io: &mut I, inst_block_phys: u64, method: u32) -> NvStatus {
    fecs_save_with_aperture(io, inst_block_phys, Aperture::Video, method)
}

/// `_nv013582rm` mode 0 (method `0x01`) or mode 2 (method `0x09`):
/// clears `0x409840 = 0x03`, submits FECS method with `inst_block_word(inst_block_phys, aperture)`,
/// polls `0x409800` for `0x01` (ok) or `0x02` (fail).
pub fn fecs_save_with_aperture<I: Io>(
    io: &mut I,
    inst_block_phys: u64,
    aperture: Aperture,
    method: u32,
) -> NvStatus {
    let inst_word = inst_block_word(inst_block_phys, aperture);
    // nouveau `gf100_gr_fecs_wfi_golden_save`: clear status bits 0:1 of 0x409800.
    let stat = io.read32(FECS_MAILBOX0);
    io.write32(FECS_MAILBOX0, stat & !0x3);
    io.write32(FECS_METHOD_DATA, inst_word);
    io.write32(FECS_METHOD_PUSH, method);
    for _ in 0..MAX_POLLS {
        let mb0 = io.read32(FECS_MAILBOX0);
        if mb0 == u32::MAX {
            return TIMEOUT;
        }
        if is_pri_error(mb0) {
            return TIMEOUT;
        }
        if mb0 & 0x02 != 0 {
            return GENERIC;
        }
        if mb0 & 0x01 != 0 {
            return NvStatus::OK;
        }
        io.delay_us(1);
    }
    TIMEOUT
}

/// `_nv013582rm` mode 2: FECS WFI golden save (method `0x09`).
pub fn fecs_golden_save<I: Io>(io: &mut I, inst_block_phys: u64) -> NvStatus {
    fecs_save(io, inst_block_phys, FECS_METHOD_GOLDEN_SAVE)
}

/// `_nv033702rm`: unloads the scratch context via FECS bind (method `0x03`) +
/// save/unload (method `0x01`), then clears bit 31 of `0x409b00` (`GR_CUR_CTX`).
pub fn fecs_unload_ctx<I: Io>(io: &mut I, inst_block_phys: u64) -> NvStatus {
    let st = fecs_bind(io, inst_block_phys);
    if st != NvStatus::OK {
        return st;
    }
    let st = fecs_save(io, inst_block_phys, FECS_METHOD_SAVE);
    let cur = io.read32(GR_CUR_CTX);
    io.write32(GR_CUR_CTX, cur & 0x7fff_ffff);
    st
}

/// Falcon `FECS` identity/state registers sampled by the Maxwell2 discriminator.
pub const FECS_CPUCTL: u32 = 0x40_9100;
pub const FECS_BOOTVEC: u32 = 0x40_9104;
pub const FECS_DMACTL: u32 = 0x40_910c;
/// Falcon `FECS` reglist operand register (`gf100_gr_fecs_set_reglist_*`).
pub const FECS_REGLIST_OPERAND: u32 = 0x40_9810;
/// `gf100_gr_fecs_ctrl_ctxsw` reply register (a second method mailbox; `0x409500` is the data).
pub const FECS_CTXSW_STATUS: u32 = 0x40_9804;
/// `gf100_gr_chsw_load` context-switch trace register (firmware path reads bit `0x00080000`).
pub const FECS_CTXSW_TRACE: u32 = 0x40_981c;
/// FECS interrupt/error status (`gf100_gr_ctxctl_isr`).
pub const FECS_IRQ_STATUS: u32 = 0x40_9c18;
/// FECS ucode error code; `E_BAD_FWMTHD` names a rejected method.
pub const FECS_ERROR_CODE: u32 = 0x40_9814;
/// FECS interrupt clear (`gf100_gr_ctxctl_isr` writes back the serviced bits).
pub const FECS_ISR_CLEAR: u32 = 0x40_9c20;
/// The FECS ISR bit raised by the golden-context `bind` push.
pub const FECS_ISR_CTXSW_FAULT: u32 = 0x0001_0000;
/// FECS error address (`subc << 16 | mthd << 2`) for the `E_BAD_FWMTHD` case.
pub const FECS_ERROR_ADDR: u32 = 0x40_980c;

/// `gf100_gr_fecs_discover_reglist_image_size`: operand `1`, reply in `0x409800`.
pub const FECS_METHOD_DISCOVER_REGLIST_SIZE: u32 = 0x30;
/// `gf100_gr_fecs_set_reglist_bind_instance`: operand in `0x409810`, reply `== 1`.
pub const FECS_METHOD_REGLIST_BIND_INSTANCE: u32 = 0x31;
/// `gf100_gr_fecs_set_reglist_virtual_address`: operand in `0x409810`, reply `== 1`.
pub const FECS_METHOD_REGLIST_VIRTUAL_ADDRESS: u32 = 0x32;
/// `gf100_gr_fecs_ctrl_ctxsw`: stop (`0x38`) / start (`0x39`) context switching.
pub const FECS_METHOD_CTXSW_STOP: u32 = 0x38;
pub const FECS_METHOD_CTXSW_START: u32 = 0x39;

/// Discriminator poll window: 100 ms at 1 us per poll. A live falcon acknowledges in
/// microseconds; the observed failure mode stayed frozen for the full 2 s `MAX_POLLS` window.
/// Four probes therefore cost at most ~0.4 s of busy-wait instead of 8 s.
pub(crate) const DISCRIMINATOR_POLLS: u32 = 100_000;

/// Falcon identity/state and method-mailbox acknowledgements sampled by the Maxwell2
/// discriminator (plan addendum). A zero acknowledgement field means the ACR-loaded
/// `_nv031605rm` instance did not service MMIO during the probe window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FecsProbe {
    pub cpuctl: u32,
    pub bootvec: u32,
    pub dmactl: u32,
    /// Reply to method `0x30` (reglist image size), `0` on timeout.
    pub reglist_size: u32,
    /// Reply to method `0x31` (bind instance), `0` on timeout.
    pub bind_instance: u32,
    /// Reply to method `0x32` (virtual address), `0` on timeout.
    pub reglist_va: u32,
    /// Reply to method `0x38` (stop ctxsw), `0` on timeout.
    pub ctxsw_stop: u32,
    /// Reply to method `0x39` (start ctxsw), `0` on timeout.
    pub ctxsw_start: u32,
    /// Last raw `0x409800` read, so a latched-but-ignored operand stays visible.
    pub mailbox0: u32,
    /// FECS interrupt/error status at probe entry. A non-zero value here predates the golden
    /// attempt, so it names a fault left behind by the ACR bootstrap rather than by `bind`.
    pub isr: u32,
    /// FECS interrupt/error status after the probe's own method pushes. A non-zero value means
    /// the probe itself faults the ucode, so the golden sequence must not be blamed.
    pub isr_after: u32,
}

/// Pushes one FECS method with `data` and returns the first non-zero `0x409800` value.
fn fecs_method_reply<I: Io>(io: &mut I, method: u32, data: u32) -> u32 {
    io.write32(FECS_MAILBOX0, 0);
    io.write32(FECS_METHOD_DATA, data);
    io.write32(FECS_METHOD_PUSH, method);
    for _ in 0..DISCRIMINATOR_POLLS {
        let mb0 = io.read32(FECS_MAILBOX0);
        if mb0 != 0 {
            return mb0;
        }
        io.delay_us(1);
    }
    0
}

/// `gf100_gr_fecs_ctrl_ctxsw`: reply lands in `0x409804`, not `0x409800`.
fn fecs_ctrl_ctxsw<I: Io>(io: &mut I, method: u32) -> u32 {
    io.write32(FECS_CTXSW_STATUS, u32::MAX);
    io.write32(FECS_MAILBOX0, 0);
    io.write32(FECS_METHOD_DATA, u32::MAX);
    io.write32(FECS_METHOD_PUSH, method);
    for _ in 0..DISCRIMINATOR_POLLS {
        let status = io.read32(FECS_CTXSW_STATUS);
        if status != u32::MAX && status != 0 {
            return status;
        }
        io.delay_us(1);
    }
    0
}

/// Plan addendum discriminator: is the ACR-loaded GR falcon alive and method-capable, or
/// inert? Samples `CPUCTL`/`BOOTVEC`/`DMACTL`, then probes the three reglist methods
/// (`0x30`, `0x31`, `0x32`) and the `0x38`/`0x39` context-switch controls. A non-zero ack
/// means the ACR image is serving MMIO, so a PIO reload would double-boot a running falcon.
///
/// The reglist operands are `0`, matching `gf100_gr_fecs_elpg_bind`, the only caller in
/// nouveau; the value does not affect whether the falcon acknowledges.
#[inline(never)]
pub fn probe_fecs_state<I: Io>(io: &mut I) -> FecsProbe {
    let mut out = FecsProbe {
        cpuctl: io.read32(FECS_CPUCTL),
        bootvec: io.read32(FECS_BOOTVEC),
        dmactl: io.read32(FECS_DMACTL),
        isr: io.read32(FECS_IRQ_STATUS),
        ..FecsProbe::default()
    };
    out.reglist_size = fecs_method_reply(io, FECS_METHOD_DISCOVER_REGLIST_SIZE, 1);
    io.write32(FECS_REGLIST_OPERAND, 0);
    out.bind_instance = fecs_method_reply(io, FECS_METHOD_REGLIST_BIND_INSTANCE, 1);
    io.write32(FECS_REGLIST_OPERAND, 0);
    out.reglist_va = fecs_method_reply(io, FECS_METHOD_REGLIST_VIRTUAL_ADDRESS, 1);
    out.mailbox0 = io.read32(FECS_MAILBOX0);
    out.ctxsw_stop = fecs_ctrl_ctxsw(io, FECS_METHOD_CTXSW_STOP);
    // Restore the running state the ACR bootstrap left behind, and record its ack too.
    out.ctxsw_start = fecs_ctrl_ctxsw(io, FECS_METHOD_CTXSW_START);
    out.isr_after = io.read32(FECS_IRQ_STATUS);
    out
}

/// A control matrix for the operand-carrying ctxctl methods. Every method that acks during
/// `probe_fecs_state` is pushed with operand `0`; methods `0x01` (set context pointer) and
/// `0x03` (bind) are also pushed with the real instance word. `0x409c18` and `0x409814` are
/// the FECS interrupt status and ucode error code (`gf100_gr_ctxctl_isr`), so a rejected
/// method is visible even when the mailbox stays silent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FecsOperandProbe {
    pub bind_zero: u32,
    pub bind_inst: u32,
    pub set_ctx_zero: u32,
    pub set_ctx_inst: u32,
    pub golden_save_zero: u32,
    pub mailbox0: u32,
    pub isr: u32,
    pub error: u32,
    pub error_addr: u32,
}

pub fn probe_fecs_operands<I: Io>(io: &mut I, inst_word: u32) -> FecsOperandProbe {
    FecsOperandProbe {
        bind_zero: fecs_method_reply(io, 0, FECS_METHOD_BIND),
        set_ctx_zero: fecs_method_reply(io, 0, FECS_METHOD_SAVE),
        golden_save_zero: fecs_method_reply(io, 0, FECS_METHOD_GOLDEN_SAVE),
        set_ctx_inst: fecs_method_reply(io, inst_word, FECS_METHOD_SAVE),
        bind_inst: fecs_method_reply(io, inst_word, FECS_METHOD_BIND),
        mailbox0: io.read32(FECS_MAILBOX0),
        isr: io.read32(FECS_IRQ_STATUS),
        error: io.read32(FECS_ERROR_CODE),
        error_addr: io.read32(FECS_ERROR_ADDR),
    }
}

/// A single `bind` push with an arbitrary instance word, for control experiments that need to
/// vary only the instance block. Clears the FECS ISR first so the returned flags belong to this
/// push alone, and returns `(mailbox, isr)` without the 2 s `MAX_POLLS` window.
pub fn probe_bind_word<I: Io>(io: &mut I, word: u32) -> (u32, u32) {
    io.write32(FECS_ISR_CLEAR, FECS_ISR_CTXSW_FAULT);
    let mailbox = fecs_method_reply(io, word, FECS_METHOD_BIND);
    (mailbox, io.read32(FECS_IRQ_STATUS))
}

/// `_nv033774rm(..., 0)` + `_nv031689rm` (Rows 9-10 of `_nv033275rm`):
/// programs global circular buffers (`PAGEPOOL`, `BUNDLE_CB`, `ATTRIBUTE_CB`) and
/// per-PPC CB sizes directly into PGRAPH registers before `sw_bundle_init`.
/// Matches `target/trace/b3-bar0.txt` lines 170373-170505.
pub fn program_global_ctx_buffers<I: Io>(
    io: &mut I,
    regions: &GoldenRegions<'_>,
    cb: &GlobalCtxBuffers,
) {
    if cb.bundle_cb_va == 0 || cb.pagepool_va == 0 || cb.attrib_cb_va == 0 {
        return;
    }
    let pagepool_base = (cb.pagepool_va >> 8) as u32;
    let bundle_base = (cb.bundle_cb_va >> 8) as u32;
    let bundle_sz_word = 0x8000_0000 | (cb.bundle_cb_size >> 8);
    let attrib_base = (cb.attrib_cb_va >> 12) as u32;
    let attrib_sz_word = 0x8000_0000 | (cb.attrib_cb_size >> 7);

    // `_nv033774rm(..., 0)` direct register writes (transcript lines 170373-170389).
    io.write32(SCC_RM_PAGEPOOL_BASE, pagepool_base);
    io.write32(SCC_RM_PAGEPOOL, 0x8007_d800);
    io.write32(GPCS_GCC_RM_PAGEPOOL_BASE, pagepool_base);
    io.write32(GPCS_GCC_RM_PAGEPOOL, 0);
    io.write32(SCC_RM_BUNDLE_CB_BASE, bundle_base);
    io.write32(SCC_RM_BUNDLE_CB_SIZE, bundle_sz_word);
    io.write32(GPCS_SWDX_RM_BUNDLE_CB_BASE, bundle_base);
    io.write32(GPCS_SWDX_RM_BUNDLE_CB_SIZE, bundle_sz_word);
    io.write32(0x40_64c8, 0x0180_1680);
    io.write32(0x41_8810, 0x8000_0000 | attrib_base);
    io.write32(0x41_9848, 0x1000_0000 | attrib_base);
    io.write32(0x41_9c2c, 0x1000_0000 | attrib_base);
    io.write32(GPCS_ATTRIB_CB_BASE, attrib_base);
    io.write32(GPCS_ATTRIB_CB_SIZE, attrib_sz_word);
    io.write32(0x40_5830, 0x480);
    io.write32(0x40_585c, 0x800);
    io.write32(0x40_64c4, 0x0200_ffff);

    // `_nv031689rm` -> `_nv031699rm`: per-PPC CB offsets & sizes (3 PPCs per GPC on GV100).
    let gpc_count = usize::from(regions.gpc_count).min(6);
    let mut beta_off = 0x1_e000u32;
    let mut alpha_off = 0u32;
    let mut ppc_global = 0u32;
    for (gpc, &tpc_cnt_u8) in regions.gpc_tpc_counts.iter().enumerate().take(gpc_count) {
        let gpc_base = GPC_UNICAST_BASE + (gpc as u32) * GPC_STRIDE;
        let tpc_cnt = usize::from(tpc_cnt_u8);
        for ppc in 0..3u32 {
            let ppc_base = gpc_base + PPC_IN_GPC_BASE + ppc * PPC_STRIDE;
            let ppc_tpcs = if ppc == 0 && tpc_cnt >= 7 { 3u32 } else { 2u32 };
            io.write32(ppc_base + 0xc0, 0x2730);
            io.write32(ppc_base + 0xf4, beta_off);
            io.write32(ppc_base + 0xf0, 0xd80);
            io.write32(ppc_base + 0xe4, ppc_tpcs * 0x800);
            io.write32(ppc_base + 0xf8, alpha_off);
            io.write32(0x41_8ea0 + ppc_global * 4, 0xd80);
            beta_off += 0x2730;
            alpha_off += ppc_tpcs * 0xc00;
            ppc_global += 1;
        }
    }
    io.write32(0x41_81e4, 0x100);
    io.write32(0x41_befc, 0x100);
    let v = io.read32(0x41_980c);
    io.write32(0x41_980c, v | 0x10);
    let v = io.read32(0x41_be08);
    io.write32(0x41_be08, v | 0x4);
}

/// Maxwell2 (`GM200`) global circular buffers (`PAGEPOOL`, `BUNDLE_CB`, `ATTRIBUTE_CB`),
/// per-PPC CB sizes, and DS/PD/SWDX/TPC enables matching `580.178.04` GM200 HALs
/// (`_nv031695rm`, `_nv031693rm`, `_nv031690rm`, `_nv031684rm`, `_nv031687rm`).
pub fn program_global_ctx_buffers_gm200<I: Io>(
    io: &mut I,
    regions: &GoldenRegions<'_>,
    cb: &GlobalCtxBuffers,
) {
    if cb.bundle_cb_va == 0 || cb.pagepool_va == 0 || cb.attrib_cb_va == 0 {
        return;
    }
    let pagepool_base = (cb.pagepool_va >> 8) as u32;
    let bundle_blocks = (cb.bundle_cb_size >> 8) & 0x7ff;
    let bundle_base = (cb.bundle_cb_va >> 8) as u32;
    let bundle_sz_word = 0x8000_0000 | bundle_blocks;
    let attrib_base = ((cb.attrib_cb_va >> 12) as u32) & 0x0fff_ffff;

    // `_nv031695rm` + `_nv031618rm`: Maxwell pagepool (`grinfo_40 = 0x80` -> 128 pages = 32 KiB).
    const GM200_PAGEPOOL_PAGES: u32 = 0x80;
    io.write32(SCC_RM_PAGEPOOL_BASE, pagepool_base);
    io.write32(SCC_RM_PAGEPOOL, 0x8000_0000 | GM200_PAGEPOOL_PAGES);
    io.write32(GPCS_GCC_RM_PAGEPOOL_BASE, pagepool_base);
    io.write32(GPCS_GCC_RM_PAGEPOOL, GM200_PAGEPOOL_PAGES);
    io.write32(0x40_64cc, 0x8000_0000 | GM200_PAGEPOOL_PAGES);
    io.write32(0x41_8e30, 0x8000_0000 | GM200_PAGEPOOL_PAGES);

    // `_nv031693rm` + `_nv031638rm`: Maxwell bundle CB + PD_AB_DIST_CONFIG_2 (0x4064c8).
    io.write32(SCC_RM_BUNDLE_CB_BASE, bundle_base);
    io.write32(SCC_RM_BUNDLE_CB_SIZE, bundle_sz_word);
    io.write32(GPCS_SWDX_RM_BUNDLE_CB_BASE, bundle_base);
    io.write32(GPCS_SWDX_RM_BUNDLE_CB_SIZE, bundle_sz_word);
    let state_limit = (bundle_blocks << 3).min(0x780);
    io.write32(0x40_64c8, (state_limit << 16) | 0x780);

    // `_nv031690rm`: Maxwell attribute CB base in SETUP/PE/MPC (GM200 has no 0x419e00/04).
    io.write32(0x41_8810, 0x8000_0000 | attrib_base);
    io.write32(0x41_9848, 0x1000_0000 | attrib_base);
    io.write32(0x41_9c2c, 0x1000_0000 | attrib_base);

    // `_nv031684rm` + `_nv031670rm` + `_nv033349rm`:
    //   BETA_DEFAULT = 0x400, BETA_MAX = 0x600 (1.5x), ALPHA_DEFAULT = 0x1000, ALPHA_MAX = 0x1800.
    //   0x405830 = (BETA_DEFAULT << 16) | ALPHA_DEFAULT; 0x4064c4 = (ALPHA_DEFAULT << 14) | 0xffff;
    //   beta_off starts at 0, alpha_off starts at total_tpcs * BETA_MAX;
    //   per-PPC: +0xc0 = beta_sz, +0xf4 = beta_off, +0xe4 = alpha_sz, +0xf8 = alpha_off,
    //            0x418ea0 + 4*ppc_global = ((beta_sz / 3) << 16) | beta_sz.
    const BETA_DEFAULT: u32 = 0x400;
    const BETA_MAX: u32 = 0x600;
    const ALPHA_DEFAULT: u32 = 0x1000;
    const ALPHA_MAX: u32 = 0x1800;
    io.write32(0x40_5830, (BETA_DEFAULT << 16) | ALPHA_DEFAULT);
    io.write32(0x40_64c4, (ALPHA_DEFAULT << 14) | 0xffff);

    let gpc_count = usize::from(regions.gpc_count).min(6);
    let total_tpcs = u32::from(regions.tpc_count).max(1);
    let mut beta_off = 0u32;
    let mut alpha_off = total_tpcs * BETA_MAX;
    let mut ppc_global = 0u32;
    for (gpc, &tpc_cnt_u8) in regions.gpc_tpc_counts.iter().enumerate().take(gpc_count) {
        let gpc_base = GPC_UNICAST_BASE + (gpc as u32) * GPC_STRIDE;
        let tpc_cnt = u32::from(tpc_cnt_u8);
        for ppc in 0..2u32 {
            let ppc_base = gpc_base + PPC_IN_GPC_BASE + ppc * PPC_STRIDE;
            let hw_pes_mask = io.read32(gpc_base + 0xc30 + ppc * 4);
            let ppc_tpcs = if !is_pri_error(hw_pes_mask) && (hw_pes_mask & 0xff) != 0 {
                (hw_pes_mask & 0xff).count_ones()
            } else if ppc == 0 {
                tpc_cnt.min(2)
            } else {
                tpc_cnt.saturating_sub(2).min(2)
            };
            let beta_sz = ppc_tpcs * BETA_DEFAULT;
            let alpha_sz = ppc_tpcs * ALPHA_DEFAULT;
            io.write32(ppc_base + 0xc0, beta_sz & 0xffff);
            io.write32(ppc_base + 0xf4, beta_off & 0x3f_ffff);
            io.write32(ppc_base + 0xe4, alpha_sz & 0xffff);
            io.write32(ppc_base + 0xf8, alpha_off & 0x3f_ffff);
            io.write32(
                0x41_8ea0 + ppc_global * 4,
                ((beta_sz / 3) << 16) | (beta_sz & 0xffff),
            );
            beta_off += ppc_tpcs * BETA_MAX;
            alpha_off += ppc_tpcs * ALPHA_MAX;
            ppc_global += 1;
        }
    }

    // `_nv031687rm`: post-CB enables in TPCS, PPCS, PD, DS, GPCS.
    let v = io.read32(0x41_980c);
    io.write32(0x41_980c, v | 0x10);
    let v = io.read32(0x41_be08);
    io.write32(0x41_be08, v | 0x4);
    let v = io.read32(0x40_64c0);
    io.write32(0x40_64c0, v | 0x8000_0000);
    let v = io.read32(0x40_5800);
    io.write32(0x40_5800, v | 0x0800_0000);
    let v = io.read32(0x41_8c6c);
    io.write32(0x41_8c6c, v | 0x1);
    let v = io.read32(0x41_9c00);
    io.write32(0x41_9c00, v | 0x8);
}

/// Maxwell2 (`GM200`) screen tile map and Primitive Distributor skip table loader
/// (`_nv033211rm` + `_nv033637rm` + `_nv033195rm`):
/// programs `GPCS_CRSTR_MAP_TABLE_*` (`0x418bb8`, `0x418b08..0x418b1c`),
/// `GPCS_PPCS_WWDX_MAP_TABLE_*` (`0x41bfd0`, `0x41bfe4`, `0x41bf00..0x41bf14`),
/// `RSTR2D_MAP_TABLE_*` (`0x4078bc`, `0x40780c..0x407820`), and
/// `PD_DIST_SKIP_TABLE(0..7)` (`0x4064d0..0x4064ec`).
pub fn program_tile_map_gm200<I: Io>(io: &mut I, regions: &GoldenRegions<'_>) {
    let gpc_count = usize::from(regions.gpc_count).min(6);
    let total_tpcs = usize::from(regions.tpc_count).min(32);
    if gpc_count == 0 || total_tpcs == 0 {
        return;
    }
    // `_nv033211rm`: distribute `total_tpcs` tiles evenly across active GPCs proportional to
    // each GPC's active TPC count, and pick the first odd prime not dividing `total_tpcs`.
    let mut tiles = [0u8; 32];
    let mut max_tpc = 0u8;
    for &c in regions.gpc_tpc_counts.iter().take(gpc_count) {
        if c > max_tpc {
            max_tpc = c;
        }
    }
    let mut idx = 0usize;
    for pass in 0..max_tpc {
        for (gpc, &cnt) in regions.gpc_tpc_counts.iter().enumerate().take(gpc_count) {
            if pass < cnt && idx < total_tpcs {
                tiles[idx] = gpc as u8;
                idx += 1;
            }
        }
    }
    let n = idx as u32;
    if n == 0 {
        return;
    }
    let mut row_offset = 1u32;
    for p in [3u32, 5, 7, 11, 13] {
        if !n.is_multiple_of(p) {
            row_offset = p;
            break;
        }
    }
    // `_nv033637rm`: pack 6 x 5-bit (3-bit GPC ID) entries per register across 6 registers.
    let mut packed = [0u32; 6];
    for (word, slot) in packed.iter_mut().enumerate() {
        let base = word * 6;
        let mut val = 0u32;
        for lane in 0..6usize {
            let ti = base + lane;
            if ti < 32 {
                val |= u32::from(tiles[ti] & 0x7) << (lane * 5);
            }
        }
        *slot = val;
    }
    let cfg = (n << 8) | (row_offset & 0xff);
    // GPCS_CRSTR (`0x41_8b00`).
    io.write32(0x41_8bb8, cfg);
    for (i, &w) in packed.iter().enumerate() {
        io.write32(0x41_8b08 + (i as u32) * 4, w);
    }
    // GPCS_PPCS_WWDX (`0x41_be00` + `0x1d0`, `0x1e4`, `0x100..0x114`).
    let wwdx_cfg = cfg | ((n & 0x1f) << 16) | (((32 % n) & 0x1f) << 24);
    let wwdx_cfg2 = ((64 % n) & 0x1f)
        | (((128 % n) & 0x1f) << 5)
        | (((256 % n) & 0x1f) << 10)
        | (((512 % n) & 0x1f) << 15)
        | (((1024 % n) & 0x1f) << 20)
        | (((2048 % n) & 0x1f) << 25);
    io.write32(0x41_bfd0, wwdx_cfg);
    io.write32(0x41_bfe4, wwdx_cfg2);
    for (i, &w) in packed.iter().enumerate() {
        io.write32(0x41_bf00 + (i as u32) * 4, w);
    }
    // RSTR2D (`0x40_7800`).
    io.write32(0x40_78bc, cfg);
    for (i, &w) in packed.iter().enumerate() {
        io.write32(0x40_780c + (i as u32) * 4, w);
    }
    // PD_DIST_SKIP_TABLE(0..7) (`0x40_64d0..0x40_64ec`) + `0x40_6500` (`_nv033195rm`).
    for i in 0..8u32 {
        io.write32(0x40_64d0 + i * 4, 0);
    }
    io.write32(0x40_6500, 0);

    // `_nv033278rm` (`_nv033609rm` + `_nv033643rm` + `_nv033420rm` + `_nv033424rm` + `_nv033393rm`):
    // PPC(0,0)+0x18 |= 1, GPC tile-local map (`0x418980..`), per-GPC ZCULL/TPCM counts & share
    // (`gpc+0x910/0x914/0x918`, `0x41bfd4`), and GPC_BROADCAST+0x1d0.
    let p0 = io.read32(GPC_UNICAST_BASE + PPC_IN_GPC_BASE + 0x18);
    if !is_pri_error(p0) {
        io.write32(GPC_UNICAST_BASE + PPC_IN_GPC_BASE + 0x18, p0 | 1);
    }
    let tile_words = (n as usize).div_ceil(8);
    let mut entry = 0usize;
    for wi in 0..tile_words {
        let mut word = 0u32;
        for pos in 0..8usize {
            let val = if entry < (n as usize) {
                let owner = tiles[entry];
                tiles[..entry].iter().filter(|&&e| e == owner).count() as u32
            } else {
                0
            };
            word |= (val & 7) << (4 * pos);
            entry += 1;
        }
        io.write32(0x41_8980 + (wi as u32) * 4, word);
    }
    let share = (1u32 << 23).div_ceil(n) & 0xff_ffff;
    let mut fs_1d0 = 0u32;
    for (gpc, &cnt_u8) in regions.gpc_tpc_counts.iter().enumerate().take(gpc_count) {
        let gpc_base = GPC_UNICAST_BASE + (gpc as u32) * GPC_STRIDE;
        let cnt = u32::from(cnt_u8);
        io.write32(gpc_base + 0x914, ((row_offset & 0xf) << 8) | (cnt & 0xf));
        io.write32(gpc_base + 0x910, (n & 0x1ff) | ((cnt & 0xf) << 16));
        io.write32(gpc_base + 0x918, share);
        let c50 = io.read32(gpc_base + 0xc50);
        if !is_pri_error(c50) {
            fs_1d0 |= (c50 & 0xf) << ((4 * gpc) & 31);
        }
    }
    io.write32(0x41_bfd4, share);
    io.write32(0x41_81d0, fs_1d0);
}

/// `_nv033196rm` (`_nv033195rm` + `_nv033400rm`/`_nv033409rm` + `_nv033310rm`):
/// programs per-TPC/GPC SM ID registers, CWD/PD per-GPC TPC counts (`0x405870..0x40587c`,
/// `0x406028..0x406034`), `CWD_FS` (`0x405b00 = (tpc_count << 8) | gpc_count`),
/// and CWD SM ID lookup tables (`0x405b60..`, `0x405ba0..0x405bdc`).
pub fn program_cwd_floorsweep<I: Io>(io: &mut I, regions: &GoldenRegions<'_>) {
    program_cwd_floorsweep_for(io, regions, false);
}

fn program_cwd_floorsweep_for<I: Io>(io: &mut I, regions: &GoldenRegions<'_>, is_gm200: bool) {
    if regions.gpc_count == 0 {
        return;
    }
    let gpc_count = usize::from(regions.gpc_count).min(32);

    // `_nv033400rm`: Maxwell uses `_nv033405rm` (`SM_CONFIG` at `tpc_base + 0x698`);
    // GV100 uses `_nv033409rm` (`tpc_base + 0x608`).
    let sm_cfg_off = if is_gm200 { 0x698u32 } else { 0x608u32 };
    let mut sm_id = 0u32;
    let mut cwd_sm_words = [0u32; 16];
    let mut inv_sm_words = [0u32; 16];
    let mut fe_tpc_fs_mask = 0u32;
    for (gpc, &tpc_cnt_u8) in regions.gpc_tpc_counts.iter().enumerate().take(gpc_count) {
        let tpc_cnt = usize::from(tpc_cnt_u8);
        if is_gm200 && gpc < 8 {
            let mask = if tpc_cnt >= 4 {
                0xfu32
            } else {
                (1u32 << tpc_cnt) - 1
            };
            fe_tpc_fs_mask |= mask << (gpc * 4);
        }
        let gpc_base = GPC_UNICAST_BASE + (gpc as u32) * GPC_STRIDE;
        for tpc in 0..tpc_cnt {
            let tpc_base = gpc_base + TPC_IN_GPC_BASE + (tpc as u32) * TPC_STRIDE;
            io.write32(tpc_base + sm_cfg_off, sm_id);
            io.write32(gpc_base + 0xc10 + (tpc as u32) * 4, sm_id & 0xff);
            io.write32(tpc_base + 0x088, sm_id);

            let word = (sm_id / 4) as usize;
            let lane = (sm_id % 4) * 8;
            if word < cwd_sm_words.len() {
                cwd_sm_words[word] |= (((gpc as u32) & 0xf) << 4 | ((tpc as u32) & 0xf)) << lane;
            }
            let inv_idx = (tpc >> 2) * gpc_count + gpc;
            if inv_idx < inv_sm_words.len() {
                inv_sm_words[inv_idx] |= (sm_id & 0xff) << ((tpc & 3) * 8);
            }
            sm_id += 1;
        }
    }

    // `_nv033195rm`: CWD and PD per-GPC TPC counts.
    for word_idx in 0..4usize {
        let base = word_idx * 8;
        let mut packed = 0u32;
        for lane in 0..8usize {
            let cnt = u32::from(regions.gpc_tpc_counts[base + lane] & 0xf);
            packed |= cnt << (lane * 4);
        }
        io.write32(CWD_GPC_TPC_ID_BASE + (word_idx as u32) * 4, packed);
        io.write32(PD_GPC_TPC_ID_BASE + (word_idx as u32) * 4, packed);
    }
    io.write32(
        CWD_FS,
        (u32::from(regions.tpc_count) << 8) | u32::from(regions.gpc_count),
    );
    // `_nv033312rm` (`+0xa78`): Maxwell FE active TPC floorsweep mask (`0x4041c4`).
    if is_gm200 {
        io.write32(0x40_41c4, fe_tpc_fs_mask);
    }

    // `_nv033310rm` (slot +0xa80): CWD SM-to-GPC/TPC and inverse GPC/TPC-to-SM tables.
    let num_sm_words = if sm_id == 0 {
        0
    } else {
        (((sm_id - 1) >> 2) + 1).min(16) as usize
    };
    for (i, &w) in cwd_sm_words.iter().enumerate().take(num_sm_words) {
        io.write32(CWD_SM_ID_BASE + (i as u32) * 4, w);
    }
    for (i, &w) in inv_sm_words.iter().enumerate() {
        io.write32(CWD_GPC_TPC_SM_ID_BASE + (i as u32) * 4, w);
    }
}

fn wait_fe_bundle_ready<I: Io>(io: &mut I) -> NvStatus {
    for _ in 0..MAX_POLLS {
        if (io.read32(GR_STATUS) & 4) == 0 {
            return NvStatus::OK;
        }
        io.delay_us(1);
    }
    TIMEOUT
}

fn replay_bundle_list<I: Io>(io: &mut I, list: &[u8]) -> NvStatus {
    let mut last_data = 0u32;
    let mut first = true;
    for chunk in list.as_chunks::<8>().0 {
        let addr = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let data = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        if first || data != last_data {
            io.write32(FE_BUNDLE_DATA, data);
            last_data = data;
            first = false;
        }
        io.write32(FE_BUNDLE_ADDR, addr);
        let st = if (addr as i16) == -0x1f00 {
            wait_gr_idle(io)
        } else {
            wait_fe_bundle_ready(io)
        };
        if st != NvStatus::OK {
            return st;
        }
    }
    NvStatus::OK
}

/// `_nv033228rm` (slot +0x1148) + `_nv033739rm` (slot +0x1150):
/// for every `sw_veid_bundle_init` entry with `(addr as i16) != -0x1f00`,
/// broadcasts `addr | ((veid & 0x3f) << 20)` across all 64 GV100 VEIDs;
/// for `(addr as i16) == -0x1f00` (`0xe100`), writes `addr` once and waits for GR idle.
fn replay_veid_bundle_list<I: Io>(io: &mut I, list: &[u8]) -> NvStatus {
    let mut last_data = 0u32;
    let mut first = true;
    for chunk in list.as_chunks::<8>().0 {
        let addr = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let data = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        if first || data != last_data {
            io.write32(FE_BUNDLE_DATA, data);
            last_data = data;
            first = false;
        }
        if (addr as i16) == -0x1f00 {
            io.write32(FE_BUNDLE_ADDR, addr);
            let st = wait_gr_idle(io);
            if st != NvStatus::OK {
                return st;
            }
        } else {
            for veid in 0..GV100_MAX_SUBCTX {
                io.write32(FE_BUNDLE_ADDR, addr | ((veid & 0x3f) << 20));
                let st = wait_fe_bundle_ready(io);
                if st != NvStatus::OK {
                    return st;
                }
            }
        }
    }
    NvStatus::OK
}

/// `_nv033275rm`: replays `sw_ctx_load`, global CBs, `sw_bundle_init`,
/// `sw_veid_bundle_init`, and `sw_method_init` onto the bound Graphics context.
pub fn replay_init_lists<I: Io>(
    io: &mut I,
    regions: &GoldenRegions<'_>,
    global_cbs: &GlobalCtxBuffers,
) -> NvStatus {
    let st = wait_gr_idle(io);
    if st != NvStatus::OK {
        return st;
    }

    // sw_ctx_load (netlist region 5): 12-byte (addr, index, value) triples.
    for chunk in regions.sw_ctx_load.as_chunks::<12>().0 {
        let addr = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let value = u32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
        io.write32(addr, value);
    }

    // Slot +0xbb0 (_nv033574rm).
    let r = io.read32(0x41_9bd8);
    io.write32(0x41_9bd8, (r & 0xffff_f8ff) | 0x300);

    let st = wait_gr_idle(io);
    if st != NvStatus::OK {
        return st;
    }

    // Save & clear 0x404154.
    let saved_404154 = io.read32(FE_CTXSW_HALT_REG);
    let _ = io.read32(FE_CTXSW_HALT_REG);
    io.write32(FE_CTXSW_HALT_REG, 0);

    // Row 9 & 10: `_nv033774rm(..., 0)` global CBs + `_nv031689rm` per-PPC CBs.
    program_global_ctx_buffers(io, regions, global_cbs);

    // Slot +0xa48 (_nv033196rm -> _nv033195rm): CWD/PD floorsweep + SM ID tables.
    program_cwd_floorsweep(io, regions);

    let st = wait_gr_idle(io);
    if st != NvStatus::OK {
        return st;
    }

    // Slot +0x1248(0) (_nv033490rm): clear bits 18:17 of 0x400088.
    let clk = io.read32(GR_CLK_GATE_CTRL);
    io.write32(GR_CLK_GATE_CTRL, clk & 0xfff9_ffff);

    // Enable bundle broadcast and replay sw_bundle_init + sw_veid_bundle_init.
    io.write32(FE_BUNDLE_CONFIG, 0x8000_0000);
    let st = replay_bundle_list(io, regions.sw_bundle_init);
    if st != NvStatus::OK {
        io.write32(FE_BUNDLE_CONFIG, 0);
        let clk = io.read32(GR_CLK_GATE_CTRL);
        io.write32(GR_CLK_GATE_CTRL, clk | 0x6_0000);
        io.write32(FE_CTXSW_HALT_REG, saved_404154);
        return st;
    }
    let st = replay_veid_bundle_list(io, regions.sw_veid_bundle_init);
    io.write32(FE_BUNDLE_CONFIG, 0);
    if st != NvStatus::OK {
        let clk = io.read32(GR_CLK_GATE_CTRL);
        io.write32(GR_CLK_GATE_CTRL, clk | 0x6_0000);
        io.write32(FE_CTXSW_HALT_REG, saved_404154);
        return st;
    }

    let st = wait_gr_idle(io);
    if st != NvStatus::OK {
        let clk = io.read32(GR_CLK_GATE_CTRL);
        io.write32(GR_CLK_GATE_CTRL, clk | 0x6_0000);
        io.write32(FE_CTXSW_HALT_REG, saved_404154);
        return st;
    }

    // Slot +0x1248(1) (_nv033490rm) & restore 0x404154.
    let clk = io.read32(GR_CLK_GATE_CTRL);
    io.write32(GR_CLK_GATE_CTRL, clk | 0x6_0000);
    io.write32(FE_CTXSW_HALT_REG, saved_404154);

    // sw_method_init (netlist region 7): 8-byte (addr, data) pairs.
    let mut last_data = 0u32;
    let mut first = true;
    for chunk in regions.sw_method_init.as_chunks::<8>().0 {
        let addr = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let data = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        if method_class_kind(addr as u16) == 4 {
            continue;
        }
        if first || data != last_data {
            io.write32(FE_METHOD_DATA, data);
            last_data = data;
            first = false;
        }
        io.write32(FE_METHOD_ADDR, addr | 0x8000_0000);
    }

    // Slot +0x1008 (_nv031591rm) post-init enables observed in GV100 transcript.
    let r = io.read32(0x41_8800);
    io.write32(0x41_8800, r | 0x20_0000);
    let r = io.read32(0x41_be10);
    io.write32(0x41_be10, r | 0x80_0000);
    let r = io.read32(0x40_8804);
    io.write32(0x40_8804, r | 0x400_0000);

    wait_gr_idle(io)
}

/// Diagnostic outcome of [`create_golden_diag`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GoldenOutcome {
    pub status: NvStatus,
    /// Step where execution stopped (or `7` on full completion):
    /// `1` = pre-idle, `2` = ctxsw_reset, `3` = fecs_bind, `4` = replay_init_lists,
    /// `5` = fecs_golden_save, `6` = fecs_unload_ctx, `7` = post-idle / done.
    pub step: u32,
    pub fecs_mailbox0: u32,
    pub gr_status: u32,
}

/// Complete GV100 golden context creation sequence with per-step diagnostics.
pub fn create_golden_diag<I: Io>(
    io: &mut I,
    inst_block_phys: u64,
    regions: &GoldenRegions<'_>,
    global_cbs: &GlobalCtxBuffers,
) -> GoldenOutcome {
    create_golden_diag_impl(io, inst_block_phys, regions, global_cbs, false)
}

/// Complete Maxwell2 (`GM200`) golden context creation sequence with per-step diagnostics.
pub fn create_golden_diag_gm200<I: Io>(
    io: &mut I,
    inst_block_phys: u64,
    regions: &GoldenRegions<'_>,
    global_cbs: &GlobalCtxBuffers,
) -> GoldenOutcome {
    create_golden_diag_impl(io, inst_block_phys, regions, global_cbs, true)
}

/// Maxwell/Pascal (`_nv033728rm`) GR idle poll: `(GR_STATUS & 0xffff_ff7e) == 0`.
pub fn wait_gr_idle_gm200<I: Io>(io: &mut I) -> NvStatus {
    for _ in 0..MAX_POLLS {
        let status = io.read32(GR_STATUS);
        let pmc = io.read32(PMC_ENABLE);
        if is_pri_error(status) || is_pri_error(pmc) {
            return TIMEOUT;
        }
        if (pmc & PMC_ENABLE_GR) == 0 || (status & 0xffff_ff7e) == 0 {
            return NvStatus::OK;
        }
        io.delay_us(1);
    }
    TIMEOUT
}

fn wait_gr_idle_for<I: Io>(io: &mut I, _is_gm200: bool) -> NvStatus {
    // `_nv033729rm` (`grWaitIdle_GM107`) applies to GM107+, GM20x, GP10x, and GV100.
    wait_gr_idle(io)
}

fn replay_bundle_list_for<I: Io>(io: &mut I, list: &[u8], is_gm200: bool) -> NvStatus {
    let mut last_data = 0u32;
    let mut first = true;
    for chunk in list.as_chunks::<8>().0 {
        let addr = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let data = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        if first || data != last_data {
            io.write32(FE_BUNDLE_DATA, data);
            last_data = data;
            first = false;
        }
        io.write32(FE_BUNDLE_ADDR, addr);
        let st = if (addr as i16) == -0x1f00 {
            wait_gr_idle_for(io, is_gm200)
        } else {
            wait_fe_bundle_ready(io)
        };
        if st != NvStatus::OK {
            return st;
        }
    }
    NvStatus::OK
}

fn replay_init_lists_impl<I: Io>(
    io: &mut I,
    regions: &GoldenRegions<'_>,
    global_cbs: &GlobalCtxBuffers,
    is_gm200: bool,
) -> (NvStatus, u32) {
    let st = wait_gr_idle_for(io, is_gm200);
    if st != NvStatus::OK {
        return (st, 41);
    }

    // sw_ctx_load (netlist region 5): 12-byte (addr, index, value) triples.
    for chunk in regions.sw_ctx_load.as_chunks::<12>().0 {
        let addr = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let value = u32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
        io.write32(addr, value);
    }

    if !is_gm200 {
        // Slot +0xbb0 (_nv033574rm).
        let r = io.read32(0x41_9bd8);
        io.write32(0x41_9bd8, (r & 0xffff_f8ff) | 0x300);
    }

    let st = wait_gr_idle_for(io, is_gm200);
    if st != NvStatus::OK {
        return (st, 42);
    }

    // Save & clear 0x404154.
    let saved_404154 = io.read32(FE_CTXSW_HALT_REG);
    let _ = io.read32(FE_CTXSW_HALT_REG);
    io.write32(FE_CTXSW_HALT_REG, 0);

    if is_gm200 {
        program_global_ctx_buffers_gm200(io, regions, global_cbs);
    } else {
        program_global_ctx_buffers(io, regions, global_cbs);
    }

    // Slot +0xa48 (_nv033196rm -> _nv033195rm): CWD/PD floorsweep + SM ID tables.
    program_cwd_floorsweep_for(io, regions, is_gm200);
    if is_gm200 {
        program_tile_map_gm200(io, regions);
    }

    let st = wait_gr_idle_for(io, is_gm200);
    if st != NvStatus::OK {
        io.write32(FE_CTXSW_HALT_REG, saved_404154);
        return (st, 43);
    }

    // Slot +0x1248(0) (_nv033490rm): GV100-only; stub on GM200.
    if !is_gm200 {
        let clk = io.read32(GR_CLK_GATE_CTRL);
        io.write32(GR_CLK_GATE_CTRL, clk & 0xfff9_ffff);
    }

    // Enable bundle broadcast and replay sw_bundle_init (+ sw_veid_bundle_init on GV100).
    io.write32(FE_BUNDLE_CONFIG, 0x8000_0000);
    let st = replay_bundle_list_for(io, regions.sw_bundle_init, is_gm200);
    if st != NvStatus::OK {
        io.write32(FE_BUNDLE_CONFIG, 0);
        if !is_gm200 {
            let clk = io.read32(GR_CLK_GATE_CTRL);
            io.write32(GR_CLK_GATE_CTRL, clk | 0x6_0000);
        }
        io.write32(FE_CTXSW_HALT_REG, saved_404154);
        return (st, 44);
    }
    let st = if is_gm200 {
        NvStatus::OK
    } else {
        replay_veid_bundle_list(io, regions.sw_veid_bundle_init)
    };
    io.write32(FE_BUNDLE_CONFIG, 0);
    if st != NvStatus::OK {
        if !is_gm200 {
            let clk = io.read32(GR_CLK_GATE_CTRL);
            io.write32(GR_CLK_GATE_CTRL, clk | 0x6_0000);
        }
        io.write32(FE_CTXSW_HALT_REG, saved_404154);
        return (st, 45);
    }

    let st = wait_gr_idle_for(io, is_gm200);
    if st != NvStatus::OK {
        if !is_gm200 {
            let clk = io.read32(GR_CLK_GATE_CTRL);
            io.write32(GR_CLK_GATE_CTRL, clk | 0x6_0000);
        }
        io.write32(FE_CTXSW_HALT_REG, saved_404154);
        return (st, 46);
    }

    // Slot +0x1248(1) (_nv033490rm) & restore 0x404154.
    if !is_gm200 {
        let clk = io.read32(GR_CLK_GATE_CTRL);
        io.write32(GR_CLK_GATE_CTRL, clk | 0x6_0000);
    }
    io.write32(FE_CTXSW_HALT_REG, saved_404154);

    // sw_method_init (netlist region 7): 8-byte (addr, data) pairs.
    let mut last_data = 0u32;
    let mut first = true;
    for chunk in regions.sw_method_init.as_chunks::<8>().0 {
        let addr = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let data = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        if method_class_kind(addr as u16) == 4 {
            continue;
        }
        if first || data != last_data {
            io.write32(FE_METHOD_DATA, data);
            last_data = data;
            first = false;
        }
        io.write32(FE_METHOD_ADDR, addr | 0x8000_0000);
    }

    if is_gm200 {
        // Slot +0x1008 (`_nv031590rm` / `_nv031591rm`) + slot +0xfe8 (`_nv031800rm`)
        // + slot +0x1030 (`_nv031598rm`) + `_nv031601rm` (TPC broadcast SM/TEX/L1C) on GM200.
        let r = io.read32(0x40_8908);
        io.write32(0x40_8908, (r & 0xfffe_7fff) | 0x8000);
        let r = io.read32(0x41_9a3c);
        io.write32(0x41_9a3c, r & 0xffff_ffeb);
        let r = io.read32(0x41_9e00);
        io.write32(0x41_9e00, r | 0x0080_8080);
        let r = io.read32(0x41_9ccc);
        io.write32(0x41_9ccc, r | 0x8000_0000);
        let r = io.read32(0x41_9f80);
        io.write32(0x41_9f80, r | 0x8000_0000);
        let r = io.read32(0x41_9f88);
        io.write32(0x41_9f88, r | 0x8000_0000);
        let r = io.read32(0x41_8800);
        io.write32(0x41_8800, r | 0x20_0000);
        let r = io.read32(0x41_be10);
        io.write32(0x41_be10, r | 0x80_0000);
        let r = io.read32(0x40_8804);
        io.write32(0x40_8804, r | 0x0400_0000);
        // `_nv031582rm` (`OBJGR+0x1018`) and `_nv031579rm` (`OBJGR+0x1028`) inside `_nv031591rm`.
        let r = io.read32(0x41_8e94);
        io.write32(0x41_8e94, (r & 0xffff) | 0xc423_0000);
        let r = io.read32(0x41_8e4c);
        io.write32(0x41_8e4c, r | 0x7000_0000);
        let r = io.read32(0x40_8840);
        io.write32(0x40_8840, r & !3);
    } else {
        // Slot +0x1008 (_nv031591rm) post-init enables observed in GV100 transcript.
        let r = io.read32(0x41_8800);
        io.write32(0x41_8800, r | 0x20_0000);
        let r = io.read32(0x41_be10);
        io.write32(0x41_be10, r | 0x80_0000);
        let r = io.read32(0x40_8804);
        io.write32(0x40_8804, r | 0x400_0000);
    }

    (wait_gr_idle_for(io, is_gm200), 47)
}

fn create_golden_diag_impl<I: Io>(
    io: &mut I,
    inst_block_phys: u64,
    regions: &GoldenRegions<'_>,
    global_cbs: &GlobalCtxBuffers,
    is_gm200: bool,
) -> GoldenOutcome {
    let finish = |io: &mut I, status: NvStatus, step: u32| GoldenOutcome {
        status,
        step,
        fecs_mailbox0: io.read32(FECS_MAILBOX0),
        gr_status: io.read32(GR_STATUS),
    };
    let st = wait_gr_idle_for(io, is_gm200);
    if st != NvStatus::OK {
        return finish(io, st, 1);
    }
    let st = ctxsw_reset(io);
    GOLDEN_ISR_RESET.store(io.read32(FECS_IRQ_STATUS), Ordering::Relaxed);
    if st != NvStatus::OK {
        return finish(io, st, 2);
    }
    if is_gm200 {
        // `gf100_grctx_generate` writes "Init SCC RAM" inside the reset window, before the
        // context allocation and the FECS bind. The ACR-loaded GM200 falcon acknowledges
        // `0x30`/`0x31`/`0x32`/`0x38`/`0x39` without it but never method `0x03` (observed
        // discriminator run 2026-12-14 16:07).
        io.write32(SCC_RAM_INIT, 1);
    }
    let st = fecs_bind(io, inst_block_phys);
    GOLDEN_ISR_BIND.store(io.read32(FECS_IRQ_STATUS), Ordering::Relaxed);
    if st != NvStatus::OK {
        return finish(io, st, 3);
    }
    let (st, sub) = replay_init_lists_impl(io, regions, global_cbs, is_gm200);
    GOLDEN_ISR_REPLAY.store(io.read32(FECS_IRQ_STATUS), Ordering::Relaxed);
    if st != NvStatus::OK {
        return finish(io, st, sub);
    }
    let st = fecs_golden_save(io, inst_block_phys);
    GOLDEN_ISR_SAVE.store(io.read32(FECS_IRQ_STATUS), Ordering::Relaxed);
    if st != NvStatus::OK {
        return finish(io, st, 5);
    }
    // `_nv033702rm`: unload scratch context and clear GR_CUR_CTX valid bit 31.
    let st = fecs_unload_ctx(io, inst_block_phys);
    GOLDEN_ISR_UNLOAD.store(io.read32(FECS_IRQ_STATUS), Ordering::Relaxed);
    if st != NvStatus::OK {
        return finish(io, st, 6);
    }
    let st = wait_gr_idle_for(io, is_gm200);
    finish(io, st, 7)
}

/// Complete GV100 golden context creation sequence:
/// 1. `wait_gr_idle`
/// 2. `ctxsw_reset` (`_nv031734rm`)
/// 3. `fecs_bind` (`_nv031605rm`)
/// 4. `replay_init_lists` (`_nv033275rm`)
/// 5. `fecs_golden_save` (`_nv013582rm` mode 2)
/// 6. `fecs_unload_ctx` (`_nv033702rm`)
/// 7. `wait_gr_idle`
///
/// The caller must have initialized `inst_block_phys` with a valid GV100 V2 page directory
/// (`0x200/0x204`, `0x208`, `0x298/0x2a0..`) mapping the target VRAM context buffer at a GPU VA,
/// committed `NV_RAMIN_ENGINE_WFI_PTR_LO/HI` (`0x210/0x214`) to `(va & !0xfff) | 4` (`MODE_VIRTUAL`),
/// set `RAMFC + 0xac |= 0x1_0000`, flushed the MMU TLB, and written `1` to `ctx_buf + 0x1c`.
pub fn create_golden<I: Io>(
    io: &mut I,
    inst_block_phys: u64,
    regions: &GoldenRegions<'_>,
) -> NvStatus {
    create_golden_diag(io, inst_block_phys, regions, &GlobalCtxBuffers::default()).status
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate std;
    use std::vec::Vec;

    struct FakeGr {
        writes: Vec<(u32, u32)>,
        last_fecs_method: u32,
        fail_save: bool,
    }

    impl FakeGr {
        fn new() -> Self {
            Self {
                writes: Vec::new(),
                last_fecs_method: 0,
                fail_save: false,
            }
        }
    }

    impl Io for FakeGr {
        fn read32(&mut self, offset: u32) -> u32 {
            match offset {
                GR_STATUS => 0,
                GR_CUR_CTX => 0x807f_db90,
                PMC_ENABLE => PMC_ENABLE_GR,
                GR_ACTIVITY_PENDING => 0,
                FE_CTXSW_USER_STATE => 0,
                FE_CTXSW_HALT_REG => 0x1800,
                GR_CLK_GATE_CTRL => 0xfe07_bfe7,
                FECS_MAILBOX0 => match self.last_fecs_method {
                    FECS_METHOD_BIND => 0x10,
                    FECS_METHOD_GOLDEN_SAVE | FECS_METHOD_SAVE => {
                        if self.fail_save {
                            0x02
                        } else {
                            0x01
                        }
                    }
                    _ => 0,
                },
                _ => 0,
            }
        }
        fn write32(&mut self, offset: u32, value: u32) {
            self.writes.push((offset, value));
            if offset == FECS_METHOD_PUSH {
                self.last_fecs_method = value;
            }
        }
        fn delay_us(&mut self, _microseconds: u32) {}
    }

    #[test]
    fn inst_block_word_matches_gv100_transcript() {
        // Observed [T]: instance block 0x7_fdb9_0000 -> 0x807f_db90.
        assert_eq!(inst_block_word_vidmem(0x7_fdb9_0000), 0x807f_db90);
    }

    #[test]
    fn inst_block_word_encodes_aperture_target() {
        let phys = 0x7_fdb9_0000;
        assert_eq!(inst_block_word(phys, Aperture::Video), 0x807f_db90);
        assert_eq!(inst_block_word(phys, Aperture::SystemCoherent), 0xa07f_db90);
        assert_eq!(
            inst_block_word(phys, Aperture::SystemNoncoherent),
            0xb07f_db90
        );
        // 40-bit sysmem address: bits above 39 are outside the 28-bit page field.
        assert_eq!(
            inst_block_word(0xff_ffff_f000, Aperture::SystemNoncoherent),
            0xbfff_ffff
        );
        assert_eq!(
            inst_block_word(0x100_0000_0000, Aperture::Video),
            0x8000_0000
        );
    }

    struct MailboxGr {
        writes: Vec<(u32, u32)>,
        reply: u32,
    }

    impl Io for MailboxGr {
        fn read32(&mut self, offset: u32) -> u32 {
            if offset == FECS_MAILBOX0 {
                self.reply
            } else {
                0
            }
        }
        fn write32(&mut self, offset: u32, value: u32) {
            self.writes.push((offset, value));
        }
        fn delay_us(&mut self, _us: u32) {}
    }

    fn mailbox_gr(reply: u32) -> MailboxGr {
        MailboxGr {
            writes: Vec::new(),
            reply,
        }
    }

    #[test]
    fn fecs_bind_and_save_with_aperture_emit_target_bits() {
        // `gf100_gr_fecs_bind_pointer`: status bits 4:5 of `0x409800` are cleared in place, so a
        // stale `0x10` in the mailbox cannot be mistaken for a fresh acknowledgement.
        let mut gr = mailbox_gr(0x10);
        let st = fecs_bind_with_aperture(&mut gr, 0x8000_0000, Aperture::SystemNoncoherent);
        assert_eq!(st, NvStatus::OK);
        assert_eq!(
            gr.writes,
            [
                (FECS_MAILBOX0, 0u32),
                // Diagnostic clear of the `ctrl_ctxsw` reply register before the push. Not in
                // `gf100_gr_fecs_bind_pointer`; it exists so a bind ack written to `0x409804`
                // cannot be confused with the preceding `0x39` probe ack.
                (FECS_CTXSW_STATUS, 0u32),
                (FECS_METHOD_DATA, 0xb008_0000),
                (FECS_METHOD_PUSH, FECS_METHOD_BIND),
            ]
        );
        let mut gr = mailbox_gr(0x01);
        let st = fecs_save_with_aperture(
            &mut gr,
            0x8000_0000,
            Aperture::SystemCoherent,
            FECS_METHOD_GOLDEN_SAVE,
        );
        assert_eq!(st, NvStatus::OK);
        assert_eq!(
            gr.writes,
            [
                (FECS_MAILBOX0, 0u32),
                (FECS_METHOD_DATA, 0xa008_0000),
                (FECS_METHOD_PUSH, FECS_METHOD_GOLDEN_SAVE),
            ]
        );
    }

    #[test]
    fn fecs_bind_and_save_video_delegates_are_unchanged() {
        let phys = 0x7_fdb9_0000;
        let mut a = mailbox_gr(0x10);
        let mut b = mailbox_gr(0x10);
        assert_eq!(fecs_bind(&mut a, phys), NvStatus::OK);
        assert_eq!(
            fecs_bind_with_aperture(&mut b, phys, Aperture::Video),
            NvStatus::OK
        );
        assert_eq!(a.writes, b.writes);
        assert!(a.writes.contains(&(FECS_METHOD_DATA, 0x807f_db90)));

        let mut a = mailbox_gr(0x02);
        let mut b = mailbox_gr(0x02);
        assert_eq!(fecs_save(&mut a, phys, FECS_METHOD_SAVE), GENERIC);
        assert_eq!(
            fecs_save_with_aperture(&mut b, phys, Aperture::Video, FECS_METHOD_SAVE),
            GENERIC
        );
        assert_eq!(a.writes, b.writes);
        assert_eq!(fecs_bind(&mut mailbox_gr(0x21), phys), GENERIC);
    }

    #[test]
    fn method_class_kind_matches_nv041172rm() {
        assert_eq!(method_class_kind(0xc397), 0); // Volta 3D
        assert_eq!(method_class_kind(0x902d), 1); // 2D
        assert_eq!(method_class_kind(0xa140), 2); // I2M
        assert_eq!(method_class_kind(0xc3c0), 3); // Volta Compute
        assert_eq!(method_class_kind(0x1234), 4); // Unknown
    }

    #[test]
    fn create_golden_emits_exact_fecs_and_list_sequence() {
        let mut ctx_load = [0u8; 12];
        ctx_load[0..4].copy_from_slice(&0x40_5000u32.to_le_bytes());
        ctx_load[8..12].copy_from_slice(&0xdead_beefu32.to_le_bytes());

        let mut bundle = [0u8; 16];
        bundle[0..4].copy_from_slice(&0x0001_0004u32.to_le_bytes());
        bundle[4..8].copy_from_slice(&0x1111_2222u32.to_le_bytes());
        bundle[8..12].copy_from_slice(&0x0001_0008u32.to_le_bytes());
        bundle[12..16].copy_from_slice(&0x1111_2222u32.to_le_bytes()); // same data -> deduped

        let mut methods = [0u8; 16];
        methods[0..4].copy_from_slice(&0x0001_c3c0u32.to_le_bytes());
        methods[4..8].copy_from_slice(&0x5555_6666u32.to_le_bytes());
        methods[8..12].copy_from_slice(&0x0001_1234u32.to_le_bytes()); // unknown class -> skipped
        methods[12..16].copy_from_slice(&0x7777_8888u32.to_le_bytes());

        let mut veid_bundle = [0u8; 16];
        veid_bundle[0..4].copy_from_slice(&0x0001_000cu32.to_le_bytes()); // normal -> 64 VEIDs
        veid_bundle[4..8].copy_from_slice(&0x3333_4444u32.to_le_bytes());
        veid_bundle[8..12].copy_from_slice(&0x0001_e100u32.to_le_bytes()); // 0xe100 -> once + wait_idle
        veid_bundle[12..16].copy_from_slice(&0x0200_0001u32.to_le_bytes());

        let mut gpc_tpc_counts = [0u8; 32];
        gpc_tpc_counts[..6].copy_from_slice(&[7, 7, 7, 6, 7, 6]);
        let regions = GoldenRegions {
            sw_bundle_init: &bundle,
            sw_ctx_load: &ctx_load,
            sw_method_init: &methods,
            sw_veid_bundle_init: &veid_bundle,
            gpc_tpc_counts,
            gpc_count: 6,
            tpc_count: 40,
        };
        let global_cbs = GlobalCtxBuffers {
            bundle_cb_va: 0x1_0000_6000,
            bundle_cb_size: 0x3000,
            pagepool_va: 0x1_0020_0000,
            attrib_cb_va: 0x1_0100_0000,
            attrib_cb_size: 0x98_2c00,
        };
        let mut gr = FakeGr::new();
        let out = create_golden_diag(&mut gr, 0x7_fdb9_0000, &regions, &global_cbs);
        assert_eq!(out.status, NvStatus::OK);
        assert_eq!(out.step, 7);

        // Verify global circular buffers (_nv033774rm + _nv031689rm).
        assert!(gr.writes.contains(&(SCC_RM_BUNDLE_CB_BASE, 0x0100_0060)));
        assert!(gr.writes.contains(&(SCC_RM_BUNDLE_CB_SIZE, 0x8000_0030)));
        assert!(gr.writes.contains(&(SCC_RM_PAGEPOOL_BASE, 0x0100_2000)));
        assert!(gr.writes.contains(&(SCC_RM_PAGEPOOL, 0x8007_d800)));
        assert!(gr.writes.contains(&(GPCS_ATTRIB_CB_BASE, 0x0010_1000)));
        assert!(gr.writes.contains(&(GPCS_ATTRIB_CB_SIZE, 0x8001_3058)));
        assert!(gr.writes.contains(&(0x50_30c0, 0x2730)));
        assert!(gr.writes.contains(&(0x50_30f4, 0x1_e000)));

        // Verify FECS bind clears status bits 4:5 of 0x409800 in place (`gf100_gr_fecs_bind_pointer`)
        // rather than writing 0x30 to the clear register, and submits 0x807fdb90.
        assert!(!gr.writes.iter().any(|&(a, _)| a == FECS_MAILBOX0_CLEAR));
        assert!(gr
            .writes
            .iter()
            .any(|&(a, v)| a == FECS_MAILBOX0 && v & 0x30 == 0));
        assert!(gr.writes.contains(&(FECS_METHOD_DATA, 0x807f_db90)));
        assert!(gr.writes.contains(&(FECS_METHOD_PUSH, FECS_METHOD_BIND)));
        // Verify sw_ctx_load write.
        assert!(gr.writes.contains(&(0x40_5000, 0xdead_beef)));
        // Verify CWD floorsweep + SM ID tables (_nv033195rm + _nv033409rm + _nv033310rm).
        assert!(gr.writes.contains(&(CWD_GPC_TPC_ID_BASE, 0x0067_6777)));
        assert!(gr.writes.contains(&(CWD_FS, (40 << 8) | 6)));
        assert!(gr.writes.contains(&(CWD_SM_ID_BASE, 0x0302_0100)));
        assert!(gr.writes.contains(&(CWD_GPC_TPC_SM_ID_BASE, 0x0302_0100)));
        // Verify sw_veid_bundle_init broadcasts 64 VEIDs for non-0xe100 + 1 write for 0xe100.
        let veid_writes = gr
            .writes
            .iter()
            .filter(|&&(a, v)| a == FE_BUNDLE_ADDR && (v & 0xffff) == 0x000c)
            .count();
        assert_eq!(veid_writes, 64);
        assert!(gr
            .writes
            .contains(&(FE_BUNDLE_ADDR, 0x0001_000c | (63 << 20))));
        assert!(gr.writes.contains(&(FE_BUNDLE_ADDR, 0x0001_e100)));
        // Verify bundle data written once for sw_bundle_init (deduped) + twice for sw_veid_bundle_init.
        let bundle_data_writes = gr
            .writes
            .iter()
            .filter(|&&(a, _)| a == FE_BUNDLE_DATA)
            .count();
        assert_eq!(bundle_data_writes, 3);
        assert!(gr.writes.contains(&(FE_BUNDLE_ADDR, 0x0001_0004)));
        assert!(gr.writes.contains(&(FE_BUNDLE_ADDR, 0x0001_0008)));
        // Verify valid method written with bit 31 set, unknown class skipped.
        assert!(gr.writes.contains(&(FE_METHOD_ADDR, 0x8001_c3c0)));
        assert!(!gr
            .writes
            .iter()
            .any(|&(a, v)| a == FE_METHOD_ADDR && (v & 0xffff) == 0x1234));
        // Verify 0x404154 restored to 0x1800.
        assert!(gr.writes.contains(&(FE_CTXSW_HALT_REG, 0x1800)));
        // Verify FECS golden save (0x09) and unload (_nv033702rm: 0x01 + GR_CUR_CTX bit 31 cleared).
        assert!(gr
            .writes
            .iter()
            .any(|&(a, v)| a == FECS_MAILBOX0 && v & 0x03 == 0));
        assert!(gr
            .writes
            .contains(&(FECS_METHOD_PUSH, FECS_METHOD_GOLDEN_SAVE)));
        assert!(gr.writes.contains(&(FECS_METHOD_PUSH, FECS_METHOD_SAVE)));
        assert!(gr.writes.contains(&(GR_CUR_CTX, 0x007f_db90)));
    }

    #[test]
    fn fecs_golden_save_reports_failure() {
        let mut gr = FakeGr::new();
        gr.fail_save = true;
        let st = create_golden(&mut gr, 0x7_fdb9_0000, &GoldenRegions::default());
        assert_eq!(st, GENERIC);
    }

    #[test]
    fn gpu_lost_readbacks_bail_immediately_without_spinning() {
        struct DeadGpu {
            delays: u32,
        }
        impl Io for DeadGpu {
            fn read32(&mut self, _offset: u32) -> u32 {
                u32::MAX
            }
            fn write32(&mut self, _offset: u32, _value: u32) {}
            fn delay_us(&mut self, us: u32) {
                self.delays += us;
            }
        }
        let mut dead = DeadGpu { delays: 0 };
        assert_eq!(wait_gr_idle(&mut dead), TIMEOUT);
        assert_eq!(ctxsw_reset(&mut dead), TIMEOUT);
        assert_eq!(fecs_bind(&mut dead, 0x7_fdb9_0000), TIMEOUT);
        assert_eq!(fecs_golden_save(&mut dead, 0x7_fdb9_0000), TIMEOUT);
        assert_eq!(dead.delays, 0);

        // 0xbad0_xxxx PRI error readbacks must also fail with TIMEOUT rather than OK.
        struct PriErrorGpu;
        impl Io for PriErrorGpu {
            fn read32(&mut self, offset: u32) -> u32 {
                match offset {
                    GR_CUR_CTX => 0x8000_0001,
                    PMC_ENABLE => PMC_ENABLE_GR,
                    _ => 0xbad0_0000,
                }
            }
            fn write32(&mut self, _offset: u32, _value: u32) {}
            fn delay_us(&mut self, _us: u32) {}
        }
        let mut pri_err = PriErrorGpu;
        assert_eq!(wait_gr_idle(&mut pri_err), TIMEOUT);
        assert_eq!(ctxsw_reset(&mut pri_err), TIMEOUT);

        // 0xbad0_xxxx PRI error on FECS_MAILBOX0 must bail immediately in fecs_bind and fecs_save.
        struct MailboxPriErr {
            delays: u32,
        }
        impl Io for MailboxPriErr {
            fn read32(&mut self, _offset: u32) -> u32 {
                0xbad0_0001
            }
            fn write32(&mut self, _offset: u32, _value: u32) {}
            fn delay_us(&mut self, us: u32) {
                self.delays += us;
            }
        }
        let mut mb_err = MailboxPriErr { delays: 0 };
        assert_eq!(fecs_bind(&mut mb_err, 0x7_fdb9_0000), TIMEOUT);
        assert_eq!(fecs_golden_save(&mut mb_err, 0x7_fdb9_0000), TIMEOUT);
        assert_eq!(mb_err.delays, 0);

        // Force-clock PRI error on GPCCS/BE after FECS/GPCCS was forced on must clear prior force-clock bits.
        struct PartialForceClkPriErr {
            fail_reg: u32,
            writes: Vec<(u32, u32)>,
        }
        impl Io for PartialForceClkPriErr {
            fn read32(&mut self, offset: u32) -> u32 {
                if offset == FE_CTXSW_USER_STATE {
                    0
                } else if offset == self.fail_reg {
                    0xbad0_0000
                } else {
                    0x0000_0001
                }
            }
            fn write32(&mut self, offset: u32, value: u32) {
                self.writes.push((offset, value));
            }
            fn delay_us(&mut self, _us: u32) {}
        }
        let mut gpccs_err = PartialForceClkPriErr {
            fail_reg: GPCCS_FORCE_CLK,
            writes: Vec::new(),
        };
        assert_eq!(ctxsw_reset(&mut gpccs_err), TIMEOUT);
        assert_eq!(
            gpccs_err
                .writes
                .iter()
                .rev()
                .find(|&&(r, _)| r == FECS_FORCE_CLK)
                .map(|&(_, v)| v & 0x10),
            Some(0)
        );
        let mut be_err = PartialForceClkPriErr {
            fail_reg: BE_FORCE_CLK,
            writes: Vec::new(),
        };
        assert_eq!(ctxsw_reset(&mut be_err), TIMEOUT);
        assert_eq!(
            be_err
                .writes
                .iter()
                .rev()
                .find(|&&(r, _)| r == GPCCS_FORCE_CLK)
                .map(|&(_, v)| v & 0x10),
            Some(0)
        );
        assert_eq!(
            be_err
                .writes
                .iter()
                .rev()
                .find(|&&(r, _)| r == FECS_FORCE_CLK)
                .map(|&(_, v)| v & 0x10),
            Some(0)
        );

        // Force-clock read returning 0xbad0_0000 after healthy halt poll must bail without writing.
        struct ForceClkPriErr {
            writes: Vec<(u32, u32)>,
        }
        impl Io for ForceClkPriErr {
            fn read32(&mut self, offset: u32) -> u32 {
                if offset == FE_CTXSW_USER_STATE {
                    0
                } else {
                    0xbad0_0000
                }
            }
            fn write32(&mut self, offset: u32, value: u32) {
                self.writes.push((offset, value));
            }
            fn delay_us(&mut self, _us: u32) {}
        }
        let mut fc_err = ForceClkPriErr { writes: Vec::new() };
        assert_eq!(ctxsw_reset(&mut fc_err), TIMEOUT);
        assert!(!fc_err.writes.iter().any(|&(r, _)| r == FECS_FORCE_CLK));
        assert_eq!(
            fc_err
                .writes
                .iter()
                .rev()
                .find(|&&(r, _)| r == FE_CTXSW_USER_STATE),
            Some(&(FE_CTXSW_USER_STATE, 0x10))
        );

        // Final FE_CTXSW_USER_STATE reset poll returning 0xbad0_0000 must return TIMEOUT, not OK.
        struct FinalPollPriErr {
            fe_reads: u32,
        }
        impl Io for FinalPollPriErr {
            fn read32(&mut self, offset: u32) -> u32 {
                if offset == FE_CTXSW_USER_STATE {
                    self.fe_reads += 1;
                    if self.fe_reads == 1 {
                        0
                    } else {
                        0xbad0_0000
                    }
                } else {
                    0
                }
            }
            fn write32(&mut self, _offset: u32, _value: u32) {}
            fn delay_us(&mut self, _us: u32) {}
        }
        let mut final_err = FinalPollPriErr { fe_reads: 0 };
        assert_eq!(ctxsw_reset(&mut final_err), TIMEOUT);

        // Initial halt-state poll returning 0xbad0_0000 after writing 0x12 must still issue 0x10 unhalt.
        struct HaltPollPriErr {
            writes: Vec<(u32, u32)>,
        }
        impl Io for HaltPollPriErr {
            fn read32(&mut self, _offset: u32) -> u32 {
                0xbad0_0000
            }
            fn write32(&mut self, offset: u32, value: u32) {
                self.writes.push((offset, value));
            }
            fn delay_us(&mut self, _us: u32) {}
        }
        let mut halt_err = HaltPollPriErr { writes: Vec::new() };
        assert_eq!(ctxsw_reset(&mut halt_err), TIMEOUT);
        assert_eq!(
            halt_err.writes.as_slice(),
            &[(FE_CTXSW_USER_STATE, 0x12), (FE_CTXSW_USER_STATE, 0x10)]
        );
    }

    /// Discriminator: a falcon that services the reglist and ctxsw methods must report every
    /// acknowledgement; a silent falcon must report all-zero acknowledgements while still
    /// surfacing the identity registers and the last `0x409800` read.
    #[test]
    fn fecs_discriminator_reports_acks_and_silence() {
        struct AckGr {
            reglist_size: u32,
            mailbox0: u32,
            ctxsw: u32,
        }
        impl Io for AckGr {
            fn read32(&mut self, offset: u32) -> u32 {
                match offset {
                    FECS_CPUCTL => 0x0010_0000,
                    FECS_BOOTVEC => 0x0000_0400,
                    FECS_DMACTL => 0x0000_0001,
                    FECS_MAILBOX0 => self.mailbox0,
                    FECS_CTXSW_STATUS => self.ctxsw,
                    _ => 0,
                }
            }
            fn write32(&mut self, offset: u32, value: u32) {
                match offset {
                    FECS_MAILBOX0 => self.mailbox0 = 0,
                    FECS_METHOD_PUSH => {
                        self.mailbox0 = match value {
                            FECS_METHOD_DISCOVER_REGLIST_SIZE => self.reglist_size,
                            FECS_METHOD_REGLIST_BIND_INSTANCE
                            | FECS_METHOD_REGLIST_VIRTUAL_ADDRESS => 1,
                            _ => 0,
                        };
                    }
                    _ => {}
                }
            }
            fn delay_us(&mut self, _us: u32) {}
        }
        let mut ack = AckGr {
            reglist_size: 0x100,
            mailbox0: 0,
            ctxsw: 1,
        };
        assert_eq!(
            probe_fecs_state(&mut ack),
            FecsProbe {
                cpuctl: 0x0010_0000,
                bootvec: 0x0000_0400,
                dmactl: 0x0000_0001,
                reglist_size: 0x100,
                bind_instance: 1,
                reglist_va: 1,
                ctxsw_stop: 1,
                ctxsw_start: 1,
                mailbox0: 1,
                isr: 0,
                isr_after: 0,
            }
        );

        struct SilentGr;
        impl Io for SilentGr {
            fn read32(&mut self, _offset: u32) -> u32 {
                0
            }
            fn write32(&mut self, _offset: u32, _value: u32) {}
            fn delay_us(&mut self, _us: u32) {}
        }
        assert_eq!(probe_fecs_state(&mut SilentGr), FecsProbe::default());
    }

    /// GM200 parity: `gf100_grctx_generate` initialises SCC RAM after the context-switch reset
    /// and before the FECS bind. Order matters: the ACR-loaded falcon refused method `0x03`
    /// until this write was present (discriminator run 2026-12-14 16:07).
    #[test]
    fn gm200_golden_writes_scc_ram_init_between_reset_and_bind() {
        let regions = GoldenRegions::default();
        let global_cbs = GlobalCtxBuffers {
            bundle_cb_va: 0x1_0000_6000,
            bundle_cb_size: 0x3000,
            pagepool_va: 0x1_0020_0000,
            attrib_cb_va: 0x1_0100_0000,
            attrib_cb_size: 0x98_2c00,
        };
        let mut gr = FakeGr::new();
        let out = create_golden_diag_gm200(&mut gr, 0x7_fdb9_0000, &regions, &global_cbs);
        assert_eq!(out.status, NvStatus::OK);
        let init = gr
            .writes
            .iter()
            .position(|&(a, v)| a == SCC_RAM_INIT && v == 1)
            .expect("SCC RAM init write");
        let bind = gr
            .writes
            .iter()
            .position(|&(a, v)| a == FECS_METHOD_PUSH && v == FECS_METHOD_BIND)
            .expect("FECS bind push");
        assert!(init < bind, "SCC RAM init must precede the FECS bind");
    }
}
