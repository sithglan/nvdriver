//! GM20x PMU applications carried in the VBIOS (nouveau `nvbios_pmuRm` and
//! `gm200_devinit_post` parity).
//!
//! A GM204 VBIOS does not embed a signed ACR Devinit image. It carries the
//! Devinit (and PREOS) payloads as bare Falcon applications in the NVIDIA
//! firmware image, reached through BIT entry `'p'` (PMU table) and BIT entry
//! `'I'` (PMU init data). The host writes them into IMEM/DMEM through the
//! Falcon transfer ports and starts the core: no descriptor, no DMA, no
//! signature step, so `acr_unload::launch` never matches this layout.

use super::{acr_load::PMU_BASE, nvdec_hs_run as flcn, registers::RegisterIo};

/// Application identifiers in the PMU table (`nvbios_pmuE.type`).
#[allow(dead_code)]
pub const APP_PREOS: u8 = 0x01;
pub const APP_DEVINIT: u8 = 0x04;

const IMEM_TAG: u32 = 0x180;
const IMEM_DATA: u32 = 0x184;
const IMEM_OFFSET: u32 = 0x188;
const DMEM_OFFSET: u32 = 0x1c0;
const DMEM_DATA: u32 = 0x1c4;
/// 0x10a040: written `STATUS_KICK` before the start, polled for `STATUS_STARTED`.
const STATUS: u32 = 0x40;
const STATUS_KICK: u32 = 0x5000;
const STATUS_STARTED: u32 = 0x2000;
/// Bit 24 marks an IMEM block start; bit 28 selects the secure loader.
const TRANSFER_START: u32 = 0x0100_0000;
const TRANSFER_SECURE: u32 = 0x1000_0000;
const RESET: u32 = 0x3c0;
const RESET_ALLOWED: u32 = 0x3c4;
const REG_1221FC: u32 = 0x12_21fc;
/// Bytes `gm200_devinit_post` uploads before the application is started.
pub const INIT_TABLES: usize = 0x14;
pub const INIT_SCRIPTS: usize = 0x18;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NoBitEntry,
    NoPmuTable,
    NoApplication,
    NoInitData,
    Truncated,
    ResetNotAllowed,
    Register,
}

impl Error {
    /// The negative errno the Devinit entry point returns for this failure.
    pub const fn errno(self) -> i32 {
        match self {
            Error::Register | Error::ResetNotAllowed => -5,
            _ => -22,
        }
    }

    /// Discriminator for the bring-up notes.
    pub const fn kind(self) -> u32 {
        match self {
            Error::NoBitEntry => 1,
            Error::NoPmuTable => 2,
            Error::NoApplication => 3,
            Error::NoInitData => 4,
            Error::Truncated => 5,
            Error::ResetNotAllowed => 6,
            Error::Register => 7,
        }
    }
}

/// The VBIOS as the driver's logical image: image 0 followed by the NVIDIA
/// firmware image, with any UEFI image skipped (`_nv059989rm`).
pub struct Rom<'a> {
    bytes: &'a [u8],
    image0: usize,
    uefi: usize,
}

impl<'a> Rom<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        let (image0, uefi) = super::vbios_devinit::expansion_rom_map(bytes);
        Self {
            bytes,
            image0,
            uefi,
        }
    }

    fn physical(&self, logical: usize) -> Option<usize> {
        let physical = if self.image0 != 0 && logical >= self.image0 {
            logical.checked_add(self.uefi)?
        } else {
            logical
        };
        (physical < self.bytes.len()).then_some(physical)
    }

    pub fn byte(&self, logical: usize) -> Option<u8> {
        self.physical(logical).map(|physical| self.bytes[physical])
    }

    pub fn word(&self, logical: usize) -> Option<u32> {
        let mut value = 0u32;
        for index in 0..4u32 {
            let byte = self.byte(logical.checked_add(index as usize)?)?;
            value |= u32::from(byte) << (8 * index);
        }
        Some(value)
    }

    fn readable(&self, logical: usize, bytes: usize) -> bool {
        (0..bytes).all(|offset| {
            logical
                .checked_add(offset)
                .and_then(|at| self.byte(at))
                .is_some()
        })
    }
}

/// BIT table entry: version, declared length and logical offset
/// (`struct bit_entry`).
fn bit_entry(rom: &Rom<'_>, tag: u8) -> Option<(u8, u16, usize)> {
    let bytes = rom.bytes;
    let position = bytes
        .windows(6)
        .position(|window| window == b"\xff\xb8BIT\x00")?;
    let header = *bytes.get(position.checked_add(8)?)? as usize;
    let stride = *bytes.get(position.checked_add(9)?)? as usize;
    let count = *bytes.get(position.checked_add(10)?)? as usize;
    if stride < 6 {
        return None;
    }
    for index in 0..count {
        let entry = position
            .checked_add(header)?
            .checked_add(index.checked_mul(stride)?)?;
        if *bytes.get(entry)? != tag {
            continue;
        }
        let version = *bytes.get(entry.checked_add(1)?)?;
        let length = u16::from_le_bytes([
            *bytes.get(entry.checked_add(2)?)?,
            *bytes.get(entry.checked_add(3)?)?,
        ]);
        let offset = u16::from_le_bytes([
            *bytes.get(entry.checked_add(4)?)?,
            *bytes.get(entry.checked_add(5)?)?,
        ]) as usize;
        return Some((version, length, offset));
    }
    None
}

/// One `nvbios_pmuR` record, in logical VBIOS offsets.
#[derive(Clone, Copy, Debug)]
pub struct Application {
    pub init_addr: u32,
    pub args_addr: u32,
    pub boot_addr: usize,
    pub boot_addr_pmu: u32,
    pub boot_size: u32,
    pub code_addr: usize,
    pub code_addr_pmu: u32,
    pub code_size: u32,
    pub data_addr: usize,
    pub data_addr_pmu: u32,
    pub data_size: u32,
}

/// Locates the application of `kind` through BIT `'p'` and its record.
pub fn application(rom: &Rom<'_>, kind: u8) -> Result<Application, Error> {
    let (version, length, offset) = bit_entry(rom, b'p').ok_or(Error::NoBitEntry)?;
    if version != 2 || length < 4 {
        return Err(Error::NoPmuTable);
    }
    // BIT 'p' version 2 stores a u32 pointer to the table, not the table.
    let table = rom.word(offset).ok_or(Error::Truncated)? as usize;
    let header = rom.byte(table + 1).ok_or(Error::Truncated)? as usize;
    let length = rom.byte(table + 2).ok_or(Error::Truncated)? as usize;
    let count = rom.byte(table + 3).ok_or(Error::Truncated)? as usize;
    if length < 6 {
        return Err(Error::NoPmuTable);
    }
    for index in 0..count {
        let entry = table
            .checked_add(header)
            .and_then(|base| base.checked_add(index.checked_mul(length)?))
            .ok_or(Error::Truncated)?;
        if rom.byte(entry).ok_or(Error::Truncated)? != kind {
            continue;
        }
        let record = rom.word(entry + 2).ok_or(Error::Truncated)? as usize;
        return record_application(rom, record);
    }
    Err(Error::NoApplication)
}

fn record_application(rom: &Rom<'_>, record: usize) -> Result<Application, Error> {
    let boot_addr = record.checked_add(0x30).ok_or(Error::Truncated)?;
    let start = rom.word(record + 0x18).ok_or(Error::Truncated)?;
    let boot_addr_pmu = rom
        .word(record + 0x10)
        .ok_or(Error::Truncated)?
        .wrapping_add(start);
    let boot_size = rom
        .word(record + 0x1c)
        .ok_or(Error::Truncated)?
        .wrapping_sub(start);
    let code_addr = boot_addr
        .checked_add(boot_size as usize)
        .ok_or(Error::Truncated)?;
    let code_addr_pmu = boot_addr_pmu.wrapping_add(boot_size);
    let code_size = rom.word(record + 0x20).ok_or(Error::Truncated)?;
    let data_addr = boot_addr
        .checked_add(rom.word(record + 0x24).ok_or(Error::Truncated)? as usize)
        .ok_or(Error::Truncated)?;
    let data_addr_pmu = rom.word(record + 0x28).ok_or(Error::Truncated)?;
    let data_size = rom.word(record + 0x2c).ok_or(Error::Truncated)?;
    if boot_size == 0 || code_size == 0 || data_size == 0 {
        return Err(Error::NoApplication);
    }
    for (address, bytes) in [
        (boot_addr, boot_size as usize),
        (code_addr, code_size as usize),
        (data_addr, data_size as usize),
    ] {
        if !rom.readable(address, bytes) {
            return Err(Error::Truncated);
        }
    }
    Ok(Application {
        init_addr: rom.word(record + 0x08).ok_or(Error::Truncated)?,
        args_addr: rom.word(record + 0x0c).ok_or(Error::Truncated)?,
        boot_addr,
        boot_addr_pmu,
        boot_size,
        code_addr,
        code_addr_pmu,
        code_size,
        data_addr,
        data_addr_pmu,
        data_size,
    })
}

/// The two BIT `'I'` images `gm200_devinit_post` uploads into DMEM: the tables
/// the boot scripts index and the scripts themselves.
pub fn init_images(rom: &Rom<'_>) -> Result<((usize, u32), (usize, u32)), Error> {
    let (version, length, entry) = bit_entry(rom, b'I').ok_or(Error::NoBitEntry)?;
    if version != 1 || length < 0x1c {
        return Err(Error::NoInitData);
    }
    let half = |offset: usize| -> Result<u16, Error> {
        Ok(u16::from_le_bytes([
            rom.byte(entry + offset).ok_or(Error::Truncated)?,
            rom.byte(entry + offset + 1).ok_or(Error::Truncated)?,
        ]))
    };
    let tables = (
        half(INIT_TABLES)? as usize,
        u32::from(half(INIT_TABLES + 2)?),
    );
    let scripts = (
        half(INIT_SCRIPTS)? as usize,
        u32::from(half(INIT_SCRIPTS + 2)?),
    );
    if tables.1 == 0 || scripts.1 == 0 {
        return Err(Error::NoInitData);
    }
    if !rom.readable(tables.0, tables.1 as usize) || !rom.readable(scripts.0, scripts.1 as usize) {
        return Err(Error::Truncated);
    }
    Ok((tables, scripts))
}

fn write<I: RegisterIo>(io: &mut I, offset: u32, value: u32) -> Result<(), Error> {
    io.write32(offset, value).map_err(|_| Error::Register)
}

fn read<I: RegisterIo>(io: &mut I, offset: u32) -> Result<u32, Error> {
    io.read32(offset).map_err(|_| Error::Register)
}

/// Falcon reset through `RESET` / `RESET_ALLOWED` (`_nv052194rm`): assert, read
/// back ten times, release, read back ten times.
///
/// `_nv052194rm` reports RESET_NOT_ALLOWED when `0x3c4` bit 4 is clear, but its
/// callers discard that status and write `RESET` anyway, so on GM204 a clear
/// bit is diagnostic only: record it and keep the write sequence.
pub fn reset<I: RegisterIo>(io: &mut I) -> Result<(), Error> {
    read(io, REG_1221FC)?;
    let _allowed = read(io, PMU_BASE + RESET_ALLOWED)?;
    // `RESET` (0x3c0) and `RESET_ALLOWED` (0x3c4) do not exist on GM204: both
    // read 0 permanently, so the assert/release pair below is a no-op on this
    // chip. The sequence is kept for Pascal/Volta but is skipped on GM20x,
    // inside `reset` because that is where the caller's `0x4449_0064` probe
    // observes the page. Measured 2026-12-14: `DEVINIT_RESET_GM20X` off.
    if !RESET_GM20X {
        for release in [false, true] {
            write(io, PMU_BASE + RESET, u32::from(!release))?;
            for _ in 0..10 {
                read(io, PMU_BASE + RESET)?;
            }
        }
    }

    // GM20x halts through the ICD doorbell, not `RESET`: measured on GM204
    // 2026-12-14, `RESET` and `RESET_ALLOWED` read 0 permanently while writing
    // 2 to `0x10a0a4` moves `CPUCTL` from 0x20 to 0 and acknowledges in bit 6.
    //
    // The halt is one-way: after it, `ICD_COMMAND` keeps reading 0x100 even
    // when zero is written, and `CPUCTL` never moves again across our start
    // write (measured 2026-12-14, notes 0x4449_00f0-00f5). So it is off while
    // `pmc_reset` is used instead.
    if ICD_HALT_ON_RESET {
        let itfen = read(io, PMU_BASE + ITFEN)?;
        write(io, PMU_BASE + ITFEN, itfen | 0x100)?;
        write(io, PMU_BASE + ICD_COMMAND, ICD_HALT)?;
        for _ in 0..100_000 {
            if read(io, PMU_BASE + ICD_COMMAND)? & ICD_ACK != 0 {
                break;
            }
        }
    }
    Ok(())
}

/// The PMU reset that actually exists on GM204: `gf100_pmu_reset` clears and
/// then sets the PMU bit of `PMC_ENABLE` (`nvkm_mc_disable`/`nvkm_mc_enable`
/// through `gk104_mc_reset`, whose PMU entry is statistic `0x00002000`).
/// Returns `(before, after_clear, after_set)`.
pub fn pmc_reset<I: RegisterIo>(io: &mut I) -> Result<(u32, u32, u32), Error> {
    let before = read(io, PMC_ENABLE)?;
    write(io, PMC_ENABLE, before & !PMC_PMU)?;
    let cleared = read(io, PMC_ENABLE)?;
    write(io, PMC_ENABLE, cleared | PMC_PMU)?;
    let enabled = read(io, PMC_ENABLE)?;
    Ok((before, cleared, enabled))
}

/// `0x10a3c4`, the word `_nv052194rm` tests for permission to reset.
pub fn reset_state<I: RegisterIo>(io: &mut I) -> Result<u32, Error> {
    read(io, PMU_BASE + RESET_ALLOWED)
}

/// `pmu_code`: IMEM block transfer tagged every 256 bytes, padded to 256.
fn imem<I: RegisterIo>(
    io: &mut I,
    rom: &Rom<'_>,
    address: u32,
    image: usize,
    bytes: u32,
    secure: bool,
) -> Result<(), Error> {
    let mut tag = TRANSFER_START | address;
    if secure {
        tag |= TRANSFER_SECURE;
    }
    write(io, PMU_BASE + IMEM_TAG, tag)?;
    let mut offset = 0u32;
    while offset < bytes {
        if offset & 0xff == 0 {
            write(
                io,
                PMU_BASE + IMEM_OFFSET,
                address.wrapping_add(offset) >> 8,
            )?;
        }
        write(
            io,
            PMU_BASE + IMEM_DATA,
            rom.word(image + offset as usize).ok_or(Error::Truncated)?,
        )?;
        offset += 4;
    }
    while offset & 0xff != 0 {
        write(io, PMU_BASE + IMEM_DATA, 0)?;
        offset += 4;
    }
    Ok(())
}

/// `pmu_data`: DMEM block transfer, masked to the real length when it is not a
/// multiple of four bytes.
fn dmem<I: RegisterIo>(
    io: &mut I,
    rom: &Rom<'_>,
    address: u32,
    image: usize,
    bytes: u32,
) -> Result<(), Error> {
    write(io, PMU_BASE + DMEM_OFFSET, TRANSFER_START | address)?;
    let mut offset = 0u32;
    while offset + 4 <= bytes {
        write(
            io,
            PMU_BASE + DMEM_DATA,
            rom.word(image + offset as usize).ok_or(Error::Truncated)?,
        )?;
        offset += 4;
    }
    if offset < bytes {
        let remainder = bytes - offset;
        let value = rom.word(image + offset as usize).ok_or(Error::Truncated)?;
        let mask = (1u32 << (remainder * 8)) - 1;
        write(io, PMU_BASE + DMEM_DATA, value & mask)?;
    }
    Ok(())
}

/// `pmu_args`: the address word of the argument block the application reads.
pub fn argument<I: RegisterIo>(io: &mut I, pointer: u32, index: u32) -> Result<u32, Error> {
    write(io, PMU_BASE + DMEM_OFFSET, pointer)?;
    let data = read(io, PMU_BASE + DMEM_DATA)?;
    write(io, PMU_BASE + DMEM_OFFSET, data.wrapping_add(index))?;
    read(io, PMU_BASE + DMEM_DATA)
}

/// Uploads the Devinit application and its BIT `'I'` tables and boot scripts,
/// leaving the core reset and idle. Returns the record so the caller can start
/// it separately (`execute`).
pub fn load<I: RegisterIo>(io: &mut I, rom: &Rom<'_>) -> Result<Application, Error> {
    let app = application(rom, APP_DEVINIT)?;
    let (tables, scripts) = init_images(rom)?;
    reset(io)?;
    imem(
        io,
        rom,
        app.boot_addr_pmu,
        app.boot_addr,
        app.boot_size,
        false,
    )?;
    imem(
        io,
        rom,
        app.code_addr_pmu,
        app.code_addr,
        app.code_size,
        SECURE_CODE,
    )?;
    dmem(io, rom, app.data_addr_pmu, app.data_addr, app.data_size)?;
    let table_address = argument(io, app.args_addr.wrapping_add(8), 8)?;
    dmem(io, rom, table_address, tables.0, tables.1)?;
    let script_address = argument(io, app.args_addr.wrapping_add(8), 0x10)?;
    dmem(io, rom, script_address, scripts.0, scripts.1)?;
    Ok(app)
}

/// Writes the `0x5000` kick and returns what the register reads back.
pub fn kick<I: RegisterIo>(io: &mut I) -> Result<u32, Error> {
    write(io, PMU_BASE + STATUS, STATUS_KICK)?;
    read(io, PMU_BASE + STATUS)
}

/// `pmu_exec`: boot vector, DMA control, then the start trigger.
pub fn execute<I: RegisterIo>(io: &mut I, init_addr: u32) -> Result<(), Error> {
    write(io, PMU_BASE + flcn::BOOTVEC, init_addr)?;
    write(io, PMU_BASE + flcn::DMACTL, 0)?;
    write(io, PMU_BASE + flcn::CPUCTL, flcn::CPUCTL_STARTCPU)?;
    Ok(())
}

/// Withdraws the ICD halt that `reset` issues: clears `ITFEN` bit 8 and writes
/// zero to the doorbell, returning `(ICD_COMMAND, CPUCTL)` as read afterwards.
///
/// Diagnostic: on GM204 the core reads `CPUCTL = 0x20` both before the halt
/// and after the start write, so the question is whether the ICD still owns the
/// core when `execute` fires. Measured 2026-12-14.
pub fn release_halt<I: RegisterIo>(io: &mut I) -> Result<(u32, u32), Error> {
    let itfen = read(io, PMU_BASE + ITFEN)?;
    write(io, PMU_BASE + ITFEN, itfen & !0x100)?;
    write(io, PMU_BASE + ICD_COMMAND, 0)?;
    let icd = read(io, PMU_BASE + ICD_COMMAND)?;
    let cpuctl = read(io, PMU_BASE + flcn::CPUCTL)?;
    Ok((icd, cpuctl))
}

/// Whether the application reported completion (`0x10a040 & 0x2000`).
pub fn started<I: RegisterIo>(io: &mut I) -> Result<bool, Error> {
    Ok(read(io, PMU_BASE + STATUS)? & STATUS_STARTED != 0)
}

/// Raw `0x10a040`, for the bring-up notes.
pub fn status<I: RegisterIo>(io: &mut I) -> Result<u32, Error> {
    read(io, PMU_BASE + STATUS)
}

/// Raw `0x10a104`, the boot vector the core starts from.
pub fn boot_vector<I: RegisterIo>(io: &mut I) -> Result<u32, Error> {
    read(io, PMU_BASE + flcn::BOOTVEC)
}

/// One IMEM word through the 0x180/0x184 port, for upload verification.
pub fn peek_imem<I: RegisterIo>(io: &mut I, address: u32) -> Result<u32, Error> {
    write(io, PMU_BASE + IMEM_TAG, TRANSFER_START | address)?;
    read(io, PMU_BASE + IMEM_DATA)
}

/// One DMEM word through the 0x1c0/0x1c4 port.
pub fn peek_dmem<I: RegisterIo>(io: &mut I, address: u32) -> Result<u32, Error> {
    write(io, PMU_BASE + DMEM_OFFSET, TRANSFER_START | address)?;
    read(io, PMU_BASE + DMEM_DATA)
}

/// Falcon CPU control word, for the bring-up notes.
pub fn cpuctl<I: RegisterIo>(io: &mut I) -> Result<u32, Error> {
    read(io, PMU_BASE + flcn::CPUCTL)
}

/// Write then read back, to tell a dropped write from a matched one.
/// Write then read back a **PMU-relative** offset (PMU_BASE is added here, as
/// `peek_dmem` and `cpuctl` already do). Pass raw BAR0 addresses to
/// `peek_device` instead.
///
/// The earlier version took an absolute offset while every caller passed a PMU
/// offset, so probes of `ITFEN` (0x48), `ICD_COMMAND` (0xa4), `RESET` (0x3c0)
/// and `IDLE` (0x4c) actually read PMC/other blocks and produced the spurious
/// `bad00200` PRI-fault pattern that was mistaken for a dead PMU aperture.
pub fn poke<I: RegisterIo>(io: &mut I, offset: u32, value: u32) -> Result<u32, Error> {
    write(io, PMU_BASE + offset, value)?;
    read(io, PMU_BASE + offset)
}

/// Read a **PMU-relative** offset; see `poke`.
pub fn peek<I: RegisterIo>(io: &mut I, offset: u32) -> Result<u32, Error> {
    read(io, PMU_BASE + offset)
}

/// Falcon interrupt enable, and the ICD doorbell that actually halts the
/// GM20x PMU (`0x10a048` / `0x10a0a4`; `_nv052215rm` maps the window).
pub const ITFEN: u32 = 0x48;
pub const ICD_COMMAND: u32 = 0xa4;
const ICD_HALT: u32 = 2;
const ICD_ACK: u32 = 0x100;
/// Whether `reset` halts through the ICD doorbell. Off on GM204: the halt is
/// one-way (see `release_halt`), while `pmc_reset` really resets the core.
const ICD_HALT_ON_RESET: bool = false;
/// `PMC_ENABLE` and the bit that powers the PMU on Maxwell
/// (`gk104_mc_reset`: PMU statistic 0x00002000).
pub const PMC_ENABLE: u32 = 0x200;
pub const PMC_PMU: u32 = 0x2000;
/// Whether the code image is written with the secure transfer bit
/// (`TRANSFER_SECURE`, 0x1000_0000). nouveau sets it, but on this GM204 the
/// secure region cannot be read back (`0x100`/`0x104` return the poison word
/// while the non-secure boot stub at `0` reads back correctly, notes
/// 0x4449_0100-0103), and the application writes nothing to DMEM - so the
/// secure writes may be dropped outright. Try non-secure to tell the two
/// cases apart. Measured 2026-12-14.
pub const SECURE_CODE: bool = false;

/// GM204 has no `RESET`/`RESET_ALLOWED` pair: both words read 0 forever, so the
/// assert/release writes hit an address the chip does not decode. Set to `true`
/// to restore the Pascal/Volta sequence for a bisect.
const RESET_GM20X: bool = false;

/// Falcon reset control and idle, for the retention probe.
pub const RESET_REGISTER: u32 = RESET;
pub const IDLE_REGISTER: u32 = 0x4c;

/// A device register outside the falcon aperture (PMC), for the probes.
pub fn peek_device<I: RegisterIo>(io: &mut I, offset: u32) -> Result<u32, Error> {
    io.read32(offset).map_err(|_| Error::Register)
}

/// Set one PMC enable bit and report whether the Falcon aperture became
/// decodable: (PMC_ENABLE read-back, RESET register read).
pub fn try_pmc_bit<I: RegisterIo>(io: &mut I, bit: u32) -> Result<(u32, u32), Error> {
    let enable = io.read32(0x200).map_err(|_| Error::Register)? | bit;
    io.write32(0x200, enable).map_err(|_| Error::Register)?;
    for _ in 0..2000 {
        core::hint::spin_loop();
    }
    let back = io.read32(0x200).map_err(|_| Error::Register)?;
    let reset = read(io, RESET)?;
    Ok((back, reset))
}
