//! The privileged half: read a request, check it, make the change, answer.
//!
//! Anything running as the user can start this once `rochgpu setup` has been run, so what it accepts is
//! what the window offers: the listed changes, each inside the range the card itself reports, and reads
//! of the temperature registers. Never an arbitrary register, and never a register write.

use std::collections::BTreeSet;
use std::io::{self, BufReader};

use roch_core::{GpuBackend, GpuCapabilities, Result};
use roch_nvidia::{NvidiaBackend, private};

use super::protocol::{self, Change, Hello, Reply, Request};

/// Serves the window until it goes away; the process's exit code. Stdout is the protocol, so nothing
/// else may be written to it. What the window left on the card stays there, as it does on Windows, but
/// for one thing: fans it was holding when it died go back to the card, which nobody else would do.
pub fn serve() -> i32 {
    outlive_the_window();
    let mut input = BufReader::new(io::stdin().lock());
    let mut output = io::stdout().lock();
    let mut backend = NvidiaBackend::new();
    let opened = open(&mut backend);
    if protocol::write_line(&mut output, &Hello::new(opened.as_ref().err().cloned())).is_err() || opened.is_err() {
        return 1;
    }
    let mut held = BTreeSet::new();
    // An error is the window gone without a word, or the two out of step.
    while let Ok(request) = protocol::read_line::<Request>(&mut input) {
        if request == Request::Leave {
            return 0;
        }
        let asked = request.clone();
        let reply = answer(&mut backend, request);
        note_fans(&mut held, &asked, &reply);
        if protocol::write_line(&mut output, &reply).is_err() {
            break;
        }
    }
    for bus in held {
        let _ = answer(&mut backend, Request::Change { bus, change: Change::FanAuto });
    }
    0
}

/// Ctrl+C in a terminal, or the terminal closing, reaches the helper as well as the window. It has to
/// stay long enough for the window to put the fans back, or to do it itself; it leaves when its input ends.
fn outlive_the_window() {
    for signal in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
        // SAFETY: SIG_IGN is a valid disposition for these signals, and no handler runs.
        unsafe { libc::signal(signal, libc::SIG_IGN) };
    }
}

/// Keep track of the cards, by PCI bus, whose fans this window has on a speed of its own.
fn note_fans(held: &mut BTreeSet<u32>, request: &Request, reply: &Reply) {
    let Request::Change { bus, change } = request else { return };
    match (change, reply) {
        // Refused or not, a fan may have moved: a card has several, set one by one.
        (Change::FanSpeed { .. }, _) => {
            held.insert(*bus);
        }
        (Change::FanAuto | Change::Reset, Reply::Done) => {
            held.remove(bus);
        }
        _ => {}
    }
}

fn open(backend: &mut NvidiaBackend) -> std::result::Result<(), String> {
    if !super::is_root() {
        return Err("The NVIDIA helper was not started as root.".into());
    }
    backend.initialize().map_err(|e| e.message)?;
    // Read before anything is changed: the rails' stock ceilings, which a reset goes back to, are what
    // they are at first sight.
    for gpu in 0..backend.devices().len() {
        backend.capabilities(gpu).map_err(|e| e.message)?;
    }
    Ok(())
}

fn answer(b: &mut NvidiaBackend, request: Request) -> Reply {
    let bus = match &request {
        Request::Change { bus, .. }
        | Request::DomainOffset { bus, .. }
        | Request::TuningState { bus }
        | Request::VoltageLock { bus }
        | Request::Registers { bus, .. } => *bus,
        Request::Leave => return Reply::Done,
    };
    let mut cards = b.devices().iter().enumerate().filter(|(_, d)| d.pci_bus == Some(bus)).map(|(gpu, _)| gpu);
    let Some(gpu) = cards.next() else {
        return Reply::Refused(format!("There is no NVIDIA card on PCI bus {bus}."));
    };
    // The driver names the bus without its PCI domain, which a server board can have several of.
    if cards.next().is_some() {
        return Reply::Refused(format!("Two NVIDIA cards call themselves PCI bus {bus}, so neither is changed."));
    }
    drop(cards);
    match request {
        Request::Change { change, .. } => {
            let result = b.capabilities(gpu).and_then(|caps| {
                check(&change, &caps)?;
                make(b, gpu, &change)
            });
            match result {
                Ok(()) => Reply::Done,
                Err(e) => Reply::Refused(e.message),
            }
        }
        Request::DomainOffset { slot, mhz, .. } => {
            let domains = b.read_clock_domains(gpu);
            match domains.iter().find(|d| d.slot == slot && d.has_range) {
                Some(d) if (d.min_mhz..=d.max_mhz).contains(&mhz) => {
                    Reply::Status(b.set_clock_domain_offset(gpu, slot, mhz))
                }
                Some(d) => Reply::Refused(format!("Slot {slot} takes {}..{} MHz, not {mhz}.", d.min_mhz, d.max_mhz)),
                None => Reply::Refused(format!("Slot {slot} is not a clock domain with a range.")),
            }
        }
        Request::TuningState { .. } => match b.read_tuning_state(gpu) {
            Ok(state) => Reply::TuningState(Box::new(state)),
            Err(e) => Reply::Refused(e.message),
        },
        Request::VoltageLock { .. } => {
            Reply::VoltageLock { millivolts: b.read_voltage_lock_mv(gpu), mechanism: b.voltage_lock_mechanism() }
        }
        Request::Registers { offsets, .. } => {
            if let Some(other) = offsets.iter().find(|&&o| !private::is_temperature_register(o)) {
                return Reply::Refused(format!("Register 0x{other:08X} is not a temperature."));
            }
            match b.read_registers(gpu, &offsets) {
                Ok(values) => Reply::Registers(values),
                Err(e) => Reply::Refused(e.message),
            }
        }
        Request::Leave => Reply::Done,
    }
}

/// Whether a change is one the window could have asked for. The window clamps to the same ranges, so
/// this refuses nothing it sends; the driver has the last word after it.
pub fn check(change: &Change, c: &GpuCapabilities) -> Result<()> {
    let within = |what: &str, offered: bool, v: i32, lo: i32, hi: i32| {
        if !offered {
            roch_core::bail!("This card does not offer {what}.");
        }
        if !(lo..=hi).contains(&v) {
            roch_core::bail!("{what} takes {lo}..{hi}, not {v}.");
        }
        Ok(())
    };
    // 0 hands the control back to the card.
    let released_or = |what: &str, offered: bool, v: i32, lo: i32, hi: i32| {
        if v == 0 { Ok(()) } else { within(what, offered, v, lo, hi) }
    };
    let ocp = |what: &str, v: i32, lo: i32, hi: i32, stock: i32| {
        // No window from the driver: the one the window derives, half to one and a half times stock.
        let (lo, hi) = if hi > 0 { (lo, hi) } else { (stock / 2, stock.saturating_mul(3) / 2) };
        if v == stock { Ok(()) } else { within(what, c.can_set_ocp, v, lo, hi) }
    };
    match change {
        Change::CoreOffset(v) => {
            within("a core offset", c.can_set_core_offset, *v, c.core_offset_min_mhz, c.core_offset_max_mhz)
        }
        Change::MemoryOffset(v) => {
            within("a memory offset", c.can_set_memory_offset, *v, c.memory_offset_min_mhz, c.memory_offset_max_mhz)
        }
        Change::PowerLimit(v) => {
            within("a power limit", c.can_set_power_limit, *v, c.power_limit_min_percent, c.power_limit_max_percent)
        }
        Change::TempLimit(v) => {
            within("a temperature limit", c.can_set_temp_limit, *v, c.temp_limit_min_c, c.temp_limit_max_c)
        }
        Change::VoltageBoost(v) => within("a voltage boost", c.can_set_voltage_boost, *v, 0, 100),
        Change::VoltageCurveOffset { offset_mv, extra_clock_mhz } => {
            // Only down, and measured from where the card runs, which is above the offered window's base.
            within("an undervolt", c.can_set_voltage_curve, *offset_mv, -1000, 0)?;
            within("a clock offset", true, *extra_clock_mhz, c.core_offset_min_mhz, c.core_offset_max_mhz)
        }
        Change::VoltageLock(v) => released_or("a voltage cap", c.can_set_voltage(), *v, 400, c.max_voltage_mv),
        Change::NvvddMax(v) => released_or(
            "a core voltage ceiling",
            c.can_set_voltage_rail,
            *v,
            c.voltage_rail_min_mv,
            c.voltage_rail_max_mv,
        ),
        Change::MsvddMax(v) => {
            released_or("an MSVDD voltage ceiling", c.can_set_msvdd_rail, *v, c.msvdd_rail_min_mv, c.msvdd_rail_max_mv)
        }
        Change::NvvddFloor(v) => released_or(
            "a core voltage floor",
            c.can_set_voltage_rail,
            *v,
            c.voltage_rail_floor_min_mv,
            c.voltage_rail_floor_max_mv,
        ),
        Change::MsvddFloor(v) => released_or(
            "an MSVDD voltage floor",
            c.can_set_msvdd_rail,
            *v,
            c.msvdd_rail_floor_min_mv,
            c.msvdd_rail_floor_max_mv,
        ),
        Change::XbarOffset(v) => {
            within("a crossbar offset", c.can_set_xbar_offset, *v, c.xbar_offset_min_mhz, c.xbar_offset_max_mhz)
        }
        Change::SysOffset(v) => {
            within("a SYS offset", c.can_set_sys_offset, *v, c.sys_offset_min_mhz, c.sys_offset_max_mhz)
        }
        Change::VideoOffset(v) => {
            within("a video offset", c.can_set_video_offset, *v, c.video_offset_min_mhz, c.video_offset_max_mhz)
        }
        Change::ClockRange { min_mhz, max_mhz } => {
            released_or("a clock range", c.can_lock_clocks, *min_mhz, 0, c.clock_lock_max_mhz)?;
            released_or("a clock range", c.can_lock_clocks, *max_mhz, 0, c.clock_lock_max_mhz)
        }
        Change::MemoryLock { min_mhz, max_mhz } => {
            released_or("a memory clock lock", c.can_lock_memory_clock, *min_mhz, 0, c.memory_lock_max_mhz)?;
            released_or("a memory clock lock", c.can_lock_memory_clock, *max_mhz, 0, c.memory_lock_max_mhz)
        }
        Change::NvvddOcp(v) => ocp(
            "a core current limit",
            *v,
            c.nvvdd_ocp_min_milliamps,
            c.nvvdd_ocp_max_milliamps,
            c.nvvdd_ocp_stock_milliamps,
        ),
        Change::MsvddOcp(v) => ocp(
            "an MSVDD current limit",
            *v,
            c.msvdd_ocp_min_milliamps,
            c.msvdd_ocp_max_milliamps,
            c.msvdd_ocp_stock_milliamps,
        ),
        Change::FanSpeed { fan, percent } => {
            within("a fan", c.can_set_fan_speed, *fan, -1, c.fan_count)?;
            within("a fan speed", c.can_set_fan_speed, *percent, 0, 100)
        }
        Change::VfTargets(points) => {
            if !c.can_set_voltage_curve || points.len() > 512 {
                roch_core::bail!("This card does not take that V/F curve.");
            }
            Ok(())
        }
        Change::FanAuto | Change::Reset => Ok(()),
    }
}

fn make(b: &mut NvidiaBackend, gpu: usize, change: &Change) -> Result<()> {
    match change {
        Change::CoreOffset(v) => b.set_core_offset(gpu, *v),
        Change::MemoryOffset(v) => b.set_memory_offset(gpu, *v),
        Change::PowerLimit(v) => b.set_power_limit(gpu, *v),
        Change::TempLimit(v) => b.set_temp_limit(gpu, *v),
        Change::VoltageBoost(v) => b.set_voltage_boost(gpu, *v),
        Change::VoltageCurveOffset { offset_mv, extra_clock_mhz } => {
            b.set_voltage_curve_offset(gpu, *offset_mv, *extra_clock_mhz)
        }
        Change::VoltageLock(v) => b.set_voltage_lock(gpu, *v),
        Change::NvvddMax(v) => b.set_voltage_rail_max(gpu, *v),
        Change::MsvddMax(v) => b.set_msvdd_rail_max(gpu, *v),
        Change::NvvddFloor(v) => b.set_voltage_rail_floor(gpu, *v),
        Change::MsvddFloor(v) => b.set_msvdd_rail_floor(gpu, *v),
        Change::XbarOffset(v) => b.set_xbar_offset(gpu, *v),
        Change::SysOffset(v) => b.set_sys_offset(gpu, *v),
        Change::VideoOffset(v) => b.set_video_offset(gpu, *v),
        Change::ClockRange { min_mhz, max_mhz } => b.set_clock_range(gpu, *min_mhz, *max_mhz),
        Change::MemoryLock { min_mhz, max_mhz } => b.set_memory_lock(gpu, *min_mhz, *max_mhz),
        Change::NvvddOcp(v) => b.set_nvvdd_ocp_milliamps(gpu, *v),
        Change::MsvddOcp(v) => b.set_msvdd_ocp_milliamps(gpu, *v),
        Change::FanSpeed { fan, percent } => b.set_fan_speed(gpu, *fan, *percent),
        Change::FanAuto => b.set_fan_auto(gpu),
        Change::VfTargets(points) => b.set_vf_curve_targets(gpu, points),
        Change::Reset => b.reset_to_defaults(gpu),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What an RTX 5070 Ti reports on driver 615.78.08.
    fn card() -> GpuCapabilities {
        GpuCapabilities {
            can_set_core_offset: true,
            core_offset_min_mhz: -1000,
            core_offset_max_mhz: 1000,
            can_set_memory_offset: true,
            memory_offset_min_mhz: -1000,
            memory_offset_max_mhz: 3000,
            can_set_power_limit: true,
            power_limit_min_percent: 83,
            power_limit_max_percent: 117,
            can_set_voltage_boost: true,
            can_set_voltage_curve: true,
            stock_max_voltage_mv: 1240,
            max_voltage_mv: 1300,
            can_set_voltage_rail: true,
            voltage_rail_min_mv: 800,
            voltage_rail_max_mv: 1240,
            voltage_rail_floor_min_mv: 800,
            voltage_rail_floor_max_mv: 945,
            can_set_ocp: true,
            nvvdd_ocp_min_milliamps: 250_000,
            nvvdd_ocp_max_milliamps: 300_000,
            nvvdd_ocp_stock_milliamps: 300_000,
            msvdd_ocp_stock_milliamps: 120_000,
            can_lock_clocks: true,
            clock_lock_min_mhz: 180,
            clock_lock_max_mhz: 3090,
            can_set_fan_speed: true,
            fan_count: 2,
            ..Default::default()
        }
    }

    #[test]
    fn what_the_window_offers_is_accepted() {
        let c = card();
        for change in [
            Change::CoreOffset(-1000),
            Change::MemoryOffset(3000),
            Change::PowerLimit(117),
            Change::VoltageBoost(100),
            Change::VoltageCurveOffset { offset_mv: -355, extra_clock_mhz: 150 },
            Change::VoltageCurveOffset { offset_mv: 0, extra_clock_mhz: 0 },
            Change::VoltageLock(950),
            Change::VoltageLock(0),
            Change::NvvddMax(1240),
            Change::NvvddMax(0),
            Change::NvvddFloor(945),
            Change::ClockRange { min_mhz: 0, max_mhz: 0 },
            Change::ClockRange { min_mhz: 180, max_mhz: 3090 },
            Change::NvvddOcp(300_000),
            // No window reported for this rail: half to one and a half times stock.
            Change::MsvddOcp(60_000),
            Change::MsvddOcp(180_000),
            Change::FanSpeed { fan: -1, percent: 30 },
            Change::FanSpeed { fan: 2, percent: 100 },
            Change::FanAuto,
            Change::Reset,
        ] {
            assert!(check(&change, &c).is_ok(), "{change:?}: {:?}", check(&change, &c));
        }
    }

    #[test]
    fn fans_are_held_until_they_are_given_back() {
        let mut held = BTreeSet::new();
        let fan = |bus, change| Request::Change { bus, change };
        note_fans(&mut held, &fan(1, Change::FanSpeed { fan: 0, percent: 40 }), &Reply::Done);
        note_fans(&mut held, &fan(2, Change::FanSpeed { fan: 0, percent: 40 }), &Reply::Refused("no".into()));
        note_fans(&mut held, &fan(3, Change::PowerLimit(90)), &Reply::Done);
        assert_eq!(held.iter().copied().collect::<Vec<_>>(), [1, 2]);
        note_fans(&mut held, &fan(1, Change::FanAuto), &Reply::Refused("busy".into()));
        assert!(held.contains(&1), "still on the speed it was given");
        note_fans(&mut held, &fan(1, Change::FanAuto), &Reply::Done);
        note_fans(&mut held, &fan(2, Change::Reset), &Reply::Done);
        assert!(held.is_empty());
    }

    #[test]
    fn anything_outside_the_cards_ranges_is_refused() {
        let c = card();
        for change in [
            Change::CoreOffset(1001),
            Change::MemoryOffset(3001),
            Change::PowerLimit(118),
            Change::PowerLimit(0),
            Change::VoltageBoost(101),
            Change::VoltageCurveOffset { offset_mv: 5, extra_clock_mhz: 0 },
            Change::VoltageLock(1301),
            Change::VoltageLock(-1),
            Change::NvvddMax(1241),
            Change::NvvddMax(1),
            Change::NvvddFloor(946),
            Change::ClockRange { min_mhz: 180, max_mhz: 3091 },
            Change::NvvddOcp(300_001),
            Change::MsvddOcp(180_001),
            Change::MsvddOcp(0),
            Change::FanSpeed { fan: 3, percent: 50 },
            Change::FanSpeed { fan: -1, percent: 101 },
            // Controls this card does not have.
            Change::TempLimit(80),
            Change::MsvddMax(1000),
            Change::XbarOffset(10),
            Change::MemoryLock { min_mhz: 810, max_mhz: 810 },
        ] {
            assert!(check(&change, &c).is_err(), "{change:?}");
        }
    }
}
