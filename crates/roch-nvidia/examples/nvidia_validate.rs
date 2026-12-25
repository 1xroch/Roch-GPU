//! Write/readback/restore check on a real NVIDIA card. Each step moves one control a small way, in
//! the direction of less power, voltage or clock wherever the range has one, reads it back, puts it
//! back, and checks the whole tuning state is what it was at the start. Every step runs whatever the
//! one before it did, and the card is reset to its defaults at the end either way.
//!
//! Dry run, read-only:  cargo run -p roch-nvidia --example nvidia_validate
//! Write run:           sudo target/debug/examples/nvidia_validate --write
//!
//! Close Roch GPU (window and tray) first: two processes tuning one card would race each other.

use std::process::ExitCode;
use std::thread::sleep;
use std::time::Duration;

use roch_core::{GpuBackend, GpuTuningState, Result, VfCurveSample};
use roch_nvidia::NvidiaBackend;

const GPU: usize = 0;
/// The point of the curve moved, and how far down.
const CURVE_POINT_MV: i32 = 1000;
const CURVE_STEP_MHZ: i32 = 45;
const FAN_PERCENT: i32 = 40;
const VOLTAGE_CAP_MV: i32 = 950;

type Setter = fn(&mut NvidiaBackend, usize, i32) -> Result<()>;
type Getter = fn(&GpuTuningState) -> i32;

struct Scalar {
    name: &'static str,
    set: Setter,
    get: Getter,
    /// What to write, from the value the card has now.
    step: i32,
    /// How far the read-back may be from what was written, for a control with coarser steps.
    slack: i32,
}

const SCALARS: [Scalar; 13] = [
    Scalar {
        name: "Core offset (MHz)",
        set: |b, g, v| b.set_core_offset(g, v),
        get: |s| s.core_offset_mhz,
        step: -30,
        slack: 0,
    },
    Scalar {
        name: "Memory offset (MHz)",
        set: |b, g, v| b.set_memory_offset(g, v),
        get: |s| s.memory_offset_mhz,
        step: -50,
        slack: 0,
    },
    Scalar {
        name: "Power limit (%)",
        set: |b, g, v| b.set_power_limit(g, v),
        get: |s| s.power_limit_percent,
        step: -10,
        slack: 0,
    },
    // Written at the value it has: the only way it moves is up.
    Scalar {
        name: "Voltage boost (%), rewritten",
        set: |b, g, v| b.set_voltage_boost(g, v),
        get: |s| s.voltage_boost_percent,
        step: 0,
        slack: 0,
    },
    Scalar {
        name: "NVVDD ceiling (mV)",
        set: |b, g, v| b.set_voltage_rail_max(g, v),
        get: |s| s.voltage_rail_max_mv,
        step: -15,
        slack: 7,
    },
    Scalar {
        name: "MSVDD ceiling (mV)",
        set: |b, g, v| b.set_msvdd_rail_max(g, v),
        get: |s| s.msvdd_rail_max_mv,
        step: -15,
        slack: 7,
    },
    // The floors only rise. 5 mV is below what the card idles at.
    Scalar {
        name: "NVVDD floor (mV)",
        set: |b, g, v| b.set_voltage_rail_floor(g, v),
        get: |s| s.voltage_rail_floor_mv,
        step: 5,
        slack: 7,
    },
    Scalar {
        name: "MSVDD floor (mV)",
        set: |b, g, v| b.set_msvdd_rail_floor(g, v),
        get: |s| s.msvdd_rail_floor_mv,
        step: 5,
        slack: 7,
    },
    Scalar {
        name: "Crossbar offset (MHz)",
        set: |b, g, v| b.set_xbar_offset(g, v),
        get: |s| s.xbar_offset_mhz,
        step: -15,
        slack: 0,
    },
    Scalar {
        name: "SYS offset (MHz)",
        set: |b, g, v| b.set_sys_offset(g, v),
        get: |s| s.sys_offset_mhz,
        step: -15,
        slack: 0,
    },
    Scalar {
        name: "Video offset (MHz)",
        set: |b, g, v| b.set_video_offset(g, v),
        get: |s| s.video_offset_mhz,
        step: -15,
        slack: 0,
    },
    Scalar {
        name: "NVVDD OCP (mA)",
        set: |b, g, v| b.set_nvvdd_ocp_milliamps(g, v),
        get: |s| s.nvvdd_ocp_milliamps,
        step: -10_000,
        slack: 0,
    },
    Scalar {
        name: "MSVDD OCP (mA)",
        set: |b, g, v| b.set_msvdd_ocp_milliamps(g, v),
        get: |s| s.msvdd_ocp_milliamps,
        step: -5_000,
        slack: 0,
    },
];

struct Report {
    failed: usize,
}

impl Report {
    fn say(&mut self, name: &str, r: std::result::Result<String, String>) {
        match r {
            Ok(text) => println!("  ok    {name}: {text}"),
            Err(text) => {
                self.failed += 1;
                println!("  FAIL  {name}: {text}");
            }
        }
    }
}

fn state(b: &mut NvidiaBackend) -> std::result::Result<GpuTuningState, String> {
    b.read_tuning_state(GPU).map_err(|e| e.message)
}

fn scalar(b: &mut NvidiaBackend, s: &Scalar) -> std::result::Result<String, String> {
    let before = (s.get)(&state(b)?);
    let target = before + s.step;
    (s.set)(b, GPU, target).map_err(|e| e.message)?;
    let after = (s.get)(&state(b)?);
    let restored = (s.set)(b, GPU, before).map_err(|e| format!("could not be put back: {}", e.message));
    let last = (s.get)(&state(b)?);
    restored?;
    if (after - target).abs() > s.slack || (s.step != 0 && after == before) {
        return Err(format!("wrote {target}, read {after}"));
    }
    if last != before {
        return Err(format!("{before} -> {after}, but it went back to {last}"));
    }
    Ok(format!("{before} -> {after} -> {last}"))
}

fn live(curve: &[VfCurveSample], index: i32) -> i32 {
    curve.iter().find(|p| p.index == index).map_or(0, |p| p.live_mhz)
}

fn curve_point(b: &mut NvidiaBackend) -> std::result::Result<String, String> {
    let before = b.read_vf_curve(GPU).map_err(|e| e.message)?;
    let point = *before.iter().find(|p| p.voltage_mv >= CURVE_POINT_MV).ok_or("no such point")?;
    let target = point.live_mhz - CURVE_STEP_MHZ;
    let targets: Vec<VfCurveSample> = before
        .iter()
        .map(|p| VfCurveSample { live_mhz: if p.index == point.index { target } else { p.live_mhz }, ..*p })
        .collect();
    let wrote = b.set_vf_curve_targets(GPU, &targets).map_err(|e| e.message);
    let after = b.read_vf_curve(GPU).map_err(|e| e.message)?;
    let cleared = b.set_voltage_curve_offset(GPU, 0, 0).map_err(|e| format!("could not be cleared: {}", e.message));
    let last = b.read_vf_curve(GPU).map_err(|e| e.message)?;
    wrote?;
    cleared?;
    let (was, now, end) = (point.live_mhz, live(&after, point.index), live(&last, point.index));
    if (now - target).abs() > 15 {
        return Err(format!("asked for {target} MHz at {} mV, read {now}", point.voltage_mv));
    }
    // The clocks a curve reads move a step with temperature, so the end is compared with the stock column.
    if (end - was).abs() > 15 {
        return Err(format!("{was} -> {now} MHz, but it went back to {end}"));
    }
    Ok(format!("{} mV: {was} -> {now} -> {end} MHz", point.voltage_mv))
}

fn voltage_cap(b: &mut NvidiaBackend) -> std::result::Result<String, String> {
    b.set_voltage_lock(GPU, VOLTAGE_CAP_MV).map_err(|e| e.message)?;
    let (held, how) = (b.read_voltage_lock_mv(GPU), b.voltage_lock_mechanism());
    b.set_voltage_lock(GPU, 0).map_err(|e| format!("could not be released: {}", e.message))?;
    let end = b.read_voltage_lock_mv(GPU);
    if (held - VOLTAGE_CAP_MV).abs() > 10 || end != 0 {
        return Err(format!("asked for {VOLTAGE_CAP_MV} mV, read {held}, released to {end}"));
    }
    Ok(format!("none -> {held} mV ({how}) -> none"))
}

fn clock_range(b: &mut NvidiaBackend) -> std::result::Result<String, String> {
    let floor = b.capabilities(GPU).map_err(|e| e.message)?.clock_lock_min_mhz;
    b.set_clock_range(GPU, floor, 1500).map_err(|e| e.message)?;
    sleep(Duration::from_millis(600));
    let clock = b.read_telemetry(GPU).map_err(|e| e.message)?.core_clock_mhz;
    b.set_clock_range(GPU, 0, 0).map_err(|e| format!("could not be released: {}", e.message))?;
    if clock > 1515.0 { Err(format!("the core ran at {clock:.0} MHz")) } else { Ok(format!("held to {clock:.0} MHz")) }
}

fn memory_lock(b: &mut NvidiaBackend) -> std::result::Result<String, String> {
    let clocks = b.capabilities(GPU).map_err(|e| e.message)?.memory_lock_clocks_mhz;
    // A middle one: the lowest can be too slow for a large display, the highest is the full clock.
    let target = clocks.get(1).or(clocks.first()).copied().ok_or("this card lists no memory clocks")?;
    b.set_memory_lock(GPU, target, target).map_err(|e| e.message)?;
    sleep(Duration::from_millis(1500));
    let clock = b.read_telemetry(GPU).map_err(|e| e.message)?.memory_clock_mhz;
    b.set_memory_lock(GPU, 0, 0).map_err(|e| format!("could not be released: {}", e.message))?;
    if (clock - f64::from(target)).abs() > 20.0 {
        return Err(format!("asked for {target} MHz, it ran at {clock:.0}"));
    }
    Ok(format!("{clock:.0} MHz -> released"))
}

fn fans(b: &mut NvidiaBackend) -> std::result::Result<String, String> {
    b.set_fan_speed(GPU, -1, FAN_PERCENT).map_err(|e| e.message)?;
    sleep(Duration::from_secs(5));
    let t = b.read_telemetry(GPU).map_err(|e| e.message);
    let manual = state(b).map(|s| s.fan_manual);
    b.set_fan_auto(GPU).map_err(|e| format!("could not go back to automatic: {}", e.message))?;
    let t = t?;
    if !manual? || state(b)?.fan_manual {
        return Err("the mode did not read back".into());
    }
    if t.fan_rpms.iter().any(|&r| r < 300.0) {
        return Err(format!("{:?} % at {:?} rpm", t.fan_percents, t.fan_rpms));
    }
    Ok(format!("{:?} % at {:?} rpm -> automatic", t.fan_percents, t.fan_rpms))
}

fn main() -> ExitCode {
    let mut b = NvidiaBackend::new();
    if let Err(e) = b.initialize() {
        eprintln!("{}", e.message);
        return ExitCode::FAILURE;
    }
    println!("{} (driver {})", b.devices()[GPU].name, b.devices()[GPU].driver_version);
    // Reads the stock rails before anything moves them.
    if let Err(e) = b.capabilities(GPU) {
        eprintln!("{}", e.message);
        return ExitCode::FAILURE;
    }
    let mut report = Report { failed: 0 };
    let t = b.read_telemetry(GPU).unwrap_or_default();
    println!(
        "hot spot {:.1} °C with the GPU at {:.0} °C and its memory at {:.0} °C",
        t.hot_spot_c, t.temperature_c, t.memory_temperature_c
    );
    for s in t.supplemental_sensors.iter().filter(|s| s.key.starts_with("nv:memchip")) {
        println!("  {}: {} °C", s.name, s.value);
    }
    let start = match state(&mut b) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };
    if !std::env::args().any(|a| a == "--write") {
        println!("Read-only. With --write, each of these is moved a step, read back and put back:");
        for s in &SCALARS {
            println!("  {}: {} -> {}", s.name, (s.get)(&start), (s.get)(&start) + s.step);
        }
        return ExitCode::SUCCESS;
    }

    for s in &SCALARS {
        let r = scalar(&mut b, s);
        report.say(s.name, r);
    }
    let r = curve_point(&mut b);
    report.say("V/F curve point", r);
    let r = voltage_cap(&mut b);
    report.say("Voltage cap", r);
    let r = clock_range(&mut b);
    report.say("Clock range to 1500 MHz", r);
    let r = memory_lock(&mut b);
    report.say("Memory clock lock", r);
    let r = fans(&mut b);
    report.say("Fans", r);
    let r = b.reset_to_defaults(GPU).map(|()| "accepted".to_string()).map_err(|e| e.message);
    report.say("Reset", r);

    let end = state(&mut b);
    // An automatic fan is wherever it is; the mode is what has to match.
    let same = |s: &GpuTuningState| GpuTuningState { fan_percent: 0, ..s.clone() };
    let r = match end {
        Ok(end) if same(&end) == same(&start) => Ok("as it was at the start".to_string()),
        Ok(end) => Err(format!("\n  start {start:?}\n  end   {end:?}")),
        Err(e) => Err(e),
    };
    report.say("Tuning state", r);
    if report.failed == 0 { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}
