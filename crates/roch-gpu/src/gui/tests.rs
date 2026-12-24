//! View-model tests: the checks of `tests/GpuTuner.App.Tests/Program.cs`, plus the actions the
//! WPF suite only exercised by hand (apply, slots, levers, reset, startup). Everything runs on the
//! simulated GPU with a throwaway profile folder and a fake logon task.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use roch_core::mock::MockBackend;
use roch_core::services::{AppSettings, ProfileStore, TuningService};
use roch_core::{FanCurve, FanMode, FanPoint, GpuCapabilities, Result, TuningProfile, VoltageControlStyle, XocLever};

use super::shared::{Shared, StartupTasks};
use super::view_model::{Field, MainViewModel};

/// A logon task that lives in memory.
#[derive(Default)]
struct FakeStartup {
    registered: AtomicBool,
    name: Mutex<Option<String>>,
}

impl StartupTasks for FakeStartup {
    fn exists(&self) -> bool {
        self.registered.load(Ordering::SeqCst)
    }
    fn register(&self, _exe: &str, profile: &str) -> Result<()> {
        self.registered.store(true, Ordering::SeqCst);
        *self.name.lock().unwrap() = Some(profile.to_string());
        Ok(())
    }
    fn unregister(&self) -> Result<()> {
        self.registered.store(false, Ordering::SeqCst);
        Ok(())
    }
}

/// A unique temporary folder, removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        static N: AtomicUsize = AtomicUsize::new(0);
        let p = std::env::temp_dir().join(format!(
            "RochGpuGuiTests-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::SeqCst)
        ));
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct Fixture {
    _dir: TempDir,
    shared: Shared,
    startup: Arc<FakeStartup>,
}

fn fixture() -> Fixture {
    let dir = TempDir::new();
    let store = Arc::new(ProfileStore::new(Some(dir.0.clone())).unwrap());
    let service = Arc::new(TuningService::new(Box::new(MockBackend::new())));
    service.initialize(0).unwrap();
    let startup = Arc::new(FakeStartup::default());
    let shared = Shared::new(service, store, AppSettings::default(), startup.clone());
    let recovery = shared.open_recovery().unwrap();
    shared.set_recovery(Some(recovery));
    Fixture { _dir: dir, shared, startup }
}

fn multi_fixture() -> Fixture {
    let dir = TempDir::new();
    let store = Arc::new(ProfileStore::new(Some(dir.0.clone())).unwrap());
    let service = Arc::new(TuningService::new(Box::new(MockBackend::with_second_gpu())));
    service.initialize(0).unwrap();
    let startup = Arc::new(FakeStartup::default());
    let shared = Shared::new(service, store, AppSettings::default(), startup.clone());
    let recovery = shared.open_recovery().unwrap();
    shared.set_recovery(Some(recovery));
    Fixture { _dir: dir, shared, startup }
}

fn twin_fixture(boards: [&str; 2]) -> Fixture {
    let dir = TempDir::new();
    let store = Arc::new(ProfileStore::new(Some(dir.0.clone())).unwrap());
    let service = Arc::new(TuningService::new(Box::new(MockBackend::with_twin_gpus(boards))));
    service.initialize(0).unwrap();
    let startup = Arc::new(FakeStartup::default());
    let shared = Shared::new(service, store, AppSettings::default(), startup.clone());
    let recovery = shared.open_recovery().unwrap();
    shared.set_recovery(Some(recovery));
    Fixture { _dir: dir, shared, startup }
}

#[test]
fn two_cards_of_one_model_are_told_apart_by_maker_then_bus() {
    // Different makers: the maker is enough.
    let f = twin_fixture(["MSI", "ASUSTeK Computer"]);
    let mut model = vm(&f);
    assert_eq!(model.device_model_name(), "Simulated RTX 4070 SUPER (12GB)");
    assert_eq!(model.device_board_line(), "Board: MSI");
    assert_eq!(model.device_display_name(), "Simulated RTX 4070 SUPER (12GB) · MSI");
    assert_eq!(model.gpu_choice_label(1), "2  ·  Simulated RTX 4070 SUPER  ·  ASUSTeK Computer  (PCI bus 2, slot 0)");
    model.switch_gpu(1).unwrap();
    assert_eq!(model.device_display_name(), "Simulated RTX 4070 SUPER (12GB) · ASUSTeK Computer");
    assert_eq!(model.device_board_line(), "Board: ASUSTeK Computer");

    // The same maker twice: the bus says which.
    let f = twin_fixture(["MSI", "MSI"]);
    assert_eq!(vm(&f).device_display_name(), "Simulated RTX 4070 SUPER (12GB) · MSI · bus 1");
    assert_eq!(vm(&f).device_board_line(), "Board: MSI · bus 1");

    // No maker known: the bus alone.
    let f = twin_fixture(["", ""]);
    assert_eq!(vm(&f).device_display_name(), "Simulated RTX 4070 SUPER (12GB) · bus 1");
    assert_eq!(vm(&f).device_board_line(), "PCIe address: bus 1");

    // Different models keep their plain names.
    assert_eq!(vm(&multi_fixture()).device_display_name(), "Simulated RTX 4070 SUPER (12GB)");
}

fn vm(f: &Fixture) -> MainViewModel {
    MainViewModel::new(f.shared.clone())
}

#[test]
fn switching_gpu_rebuilds_the_editor_and_persists_the_choice() {
    let f = multi_fixture();
    let mut vm = vm(&f);
    assert_eq!(vm.gpu_count(), 2);
    assert_eq!(vm.gpu_index(), 0);
    assert!(vm.gpu_choice_label(1).contains("Simulated RTX 4070 SUPER (2)"), "{}", vm.gpu_choice_label(1));
    let second = f.shared.service.devices()[1].name.clone();

    // A fixed fan duty stays on the old card through the switch: only exit hands it back.
    f.shared.service.set_fans(FanMode::Fixed, 70, &[], &FanCurve::default(), None);
    let fans = |gpu| f.shared.service.with_backend(|b| b.read_tuning_state(gpu)).unwrap();
    assert!(fans(0).fan_manual);

    vm.switch_gpu(1).unwrap();
    assert_eq!(vm.gpu_index(), 1);
    assert_eq!(vm.device.name, second);
    assert_eq!(f.shared.service.gpu_index(), 1);
    assert_eq!(f.shared.settings().gpu_index, 1, "choice is persisted");
    assert!(fans(0).fan_manual && fans(0).fan_percent == 70, "old card keeps its fan duty");
    assert!(!fans(1).fan_manual, "new card's fans untouched");
    assert!(!vm.is_fixed_fan(), "the editor shows the new card's fans");
    assert!(f.shared.service.drives_other_fans(), "closing would hand the old card's fans back");

    // An index the backend did not report leaves the editor on the current card.
    assert!(vm.switch_gpu(9).is_err());
    assert_eq!(vm.gpu_index(), 1);
    assert_eq!(vm.device.name, second);

    vm.switch_gpu(0).unwrap();
    assert_eq!(vm.gpu_index(), 0);
    assert_eq!(f.shared.settings().gpu_index, 0);
    assert!(vm.is_fixed_fan() && vm.get(Field::FixedFan) == 70, "back on the first card, its fixed duty shows");

    f.shared.service.release_fan_control();
    assert!(!fans(0).fan_manual, "exit hands the fans back");
}

/// The curve window's flatten writes the voltage cap straight to the card, so the main window
/// shows it without calling it an unapplied change; an edit made there before still counts.
#[test]
fn a_value_another_window_wrote_is_not_unapplied() {
    let f = fixture();
    let mut vm = vm(&f);
    assert!(!vm.pending_changes());
    vm.sync_from_card(Field::TargetVoltage, 900);
    assert_eq!(vm.get(Field::TargetVoltage), 900);
    assert!(!vm.pending_changes(), "a flatten already on the card is not unapplied");

    vm.set(Field::PowerLimit, 90);
    vm.sync_from_card(Field::TargetVoltage, 950);
    assert!(vm.pending_changes(), "the power edit is still unapplied");
}

#[test]
fn a_fan_curve_survives_switching_gpu_and_shows_again_on_return() {
    let f = multi_fixture();
    let mut vm = vm(&f);
    let curve = FanCurve::with_points(vec![FanPoint::new(0.0, 64.0), FanPoint::new(120.0, 64.0)]);
    f.shared.service.set_fans(FanMode::Curve, 40, &[], &curve, None);

    vm.switch_gpu(1).unwrap();
    assert!(!vm.is_curve_fan(), "the second card has no curve");
    vm.switch_gpu(0).unwrap();
    assert!(vm.is_curve_fan(), "the first card's curve shows again");
    assert_eq!(vm.editor_curve().points.len(), 2);
}

#[test]
fn theme_preference_round_trips() {
    let dir = TempDir::new();
    let store = ProfileStore::new(Some(dir.0.clone())).unwrap();
    assert!(!store.load_settings().dark_mode, "fresh settings open in light mode");
    store.save_settings(&AppSettings { dark_mode: true, ..Default::default() }).unwrap();
    assert!(store.load_settings().dark_mode, "saved dark preference survives loading");
    store.save_settings(&AppSettings { dark_mode: false, ..Default::default() }).unwrap();
    assert!(!store.load_settings().dark_mode, "saved light preference survives loading");
}

#[test]
fn fan_window_writes_stay_in_sync_with_the_editor() {
    let f = fixture();
    let mut vm = vm(&f);
    let svc = f.shared.service.clone();
    // Start with a different old value, exactly as when the fan window owns its own slider.
    vm.set(Field::FixedFan, 35);
    let errors = svc.set_fans(FanMode::Fixed, 65, &[], &FanCurve::default(), None);
    assert!(errors.is_empty(), "fan-only apply succeeds: {errors:?}");
    vm.sync_fans_from_service(FanMode::Fixed, 65, &[]);
    assert_eq!(vm.get(Field::FixedFan), 65, "linked fan speed synchronized");

    vm.set(Field::PowerLimit, 95);
    let next = vm.build_profile_from_editor("Power change");
    assert!(
        next.fan_mode == FanMode::Fixed && next.fixed_fan_percent == 65 && next.fixed_fan_percents.is_empty(),
        "power profile retains selected fixed fan speed"
    );
    assert!(svc.apply(&next).is_empty(), "main apply succeeds");
    let actual = svc.with_backend(|b| b.read_tuning_state(0)).unwrap();
    assert!(
        actual.power_limit_percent == 95 && actual.fan_manual && actual.fan_percent == 65,
        "power changes while fan stays fixed"
    );

    let mut separate = vec![60, 75];
    vm.sync_fans_from_service(FanMode::Fixed, 60, &separate);
    separate[0] = 10;
    let next = vm.build_profile_from_editor("Separate fans");
    assert!(
        next.fixed_fan_percent == 60 && next.fixed_fan_percents == vec![60, 75],
        "individual fan settings are copied"
    );
    vm.sync_fans_from_service(FanMode::Fixed, 70, &[]);
    let next = vm.build_profile_from_editor("Relink fans");
    assert!(
        next.fixed_fan_percent == 70 && next.fixed_fan_percents.is_empty(),
        "relinked speed replaces old individual settings"
    );
    vm.sync_fans_from_service(FanMode::Auto, 70, &[]);
    assert_eq!(vm.build_profile_from_editor("Auto").fan_mode, FanMode::Auto, "automatic mode still synchronizes");
}

fn intel_caps(base: &GpuCapabilities) -> GpuCapabilities {
    GpuCapabilities {
        voltage_style: VoltageControlStyle::Percent,
        core_offset_step_mhz: 1,
        core_offset_min_mhz: -300,
        memory_clock_is_absolute: true,
        memory_clock_unit: "Mbps".into(),
        memory_offset_min_mhz: 19000,
        memory_offset_max_mhz: 22000,
        temp_limit_min_c: 60,
        temp_limit_max_c: 100,
        power_limit_max_percent: 120,
        ..base.clone()
    }
}

#[test]
fn intel_steps_ranges_and_clock_window() {
    let f = fixture();
    let mut vm = vm(&f);
    // Intel capabilities without touching a physical GPU.
    vm.caps = intel_caps(&vm.caps);
    vm.load_into_editor(&TuningProfile {
        core_offset_mhz: 91,
        memory_offset_mhz: 19001,
        voltage_boost_percent: 41,
        power_limit_percent: 101,
        temp_limit_c: 99,
        ..Default::default()
    });
    assert_eq!(
        [Field::CoreOffset, Field::MemoryOffset, Field::VoltageBoost, Field::PowerLimit, Field::TempLimit]
            .map(|x| vm.get(x)),
        [91, 19001, 41, 101, 99],
        "loading Intel settings preserves off-grid values"
    );
    vm.set(Field::CoreOffset, 90);
    vm.set(Field::MemoryOffset, 19000);
    vm.set(Field::VoltageBoost, 40);
    vm.set(Field::PowerLimit, 100);
    vm.set(Field::TempLimit, 90);
    for key in ["core", "mem", "voltboost", "power", "temp"] {
        vm.nudge_spec(&format!("{key}:1"));
    }
    assert_eq!(vm.get(Field::CoreOffset), 105, "Intel core step is 15 MHz");
    assert_eq!(vm.get(Field::MemoryOffset), 19100, "Intel memory step is 100 Mbps");
    assert_eq!(vm.memory_label(), "Memory Speed");
    assert_eq!(vm.field_unit(Field::MemoryOffset), "Mbps", "Mbps is drawn next to the value");
    assert_eq!(vm.get(Field::VoltageBoost), 45, "Intel voltage step is 5 percent");
    assert_eq!(vm.get(Field::PowerLimit), 105, "Intel power step is 5 percent");
    assert_eq!(vm.get(Field::TempLimit), 95, "Intel temperature step is 5 percent");

    vm.set(Field::MemoryOffset, 22099);
    vm.set(Field::CoreOffset, -999);
    vm.set(Field::PowerLimit, 999);
    vm.set(Field::TempLimit, 999);
    assert_eq!(
        [Field::MemoryOffset, Field::CoreOffset, Field::PowerLimit, Field::TempLimit].map(|x| vm.get(x)),
        [22000, -300, 120, 100],
        "Intel edits stay inside driver ranges"
    );

    vm.set_intel_clock_range_enabled(true);
    let (lo, hi) = (vm.caps.clock_lock_min_mhz, vm.caps.clock_lock_max_mhz);
    vm.set(Field::ClockLockMin, lo);
    vm.set(Field::ClockLockMax, hi);
    let next = vm.build_profile_from_editor("Intel range");
    assert!(
        next.clock_lock_min_mhz > 0 && next.clock_lock_max_mhz > 0 && next.xoc_armed.has(XocLever::CLOCK_RANGE),
        "Intel full hardware range is explicit, not factory reset"
    );
    vm.set_intel_clock_range_enabled(false);
    let next = vm.build_profile_from_editor("Factory range");
    assert!(
        next.clock_lock_min_mhz == 0 && next.clock_lock_max_mhz == 0 && !next.xoc_armed.has(XocLever::CLOCK_RANGE),
        "Intel disabled range requests factory defaults"
    );
    vm.load_into_editor(&TuningProfile {
        xoc_armed: XocLever::CLOCK_RANGE,
        clock_lock_min_mhz: 500,
        clock_lock_max_mhz: 2300,
        ..Default::default()
    });
    assert!(
        vm.intel_clock_range_enabled()
            && vm.build_profile_from_editor("Restored range").clock_lock_min_mhz == 500
            && vm.get(Field::ClockLockMax) == 2300,
        "Intel clock-range profile round trip"
    );
}

#[test]
fn nvidia_values_snap_to_the_driver_grid_and_clamp() {
    let f = fixture();
    let mut vm = vm(&f);
    vm.commit_input(Field::CoreOffset, "+97");
    assert_eq!(vm.get(Field::CoreOffset), 90, "core snaps to 15 MHz");
    assert_eq!(vm.input_text(Field::CoreOffset), "+90");
    vm.commit_input(Field::MemoryOffset, " 1012 MHz");
    assert_eq!(vm.get(Field::MemoryOffset), 1000, "memory offset snaps to 25 MHz");
    vm.commit_input(Field::CoreOffset, "garbage");
    assert_eq!(vm.get(Field::CoreOffset), 90, "garbage leaves the value alone");
    vm.commit_input(Field::PowerLimit, "9999");
    assert_eq!(vm.get(Field::PowerLimit), vm.caps.power_limit_max_percent, "typed values clamp");
    assert_eq!(
        vm.input_text(Field::PowerLimit),
        vm.caps.power_limit_max_percent.to_string(),
        "absolute boxes unsigned"
    );
    vm.nudge(Field::CoreOffset, -1);
    assert_eq!(vm.get(Field::CoreOffset), 75);
    vm.nudge_spec("mem:-1");
    assert_eq!(vm.get(Field::MemoryOffset), 975);
    vm.set(Field::FixedFan, 63);
    assert_eq!(vm.get(Field::FixedFan), 65, "fan duty snaps to 5%");
    assert!(vm.pending_changes(), "edits mark the editor dirty");
}

#[test]
fn rdna3_absolute_core_and_voltage_load_at_stock() {
    let f = fixture();
    let mut vm = vm(&f);
    vm.caps = GpuCapabilities {
        voltage_style: VoltageControlStyle::Offset,
        core_offset_min_mhz: 500,
        core_offset_max_mhz: 5000,
        core_clock_is_absolute: true,
        core_clock_default_mhz: 2835,
        can_set_core_min_clock: true,
        core_min_clock_min_mhz: 500,
        core_min_clock_max_mhz: 5000,
        core_min_clock_default_mhz: 500,
        voltage_offset_min_mv: 700,
        voltage_offset_max_mv: 1100,
        voltage_offset_is_absolute: true,
        voltage_offset_default_mv: 1100,
        ..vm.caps.clone()
    };
    // What the Reset button loads: the card's own limits, not 500 MHz and 700 mV.
    vm.load_into_editor(&TuningProfile::stock(&vm.caps, None));
    assert_eq!((vm.get(Field::CoreOffset), vm.get(Field::VoltageOffset)), (2835, 1100));
    assert_eq!((vm.core_label(), vm.voltage_label()), ("Max Core Clock", "Max Voltage (mV)"));
    assert_eq!(
        (vm.input_text(Field::CoreOffset), vm.input_text(Field::VoltageOffset)),
        ("2835".to_string(), "1100".to_string()),
        "absolute limits are unsigned"
    );
    assert_eq!(vm.core_range_text(), "500 … 5000 MHz (stock 2835)");
    vm.nudge(Field::CoreOffset, 1);
    assert_eq!(vm.get(Field::CoreOffset), 2840, "off-grid stock is kept; a step is 5 MHz");

    // The minimum clock sits beside it, read from the driver like the maximum.
    assert!(vm.has_core_min_clock());
    assert_eq!(vm.get(Field::CoreMinClock), 500, "stock minimum");
    vm.nudge_spec("coremin:1");
    assert_eq!(vm.input_text(Field::CoreMinClock), "505");
    assert_eq!(vm.field_unit(Field::CoreMinClock), "MHz");
    assert_eq!(vm.build_profile_from_editor("x").core_min_clock_mhz, 505, "saved with the profile");
}

#[test]
fn fan_window_apply_clears_only_fan_edits() {
    let f = fixture();
    let mut vm = vm(&f);
    assert!(!vm.pending_changes());
    vm.set_fan_mode_index(FanMode::Fixed.as_number());
    vm.set(Field::FixedFan, 70);
    vm.mark_curve_dirty();
    assert!(vm.pending_changes(), "fan edits show as unapplied");
    vm.sync_fans_from_service(FanMode::Fixed, 70, &[]);
    assert!(!vm.pending_changes(), "the fan window's Apply wrote them");

    vm.set(Field::CoreOffset, 60);
    vm.set(Field::FixedFan, 40);
    vm.sync_fans_from_service(FanMode::Fixed, 40, &[]);
    assert!(vm.pending_changes(), "a core edit still waits for the main Apply");
}

#[test]
fn apply_runs_as_a_job_and_reports() {
    let f = fixture();
    let mut vm = vm(&f);
    assert_eq!(vm.applied_summary(), "Nothing applied this session (driver state shown)");
    vm.set(Field::CoreOffset, 150);
    vm.apply();
    assert!(vm.busy(), "an apply is queued, not run on the UI thread");
    vm.run_jobs_inline();
    assert!(!vm.busy());
    assert!(!vm.status_is_error, "{}", vm.status);
    assert!(vm.status.starts_with("Applied at "), "{}", vm.status);
    assert!(!vm.pending_changes());
    assert!(vm.applied_summary().starts_with("On GPU: "), "{}", vm.applied_summary());
    assert!(vm.applied_summary().contains("core +150"), "{}", vm.applied_summary());
    assert_eq!(f.shared.service.read_tuning_state().unwrap().core_offset_mhz, 150);
    // "Session" is never written, so it must not become the remembered profile.
    assert!(f.shared.settings().last_profile_by_gpu.is_empty());
}

#[test]
fn slots_save_load_and_clear() {
    let f = fixture();
    let mut vm = vm(&f);
    vm.on_slot_clicked(2);
    assert!(vm.status_is_error && vm.status.starts_with("Slot 2 is empty"), "{}", vm.status);

    vm.set(Field::CoreOffset, 60);
    vm.set_fan_mode_index(FanMode::Fixed.as_number());
    vm.set_fixed_fan_settings(65, &[]);
    vm.set_save_armed(true);
    assert_eq!(vm.status, "Pick a slot (1-5) to store the current settings");
    vm.on_slot_clicked(2);
    assert!(!vm.save_armed());
    assert_eq!(vm.status, "Saved current settings to slot 2");
    let slot = vm.slots()[1].clone();
    assert!(slot.occupied && slot.is_active);
    assert!(slot.summary.contains("core +60 MHz"), "{}", slot.summary);
    assert!(slot.summary.contains("fan 65%"), "{}", slot.summary);
    assert_eq!(vm.selected_profile(), Some("Slot 2"));

    vm.set(Field::CoreOffset, 0);
    vm.set_fan_mode_index(FanMode::Auto.as_number());
    vm.on_slot_clicked(2);
    assert_eq!(vm.get(Field::CoreOffset), 60, "clicking a slot loads it");
    vm.run_jobs_inline();
    let state = f.shared.service.read_tuning_state().unwrap();
    assert!(state.fan_manual);
    assert_eq!(state.fan_percent, 65);
    assert!(vm.status.starts_with("Slot 2 applied at "), "{}", vm.status);
    assert_eq!(f.shared.settings().last_profile_by_gpu.get(&vm.device.name).map(String::as_str), Some("Slot 2"));

    // A new view model lights up the slot applied last.
    let again = MainViewModel::new(f.shared.clone());
    assert!(again.slots()[1].is_active);

    vm.clear_slot(2);
    assert_eq!(vm.status, "Slot 2 cleared");
    assert!(!vm.slots()[1].occupied && !vm.slots()[1].is_active);
}

#[test]
fn saving_profile_captures_unapplied_fan_and_overclock_edits() {
    let f = fixture();
    let mut draft = vm(&f);
    draft.set(Field::CoreOffset, 120);
    draft.set(Field::MemoryOffset, 400);
    draft.set(Field::PowerLimit, 95);
    draft.set_zero_rpm(false);
    draft.set_fan_mode_index(FanMode::Curve.as_number());
    draft.set_fixed_fan_settings(65, &[65, 70, 80]);
    let mut curve = FanCurve::with_points(vec![FanPoint::new(35.0, 30.0), FanPoint::new(80.0, 85.0)]);
    curve.hysteresis_c = 4.0;
    curve.minimum_step_percent = 3.0;
    *draft.editor_curve_mut() = curve.clone_config();
    draft.mark_curve_dirty();

    draft.set_save_armed(true);
    draft.on_slot_clicked(4);
    assert!(!draft.busy(), "saving does not apply hardware settings");
    assert_eq!(f.shared.service.read_tuning_state().unwrap().core_offset_mhz, 0);

    let mut reopened = vm(&f);
    reopened.set_selected_profile(Some("Slot 4".into()));
    reopened.load_selected_profile();
    let restored = reopened.build_profile_from_editor("Slot 4");
    assert_eq!((restored.core_offset_mhz, restored.memory_offset_mhz, restored.power_limit_percent), (120, 400, 95));
    assert_eq!(restored.fan_mode, FanMode::Curve);
    assert_eq!(restored.fixed_fan_percent, 65);
    assert_eq!(restored.fixed_fan_percents, [65, 70, 80]);
    assert_eq!(restored.fan_curve, curve);
    assert!(!restored.zero_rpm);
}

#[test]
fn xoc_levers_arm_and_disarm_one_at_a_time() {
    let f = fixture();
    let mut vm = vm(&f);
    assert_eq!(vm.xoc_status_text(), "Nothing armed - the card is running the driver's own values.");
    vm.toggle_lever(XocLever::NVVDD);
    vm.run_jobs_inline();
    assert!(vm.is_armed(XocLever::NVVDD), "{}", vm.status);
    assert_eq!(vm.status, "NVVDD range armed");
    assert_eq!(vm.xoc_status_text(), "Live on the card: NVVDD.");
    vm.toggle_lever(XocLever::NVVDD);
    vm.run_jobs_inline();
    assert!(!vm.is_armed(XocLever::NVVDD));
    assert_eq!(vm.status, "NVVDD range disarmed");
    assert_eq!(vm.get(Field::VoltageRailFloor), vm.caps.voltage_rail_stock_floor_mv);
}

#[test]
fn the_applied_summary_does_not_call_a_raised_rail_stock() {
    let f = fixture();
    let mut vm = vm(&f);
    vm.apply();
    vm.run_jobs_inline();
    assert!(vm.applied_summary().contains("voltage stock ·"), "{}", vm.applied_summary());
    let raised = vm.stock_nvvdd_max_mv() + 25;
    vm.set(Field::VoltageRailMax, raised);
    vm.toggle_lever(XocLever::NVVDD);
    vm.run_jobs_inline();
    let summary = vm.applied_summary().to_string();
    assert!(!summary.contains("stock") && summary.contains("NVVDD"), "{summary}");
    assert!(summary.contains(&format!("{raised} mV")), "{summary}");
    vm.toggle_lever(XocLever::NVVDD);
    vm.run_jobs_inline();
    assert!(vm.applied_summary().contains("voltage stock ·"), "{}", vm.applied_summary());
}

#[test]
fn reset_loads_stock_and_disarms() {
    let f = fixture();
    let mut vm = vm(&f);
    vm.set(Field::CoreOffset, 150);
    vm.apply();
    vm.toggle_lever(XocLever::MSVDD);
    vm.run_jobs_inline();
    let confirmed = f.shared.recovery().as_ref().unwrap().last_confirmed();
    assert_eq!(confirmed.map(|p| p.core_offset_mhz), Some(150), "the apply was a confirmed trial");
    vm.reset();
    vm.run_jobs_inline();
    assert_eq!(vm.status, "Reset to driver defaults");
    assert_eq!(vm.get(Field::CoreOffset), 0);
    assert!(vm.xoc_armed().is_empty());
    assert!(!vm.pending_changes());
    // A trial that fails from here rolls back to stock, where the card is, not to +150 MHz.
    assert!(f.shared.recovery().as_ref().unwrap().last_confirmed().is_none());
}

/// A job that panics reports an error instead of leaving the window busy for good.
#[test]
fn a_panicking_job_does_not_leave_the_window_busy() {
    let f = fixture();
    let mut vm = vm(&f);
    vm.queue_custom("Applying fans…", |_| panic!("simulated driver fault"));
    vm.run_jobs_inline();
    assert!(!vm.busy());
    assert!(vm.status_is_error, "{}", vm.status);
    assert!(vm.status.contains("Applying fans stopped on an internal error (simulated driver fault)"), "{}", vm.status);
}

#[test]
fn startup_task_registers_a_confirmed_snapshot() {
    let f = fixture();
    let mut vm = vm(&f);
    assert!(!vm.apply_on_startup(), "the registered task is the truth");
    vm.set_apply_on_startup(true);
    vm.run_jobs_inline();
    assert!(vm.status_is_error && vm.status == "Pick a startup profile first", "{}", vm.status);
    assert!(!vm.apply_on_startup(), "the tick settles on what is registered");

    vm.set_save_armed(true);
    vm.on_slot_clicked(1);
    vm.set_startup_profile(Some("Slot 1".into()));
    vm.set_apply_on_startup(true);
    vm.run_jobs_inline();
    assert_eq!(vm.status, "Startup task registered for 'Slot 1'");
    assert!(vm.apply_on_startup() && f.startup.exists());
    assert_eq!(f.startup.name.lock().unwrap().as_deref(), Some("Slot 1"));
    assert!(f.shared.recovery().as_ref().unwrap().startup_profile("Slot 1").is_some());
    assert!(f.shared.settings().apply_on_startup);

    // Saving over the startup slot says the logon copy did not change.
    vm.on_slot_clicked(1);
    vm.run_jobs_inline();
    vm.set_save_armed(true);
    vm.on_slot_clicked(1);
    assert!(vm.status.ends_with("toggle Startup off/on to update it"), "{}", vm.status);

    vm.set_apply_on_startup(false);
    vm.run_jobs_inline();
    assert_eq!(vm.status, "Startup task removed");
    assert!(!f.startup.exists());
}

#[test]
fn trial_without_a_journal_applies_nothing() {
    let f = fixture();
    f.shared.set_recovery(None);
    let errors = f.shared.trial_profile(&TuningProfile::default());
    assert_eq!(errors, vec!["Profile recovery is unavailable; no settings applied.".to_string()]);
}

#[test]
fn identity_lines_and_limiter_text() {
    let f = fixture();
    let mut vm = vm(&f);
    assert!(vm.driver_line().starts_with("Driver: "));
    assert!(vm.bios_line().starts_with("vBIOS: "));
    assert!(vm.device_display_name().ends_with("GB)"), "{}", vm.device_display_name());
    assert_eq!(vm.limit_reason_text(), "Limiter — open Telemetry to sample");
    assert!(!vm.limit_is_active());
    let t = roch_core::GpuTelemetry { limit_reason: "Power".into(), ..Default::default() };
    vm.set_telemetry(Some(t));
    assert_eq!(vm.limit_reason_text(), "Limited by power");
    assert!(vm.limit_is_active());
    vm.set_telemetry(None);
    assert!(!vm.limit_is_active());
}

#[test]
fn windows_can_queue_their_own_driver_jobs() {
    let f = fixture();
    let mut vm = vm(&f);
    vm.queue_custom("Setting fans…", |sh| {
        let errors = sh.service.set_fans(FanMode::Fixed, 55, &[], &FanCurve::default(), None);
        Box::new(move |vm: &mut MainViewModel| {
            assert!(errors.is_empty(), "{errors:?}");
            vm.sync_fans_from_service(FanMode::Fixed, 55, &[]);
        })
    });
    assert_eq!(vm.busy_label(), Some("Setting fans…"));
    vm.run_jobs_inline();
    assert!(!vm.busy());
    assert!(vm.is_fixed_fan() && vm.get(Field::FixedFan) == 55);
}

// ------------------------------------------------------------------ software temperature limit

/// The fixture on an RTX 50-style simulated card: no hardware temperature limit.
fn rtx50_fixture() -> Fixture {
    let dir = TempDir::new();
    let store = Arc::new(ProfileStore::new(Some(dir.0.clone())).unwrap());
    let service = Arc::new(TuningService::new(Box::new(MockBackend::without_hardware_temp_limit())));
    service.initialize(0).unwrap();
    let startup = Arc::new(FakeStartup::default());
    let shared = Shared::new(service, store, AppSettings::default(), startup.clone());
    let recovery = shared.open_recovery().unwrap();
    shared.set_recovery(Some(recovery));
    Fixture { _dir: dir, shared, startup }
}

/// A hot reading for the controller, with the clock the card is running.
fn hot(f: &Fixture) {
    let t = roch_core::GpuTelemetry { temperature_c: 88.0, core_clock_mhz: 2610.0, ..Default::default() };
    f.shared.service.step_soft_thermal(&t);
}

#[test]
fn soft_temp_row_replaces_a_missing_hardware_limit() {
    let f = fixture();
    let vm1 = vm(&f);
    assert!(vm1.has_temp_limit() && !vm1.has_soft_temp_limit(), "a card with its own limit keeps it");
    assert_eq!(vm1.build_profile_from_editor("x").soft_thermal_limit_c, 0);

    let f = rtx50_fixture();
    let vm = vm(&f);
    assert!(!vm.has_temp_limit() && vm.has_soft_temp_limit());
    assert_eq!(vm.soft_temp_label(), "Temperature Limit");
    let tip = vm.range_text(Field::SoftTempLimit);
    assert!(tip.starts_with("50 … 105 °C. The default is 88 °C"), "{tip}");
    for words in ["only while Roch GPU is running", "from the tray", "core clock is capped", "slowdown"] {
        assert!(tip.contains(words), "tooltip says {words:?}: {tip}");
    }
    // Nothing applied yet: the card's own limit, the default/off point.
    assert_eq!(vm.input_text(Field::SoftTempLimit), "88");
    assert_eq!(vm.slider_range(Field::SoftTempLimit), (50, 105));
    assert_eq!(vm.step(Field::SoftTempLimit), 1);
    assert_eq!(vm.build_profile_from_editor("x").soft_thermal_limit_c, 0);
}

#[test]
fn soft_temp_default_follows_each_cards_own_limit() {
    let f = rtx50_fixture();
    let mut vm = vm(&f);
    for card in [85, 88, 89, 93, 100, 105] {
        vm.caps.soft_thermal_card_limit_c = card;
        vm.load_into_editor(&TuningProfile::default());
        assert_eq!(vm.input_text(Field::SoftTempLimit), card.to_string(), "default on a {card} °C card");
        assert_eq!(vm.soft_temp_off_c(), card);
        assert_eq!(
            vm.build_profile_from_editor("x").soft_thermal_limit_c,
            0,
            "the displayed default is stored as off on a {card} °C card"
        );
    }
}

#[test]
fn soft_temp_value_box_and_nudges() {
    let f = rtx50_fixture();
    let mut vm = vm(&f);
    let typed = |vm: &mut MainViewModel, text: &str| {
        vm.commit_input(Field::SoftTempLimit, text);
        (vm.input_text(Field::SoftTempLimit), vm.build_profile_from_editor("x").soft_thermal_limit_c)
    };
    assert_eq!(typed(&mut vm, "83"), ("83".into(), 83));
    assert!(vm.pending_changes());
    assert_eq!(typed(&mut vm, "0"), ("88".into(), 0), "0 is off, the card's own limit");
    assert_eq!(typed(&mut vm, "75"), ("75".into(), 75));
    assert_eq!(typed(&mut vm, "off"), ("88".into(), 0));
    assert_eq!(typed(&mut vm, "70"), ("70".into(), 70));
    assert_eq!(typed(&mut vm, "card"), ("88".into(), 0));
    assert_eq!(typed(&mut vm, "30"), ("50".into(), 50), "below the window is its bottom");
    assert_eq!(typed(&mut vm, "99"), ("99".into(), 99), "above the card's limit, below the 105 °C top");
    assert_eq!(typed(&mut vm, "abc"), ("99".into(), 99), "garbage leaves it alone");
    assert_eq!(typed(&mut vm, "87"), ("87".into(), 87), "one below the card's limit is enforced");
    vm.nudge(Field::SoftTempLimit, 1);
    assert_eq!(vm.input_text(Field::SoftTempLimit), "88", "one step up from 87 is the card's own limit");
    assert_eq!(vm.build_profile_from_editor("x").soft_thermal_limit_c, 0);
    vm.nudge(Field::SoftTempLimit, 1);
    assert_eq!(vm.input_text(Field::SoftTempLimit), "89", "the window keeps going to 105");
    vm.nudge(Field::SoftTempLimit, 1);
    assert_eq!(vm.input_text(Field::SoftTempLimit), "90");
    vm.nudge(Field::SoftTempLimit, -1);
    assert_eq!(vm.input_text(Field::SoftTempLimit), "89");
    vm.nudge_spec("softtemp:-1");
    assert_eq!(vm.get(Field::SoftTempLimit), 88);
    assert_eq!(vm.build_profile_from_editor("x").soft_thermal_limit_c, 0);
    vm.set(Field::SoftTempLimit, 105);
    assert_eq!(vm.build_profile_from_editor("x").soft_thermal_limit_c, 105, "105 is kept");
    vm.nudge(Field::SoftTempLimit, 1);
    assert_eq!(vm.input_text(Field::SoftTempLimit), "105", "105 °C is the top");
}

#[test]
fn percent_and_mhz_units_sit_beside_the_value() {
    let f = fixture();
    let vm = vm(&f);
    // MHz, % and °C leave the labels and are drawn next to the number.
    assert_eq!(vm.core_label(), "Core Offset");
    assert_eq!(vm.memory_label(), "Memory Clock Offset");
    assert_eq!(vm.power_label(), "Power Limit");
    assert_eq!(vm.temp_label(), "Temperature Limit");
    assert_eq!(vm.voltage_boost_label(), "Voltage Boost");
    for f in [
        Field::CoreOffset,
        Field::XbarOffset,
        Field::SysOffset,
        Field::VideoOffset,
        Field::MemoryOffset,
        Field::ClockLockMin,
        Field::ClockLockMax,
    ] {
        assert_eq!(vm.field_unit(f), "MHz", "{f:?}");
    }
    for f in [Field::PowerLimit, Field::VoltageBoost] {
        assert_eq!(vm.field_unit(f), "%", "{f:?}");
    }
    assert_eq!(vm.field_unit(Field::TempLimit), "°C");
    assert_eq!(vm.field_unit(Field::SoftTempLimit), "°C");
    // Units still shown in their labels.
    assert_eq!(vm.field_unit(Field::VoltageOffset), "");
}

#[test]
fn soft_temp_applies_shows_live_state_and_saves_in_slots() {
    let f = rtx50_fixture();
    let mut vm = vm(&f);
    vm.commit_input(Field::SoftTempLimit, "70");
    vm.apply();
    vm.run_jobs_inline();
    assert!(!vm.status_is_error, "{}", vm.status);
    let s = f.shared.service.soft_thermal_status();
    assert!(s.enabled && s.limit_c == 70 && !s.active, "{s:?}");
    assert!(vm.applied_summary().contains("temp 70°C (software)"), "{}", vm.applied_summary());
    assert_eq!(vm.limit_reason_text(), "Limiter — open Telemetry to sample");

    // The card passes the limit: the limiter line says what is holding it, even with no sample.
    hot(&f);
    let s = f.shared.service.soft_thermal_status();
    assert!(s.active, "{s:?}");
    assert_eq!(vm.limit_reason_text(), format!("Thermal limit active: capped at {} MHz", s.ceiling_mhz));
    assert!(vm.limit_is_active());

    // Saved in a slot like everything else, and loaded back from it.
    vm.set_save_armed(true);
    vm.on_slot_clicked(1);
    let saved = f.shared.store.load("Slot 1").unwrap().unwrap();
    assert_eq!(saved.soft_thermal_limit_c, 70);
    assert!(vm.slots()[0].summary.contains("soft temp 70 °C"), "{}", vm.slots()[0].summary);

    // Reset turns it off, hands the clock back and shows the card's own limit.
    vm.reset();
    vm.run_jobs_inline();
    assert_eq!(vm.input_text(Field::SoftTempLimit), "88");
    assert!(!f.shared.service.soft_thermal_status().enabled);
    assert_eq!(f.shared.service.read_tuning_state().unwrap().locked_clock_max_mhz, 0);
    assert!(!vm.limit_is_active());

    vm.on_slot_clicked(1);
    assert_eq!(vm.input_text(Field::SoftTempLimit), "70");
    vm.run_jobs_inline();
    assert!(f.shared.service.soft_thermal_status().enabled);

    // A new window (the app restarted from the tray, say) seeds the row from what is running.
    let again = MainViewModel::new(f.shared.clone());
    assert_eq!(again.input_text(Field::SoftTempLimit), "70");
}

#[test]
fn soft_temp_and_an_armed_clock_range_agree() {
    let f = rtx50_fixture();
    let mut vm = vm(&f);
    vm.set(Field::ClockLockMin, 1500);
    vm.set(Field::ClockLockMax, 2700);
    vm.commit_input(Field::SoftTempLimit, "70");
    vm.set_lever(XocLever::CLOCK_RANGE, true);
    vm.run_jobs_inline();
    assert!(vm.is_armed(XocLever::CLOCK_RANGE), "{}", vm.status);
    vm.apply();
    vm.run_jobs_inline();
    assert_eq!(vm.soft_thermal_clock_range_note(), None, "nothing to say while the clock is free");
    hot(&f);
    let note = vm.soft_thermal_clock_range_note().expect("a note while holding");
    assert!(note.starts_with("The software temperature limit (70 °C) is holding the clock at or below "), "{note}");
    // The sliders keep the user's range; the card has the capped one inside it.
    assert_eq!((vm.get(Field::ClockLockMin), vm.get(Field::ClockLockMax)), (1500, 2700));
    let live = f.shared.service.read_tuning_state().unwrap();
    assert_eq!(live.locked_clock_min_mhz, 1500);
    assert!(live.locked_clock_max_mhz < 2700, "{live:?}");
    assert_eq!(vm.xoc_status_text(), "Live on the card: core clock range.");
    // Exit: the user's own range comes back.
    f.shared.service.release_soft_thermal_limit();
    let live = f.shared.service.read_tuning_state().unwrap();
    assert_eq!((live.locked_clock_min_mhz, live.locked_clock_max_mhz), (1500, 2700));
}

#[test]
fn memory_clock_range_steps_through_the_cards_clocks() {
    let f = fixture();
    let mut vm = vm(&f);
    vm.commit_input(Field::MemoryLockMin, "405");
    assert_eq!(vm.get(Field::MemoryLockMin), 810, "never the clock that caps the core");
    vm.nudge(Field::MemoryLockMin, 1);
    assert_eq!(vm.get(Field::MemoryLockMin), 7001);
    vm.nudge(Field::MemoryLockMin, -1);
    vm.nudge(Field::MemoryLockMin, -1);
    assert_eq!(vm.get(Field::MemoryLockMin), 810, "stops at the lowest");
}

#[test]
fn memory_clock_range_is_written_and_full_means_unpinned() {
    let f = fixture();
    let mut vm = vm(&f);
    assert!(vm.memory_lock_is_off(), "the full window to start");
    vm.set_lever(XocLever::MEMORY_CLOCK, true);
    vm.run_jobs_inline();
    let mock = |f: &Fixture| f.shared.service.with_backend(|b| b.as_mock().unwrap().memory_lock);
    assert_eq!(mock(&f), (0, 0), "Enable on the full window pins nothing");

    vm.commit_input(Field::MemoryLockMin, "6000");
    assert_eq!(vm.get(Field::MemoryLockMin), 7001, "snapped to a listed clock");
    vm.apply();
    vm.run_jobs_inline();
    assert_eq!(mock(&f), (7001, 14001), "{}", vm.status);

    // Both ends at one figure lock it there, as mining tools do.
    vm.commit_input(Field::MemoryLockMax, "810");
    vm.commit_input(Field::MemoryLockMin, "810");
    vm.apply();
    vm.run_jobs_inline();
    assert_eq!(mock(&f), (810, 810), "{}", vm.status);
}

// ------------------------------------------------------------------ profile round trip

/// Every slider moved off its default, every XOC lever armed, saved to a slot, reset, then
/// loaded back by clicking the slot: what reaches the card is what was saved.
#[test]
fn a_slot_applies_every_setting_it_saved() {
    for (label, f) in [("rtx40", fixture()), ("rtx50", rtx50_fixture())] {
        let mut vm = vm(&f);
        for lever in [
            XocLever::NVVDD,
            XocLever::MSVDD,
            XocLever::NVVDD_OCP,
            XocLever::MSVDD_OCP,
            XocLever::CLOCK_RANGE,
            XocLever::MEMORY_CLOCK,
        ] {
            vm.set_lever(lever, true);
            vm.run_jobs_inline();
        }
        // A value inside each range but away from both ends and the default.
        for field in Field::ALL {
            let (lo, hi) = vm.bounds(field);
            if hi <= lo {
                continue;
            }
            let pick = if field == Field::ClockLockMin || field == Field::MemoryLockMin {
                lo + (hi - lo) / 4
            } else {
                lo + (hi - lo) * 3 / 4
            };
            vm.set(field, pick);
        }
        vm.set(Field::PowerLimit, vm.bounds(Field::PowerLimit).1);
        vm.set(Field::SoftTempLimit, 80);
        vm.set(Field::TempLimit, vm.bounds(Field::TempLimit).1);
        vm.set_save_armed(true);
        vm.on_slot_clicked(3);
        let saved = f.shared.store.load("Slot 3").unwrap().unwrap();

        vm.reset();
        vm.run_jobs_inline();
        let mut fresh = MainViewModel::new(f.shared.clone());
        fresh.on_slot_clicked(3);
        fresh.run_jobs_inline();
        assert!(!fresh.status_is_error, "{label}: {}", fresh.status);
        let applied = f.shared.service.applied_profile().expect("applied");
        let mut want = saved.clone();
        want.name = applied.name.clone();
        want.modified_utc = applied.modified_utc;
        let (a, w) = (format!("{applied:#?}"), format!("{want:#?}"));
        let diff: Vec<String> = a
            .lines()
            .zip(w.lines())
            .filter(|(x, y)| x != y)
            .map(|(x, y)| format!("applied {} | saved {}", x.trim(), y.trim()))
            .collect();
        assert!(diff.is_empty(), "{label}: slot 3 did not apply as saved:\n{}", diff.join("\n"));
        let st = f.shared.service.read_tuning_state().unwrap();
        assert_eq!(st.power_limit_percent, saved.power_limit_percent, "{label}: power on the card");
    }
}

/// The card does not store the software temperature limit, so a relaunch shows the last slot's
/// value rather than falling back to the card's own 88 °C.
#[test]
fn soft_temp_survives_a_relaunch() {
    for (want, enforced) in [(105, false), (80, true)] {
        let f = rtx50_fixture();
        let mut vm = vm(&f);
        vm.set(Field::SoftTempLimit, want);
        vm.set_save_armed(true);
        vm.on_slot_clicked(1);
        vm.on_slot_clicked(1);
        vm.run_jobs_inline();
        assert_eq!(vm.get(Field::SoftTempLimit), want, "after applying the slot");

        // A new run of the app: a fresh service that has applied nothing yet.
        let service = Arc::new(TuningService::new(Box::new(MockBackend::without_hardware_temp_limit())));
        service.initialize(0).unwrap();
        let shared = Shared::new(service, f.shared.store.clone(), f.shared.settings().clone(), f.startup.clone());
        let relaunched = MainViewModel::new(shared);
        assert_eq!(relaunched.get(Field::SoftTempLimit), want, "after a relaunch");
        assert_eq!(relaunched.pending_changes(), enforced, "{want} °C needs an Apply to run: {}", relaunched.status);
    }
}

/// A lever an earlier run left on the card shows as armed after a relaunch, and Disable releases
/// it — including one the card cannot report back (the memory clock lock).
#[test]
fn levers_left_on_the_card_survive_a_relaunch() {
    let f = fixture();
    let mut vm = vm(&f);
    let lo = vm.caps.memory_lock_min_mhz;
    vm.set(Field::MemoryLockMin, lo);
    vm.set(Field::MemoryLockMax, lo);
    vm.set_lever(XocLever::MEMORY_CLOCK, true);
    vm.run_jobs_inline();
    assert!(vm.is_armed(XocLever::MEMORY_CLOCK), "{}", vm.status);

    // A new run: the lock is still in the driver, and nothing in the new process knows it.
    let mut mock = MockBackend::new();
    mock.memory_lock = (lo, lo);
    let service = Arc::new(TuningService::new(Box::new(mock)));
    service.initialize(0).unwrap();
    let shared = Shared::new(service.clone(), f.shared.store.clone(), f.shared.settings().clone(), f.startup.clone());
    let mut again = MainViewModel::new(shared.clone());
    assert!(again.is_armed(XocLever::MEMORY_CLOCK), "shown as live after a relaunch: {}", again.xoc_status_text());
    assert_eq!((again.get(Field::MemoryLockMin), again.get(Field::MemoryLockMax)), (lo, lo));
    assert!(service.armed_on_card().has(XocLever::MEMORY_CLOCK));
    assert!(!again.pending_changes(), "nothing to apply: it is what the card holds");

    again.set_lever(XocLever::MEMORY_CLOCK, false);
    again.run_jobs_inline();
    let lock = service.with_backend(|b| b.as_mock().unwrap().memory_lock);
    assert_eq!(lock, (0, 0), "Disable released a lock an earlier run set");
    assert!(shared.settings().levers_on_card_by_gpu.is_empty(), "and the record went with it");

    // Reset clears the record too.
    again.set_lever(XocLever::MEMORY_CLOCK, true);
    again.run_jobs_inline();
    assert!(!shared.settings().levers_on_card_by_gpu.is_empty());
    again.reset();
    again.run_jobs_inline();
    assert!(shared.settings().levers_on_card_by_gpu.is_empty(), "Reset leaves nothing on the card");
}

/// Disable shows the driver's own values; Enable straight after puts back the ones the lever had,
/// rather than arming the full range (which pinned nothing while the window said "Live").
#[test]
fn enable_after_disable_restores_the_lever_values() {
    let f = fixture();
    let mut vm = vm(&f);
    let lo = vm.caps.memory_lock_min_mhz;
    vm.set(Field::MemoryLockMin, lo);
    vm.set(Field::MemoryLockMax, lo);
    vm.set_lever(XocLever::MEMORY_CLOCK, true);
    vm.run_jobs_inline();
    let lock = || f.shared.service.with_backend(|b| b.as_mock().unwrap().memory_lock);
    assert_eq!(lock(), (lo, lo));

    vm.set_lever(XocLever::MEMORY_CLOCK, false);
    vm.run_jobs_inline();
    assert_eq!(lock(), (0, 0));
    assert!(vm.memory_lock_is_off(), "disarmed, the window shows the driver's full range");

    vm.set_lever(XocLever::MEMORY_CLOCK, true);
    vm.run_jobs_inline();
    assert_eq!(lock(), (lo, lo), "Enable puts the lock back");
    assert_eq!((vm.get(Field::MemoryLockMin), vm.get(Field::MemoryLockMax)), (lo, lo));
    assert_eq!(vm.xoc_status_text(), "Live on the card: memory clock.");

    // A profile loaded in between wins over the remembered values.
    vm.set_lever(XocLever::MEMORY_CLOCK, false);
    vm.run_jobs_inline();
    vm.load_into_editor(&TuningProfile::stock(&vm.caps, None));
    vm.set_lever(XocLever::MEMORY_CLOCK, true);
    vm.run_jobs_inline();
    assert!(vm.memory_lock_is_off(), "the profile's full range, not the old lock");
    assert!(vm.xoc_status_text().contains("memory clock (full range, nothing pinned)"), "{}", vm.xoc_status_text());
}

/// The OCP levers are named in the XOC status, and live once written.
#[test]
fn ocp_levers_show_as_live() {
    let f = fixture();
    let mut vm = vm(&f);
    let below = vm.bounds(Field::NvvddOcpAmps).0;
    vm.set(Field::NvvddOcpAmps, below);
    vm.set_lever(XocLever::NVVDD_OCP, true);
    vm.run_jobs_inline();
    assert_eq!(vm.xoc_status_text(), "Live on the card: NVVDD OCP.");
    assert_eq!(f.shared.service.read_tuning_state().unwrap().nvvdd_ocp_milliamps, below * 1000, "the value landed");
}

/// The record keeps what was written: an armed range moved on screen but not sent is not live, and
/// switching to another card carries none of this one's levers to it.
#[test]
fn the_record_holds_what_was_written_not_what_is_on_screen() {
    let f = multi_fixture();
    let mut vm = vm(&f);
    let lo = vm.caps.memory_lock_min_mhz;
    vm.set(Field::MemoryLockMin, lo);
    vm.set(Field::MemoryLockMax, lo);
    vm.set_lever(XocLever::MEMORY_CLOCK, true);
    vm.run_jobs_inline();
    let next = *vm.caps.memory_lock_clocks_mhz.get(1).expect("a second lockable clock");
    vm.set(Field::MemoryLockMax, next);
    vm.set_lever(XocLever::NVVDD_OCP, true);
    vm.run_jobs_inline();
    let name = vm.device.name.clone();
    let rec = f.shared.settings().levers_on_card_by_gpu.get(&name).cloned().expect("recorded");
    assert_eq!((rec.memory_clock_lock_min_mhz, rec.memory_clock_lock_max_mhz), (lo, lo), "the unsent edit is not live");
    assert!(rec.levers().has(XocLever::NVVDD_OCP) && rec.levers().has(XocLever::MEMORY_CLOCK));

    vm.switch_gpu(1).unwrap();
    assert!(f.shared.service.armed_on_card().is_empty(), "the other card starts with nothing on it");
    assert_eq!(vm.xoc_status_text(), "Nothing armed - the card is running the driver's own values.");
    let other = vm.device.name.clone();
    assert_ne!(other, name);
    assert!(!f.shared.settings().levers_on_card_by_gpu.contains_key(&other), "nothing recorded for it");
    assert!(f.shared.settings().levers_on_card_by_gpu.contains_key(&name), "the first card's record is kept");
}

/// A launch recovers only the card the window opens on, so a trial interrupted on another card is
/// recovered when that card is picked, rather than left pending with every apply refused.
#[test]
fn switching_to_a_card_recovers_its_interrupted_trial() {
    let f = multi_fixture();
    let svc = f.shared.service.clone();
    svc.select_gpu(1).unwrap();
    let mut journal = f.shared.open_recovery().unwrap();
    journal.begin(&TuningProfile { core_offset_mhz: 90, ..Default::default() }).unwrap();
    assert!(journal.has_pending());
    drop(journal);
    svc.select_gpu(0).unwrap();

    let mut model = vm(&f);
    model.switch_gpu(1).unwrap();
    assert_eq!(model.status, "Recovered an interrupted profile trial on this GPU.");
    assert!(f.shared.recovery().as_ref().is_some_and(|r| !r.has_pending()));
    assert_eq!(svc.read_tuning_state().unwrap().core_offset_mhz, 0, "rolled back to stock");
}

/// A Reset that landed is reported as one even when the journal cannot record it: the journal's
/// error is logged, and the editor still goes back to stock.
#[test]
fn a_reset_that_landed_is_not_reported_failed_over_the_journal() {
    let f = fixture();
    let mut vm = vm(&f);
    vm.set(Field::CoreOffset, 150);
    vm.apply();
    vm.run_jobs_inline();
    // The journal can no longer be replaced: a folder stands where its file was.
    let path = f.shared.recovery().as_ref().unwrap().path().to_path_buf();
    std::fs::remove_file(&path).unwrap();
    std::fs::create_dir(&path).unwrap();
    vm.reset();
    vm.run_jobs_inline();
    assert_eq!(vm.status, "Reset to driver defaults");
    assert!(!vm.status_is_error);
    assert_eq!(vm.get(Field::CoreOffset), 0);
    let log = std::fs::read_to_string(f.shared.log_path()).unwrap_or_default();
    assert!(log.contains("Reset: the recovery journal could not record it"), "{log}");
    let _ = std::fs::remove_dir(&path);
}

#[test]
fn disarming_lever_does_not_mark_editor_dirty() {
    let f = fixture();
    let mut vm = vm(&f);
    let lo = vm.caps.memory_lock_min_mhz;
    vm.set(Field::MemoryLockMin, lo);
    vm.set(Field::MemoryLockMax, lo);
    vm.apply();
    vm.run_jobs_inline();
    vm.set_lever(XocLever::MEMORY_CLOCK, true);
    vm.run_jobs_inline();
    assert!(!vm.pending_changes());
    vm.set_lever(XocLever::MEMORY_CLOCK, false);
    vm.run_jobs_inline();
    assert!(!vm.pending_changes(), "Disable already wrote to the card and must not leave changes pending");
}

#[test]
fn clearing_active_startup_slot_queues_one_unregister_and_does_not_error() {
    let f = fixture();
    let mut vm = vm(&f);
    vm.set_save_armed(true);
    vm.on_slot_clicked(1);
    vm.set_startup_profile(Some("Slot 1".into()));
    vm.set_apply_on_startup(true);
    vm.run_jobs_inline();
    assert!(vm.apply_on_startup() && f.startup.exists());

    vm.clear_slot(1);
    vm.run_jobs_inline();
    assert!(!vm.apply_on_startup() && !f.startup.exists());
    assert!(!vm.status_is_error, "{}", vm.status);
    assert_eq!(vm.startup_profile(), None);
}

#[test]
fn rtx50_slot_summary_omits_zero_hardware_temp_limit() {
    let f = rtx50_fixture();
    let mut vm = vm(&f);
    vm.commit_input(Field::SoftTempLimit, "75");
    vm.set_save_armed(true);
    vm.on_slot_clicked(1);
    let summary = &vm.slots()[0].summary;
    assert!(summary.contains("soft temp 75 °C"), "{summary}");
    assert!(!summary.contains("temp 0"), "must not display a bogus 0 °C hardware temp limit: {summary}");
}

/// Two cards of one model keep their own last profile, and a Reset forgets it: the lit slot is the one
/// the card is running. By name alone the second card lit up with what only the first was given.
#[test]
fn twins_remember_their_own_profile_and_a_reset_forgets_it() {
    let f = twin_fixture(["MSI", "MSI"]);
    let lit = |vm: &MainViewModel| vm.slots().iter().find(|s| s.is_active).map(|s| s.number);
    let mut vm = vm(&f);
    vm.set(Field::CoreOffset, 60);
    vm.set_save_armed(true);
    vm.on_slot_clicked(2);
    vm.on_slot_clicked(2);
    vm.run_jobs_inline();
    assert_eq!(lit(&vm), Some(2));

    vm.switch_gpu(1).unwrap();
    assert_eq!(lit(&vm), None, "nothing was applied to the second card");
    vm.switch_gpu(0).unwrap();
    assert_eq!(lit(&vm), Some(2), "the first card's is still known");

    vm.reset();
    vm.run_jobs_inline();
    assert_eq!((lit(&vm), vm.selected_profile()), (None, None));
    assert!(vm.slots()[1].occupied, "the profile itself stays");
    assert_eq!(lit(&MainViewModel::new(f.shared.clone())), None, "nor does the next launch light it");

    // An entry both cards shared, written before they were told apart, still counts until one is applied.
    let name = vm.device.name.clone();
    f.shared.settings().last_profile_by_gpu.insert(name.clone(), "Slot 2".into());
    let mut vm = MainViewModel::new(f.shared.clone());
    assert_eq!(lit(&vm), Some(2));
    vm.on_slot_clicked(2);
    vm.run_jobs_inline();
    assert!(!f.shared.settings().last_profile_by_gpu.contains_key(&name));
    vm.switch_gpu(1).unwrap();
    assert_eq!(lit(&vm), None);
}

#[test]
fn a_pci_address_names_its_bus_as_it_is_written() {
    let bus = |bus_id: &str, pci_bus| {
        super::view_model::short_bus(&roch_core::GpuDevice { bus_id: bus_id.into(), pci_bus, ..Default::default() })
    };
    assert_eq!(bus("0000:19:00.0", Some(0x19)).as_deref(), Some("bus 19"));
    assert_eq!(bus("PCI bus 25, slot 0", Some(25)).as_deref(), Some("bus 25"));
    assert_eq!(bus("somewhere", None).as_deref(), Some("somewhere"));
}
