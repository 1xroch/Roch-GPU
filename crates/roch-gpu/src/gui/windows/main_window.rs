//! The main window (C# `MainWindow.xaml`): a custom 30 px title strip, the GPU header, the window
//! buttons, the tuning sliders, the profile bar, Apply/Reset and the footer. It draws into the
//! root viewport and reports what the user asked for as [`MainAction`]s, which the app carries out
//! (opening windows, the tray, the theme), while edits go straight to the view model.

use eframe::egui::{
    self, Align, Align2, Color32, Layout, Rect, RichText, Sense, Stroke, StrokeKind, TextureHandle, Ui, UiBuilder,
    pos2, vec2,
};

use crate::gui::theme::{self, BODY, pal};
use crate::gui::view_model::{FOOTER_LINKS, Field, MainViewModel, title_text};
use crate::gui::widgets::{self, ButtonKind};

/// Fixed window width (WPF `Width="660"`) and the floor of the content-sized height.
pub const WIDTH: f32 = 660.0;
pub const MIN_HEIGHT: f32 = 640.0;
pub fn width() -> f32 {
    WIDTH * theme::text_factor()
}
const TITLE_H: f32 = 30.0;
/// The value box and the unit column beside it, so `%` and `MHz` sit next to the number.
const VALUE_BOX_W: f32 = 60.0;
const UNIT_COL_W: f32 = 32.0;
const VALUE_COL_W: f32 = VALUE_BOX_W + 5.0 + UNIT_COL_W;

/// What the main window asks the app to do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MainAction {
    OpenCurve,
    OpenXoc,
    OpenFan,
    ToggleMonitor,
    ToggleInfo,
    OpenLog,
    OpenSettings,
    Minimize,
    Close,
    OpenUrl(&'static str),
    /// Pick another card of the same backend (the header's GPU menu).
    SelectGpu(usize),
    /// Right-click on an occupied slot: confirm, then clear.
    ConfirmClearSlot(i32),
}

/// Draw the whole window; returns the height the content needs (for SizeToContent).
pub fn show(ui: &mut Ui, vm: &mut MainViewModel, icon: Option<&TextureHandle>, actions: &mut Vec<MainAction>) -> f32 {
    let p = pal(ui.ctx());
    let full = ui.max_rect();
    ui.painter().rect_filled(full, 0.0, p.bg);

    // Title strip.
    let title_rect = Rect::from_min_size(full.min, vec2(full.width(), TITLE_H));
    title_bar(ui, title_rect, icon, actions);

    // DockPanel Margin="8".
    let body = Rect::from_min_max(
        pos2(full.left() + 8.0, title_rect.bottom() + 8.0),
        pos2(full.right() - 8.0, full.bottom() - 8.0),
    );
    let mut child = ui.new_child(UiBuilder::new().max_rect(body).layout(Layout::top_down(Align::Min)));
    child.spacing_mut().item_spacing = vec2(0.0, 0.0);
    let prefs = crate::gui::preferences::current(ui.ctx());
    let natural = egui::ScrollArea::both()
        .auto_shrink([false, false])
        .show(&mut child, |child| {
            child.set_min_width(width() - 16.0);
            let top = child.cursor().top();
            header(child, vm, &prefs, actions);
            for panel in &prefs.panels {
                if !panel.visible {
                    continue;
                }
                match panel.key.as_str() {
                    "tuning" => sliders(child, vm, &prefs, actions),
                    "profiles" => profile_bar(child, vm, actions),
                    _ => {}
                }
            }
            let controls_bottom = child.cursor().top();

            // The elastic gap: the Apply panel and the footer sit at the bottom of a window that is at
            // least MIN_HEIGHT tall, as in the WPF grid's star row.
            // They are measured before they are drawn. What the measure was out by last time (a font whose
            // rows round up at this scale) counts too, or the content is that much taller than the window.
            let footer_layout = measure_bottom(child, vm, &prefs);
            let measured = footer_layout.total_h;
            let error_id = egui::Id::unique("roch_gpu_bottom_measure_error");
            let error: f32 = child.data(|d| d.get_temp(error_id)).unwrap_or(0.0);
            let natural = (controls_bottom - top) + measured + error;
            let available = full.height() - TITLE_H - 16.0;
            if available > natural {
                child.add_space(available - natural);
            }
            let bottom_top = child.cursor().top();
            apply_panel(child, vm);
            footer(child, vm, &prefs, footer_layout, actions);
            let drawn = child.cursor().top() - bottom_top;
            if (drawn - measured - error).abs() > 0.1 {
                child.data_mut(|d| d.insert_temp(error_id, drawn - measured));
                child.ctx().request_repaint();
            }
            (controls_bottom - top) + drawn
        })
        .inner;
    TITLE_H + 16.0 + natural
}

fn title_bar(ui: &mut Ui, rect: Rect, icon: Option<&TextureHandle>, actions: &mut Vec<MainAction>) {
    let p = pal(ui.ctx());
    let drag = ui.interact(rect, ui.scope_id().with("title_drag"), Sense::click_and_drag());
    if drag.drag_started_by(egui::PointerButton::Primary) {
        ui.ctx().send_viewport_cmd(egui::ViewportCommand::StartDrag);
    }
    let mut x = rect.left() + 8.0;
    if let Some(tex) = icon {
        let r = Rect::from_center_size(pos2(x + 12.0, rect.center().y), vec2(24.0, 24.0));
        ui.painter().image(tex.id(), r, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
        x += 24.0;
    }
    ui.painter().text(pos2(x + 6.0, rect.center().y), Align2::LEFT_CENTER, title_text(), theme::bold(BODY), p.text);

    let mut buttons = ui.new_child(UiBuilder::new().max_rect(rect).layout(Layout::right_to_left(Align::Center)));
    buttons.spacing_mut().item_spacing.x = 0.0;
    if widgets::title_button(&mut buttons, "\u{00D7}", 44.0, true, 20.0).on_hover_text("Close").clicked() {
        actions.push(MainAction::Close);
    }
    if widgets::title_button(&mut buttons, "\u{2212}", 44.0, false, 18.0).on_hover_text("Minimise").clicked() {
        actions.push(MainAction::Minimize);
    }
    if widgets::title_gear_button(&mut buttons, 36.0).on_hover_text("Settings (Ctrl+,)").clicked() {
        actions.push(MainAction::OpenSettings);
    }
}

fn header(ui: &mut Ui, vm: &MainViewModel, prefs: &crate::gui::preferences::Prefs, actions: &mut Vec<MainAction>) {
    let p = pal(ui.ctx());
    // Panel Padding="6,0,6,7".
    egui::Frame::new().inner_margin(egui::Margin { left: 6, right: 6, top: 0, bottom: 7 }).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.spacing_mut().item_spacing.y = 1.0;
        ui.horizontal_top(|ui| {
            let right_w = (80.0 + 80.0 + 64.0) * theme::text_factor() + 3.0 * 6.0;
            ui.allocate_ui_with_layout(
                vec2(ui.available_width() - right_w - 8.0, 0.0),
                Layout::top_down(Align::Min),
                |ui| {
                    ui.spacing_mut().item_spacing.y = 1.0;
                    ui.add_space(2.0);
                    let name = RichText::new(vm.device_model_name()).font(theme::bold(BODY)).color(p.accent);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        // "GPU:" in the normal text colour, the card's name in the accent.
                        ui.label(RichText::new("GPU:").font(theme::bold(BODY)).color(p.text));
                        if vm.gpu_count() > 1 {
                            let current = vm.gpu_index();
                            let mut picked = None;
                            ui.add_enabled_ui(!vm.busy(), |ui| {
                                egui::ComboBox::from_id_salt("gpu_selector")
                                    .width(ui.available_width())
                                    .selected_text(name)
                                    .show_ui(ui, |ui| {
                                        for i in 0..vm.gpu_count() {
                                            if ui.selectable_label(i == current, vm.gpu_choice_label(i)).clicked() {
                                                picked = Some(i);
                                            }
                                        }
                                    })
                                    .response
                                    .on_hover_text("Choose the card Roch GPU tunes and monitors");
                            });
                            if let Some(i) = picked {
                                actions.push(MainAction::SelectGpu(i));
                            }
                        } else {
                            ui.add(egui::Label::new(name).wrap());
                        }
                    });
                    widgets::info_line(ui, &vm.device_board_line());
                    widgets::info_line(ui, &vm.driver_line());
                },
            );
            ui.with_layout(Layout::right_to_left(Align::Min), |ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                let b = |ui: &mut Ui, t: &str, w: f32| {
                    widgets::button(ui, t, ButtonKind::Header, vec2(w * theme::text_factor(), 24.0), true, false)
                };
                if b(ui, "Log", 64.0).clicked() {
                    actions.push(MainAction::OpenLog);
                }
                if b(ui, "Telemetry", 80.0).on_hover_text("Open the hardware monitor in its own window").clicked() {
                    actions.push(MainAction::ToggleMonitor);
                }
                if b(ui, "Info", 80.0).on_hover_text("Show or hide GPU and driver information").clicked() {
                    actions.push(MainAction::ToggleInfo);
                }
            });
        });
        if prefs.show_gpu_details {
            widgets::info_line(ui, &vm.bios_line());
            widgets::info_line(ui, &vm.pcie_bus_line());
            widgets::info_line(ui, &vm.resizable_bar_line());
            widgets::info_line(ui, &vm.memory_type_line());
        }
        ui.add_space(2.0);
        let color = if vm.limit_is_active() { p.warn } else { p.text };
        widgets::label(ui, vm.limit_reason_text(), color, false);
    });
}

/// One Afterburner-style row: label (180) | ◀ slider ▶ | value box (88 column).
fn slider_row(ui: &mut Ui, vm: &mut MainViewModel, label: &str, f: Field, enabled: bool, margin_y: f32) {
    slider_row_with_tip(ui, vm, label, f, enabled, margin_y, false);
}

/// [`slider_row`] with an optional tooltip on the label too (built lazily from `vm.range_text(f)`).
/// A label too wide for its column breaks before its parenthesis onto a second line.
fn slider_row_with_tip(
    ui: &mut Ui,
    vm: &mut MainViewModel,
    label: &str,
    f: Field,
    enabled: bool,
    margin_y: f32,
    tip_on_label: bool,
) {
    ui.add_space(margin_y);
    let w = ui.available_width();
    let tf = theme::text_factor();
    let row_h = theme::pitch(30.0);
    let p = pal(ui.ctx());
    let color = if enabled { p.text } else { p.muted };
    ui.allocate_ui_with_layout(vec2(w, row_h), Layout::left_to_right(Align::Center), |ui| {
        ui.spacing_mut().item_spacing.x = 0.0;
        let (r, resp) = ui.allocate_exact_size(vec2(180.0 * tf, row_h), Sense::hover());
        let font = theme::bold(BODY);
        let galley = ui.painter().layout_no_wrap(label.to_string(), font.clone(), color);
        if galley.size().x > r.width() - 4.0 {
            let wrapped = label.replacen(" (", "\n(", 1);
            ui.painter().text(r.left_center(), Align2::LEFT_CENTER, wrapped, font, color);
        } else {
            ui.painter().galley(pos2(r.left(), r.center().y - galley.size().y / 2.0), galley, color);
        }
        if tip_on_label {
            resp.on_hover_ui(|ui| {
                ui.label(vm.range_text(f));
            });
        }
        ui.add_space(8.0);
        let slider_w = w - (180.0 + VALUE_COL_W) * tf - 8.0 - 18.0;
        widgets::nudged_slider(ui, vm, f, slider_w, enabled, false);
        ui.add_space(18.0);
        ui.allocate_ui_with_layout(vec2(VALUE_COL_W * tf, row_h), Layout::left_to_right(Align::Center), |ui| {
            widgets::value_box(ui, vm, f, vec2(VALUE_BOX_W * tf, row_h), enabled).on_hover_ui(|ui| {
                ui.label(vm.range_text(f));
            });
            let unit = vm.field_unit(f);
            if !unit.is_empty() {
                ui.add_space(5.0);
                ui.allocate_ui_with_layout(vec2(UNIT_COL_W * tf, row_h), Layout::left_to_right(Align::Center), |ui| {
                    ui.label(RichText::new(unit).font(theme::regular(BODY)).color(color));
                });
            }
        });
    });
    ui.add_space(margin_y);
}

fn format_gpu_temp(t: Option<&roch_core::GpuTelemetry>) -> String {
    match t.map(|s| s.temperature_c).filter(|v| v.is_finite()) {
        Some(v) => format!("{} °C", roch_core::util::dotnet_custom(v, 0, 1)),
        None => "--".into(),
    }
}

fn format_gpu_power(t: Option<&roch_core::GpuTelemetry>) -> String {
    // Zero is a driver that does not report it, as in the voltage below: a card that is on draws something.
    match t.map(|s| s.power_watts).filter(|v| v.is_finite() && *v > 0.0) {
        Some(v) => format!("{v:.1} W"),
        None => "--".into(),
    }
}

fn format_gpu_voltage(t: Option<&roch_core::GpuTelemetry>) -> String {
    let mv = t.and_then(|s| {
        if s.voltage_mv.is_finite() && s.voltage_mv > 0.0 {
            Some(s.voltage_mv)
        } else if s.nvvdd_mv.is_finite() && s.nvvdd_mv > 0.0 {
            Some(s.nvvdd_mv)
        } else {
            None
        }
    });
    match mv {
        Some(v) => format!("{v:.0} mV"),
        None => "--".into(),
    }
}

fn gpu_telemetry_bar(ui: &mut Ui, vm: &MainViewModel, prefs: &crate::gui::preferences::Prefs) -> bool {
    let t = vm.telemetry();
    let mut items: Vec<(&'static str, String)> = Vec::with_capacity(3);
    if prefs.show_main_gpu_temp {
        items.push(("GPU Temp: ", format_gpu_temp(t)));
    }
    if prefs.show_main_gpu_power {
        items.push(("GPU Power: ", format_gpu_power(t)));
    }
    if prefs.show_main_gpu_voltage {
        items.push(("GPU Voltage: ", format_gpu_voltage(t)));
    }
    if items.is_empty() {
        return false;
    }

    let p = pal(ui.ctx());
    let width = ui.available_width();
    let height = theme::pitch(26.0);
    let (rect, _) = ui.allocate_exact_size(vec2(width, height), Sense::hover());
    let painter = ui.painter();
    painter.rect(rect, theme::radius(4), p.panel, Stroke::new(1.0, p.border), StrokeKind::Inside);

    let count = items.len();
    let font = theme::regular(BODY);
    for (i, (label, value)) in items.iter().enumerate() {
        let left = if i == 0 { 0.0 } else { (width * i as f32 / count as f32).floor() };
        let right = if i + 1 == count { width } else { (width * (i + 1) as f32 / count as f32).floor() };
        if i > 0 {
            painter.line_segment(
                [pos2(rect.left() + left, rect.top() + 4.0), pos2(rect.left() + left, rect.bottom() - 4.0)],
                Stroke::new(1.0, p.border),
            );
        }
        let mut job = egui::text::LayoutJob {
            wrap: egui::text::TextWrapping::truncate_at_width((right - left - 16.0).max(40.0)),
            ..Default::default()
        };
        job.append(label, 0.0, egui::text::TextFormat::simple(font.clone(), p.text));
        job.append(value, 0.0, egui::text::TextFormat::simple(font.clone(), p.accent));
        let galley = painter.layout_job(job);
        painter.galley(pos2(rect.left() + left + 8.0, rect.center().y - galley.size().y / 2.0), galley, p.text);
    }
    true
}

fn sliders(ui: &mut Ui, vm: &mut MainViewModel, prefs: &crate::gui::preferences::Prefs, actions: &mut Vec<MainAction>) {
    let busy = vm.busy();
    ui.add_space(4.0);
    egui::Frame::new().inner_margin(egui::Margin::same(10)).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.spacing_mut().item_spacing = vec2(0.0, 0.0);
        if gpu_telemetry_bar(ui, vm, prefs) {
            ui.add_space(6.0);
        }
        // The three hardware editors share one row; a missing one keeps its column.
        let col = (ui.available_width() - 12.0) / 3.0;
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            let size = vec2(col, 26.0);
            if vm.has_curve_editor() {
                if widgets::button(ui, "V/F Curve", ButtonKind::Normal, size, true, true)
                    .on_hover_text("Open the voltage/frequency curve (Afterburner Ctrl+F equivalent)")
                    .clicked()
                {
                    actions.push(MainAction::OpenCurve);
                }
            } else {
                ui.add_space(col);
            }
            if vm.has_xoc() {
                if widgets::button(ui, "XOC", ButtonKind::Normal, size, true, true)
                    .on_hover_text("XOC: rail ranges, OCP current limits, and the clock range")
                    .clicked()
                {
                    actions.push(MainAction::OpenXoc);
                }
            } else {
                ui.add_space(col);
            }
            if widgets::button(ui, "Fan", ButtonKind::Normal, size, vm.caps.can_set_fan_speed, true)
                .on_hover_text("Fan control: a duty per fan, or a curve")
                .clicked()
            {
                actions.push(MainAction::OpenFan);
            }
        });
        ui.add_space(7.0 + 8.0);
        widgets::layout_panel(ui, egui::Margin::symmetric(14, 10), |ui| {
            ui.spacing_mut().item_spacing = vec2(0.0, 0.0);
            if vm.has_voltage_boost() {
                let label = vm.voltage_boost_label();
                slider_row(ui, vm, label, Field::VoltageBoost, !busy, 12.0);
            }
            if vm.is_voltage_offset() {
                slider_row(ui, vm, vm.voltage_label(), Field::VoltageOffset, !busy, 12.0);
            }
            let can_core = vm.caps.can_set_core_offset && !busy;
            if vm.has_core_min_clock() {
                slider_row(ui, vm, "Min Core Clock", Field::CoreMinClock, can_core, 12.0);
            }
            slider_row(ui, vm, vm.core_label(), Field::CoreOffset, can_core, 12.0);
            if vm.has_xbar() {
                slider_row(ui, vm, "XBAR Clock Offset", Field::XbarOffset, !busy, 5.0);
            }
            if vm.has_sys() {
                slider_row(ui, vm, "SYS Clock Offset", Field::SysOffset, !busy, 5.0);
            }
            if vm.has_video() {
                slider_row(ui, vm, "Video Clock Offset", Field::VideoOffset, !busy, 5.0);
            }
            let can_mem = vm.caps.can_set_memory_offset && !busy;
            slider_row(ui, vm, vm.memory_label(), Field::MemoryOffset, can_mem, 12.0);
            if vm.has_intel_clock_range() {
                intel_clock_range(ui, vm, busy);
            }
            let can_power = vm.caps.can_set_power_limit && !busy;
            slider_row(ui, vm, vm.power_label(), Field::PowerLimit, can_power, 12.0);
            if vm.has_temp_limit() {
                let label = vm.temp_label();
                slider_row(ui, vm, &label, Field::TempLimit, !busy, 12.0);
            } else if vm.has_soft_temp_limit() {
                // Where the hardware limit would be, for a driver that has none (RTX 50).
                slider_row_with_tip(ui, vm, vm.soft_temp_label(), Field::SoftTempLimit, !busy, 12.0, true);
            }
            if vm.has_memory_timing() {
                memory_timing(ui, vm);
            }
        });
    });
}

fn intel_clock_range(ui: &mut Ui, vm: &mut MainViewModel, busy: bool) {
    ui.add_space(8.0);
    let mut on = vm.intel_clock_range_enabled();
    if widgets::checkbox(ui, &mut on, "Core Clock Range", !busy).changed() {
        vm.set_intel_clock_range_enabled(on);
    }
    ui.add_space(6.0);
    let enabled = vm.intel_clock_range_enabled() && !busy;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 8.0;
        ui.label("Minimum");
        widgets::value_box(ui, vm, Field::ClockLockMin, vec2(80.0, 22.0), enabled).on_hover_ui(|ui| {
            ui.label(vm.clock_lock_range_text());
        });
        ui.add_space(8.0);
        ui.label("Maximum");
        widgets::value_box(ui, vm, Field::ClockLockMax, vec2(80.0, 22.0), enabled).on_hover_ui(|ui| {
            ui.label(vm.clock_lock_range_text());
        });
        ui.add_space(5.0);
        let color = if enabled { pal(ui.ctx()).text } else { pal(ui.ctx()).muted };
        ui.label(RichText::new("MHz").font(theme::regular(BODY)).color(color));
    });
    ui.add_space(5.0);
    ui.add(egui::Label::new("Apply to set limits. Uncheck and Apply to restore driver defaults.").wrap());
    ui.add_space(8.0);
}

fn memory_timing(ui: &mut Ui, vm: &mut MainViewModel) {
    ui.add_space(14.0);
    ui.horizontal(|ui| {
        ui.label(RichText::new("Memory Timing").font(theme::bold(BODY)));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let mut idx = vm.memory_timing_index();
            let options = vm.memory_timing_options();
            let current = options.get(idx.max(0) as usize).map(String::as_str).unwrap_or("");
            egui::ComboBox::from_id_salt("memory_timing").width(230.0).selected_text(current).show_ui(ui, |ui| {
                for (i, o) in options.iter().enumerate() {
                    ui.selectable_value(&mut idx, i as i32, o);
                }
            });
            if idx != vm.memory_timing_index() {
                vm.set_memory_timing_index(idx);
            }
        })
        .response
        .on_hover_text("Faster memory timings at the same clock. Can cause instability — test it.");
    });
}

fn profile_bar(ui: &mut Ui, vm: &mut MainViewModel, actions: &mut Vec<MainAction>) {
    let p = pal(ui.ctx());
    let busy = vm.busy();
    ui.add_space(12.0);
    // Margin="10,12,10,0" Padding="14,14".
    ui.horizontal(|ui| {
        ui.add_space(10.0);
        let w = ui.available_width() - 10.0;
        ui.allocate_ui_with_layout(vec2(w, 0.0), Layout::top_down(Align::Min), |ui| {
            widgets::layout_panel(ui, egui::Margin::same(14), |ui| {
                ui.spacing_mut().item_spacing = vec2(0.0, 0.0);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 0.0;
                    let (r, _) =
                        ui.allocate_exact_size(vec2(56.0 * theme::text_factor(), theme::pitch(34.0)), Sense::hover());
                    ui.painter().text(r.left_center(), Align2::LEFT_CENTER, "PROFILE", theme::bold(BODY), p.text);
                    let mut clicked_slot = None;
                    for slot in vm.slots() {
                        let kind = ButtonKind::Slot { occupied: slot.occupied, active: slot.is_active };
                        let label = match slot.number {
                            1 => "1",
                            2 => "2",
                            3 => "3",
                            4 => "4",
                            5 => "5",
                            _ => "",
                        };
                        let resp = widgets::button(ui, label, kind, vec2(48.0, 34.0), !busy, true).on_hover_ui(|ui| {
                            ui.label(slot.tip());
                        });
                        if resp.clicked() {
                            clicked_slot = Some(slot.number);
                        }
                        if resp.secondary_clicked() && slot.occupied && !busy {
                            actions.push(MainAction::ConfirmClearSlot(slot.number));
                        }
                        ui.add_space(4.0);
                    }
                    if let Some(n) = clicked_slot {
                        vm.on_slot_clicked(n);
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let armed = vm.save_armed();
                        if widgets::button(
                            ui,
                            "Save",
                            ButtonKind::Toggle { checked: armed },
                            vec2(46.0 * theme::text_factor(), 34.0),
                            !busy,
                            true,
                        )
                        .on_hover_text("Press Save, then a slot number, to store the current fan and tuning settings")
                        .clicked()
                        {
                            vm.set_save_armed(!armed);
                        }
                    });
                });
                if vm.save_armed() {
                    ui.add_space(5.0);
                    widgets::label(ui, "Pick a slot to save into (press Save again to cancel)", p.warn, false);
                }
                ui.add_space(5.0);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    let mut on = vm.apply_on_startup();
                    if widgets::checkbox(ui, &mut on, "Startup", !busy)
                        .on_hover_text(if cfg!(windows) {
                            "Apply this profile automatically at Windows logon"
                        } else {
                            "Apply this profile automatically at logon"
                        })
                        .changed()
                    {
                        vm.set_apply_on_startup(on);
                    }
                    let current = vm.startup_profile().unwrap_or("").to_string();
                    let mut pick: Option<String> = None;
                    ui.add_enabled_ui(!busy, |ui| {
                        egui::ComboBox::from_id_salt("startup_profile")
                            .width(ui.available_width())
                            .selected_text(current.clone())
                            .show_ui(ui, |ui| {
                                for name in vm.profiles() {
                                    if ui.selectable_label(*name == current, name).clicked() {
                                        pick = Some(name.clone());
                                    }
                                }
                            });
                    });
                    if let Some(name) = pick {
                        vm.set_startup_profile(Some(name));
                    }
                });
            });
        });
    });
}

/// Whether the "Unapplied changes" line has its space even while there are none. On Windows the window
/// grows for it. A Wayland compositor resizes a window about its middle, so there every first edit and
/// every Apply would move the buttons under the pointer.
const KEEP_PENDING_LINE: bool = cfg!(not(windows));
const PENDING_GAP: f32 = 6.0;

struct FooterLayout {
    total_h: f32,
    overflow: Option<String>,
}

fn measure_bottom(ui: &mut Ui, vm: &MainViewModel, prefs: &crate::gui::preferences::Prefs) -> FooterLayout {
    // Apply panel: margin 12 + padding 6+6 + button 42 (+ the pending line), then the footer block.
    // The label is as tall as the font makes it: 15.8 px in JetBrains Mono, where Consolas takes 14.
    let line = theme::pitch(15.0).max(row_height(ui));
    let pending = if vm.pending_changes() || KEEP_PENDING_LINE { PENDING_GAP + line } else { 0.0 };
    let w = footer_inner_width(ui);
    let error = if vm.status_is_error { wrapped_height(ui, &vm.status, w) } else { 0.0 };
    let summary = if prefs.show_applied_summary { summary_height(ui, vm, w) + SUMMARY_GAP } else { 0.0 };
    let overflow = status_overflow(ui, vm, prefs.show_footer_links, w);
    let status = match &overflow {
        Some(text) => wrapped_height(ui, text, w),
        None => 0.0,
    };
    let total_h =
        12.0 + 12.0 + theme::pitch(42.0) + pending + 6.0 + error + summary + theme::pitch(24.0) + status + 6.0;
    FooterLayout { total_h, overflow }
}

/// Side padding of the footer block, matching the Apply panel above it so the text lines up.
const FOOTER_PAD_X: f32 = 10.0;
/// Space between the applied summary and the links row.
const SUMMARY_GAP: f32 = 4.0;
/// The applied summary may wrap to this many rows before it ends in "…".
const SUMMARY_ROWS: usize = 3;

fn footer_inner_width(ui: &Ui) -> f32 {
    ui.available_width() - 2.0 * FOOTER_PAD_X
}

fn wrapped_height(ui: &Ui, text: &str, w: f32) -> f32 {
    ui.painter().layout(text.to_string(), theme::regular(BODY), Color32::WHITE, w).size().y
}

fn row_height(ui: &Ui) -> f32 {
    ui.painter().layout_no_wrap("Ag".into(), theme::regular(BODY), Color32::WHITE).size().y
}

fn summary_height(ui: &Ui, vm: &MainViewModel, w: f32) -> f32 {
    wrapped_height(ui, vm.applied_summary(), w).min(row_height(ui) * SUMMARY_ROWS as f32 + 1.0)
}

/// The footer's status text: the busy label while working, otherwise the last status message.
fn footer_status(vm: &MainViewModel) -> String {
    match vm.busy_label() {
        Some(label) => label.to_string(),
        None => vm.status.clone(),
    }
}

/// Width the YouTube | X | Discord links take on the footer row, plus the gap after them.
fn links_width(ui: &Ui, show: bool) -> f32 {
    if !show {
        return 0.0;
    }
    let painter = ui.painter();
    let names: f32 = FOOTER_LINKS
        .iter()
        .map(|(name, _)| painter.layout_no_wrap(name.to_string(), theme::bold(BODY), Color32::WHITE).size().x)
        .sum();
    let sep = painter.layout_no_wrap(" | ".into(), theme::regular(BODY), Color32::WHITE).size().x;
    names + sep * (FOOTER_LINKS.len() - 1) as f32 + 12.0
}

/// A status too long to sit beside the links gets its own wrapped line under them, so it is read
/// in full instead of being cut off with "…". `None` when it fits on the row, is empty, or is an
/// error (an error is already shown in full above the summary).
fn status_overflow(ui: &Ui, vm: &MainViewModel, show_links: bool, w: f32) -> Option<String> {
    let status = footer_status(vm);
    if status.is_empty() || (vm.status_is_error && vm.busy_label().is_none()) {
        return None;
    }
    let need = ui.painter().layout_no_wrap(status.clone(), theme::regular(BODY), Color32::WHITE).size().x;
    (need > w - links_width(ui, show_links)).then_some(status)
}

fn apply_panel(ui: &mut Ui, vm: &mut MainViewModel) {
    let p = pal(ui.ctx());
    let busy = vm.busy();
    ui.add_space(12.0);
    egui::Frame::new().inner_margin(egui::Margin::symmetric(10, 6)).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            let w = (ui.available_width() - 8.0) / 2.0;
            if widgets::button(ui, "Apply", ButtonKind::Primary, vec2(w, 42.0), !busy, true).clicked() {
                vm.apply();
            }
            if widgets::button(ui, "Reset to Defaults", ButtonKind::Danger, vec2(w, 42.0), !busy, false)
                .on_hover_text(
                    "Write the driver's own defaults to the card and load them into the sliders (also clears the voltage curve)",
                )
                .clicked()
            {
                vm.reset();
            }
        });
        if vm.pending_changes() {
            ui.add_space(PENDING_GAP);
            widgets::label(ui, "Unapplied changes", p.warn, false);
        } else if KEEP_PENDING_LINE {
            ui.add_space(PENDING_GAP);
            widgets::label(ui, " ", p.warn, false);
        }
    });
}

fn footer(
    ui: &mut Ui,
    vm: &MainViewModel,
    prefs: &crate::gui::preferences::Prefs,
    layout: FooterLayout,
    actions: &mut Vec<MainAction>,
) {
    let p = pal(ui.ctx());
    ui.add_space(6.0);
    let pad = FOOTER_PAD_X as i8;
    egui::Frame::new().inner_margin(egui::Margin { left: pad, right: pad, top: 0, bottom: 6 }).show(ui, |ui| {
        ui.set_width(ui.available_width());
        let w = ui.available_width();
        if vm.status_is_error {
            ui.add(
                egui::Label::new(RichText::new(&vm.status).font(theme::regular(BODY)).color(p.danger))
                    .wrap()
                    .selectable(false),
            )
            .on_hover_text(&vm.status);
        }
        if prefs.show_applied_summary {
            let summary = vm.applied_summary();
            let mut job = egui::text::LayoutJob::simple(summary.to_string(), theme::regular(BODY), p.text, w);
            job.wrap.max_rows = SUMMARY_ROWS;
            job.wrap.overflow_character = Some('…');
            ui.add(egui::Label::new(job).selectable(false)).on_hover_text(summary);
            ui.add_space(SUMMARY_GAP);
        }

        let overflow = layout.overflow;
        let status = footer_status(vm);
        let color = if vm.status_is_error && vm.busy_label().is_none() { p.danger } else { p.text };

        // The shared 24 px footer: social links left, status right when it fits.
        ui.allocate_ui_with_layout(vec2(w, 24.0), Layout::left_to_right(Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            for (i, (name, url)) in FOOTER_LINKS.iter().enumerate() {
                if !prefs.show_footer_links {
                    break;
                }
                if i > 0 {
                    ui.label(RichText::new(" | ").font(theme::regular(BODY)).color(p.text));
                }
                let galley = ui.painter().layout_no_wrap(name.to_string(), theme::bold(BODY), p.brand);
                let (r, resp) = ui.allocate_exact_size(galley.size(), Sense::click());
                let color = if resp.hovered() { p.brand_hover } else { p.brand };
                ui.painter().galley_with_override_text_color(r.min, galley, color);
                let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
                let resp = if *name == "X" { resp.on_hover_text(*url) } else { resp };
                if resp.clicked() {
                    actions.push(MainAction::OpenUrl(url));
                }
            }
            ui.add_space(12.0);
            // An error is already shown in full above; one too long for this row goes below it.
            let on_row = if overflow.is_some() || (vm.status_is_error && vm.busy_label().is_none()) {
                String::new()
            } else {
                status.clone()
            };
            let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 24.0), Sense::hover());
            let galley = ui.painter().layout_no_wrap(on_row, theme::regular(BODY), color);
            let pos = pos2(rect.right() - galley.size().x, rect.center().y - galley.size().y / 2.0);
            ui.painter().galley(pos, galley, color);
        });

        if let Some(text) = overflow {
            ui.add(
                egui::Label::new(RichText::new(text).font(theme::regular(BODY)).color(color)).wrap().selectable(false),
            );
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use roch_core::GpuTelemetry;

    #[test]
    fn gpu_telemetry_bar_formats_live_and_missing_values() {
        assert_eq!(format_gpu_temp(None), "--");
        assert_eq!(format_gpu_power(None), "--");
        assert_eq!(format_gpu_voltage(None), "--");

        let mut sample = GpuTelemetry {
            temperature_c: 42.0,
            power_watts: 184.56,
            voltage_mv: 925.0,
            nvvdd_mv: 920.0,
            ..Default::default()
        };
        assert_eq!(format_gpu_temp(Some(&sample)), "42 °C");
        assert_eq!(format_gpu_power(Some(&sample)), "184.6 W");
        assert_eq!(format_gpu_power(Some(&GpuTelemetry::default())), "--", "not reported is not zero watts");
        assert_eq!(format_gpu_voltage(Some(&sample)), "925 mV");

        // Falls back to measured NVVDD when VID voltage is unavailable.
        sample.voltage_mv = f64::NAN;
        assert_eq!(format_gpu_voltage(Some(&sample)), "920 mV");

        sample.temperature_c = 42.5;
        assert_eq!(format_gpu_temp(Some(&sample)), "42.5 °C");
        sample.power_watts = -1.0;
        assert_eq!(format_gpu_power(Some(&sample)), "--");
    }
}
