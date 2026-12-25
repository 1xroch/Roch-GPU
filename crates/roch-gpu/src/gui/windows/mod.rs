//! One file per window. The main window draws into the root viewport; every other window is an
//! egui *immediate* viewport (a native OS window drawn inside the root's frame), so they all share
//! the one `MainViewModel` by `&mut` without locks — the WPF windows shared one DataContext the
//! same way.
//!
//! A child window is a struct holding its own UI state, owned as `Option<T>` by the app (`None` =
//! closed). Each frame the app calls `T::show(&mut self, ctx, &mut WinCtx) -> bool`; returning
//! `false` closes it. See `GUI_NOTES.md` for the contract and the [`Tap`] subscription helper.

pub mod curve;
pub mod fan;
pub mod info;
pub mod main_window;
pub mod monitor;
pub mod xoc;

use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Weak};
use std::time::Duration;

use eframe::egui::{self, Context, IconData, Pos2, Rect, Vec2, ViewportBuilder, ViewportCommand, ViewportId, vec2};
use roch_core::GpuTelemetry;
use roch_core::services::{ListenerId, TuningService};

use super::shared::Shared;
use super::theme;
use super::view_model::MainViewModel;

/// What a child window gets each frame.
pub struct WinCtx<'a> {
    pub vm: &'a mut MainViewModel,
    /// For windows that call the service directly (Monitor, Fan, Curve).
    pub shared: &'a Shared,
    pub icon: &'a Arc<IconData>,
    pub dark: bool,
    pub main: Option<MainPlace>,
}

/// Where the main window is, for placing windows beside it. Unknown on Wayland.
#[derive(Debug, Clone, Copy)]
pub struct MainPlace {
    /// Its outer rectangle in screen points.
    rect: Rect,
    /// The size of the screen it is on.
    screen: Option<Vec2>,
}

impl MainPlace {
    pub fn read(ctx: &Context) -> Option<Self> {
        ctx.input(|i| i.viewport().outer_rect.map(|rect| Self { rect, screen: i.viewport().monitor_size }))
    }
}

/// Where a child window opens (WPF `WindowStartupLocation` / explicit Left/Top).
#[derive(Debug, Clone, Copy)]
pub enum Placement {
    /// Centred over the main window (`CenterOwner`).
    CenterOwner,
    /// To the right of the main window, tops aligned (`Left = Left + Width + 8`).
    RightOfOwner,
}

/// Child windows use a native title bar on Windows and draw their own on Linux.
fn child_builder(title: &str, size: Vec2, icon: &Arc<IconData>, pos: Option<Pos2>) -> ViewportBuilder {
    let b = ViewportBuilder::default()
        .with_title(title)
        .with_app_id("RochGPU")
        .with_inner_size(size)
        .with_icon(icon.clone())
        .with_decorations(!cfg!(target_os = "linux"))
        .with_minimize_button(false)
        .with_maximize_button(false);
    match pos {
        Some(p) => b.with_position(p),
        None => b,
    }
}

/// Where a window of `size` opens relative to the main window. On X11 it is moved back until all of it
/// is on the screen, as [`super::native::WindowMaintenance`] does on Windows. The size of a screen is
/// known here but not where it starts, so that is only done for a main window on the first one.
fn place(placement: Placement, size: Vec2, main: MainPlace) -> Pos2 {
    let at = match placement {
        Placement::CenterOwner => main.rect.center() - size / 2.0,
        Placement::RightOfOwner => Pos2::new(main.rect.right() + 8.0, main.rect.top()),
    };
    match main.screen.map(|screen| Rect::from_min_size(Pos2::ZERO, screen)) {
        Some(screen) if cfg!(not(windows)) && screen.contains_rect(main.rect) => {
            at.min(screen.max - size).max(screen.min)
        }
        _ => at,
    }
}

/// Per-window bookkeeping every child needs: push the title-bar theme to Windows when the window
/// opens and whenever the mode flips, and report a close request.
#[derive(Debug, Default)]
pub struct ChildChrome {
    maintenance: super::native::WindowMaintenance,
    maximum_sent: Option<Vec2>,
    title: String,
    level_sent: Option<bool>,
    position_restored: bool,
    theme_sent: Option<bool>,
    /// Where the window opened. Worked out once: recomputing it from the main window every frame
    /// dragged the child along whenever the main window moved or changed height.
    placed: Option<Pos2>,
    focus_requested: bool,
    fitted: Option<Vec2>,
    /// See [`OPENING_FRAMES`].
    frames_drawn: u8,
    opening_size: Option<Vec2>,
    /// The size [`ChildChrome::resize`] asked for, and for how many more frames it is the only one allowed.
    held: Option<(Vec2, u8)>,
    /// The Scale the window was last drawn at, and the size in points it is meant to have: larger than it
    /// is when the screen has no room for it.
    drawn: Option<(f32, Vec2)>,
    /// The size the builder last named, which follows the text size, and whether the window is yet to.
    built: Option<Vec2>,
    rebuilt: bool,
    minimum: Vec2,
    /// The text in it is one size whatever the text size setting, so the window is as well.
    fixed_text: bool,
}

/// How long a new window holds one fixed size on Linux. A tiling compositor decides at the moment a
/// window first appears whether to float it or tile it, and a fixed size is what says "float": without
/// it these windows open squeezed into whatever tile is free. Once that is settled the limits relax,
/// so the window is still resizable. Hyprland decides on the first buffer, which the first frame
/// delivers; three leaves room for a frame or two more on a busy desktop.
const OPENING_FRAMES: u8 = 3;
/// How long [`ChildChrome::resize`] allows no size but its own on Linux, for the same compositor's sake: it
/// ignores a window that asks to be resized, but not one that can only be one size.
const FITTING_FRAMES: u8 = 3;
const CHILD_TITLE_HEIGHT: f32 = if cfg!(target_os = "linux") { 30.0 } else { 0.0 };

impl ChildChrome {
    pub fn with_fixed_text() -> Self {
        Self { fixed_text: true, ..Self::default() }
    }

    /// The viewport builder: placed beside or over the main window when it opens, then left
    /// wherever the user puts it.
    pub fn builder(
        &mut self,
        title: &str,
        size: Vec2,
        icon: &Arc<IconData>,
        placement: Placement,
        main: Option<MainPlace>,
    ) -> ViewportBuilder {
        self.title = title.into();
        let size = if self.fixed_text { size } else { size * theme::text_factor() };
        if self.placed.is_none() {
            self.placed = main.map(|m| place(placement, size, m));
        }
        let builder = child_builder(title, size, icon, self.placed);
        if self.opening() {
            self.opening_size = Some(size);
        }
        // A new text size names a new size. egui passes that on, but on Linux it takes `resize` to be heard.
        // A fitted window is left alone: it follows its content.
        self.rebuilt |= self.built.replace(size).is_some_and(|built| built != size)
            && cfg!(not(windows))
            && !self.opening()
            && self.fitted.is_none();
        match self.only_size() {
            Some(size) => builder.with_min_inner_size(size).with_max_inner_size(size),
            None => builder,
        }
    }

    /// Still holding the fixed size described at [`OPENING_FRAMES`]? Never on Windows, where the shell
    /// does not care and the window can have its real limits from the start.
    fn opening(&self) -> bool {
        cfg!(not(windows)) && self.frames_drawn < OPENING_FRAMES
    }

    /// The one size the window may have for now, while it opens or is being fitted.
    fn only_size(&self) -> Option<Vec2> {
        if self.opening() { self.opening_size } else { self.held.map(|(size, _)| size) }
    }

    /// The minimum size to give the builder: `minimum`, once the window has finished opening.
    pub fn min_size(&mut self, minimum: Vec2) -> Vec2 {
        self.minimum = minimum;
        self.only_size().unwrap_or(minimum)
    }

    /// Call at the top of the viewport's ui callback. Returns true when the user closed it.
    pub fn frame(&mut self, ui: &mut egui::Ui, dark: bool) -> bool {
        let ctx = ui.ctx();
        // eframe clears a child window to fully transparent. Windows shows that as black and a Wayland
        // compositor shows what is behind the window, so paint the theme background under everything:
        // a window held taller than its content (XOC's minimum height on a card without the MSVDD
        // rail, or Hyprland ignoring `fit`) would otherwise show a strip below the content.
        ctx.layer_painter(egui::LayerId::background()).rect_filled(ctx.content_rect(), 0.0, theme::pal(ctx).bg);
        let opening = self.opening();
        if opening {
            self.frames_drawn += 1;
            // Nothing else is due to draw the frame that relaxes the limits.
            ctx.request_repaint();
        }
        if let Some((size, frames)) = self.held {
            self.held = (frames > 1).then_some((size, frames - 1));
            // The builder names one size this frame; the limits below come back on the first without.
            self.maximum_sent = None;
            ctx.request_repaint();
        }
        let maximum = maximum_size(ctx);
        if !opening {
            let zoom = ctx.zoom_factor();
            let now = self.held.map_or_else(|| ctx.content_rect().size(), |(size, _)| size);
            let (before, mut meant) = self.drawn.unwrap_or((zoom, now));
            let room = |size: Vec2| size.min(maximum).max(self.minimum);
            // Scale is for the window as well as what is in it: the same size in points as before.
            let mut changed = before != zoom;
            if std::mem::take(&mut self.rebuilt) {
                meant = self.built.unwrap_or(meant);
                changed = true;
            } else if !changed && (room(meant) - now).abs().max_elem() > 2.0 {
                // Resized by hand, or fitted to its content.
                meant = now;
            }
            self.drawn = Some((zoom, meant));
            if changed {
                self.resize(ctx, room(meant));
            }
        }
        if !opening && self.held.is_none() && self.maximum_sent != Some(maximum) {
            ctx.send_viewport_cmd(ViewportCommand::MaxInnerSize(maximum));
            self.maximum_sent = Some(maximum);
        }
        if let Some(size) = ctx.input(|i| i.viewport().inner_rect.map(|rect| rect.size()))
            && (size.x > maximum.x + 1.0 || size.y > maximum.y + 1.0)
        {
            ctx.send_viewport_cmd(ViewportCommand::InnerSize(size.min(maximum)));
        }
        let prefs = super::preferences::current(ctx);
        if self.level_sent != Some(prefs.always_on_top) {
            ctx.send_viewport_cmd(ViewportCommand::WindowLevel(if prefs.always_on_top {
                egui::WindowLevel::AlwaysOnTop
            } else {
                egui::WindowLevel::Normal
            }));
            self.level_sent = Some(prefs.always_on_top);
        }
        if !self.position_restored {
            self.position_restored = true;
            if prefs.remember_positions
                && let Some(at) = prefs.positions.get(&self.title)
                && let Some(point) = super::native::position_points(*at, ctx.zoom_factor())
            {
                ctx.send_viewport_cmd(ViewportCommand::OuterPosition(point));
                self.maintenance.position_restored();
            }
        }
        self.maintenance.update(ctx, &self.title, prefs.opacity);
        if self.theme_sent != Some(dark) {
            ctx.send_viewport_cmd(ViewportCommand::SetTheme(theme::system_theme(dark)));
            self.theme_sent = Some(dark);
        }
        if std::mem::take(&mut self.focus_requested) {
            ctx.send_viewport_cmd(ViewportCommand::Minimized(false));
            ctx.send_viewport_cmd(ViewportCommand::Focus);
        }
        let close_requested = ctx.input(|i| i.viewport().close_requested());
        close_requested || (cfg!(target_os = "linux") && self.title_bar(ui))
    }

    fn title_bar(&self, ui: &mut egui::Ui) -> bool {
        let palette = theme::pal(ui.ctx());
        egui::Panel::top("child_title_bar")
            .exact_size(CHILD_TITLE_HEIGHT)
            .resizable(false)
            .frame(egui::Frame::new().fill(palette.panel))
            .show(ui, |ui| {
                let (rect, _) =
                    ui.allocate_exact_size(vec2(ui.available_width(), CHILD_TITLE_HEIGHT), egui::Sense::hover());
                let button_width = 44.0;
                let drag_rect = Rect::from_min_max(rect.min, rect.max - vec2(button_width, 0.0));
                let drag = ui.interact(drag_rect, ui.scope_id().with("drag"), egui::Sense::drag());
                if drag.drag_started_by(egui::PointerButton::Primary) {
                    ui.ctx().send_viewport_cmd(ViewportCommand::StartDrag);
                }
                ui.painter().with_clip_rect(drag_rect).text(
                    drag_rect.left_center() + vec2(10.0, 0.0),
                    egui::Align2::LEFT_CENTER,
                    &self.title,
                    theme::bold(theme::BODY),
                    palette.text,
                );
                let mut button = ui.new_child(
                    egui::UiBuilder::new().max_rect(rect).layout(egui::Layout::right_to_left(egui::Align::Center)),
                );
                super::widgets::title_button(&mut button, "×", button_width, true, 20.0)
                    .on_hover_text("Close")
                    .clicked()
            })
            .inner
    }

    /// Bring the window forward on its next frame (clicking its button again).
    pub fn request_focus(&mut self) {
        self.focus_requested = true;
    }

    /// WPF `SizeToContent`: resize the window to `size` when the content's size changed.
    pub fn fit(&mut self, ctx: &Context, size: Vec2) {
        // The initial fixed-size limits would discard this request. Fit once they are lifted.
        if self.maximum_sent.is_none() {
            return;
        }
        // A pixel over: at a scale like 110 % the window can come out a fraction short, which is enough
        // for a scroll bar.
        let size = Vec2::new(size.x.round(), size.y.ceil() + 1.0 + CHILD_TITLE_HEIGHT).min(maximum_size(ctx));
        if self.fitted.is_none_or(|s| (s - size).length() > 1.0) {
            self.fitted = Some(size);
            self.resize(ctx, size);
        }
    }

    fn resize(&mut self, ctx: &Context, size: Vec2) {
        if cfg!(not(windows)) {
            self.held = Some((size, FITTING_FRAMES));
            // The builder names the same limits from the next frame, but egui drops one it named before,
            // even though `frame` has since replaced it.
            ctx.send_viewport_cmd(ViewportCommand::MinInnerSize(size));
            ctx.send_viewport_cmd(ViewportCommand::MaxInnerSize(size));
            ctx.request_repaint();
        }
        ctx.send_viewport_cmd(ViewportCommand::InnerSize(size));
    }

    /// Is this viewport the focused window?
    pub fn is_focused(ctx: &Context, id: ViewportId) -> bool {
        ctx.input(|i| i.raw.viewports.get(&id).and_then(|v| v.focused)).unwrap_or(false)
    }
}

fn maximum_size(ctx: &Context) -> Vec2 {
    ctx.input(|i| i.viewport().monitor_size.map(|size| (size - vec2(24.0, 40.0)).max(vec2(420.0, 300.0))))
        .unwrap_or(vec2(16_384.0, 16_384.0))
}

/// The themed background frame for a child window's content.
pub fn content_frame(ctx: &Context, margin: i8) -> egui::Frame {
    let p = theme::pal(ctx);
    egui::Frame::new().fill(p.bg).inner_margin(egui::Margin::same(margin))
}

/// A window's own telemetry subscription (the WPF windows' `TelemetryUpdated += ...`), with the
/// extra driver reads it needs per sample done on the polling thread, never the UI thread: the
/// listener runs right after each foreground sample, outside the driver lock, so a slow read (or
/// a long Apply holding the lock) cannot freeze the window. Results arrive through [`Tap::drain`];
/// one-off reads ([`Tap::spawn`]) and worker-job results ([`Tap::sender`]) use the same channel.
/// Dropping the tap (closing the window) unsubscribes.
pub struct Tap<T> {
    rx: Receiver<T>,
    tx: Sender<T>,
    svc: Weak<TuningService>,
    ctx: Context,
    listener: Option<ListenerId>,
}

impl<T: Send + 'static> Tap<T> {
    /// A tap with no per-sample listener (results come from [`Self::spawn`] and jobs only).
    pub fn new(svc: &Arc<TuningService>, ctx: &Context) -> Self {
        let (tx, rx) = channel();
        Self { rx, tx, svc: Arc::downgrade(svc), ctx: ctx.clone(), listener: None }
    }

    /// Run `f` on the polling thread after every foreground sample.
    pub fn listen(
        svc: &Arc<TuningService>,
        ctx: &Context,
        f: impl Fn(&TuningService, &GpuTelemetry) -> T + Send + Sync + 'static,
    ) -> Self {
        let mut tap = Self::new(svc, ctx);
        let (tx, weak, wake) = (tap.tx.clone(), tap.svc.clone(), ctx.clone());
        tap.listener = Some(svc.add_telemetry_listener(move |t| {
            if let Some(svc) = weak.upgrade() {
                let _ = tx.send(f(&svc, t));
                crate::gui::wake(&wake, Duration::ZERO);
            }
        }));
        tap
    }

    /// Run a one-off read on its own thread.
    pub fn spawn(&self, f: impl FnOnce(&TuningService) -> T + Send + 'static) {
        let (tx, weak, wake) = (self.tx.clone(), self.svc.clone(), self.ctx.clone());
        let _ = std::thread::Builder::new().name("RochGPU read".into()).spawn(move || {
            if let Some(svc) = weak.upgrade() {
                let _ = tx.send(f(&svc));
                crate::gui::wake(&wake, Duration::ZERO);
            }
        });
    }

    /// Where a worker job posts its result for this window.
    pub fn sender(&self) -> Sender<T> {
        self.tx.clone()
    }

    /// Everything that arrived since the last frame, oldest first.
    pub fn drain(&self) -> Vec<T> {
        self.rx.try_iter().collect()
    }
}

impl<T> Drop for Tap<T> {
    fn drop(&mut self) {
        if let (Some(id), Some(svc)) = (self.listener.take(), self.svc.upgrade()) {
            svc.remove_listener(id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn main_at(x: f32, screen: Option<Vec2>) -> MainPlace {
        MainPlace { rect: Rect::from_min_size(Pos2::new(x, 100.0), vec2(460.0, 700.0)), screen }
    }

    #[test]
    fn a_window_with_no_room_beside_the_main_one_opens_on_the_screen_anyway() {
        let (telemetry, screen) = (vec2(800.0, 900.0), Some(vec2(1920.0, 1080.0)));
        let beside = |x, screen| place(Placement::RightOfOwner, telemetry, main_at(x, screen));
        assert_eq!(beside(100.0, screen), Pos2::new(568.0, 100.0));
        // Windows moves it back once it is open.
        let fitted = if cfg!(windows) { 1196.0 } else { 1120.0 };
        assert_eq!(beside(728.0, screen), Pos2::new(fitted, 100.0));
        // On a second screen, or with none reported, there is nothing to judge by.
        assert_eq!(beside(2000.0, screen), Pos2::new(2468.0, 100.0));
        assert_eq!(beside(728.0, None), Pos2::new(1196.0, 100.0));
        // A window larger than the screen keeps its title bar on it.
        if cfg!(not(windows)) {
            assert_eq!(place(Placement::CenterOwner, vec2(2000.0, 1200.0), main_at(728.0, screen)), Pos2::ZERO);
        }
    }
}
