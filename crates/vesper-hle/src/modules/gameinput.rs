//! `gameinput.dll`: input devices from the host. Gamepads come from XInput
//! (host slots 0-3); while none is connected, the keyboard drives one
//! stand-in gamepad (`FALLBACK_BUTTONS`). The keyboard is a device of its own
//! too. A poll thread turns host state into readings (a new one per change)
//! and runs device callbacks on connect and disconnect.
#![allow(non_snake_case)]
// Title code calls these through the objects, passing pointers the real API
// would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::VecDeque;
use std::ffi::c_void;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Condvar, LazyLock, Mutex, MutexGuard, PoisonError};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use super::xasync::{E_INVALIDARG, E_NOTIMPL};
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleExport, HleModule};

/// The documented errors.
pub const DEVICE_DISCONNECTED: HRESULT = 0x838A_0001_u32 as i32;
pub const DEVICE_NOT_FOUND: HRESULT = 0x838A_0002_u32 as i32;
pub const READING_NOT_FOUND: HRESULT = 0x838A_0003_u32 as i32;
pub const REFERENCE_TOO_OLD: HRESULT = 0x838A_0004_u32 as i32;
const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;

/// Input kinds (bits) our devices have.
const KEYBOARD_KIND: u32 = 0x10;
const GAMEPAD_KIND: u32 = 0x4_0000;
/// Device status of a connected device: connected, input enabled.
const STATUS_CONNECTED: u32 = 0x3;
const ASYNC_ENUMERATION: u32 = 1;

/// Gamepad buttons; the title maps each bit to one of its pad buttons.
const MENU: u32 = 0x1;
const VIEW: u32 = 0x2;
const A: u32 = 0x4;
const B: u32 = 0x8;
const X: u32 = 0x10;
const Y: u32 = 0x20;
const UP: u32 = 0x40;
const DOWN: u32 = 0x80;
const LEFT: u32 = 0x100;
const RIGHT: u32 = 0x200;
const LEFT_SHOULDER: u32 = 0x400;
const RIGHT_SHOULDER: u32 = 0x800;
const LEFT_STICK: u32 = 0x1000;
const RIGHT_STICK: u32 = 0x2000;

/// Devices: host pad slots, the keyboard's stand-in pad, the keyboard.
const PADS: usize = 4;
const FALLBACK: usize = PADS;
const KEYBOARD: usize = PADS + 1;
const DEVICES: usize = PADS + 2;

/// Readings kept per device for next/previous lookups.
const HISTORY: usize = 256;
const POLL: Duration = Duration::from_millis(8);

/// The keyboard's stand-in gamepad (virtual key, button); README lists it.
/// Sticks: W/A/S/D left, I/J/K/L right; triggers Z and C.
const FALLBACK_BUTTONS: [(u8, u32); 14] = [
    (0x1B, MENU), // Esc
    (0x09, VIEW), // Tab
    (0x0D, A),    // Enter
    (0x08, B),    // Backspace
    (b'X', X),
    (b'Y', Y),
    (0x26, UP), // arrows
    (0x28, DOWN),
    (0x25, LEFT),
    (0x27, RIGHT),
    (b'Q', LEFT_SHOULDER),
    (b'E', RIGHT_SHOULDER),
    (b'F', LEFT_STICK),
    (b'H', RIGHT_STICK),
];

/// Opt-in PC-style keyboard bindings for the stand-in gamepad
/// (`VESPER_KBM_PC=1`). Left stick stays W/A/S/D; right stick is driven by
/// mouse look (toggled with F2 or `` ` `` / `~`) plus I/J/K/L fallback;
/// triggers come from LMB (RT) and RMB (LT). `Host::keys()` reports specific
/// left/right modifiers (`0xA0..=0xA5`) rather than generic `0x10..=0x12`.
const PC_KBM_BUTTONS: [(u8, u32); 26] = [
    (0x1B, MENU),           // Esc (also unlocks mouse look)
    (b'P', MENU),           // Pause / Map
    (b'V', VIEW),           // Change camera perspective
    (0xA0, A),              // Left Shift: Sprint
    (0xA1, A),              // Right Shift: Sprint
    (0x0D, A),              // Enter: Confirm (menus)
    (0x20, X),              // Space: Jump / Climb / Vault
    (b'X', X),              // X fallback
    (b'R', B),              // Reload / Melee
    (0x08, B),              // Backspace: Back / Cancel (menus)
    (b'F', Y),              // Enter / Exit vehicle
    (0x09, LEFT_SHOULDER),  // Tab: Weapon wheel (LB)
    (b'Q', RIGHT_SHOULDER), // Q: Take cover / Handbrake (RB)
    (0xA2, LEFT_STICK),     // Left Ctrl: Crouch / Stealth / Horn (L3)
    (0xA3, LEFT_STICK),     // Right Ctrl: Crouch / Stealth / Horn (L3)
    (b'C', RIGHT_STICK),    // C: Look behind / Special (R3)
    (0x14, RIGHT_STICK),    // Caps Lock: Special (R3)
    (b'H', RIGHT_STICK),    // H fallback (R3)
    (b'E', RIGHT),          // E: Interact / Talk (D-pad Right)
    (0x27, RIGHT),          // Right arrow (D-pad Right)
    (0x26, UP),             // Up arrow: Phone (D-pad Up)
    (b'M', UP),             // M: Phone / Menu (D-pad Up)
    (0x28, DOWN),           // Down arrow: Character wheel / Minimap (D-pad Down)
    (b'Z', DOWN),           // Z: Expand minimap / Character wheel (D-pad Down)
    (0x25, LEFT),           // Left arrow (D-pad Left)
    (b'G', LEFT),           // G: Throw / Context left (D-pad Left)
];

/// Returns true while PC mouse-look lock (`F2`) is active and the
/// cursor should be hidden inside the client area.
#[cfg(windows)]
pub(crate) fn cursor_locked() -> bool {
    vesper_gpu::live_controls::cursor_locked()
}

/// Clears the global cursor-lock flag immediately (e.g. on `WM_KILLFOCUS`).
#[cfg(windows)]
pub(crate) fn unlock_cursor() {
    vesper_gpu::live_controls::set_cursor_locked(false);
}

/// Parses an opt-in boolean environment variable (`1`, `true`, `yes`, `on`,
/// ignoring surrounding whitespace and ASCII case).
#[cfg(test)]
fn parse_env_flag(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

/// PC-style keyboard + mouse stand-in pad (`VESPER_KBM_PC=1`).
/// Off by default so the existing keyboard table and tests stay unchanged.
fn pc_kbm() -> bool {
    #[cfg(test)]
    {
        static ENABLED: LazyLock<bool> =
            LazyLock::new(|| std::env::var("VESPER_KBM_PC").is_ok_and(|v| parse_env_flag(&v)));
        *ENABLED
    }
    #[cfg(not(test))]
    {
        vesper_gpu::live_controls::kbm_enabled()
    }
}

/// Mouse-look sensitivity multiplier for `VESPER_KBM_PC=1`
/// (`VESPER_MOUSE_SENS`, default `1.0`).
#[cfg(windows)]
fn mouse_sens() -> f32 {
    vesper_gpu::live_controls::mouse_sens()
}

/// Invert mouse Y axis for `VESPER_KBM_PC=1` (`VESPER_MOUSE_INVERT_Y=1`).
#[cfg(windows)]
fn mouse_invert_y() -> bool {
    vesper_gpu::live_controls::mouse_invert_y()
}

/// Raw mouse-delta to right-stick converter with radial anti-deadzone and
/// non-linear curve linearization.
///
/// The title applies a 25% (`0.25`) radial inner deadzone to right-stick input.
/// Remapping normalized velocity radially onto `[ANTI_DEADZONE, 1.0]` ensures
/// even 1-count mouse adjustments break past the deadzone immediately without
/// floaty trailing inertia or diagonal clamping distortion.
#[cfg(any(windows, test))]
#[derive(Default)]
struct MouseLook {
    vx: f32,
    vy: f32,
}

#[cfg(any(windows, test))]
impl MouseLook {
    const BASE_SENS: f32 = 0.018;
    const HALF_LIFE_SECS: f32 = 0.015;
    const ANTI_DEADZONE: f32 = 0.255;
    const RESPONSE_EXP: f32 = 0.78;
    const REST_EPS: f32 = 0.002;

    fn reset(&mut self) {
        self.vx = 0.0;
        self.vy = 0.0;
    }

    fn step(&mut self, dx: i32, dy: i32, dt: Duration, sens: f32, invert_y: bool) -> (f32, f32) {
        let dt_secs = dt.as_secs_f32().clamp(0.001, 0.25);
        let decay = 0.5_f32.powf(dt_secs / Self::HALF_LIFE_SECS);
        let scale = Self::BASE_SENS * sens;
        let y_sign = if invert_y { 1.0 } else { -1.0 };
        let nx = self.vx * decay + dx as f32 * scale;
        let ny = self.vy * decay + dy as f32 * scale * y_sign;
        let raw_r = nx.hypot(ny);
        if raw_r > 1.0 {
            self.vx = nx / raw_r;
            self.vy = ny / raw_r;
        } else {
            self.vx = nx;
            self.vy = ny;
        }
        if dx == 0 && dy == 0 && raw_r < Self::REST_EPS {
            self.vx = 0.0;
            self.vy = 0.0;
            return (0.0, 0.0);
        }
        let r = self.vx.hypot(self.vy);
        if r <= f32::EPSILON {
            return (0.0, 0.0);
        }
        let shaped = r.min(1.0).powf(Self::RESPONSE_EXP);
        let out_r = (Self::ANTI_DEADZONE + (1.0 - Self::ANTI_DEADZONE) * shaped).min(1.0);
        (self.vx / r * out_r, self.vy / r * out_r)
    }
}

/// Edge-captured state for mouse buttons (`[LMB, RMB, MMB]` and optional
/// side buttons) so holding a button on window chrome or in another app and
/// dragging into the client area never fires triggers or buttons.
#[cfg(any(windows, test))]
struct MouseButtonGuard<const N: usize> {
    seeded: bool,
    prev: [bool; N],
    captured: [bool; N],
}

#[cfg(any(windows, test))]
impl<const N: usize> Default for MouseButtonGuard<N> {
    fn default() -> Self {
        Self {
            seeded: false,
            prev: [false; N],
            captured: [false; N],
        }
    }
}

#[cfg(any(windows, test))]
impl<const N: usize> MouseButtonGuard<N> {
    fn reset(&mut self) {
        self.seeded = false;
        self.prev = [false; N];
        self.captured = [false; N];
    }

    fn update(&mut self, down: [bool; N], eligible: bool) -> [bool; N] {
        if !self.seeded {
            self.seeded = true;
            self.prev = down;
            self.captured = [false; N];
            return self.captured;
        }
        for ((&is_down, prev), captured) in down.iter().zip(&mut self.prev).zip(&mut self.captured) {
            if !is_down {
                *captured = false;
            } else if !*prev && eligible {
                *captured = true;
            }
            *prev = is_down;
        }
        self.captured
    }
}

#[cfg(test)]
type MouseButtons = MouseButtonGuard<3>;

/// Live virtual controller override for automated benchmark piloting/driving.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BenchPad {
    pub buttons: u32,
    pub left_trigger: f32,
    pub right_trigger: f32,
    pub left_x: f32,
    pub left_y: f32,
    pub right_x: f32,
    pub right_y: f32,
}

static BENCH_PAD_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static BENCH_PAD: Mutex<PadState> = Mutex::new(PadState {
    buttons: 0,
    left_trigger: 0.0,
    right_trigger: 0.0,
    left_x: 0.0,
    left_y: 0.0,
    right_x: 0.0,
    right_y: 0.0,
});

/// Set or clear a live virtual gamepad override consumed by `GameInput`.
pub fn set_bench_pad(pad: Option<BenchPad>) {
    match pad {
        Some(p) => {
            if let Ok(mut g) = BENCH_PAD.lock() {
                *g = PadState {
                    buttons: p.buttons,
                    left_trigger: p.left_trigger.clamp(0.0, 1.0),
                    right_trigger: p.right_trigger.clamp(0.0, 1.0),
                    left_x: p.left_x.clamp(-1.0, 1.0),
                    left_y: p.left_y.clamp(-1.0, 1.0),
                    right_x: p.right_x.clamp(-1.0, 1.0),
                    right_y: p.right_y.clamp(-1.0, 1.0),
                };
                BENCH_PAD_ACTIVE.store(true, Ordering::Release);
            }
        }
        None => {
            BENCH_PAD_ACTIVE.store(false, Ordering::Release);
            if let Ok(mut g) = BENCH_PAD.lock() {
                *g = PadState::default();
            }
        }
    }
}

#[inline]
fn bench_pad_sample() -> Option<PadState> {
    if !BENCH_PAD_ACTIVE.load(Ordering::Acquire) {
        return None;
    }
    BENCH_PAD.lock().ok().map(|g| *g)
}

/// A gamepad reading: triggers 0 to 1, sticks -1 to 1 (up positive).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct PadState {
    buttons: u32,
    left_trigger: f32,
    right_trigger: f32,
    left_x: f32,
    left_y: f32,
    right_x: f32,
    right_y: f32,
}

/// One key held down: scan code (0xE0xx when extended), character, key.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct KeyState {
    scan_code: u32,
    code_point: u32,
    virtual_key: u8,
    dead_key: bool,
}

const _: () = assert!(size_of::<KeyState>() == 12 && size_of::<PadState>() == 28);

/// Host input, or a fake in tests.
trait Source: Send {
    /// The pad in host slot `slot`, `None` when the slot is empty.
    fn pad(&mut self, slot: usize) -> Option<PadState>;
    /// Keys held down; none while the title's window lacks focus.
    fn keys(&mut self) -> Vec<KeyState>;
    /// Motor speeds: low frequency (left), high frequency (right).
    fn rumble(&mut self, slot: usize, low: u16, high: u16);
    /// Extra stand-in pad input from the mouse when `VESPER_KBM_PC=1`.
    /// When `active` is false (a physical controller owns input), any active
    /// mouse-look capture must be released without warping the cursor.
    fn mouse_pad(&mut self, _active: bool) -> PadState {
        PadState::default()
    }
}

fn fallback(keys: &[KeyState]) -> PadState {
    fallback_for(keys, pc_kbm())
}

fn fallback_for(keys: &[KeyState], pc_kbm: bool) -> PadState {
    let on = |vk: u8| {
        if keys.iter().any(|k| k.virtual_key == vk) {
            1.0
        } else {
            0.0
        }
    };
    let table: &[(u8, u32)] = if pc_kbm { &PC_KBM_BUTTONS } else { &FALLBACK_BUTTONS };
    PadState {
        buttons: table
            .iter()
            .filter(|(vk, _)| on(*vk) != 0.0)
            .fold(0, |all, (_, bit)| all | bit),
        left_trigger: if pc_kbm { 0.0 } else { on(b'Z') },
        right_trigger: if pc_kbm { 0.0 } else { on(b'C') },
        left_x: on(b'D') - on(b'A'),
        left_y: on(b'W') - on(b'S'),
        right_x: on(b'L') - on(b'J'),
        right_y: on(b'I') - on(b'K'),
    }
}

/// Two pads as one: buttons of both, and of each axis and trigger the one
/// pushed further.
fn merged(a: PadState, b: PadState) -> PadState {
    let further = |x: f32, y: f32| if y.abs() > x.abs() { y } else { x };
    PadState {
        buttons: a.buttons | b.buttons,
        left_trigger: further(a.left_trigger, b.left_trigger),
        right_trigger: further(a.right_trigger, b.right_trigger),
        left_x: further(a.left_x, b.left_x),
        left_y: further(a.left_y, b.left_y),
        right_x: further(a.right_x, b.right_x),
        right_y: further(a.right_y, b.right_y),
    }
}

/// Whether the title sees one pad that is always there, fed by the keyboard
/// and by every host pad (on by default; `VESPER_ONE_PAD=0` shows each host
/// pad as a device of its own, and the stand-in only while there is none).
/// The title keeps to the pad it started with: with the stand-in taken away
/// when a pad was switched on, it showed its controller-disconnected screen
/// until the pad was off again. It also keeps a pad the host lists twice (its
/// own slot and a remapper's) from being two players.
fn one_pad() -> bool {
    std::env::var_os("VESPER_ONE_PAD").is_none_or(|v| v != "0")
}

/// Recorded/replayed controller stream (`VESPER_INPUT_RECORD` / `VESPER_INPUT_PLAY`),
/// split into `menu` (pre-3D boot/menus) and `play` (anchored to `t = 0 ms` at the
/// first sustained 3D gameplay frame from `vesper_gpu::gameplay_elapsed_ms()`).
mod script {
    use std::fs::File;
    use std::io::{BufWriter, Write};
    use std::path::Path;
    use std::sync::{Mutex, OnceLock};
    use std::time::{Duration, Instant};

    use super::{A, PadState};

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum Phase {
        Menu,
        Play,
    }

    impl Phase {
        fn as_str(self) -> &'static str {
            match self {
                Self::Menu => "menu",
                Self::Play => "play",
            }
        }
    }

    #[inline]
    fn pad_approx_eq(a: PadState, b: PadState) -> bool {
        let q = |v: f32| (v * 10_000.0).round() as i32;
        a.buttons == b.buttons
            && q(a.left_trigger) == q(b.left_trigger)
            && q(a.right_trigger) == q(b.right_trigger)
            && q(a.left_x) == q(b.left_x)
            && q(a.left_y) == q(b.left_y)
            && q(a.right_x) == q(b.right_x)
            && q(a.right_y) == q(b.right_y)
    }

    pub(super) struct InputRecorder {
        start: Instant,
        last_flush: Instant,
        writer: BufWriter<File>,
        last_phase: Option<Phase>,
        last_pad: Option<PadState>,
        pending_rows: u32,
    }

    impl InputRecorder {
        pub(super) fn create(path: &Path) -> std::io::Result<Self> {
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            let file = File::create(path)?;
            let mut writer = BufWriter::with_capacity(32 * 1024, file);
            writer.write_all(b"phase,t_ms,buttons,lt,rt,lx,ly,rx,ry\n")?;
            writer.flush()?;
            let now = Instant::now();
            Ok(Self {
                start: now,
                last_flush: now,
                writer,
                last_phase: None,
                last_pad: None,
                pending_rows: 0,
            })
        }

        pub(super) fn observe(&mut self, gameplay_ms: Option<u64>, pad: PadState, now: Instant) {
            let (phase, t_ms) = match gameplay_ms {
                Some(ms) => (Phase::Play, ms),
                None => (Phase::Menu, now.duration_since(self.start).as_millis() as u64),
            };
            let phase_changed = self.last_phase != Some(phase);
            let pad_changed = self.last_pad.is_none_or(|prev| !pad_approx_eq(prev, pad));
            if phase_changed || pad_changed {
                let _ = writeln!(
                    self.writer,
                    "{},{},{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4}",
                    phase.as_str(),
                    t_ms,
                    pad.buttons,
                    pad.left_trigger,
                    pad.right_trigger,
                    pad.left_x,
                    pad.left_y,
                    pad.right_x,
                    pad.right_y,
                );
                self.last_phase = Some(phase);
                self.last_pad = Some(pad);
                self.pending_rows += 1;
            }
            if phase_changed
                || self.pending_rows >= 16
                || (self.pending_rows > 0 && now.duration_since(self.last_flush) >= Duration::from_millis(500))
            {
                let _ = self.writer.flush();
                self.pending_rows = 0;
                self.last_flush = now;
            }
        }
    }

    pub(super) struct InputReplayer {
        menu: Vec<(u64, PadState)>,
        play: Vec<(u64, PadState)>,
        start: Option<Instant>,
        menu_idx: usize,
        play_idx: usize,
        last_menu_ms: u64,
        last_play_ms: u64,
        pub(super) finish_logged: bool,
    }

    impl InputReplayer {
        pub(super) fn parse(text: &str) -> Result<Self, String> {
            let mut menu = Vec::new();
            let mut play = Vec::new();
            for (line_no, raw) in text.lines().enumerate() {
                let line = raw.trim();
                if line.is_empty() || line.starts_with("phase,") || line.starts_with('#') {
                    continue;
                }
                let cols: Vec<&str> = line.split(',').collect();
                if cols.len() != 9 {
                    return Err(format!("line {}: expected 9 CSV columns, got {}", line_no + 1, cols.len()));
                }
                let t_ms: u64 = cols[1]
                    .trim()
                    .parse()
                    .map_err(|e| format!("line {}: bad t_ms: {e}", line_no + 1))?;
                let buttons: u32 = cols[2]
                    .trim()
                    .parse()
                    .map_err(|e| format!("line {}: bad buttons: {e}", line_no + 1))?;
                let pf = |idx: usize| -> Result<f32, String> {
                    cols[idx]
                        .trim()
                        .parse()
                        .map_err(|e| format!("line {}: bad float col {idx}: {e}", line_no + 1))
                };
                let pad = PadState {
                    buttons,
                    left_trigger: pf(3)?,
                    right_trigger: pf(4)?,
                    left_x: pf(5)?,
                    left_y: pf(6)?,
                    right_x: pf(7)?,
                    right_y: pf(8)?,
                };
                match cols[0].trim() {
                    "menu" => menu.push((t_ms, pad)),
                    "play" => play.push((t_ms, pad)),
                    other => return Err(format!("line {}: unknown phase {other:?}", line_no + 1)),
                }
            }
            if menu.is_empty() && play.is_empty() {
                return Err("input recording CSV contains no menu or play events".to_owned());
            }
            let last_menu_ms = menu.last().map_or(0, |e| e.0);
            let last_play_ms = play.last().map_or(0, |e| e.0);
            Ok(Self {
                menu,
                play,
                start: None,
                menu_idx: 0,
                play_idx: 0,
                last_menu_ms,
                last_play_ms,
                finish_logged: false,
            })
        }

        pub(super) fn sample(&mut self, gameplay_ms: Option<u64>, now: Instant) -> PadState {
            let start = *self.start.get_or_insert(now);
            if let Some(ms) = gameplay_ms {
                if self.play.is_empty() {
                    if !self.finish_logged && ms > 3000 {
                        self.finish_logged = true;
                        tracing::info!(duration_ms = ms, "input replay finished");
                    }
                    return PadState::default();
                }
                while self.play.get(self.play_idx + 1).is_some_and(|e| e.0 <= ms) {
                    self.play_idx += 1;
                }
                if ms > self.last_play_ms.saturating_add(3000) {
                    if !self.finish_logged {
                        self.finish_logged = true;
                        tracing::info!(duration_ms = ms, "input replay finished");
                    }
                    return PadState::default();
                }
                return if self.play[self.play_idx].0 <= ms {
                    self.play[self.play_idx].1
                } else {
                    PadState::default()
                };
            }

            let elapsed = now.duration_since(start).as_millis() as u64;
            if !self.menu.is_empty() {
                while self.menu.get(self.menu_idx + 1).is_some_and(|e| e.0 <= elapsed) {
                    self.menu_idx += 1;
                }
                if elapsed <= self.last_menu_ms.saturating_add(1500) {
                    return if self.menu[self.menu_idx].0 <= elapsed {
                        self.menu[self.menu_idx].1
                    } else {
                        PadState::default()
                    };
                }
            }
            // Menu/shader load exceeded recorded menu window: periodically pulse A to advance.
            let over = elapsed.saturating_sub(self.last_menu_ms.saturating_add(1500));
            if over % 3500 < 180 {
                PadState {
                    buttons: A,
                    ..Default::default()
                }
            } else {
                PadState::default()
            }
        }
    }

    enum ScriptMode {
        Record(InputRecorder),
        Replay(InputReplayer),
    }

    static SCRIPT: OnceLock<Option<Mutex<ScriptMode>>> = OnceLock::new();

    fn script() -> Option<&'static Mutex<ScriptMode>> {
        SCRIPT
            .get_or_init(|| {
                if let Some(play_path) = std::env::var_os("VESPER_INPUT_PLAY")
                    && !play_path.is_empty()
                {
                    let p = Path::new(&play_path);
                    match std::fs::read_to_string(p).map_err(|e| e.to_string()).and_then(|s| InputReplayer::parse(&s)) {
                        Ok(replayer) => {
                            tracing::info!(
                                path = %p.display(),
                                menu_events = replayer.menu.len(),
                                play_events = replayer.play.len(),
                                last_play_ms = replayer.last_play_ms,
                                "replaying gameinput stream (VESPER_INPUT_PLAY)"
                            );
                            return Some(Mutex::new(ScriptMode::Replay(replayer)));
                        }
                        Err(e) => {
                            tracing::error!(path = %p.display(), error = %e, "failed to load VESPER_INPUT_PLAY");
                            return None;
                        }
                    }
                }
                if let Some(rec_path) = std::env::var_os("VESPER_INPUT_RECORD")
                    && !rec_path.is_empty()
                {
                    let p = Path::new(&rec_path);
                    match InputRecorder::create(p) {
                        Ok(rec) => {
                            tracing::info!(path = %p.display(), "recording gameinput stream (VESPER_INPUT_RECORD)");
                            return Some(Mutex::new(ScriptMode::Record(rec)));
                        }
                        Err(e) => {
                            tracing::error!(path = %p.display(), error = %e, "failed to create VESPER_INPUT_RECORD");
                            return None;
                        }
                    }
                }
                None
            })
            .as_ref()
    }

    pub(super) fn replay_sample(gameplay_ms: Option<u64>) -> Option<PadState> {
        let m = script()?;
        let mut guard = m.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        match &mut *guard {
            ScriptMode::Replay(replayer) => Some(replayer.sample(gameplay_ms, Instant::now())),
            ScriptMode::Record(_) => None,
        }
    }

    pub(super) fn record_observe(gameplay_ms: Option<u64>, pad: PadState) {
        let Some(m) = script() else {
            return;
        };
        let mut guard = m.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let ScriptMode::Record(recorder) = &mut *guard {
            recorder.observe(gameplay_ms, pad, Instant::now());
        }
    }
}

#[repr(C)]
struct Table<const N: usize>([*const (); N]);
// SAFETY: function addresses only.
unsafe impl<const N: usize> Sync for Table<N> {}

/// The input object; one per hub.
#[repr(C)]
pub struct Object {
    vtable: &'static Table<22>,
    hub: *const Hub,
}

#[repr(C)]
pub struct Device {
    vtable: &'static Table<21>,
    hub: *const Hub,
    index: usize,
    info: DeviceInfo,
}

/// What a device says about itself. The title reads `id` (+0x20); the rest
/// follows the public layout and is zero where we have nothing to say.
#[repr(C)]
#[derive(Default)]
#[allow(dead_code)] // read by title code
struct DeviceInfo {
    size: u32,
    vendor: u16,
    product: u16,
    revision: u16,
    interface: u8,
    collection: u8,
    usage: [u16; 2],
    versions: [u16; 8],
    id: [u8; 32],
    root_id: [u8; 32],
    family: i32,
    capabilities: u32,
    supported_input: u32,
    rumble_motors: u32,
    /// Counts and optional detail pointers.
    rest: [u64; 26],
}

const _: () = assert!(std::mem::offset_of!(DeviceInfo, id) == 0x20);

fn kind(index: usize) -> u32 {
    if index == KEYBOARD {
        KEYBOARD_KIND
    } else {
        GAMEPAD_KIND
    }
}

impl Device {
    fn new(index: usize) -> Device {
        let mut id = [0; 32];
        let tag = b"vesper";
        id[..tag.len()].copy_from_slice(tag);
        id[31] = index as u8 + 1;
        let info = DeviceInfo {
            size: size_of::<DeviceInfo>() as u32,
            id,
            root_id: id,
            supported_input: kind(index),
            // Low and high frequency.
            rumble_motors: if index <= FALLBACK { 0x3 } else { 0 },
            ..Default::default()
        };
        Device {
            vtable: &DEVICE,
            hub: std::ptr::null(),
            index,
            info,
        }
    }

    fn hub(&self) -> &'static Hub {
        // SAFETY: set by `Hub::new`; hubs are never freed.
        unsafe { &*self.hub }
    }
}

#[derive(PartialEq)]
enum Value {
    Pad(PadState),
    Keys(Vec<KeyState>),
}

#[repr(C)]
pub struct Reading {
    vtable: &'static Table<25>,
    refs: AtomicU32,
    device: *const Device,
    sequence: u64,
    timestamp: u64,
    value: Value,
}

impl Reading {
    fn kind(&self) -> u32 {
        match self.value {
            Value::Pad(_) => GAMEPAD_KIND,
            Value::Keys(_) => KEYBOARD_KIND,
        }
    }
}

/// A counted reference to a reading.
struct Ref(NonNull<Reading>);

impl Ref {
    fn new(reading: Reading) -> Ref {
        Ref(NonNull::from(Box::leak(Box::new(reading))))
    }

    /// Another reference, for the title.
    fn share(&self) -> *const Reading {
        reading_add_ref(self.0.as_ptr());
        self.0.as_ptr()
    }
}

impl Deref for Ref {
    type Target = Reading;
    fn deref(&self) -> &Reading {
        // SAFETY: we hold a reference, so it is alive.
        unsafe { self.0.as_ref() }
    }
}

impl Drop for Ref {
    fn drop(&mut self) {
        reading_release(self.0.as_ptr());
    }
}

type DeviceCallback = extern "system" fn(u64, *mut c_void, *const Device, u64, u32, u32);

#[derive(Clone, Copy)]
struct Registration {
    token: u64,
    /// One device's address, or 0 for any.
    device: usize,
    kind: u32,
    status: u32,
    context: usize,
    callback: DeviceCallback,
}

impl Registration {
    fn matches(&self, devices: &[Device; DEVICES], index: usize) -> bool {
        kind(index) & self.kind != 0
            && (self.device == 0 || self.device == &devices[index] as *const Device as usize)
    }

    fn event(&self, device: usize, timestamp: u64, current: u32, previous: u32) -> Event {
        Event {
            registration: *self,
            device,
            timestamp,
            current,
            previous,
        }
    }
}

struct Event {
    registration: Registration,
    device: usize,
    timestamp: u64,
    current: u32,
    previous: u32,
}

#[derive(Default)]
struct Slot {
    connected: bool,
    sequence: u64,
    history: VecDeque<Ref>,
}

struct State {
    slots: [Slot; DEVICES],
    callbacks: Vec<Registration>,
    /// Asynchronous enumerations, delivered by the next poll.
    pending: Vec<Event>,
    /// Device callbacks running now: token and thread.
    running: Vec<(u64, ThreadId)>,
}

pub struct Hub {
    object: Object,
    devices: [Device; DEVICES],
    /// Apart from the state: XInput can be slow, and the title reads
    /// readings every frame.
    source: Mutex<Box<dyn Source>>,
    /// The title sees one pad ([`one_pad`]).
    one_pad: bool,
    state: Mutex<State>,
    /// A device callback returned.
    returned: Condvar,
}

fn lock<T: ?Sized>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

// SAFETY: the back pointers are set before the hub is shared and never
// change; what changes sits behind the mutex or is atomic.
unsafe impl Send for Hub {}
// SAFETY: as above.
unsafe impl Sync for Hub {}

static START: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Microseconds, the clock of every timestamp we hand out.
fn now() -> u64 {
    START.elapsed().as_micros() as u64
}

impl Hub {
    fn new(source: Box<dyn Source>, one_pad: bool) -> &'static Hub {
        let hub = Box::into_raw(Box::new(Hub {
            object: Object {
                vtable: &INPUT,
                hub: std::ptr::null(),
            },
            devices: std::array::from_fn(Device::new),
            source: Mutex::new(source),
            one_pad,
            state: Mutex::new(State {
                slots: Default::default(),
                callbacks: Vec::new(),
                pending: Vec::new(),
                running: Vec::new(),
            }),
            returned: Condvar::new(),
        }));
        // SAFETY: just allocated and never freed; nothing else sees it yet.
        unsafe {
            (*hub).object.hub = hub;
            for device in &mut (*hub).devices {
                device.hub = hub;
            }
            &*hub
        }
    }

    /// A hub over the host's input, polled from now on.
    fn start(source: Box<dyn Source>) -> &'static Hub {
        let hub = Hub::new(source, one_pad());
        hub.poll();
        std::thread::spawn(move || {
            loop {
                std::thread::sleep(POLL);
                hub.poll();
            }
        });
        hub
    }

    fn state(&self) -> MutexGuard<'_, State> {
        lock(&self.state)
    }

    /// Reads the host once; device callbacks run on the calling thread.
    fn poll(&self) {
        let gameplay_ms = vesper_gpu::gameplay_elapsed_ms();
        let (pads, keys, mouse) = if let Some(pad) = bench_pad_sample() {
            let pads = [(!self.one_pad).then_some(pad), None, None, None];
            (pads, Vec::new(), pad)
        } else if let Some(pad) = script::replay_sample(gameplay_ms) {
            let pads = [(!self.one_pad).then_some(pad), None, None, None];
            (pads, Vec::new(), pad)
        } else {
            let mut source = lock(&self.source);
            let pads: [_; PADS] = std::array::from_fn(|slot| source.pad(slot));
            let keys = source.keys();
            let stand_in_active = self.one_pad || pads.iter().all(Option::is_none);
            let mouse = source.mouse_pad(stand_in_active);
            let stand_in = merged(fallback(&keys), mouse);
            let recorded_pad = pads.into_iter().flatten().fold(stand_in, merged);
            script::record_observe(gameplay_ms, recorded_pad);
            (pads, keys, mouse)
        };
        let events = self
            .state()
            .poll(&self.devices, self.one_pad, pads, keys, mouse);
        self.deliver(events);
    }

    /// Runs callbacks, never under our lock: they call back into us. One
    /// unregistered since the event was taken does not run, and
    /// `UnregisterCallback` waits for one that runs.
    fn deliver(&self, events: Vec<Event>) {
        let me = std::thread::current().id();
        for e in events {
            let r = e.registration;
            {
                let mut state = self.state();
                if !state.callbacks.iter().any(|c| c.token == r.token) {
                    continue;
                }
                state.running.push((r.token, me));
            }
            (r.callback)(
                r.token,
                r.context as *mut c_void,
                &self.devices[e.device],
                e.timestamp,
                e.current,
                e.previous,
            );
            let mut state = self.state();
            if let Some(i) = state.running.iter().position(|&x| x == (r.token, me)) {
                state.running.swap_remove(i);
            }
            self.returned.notify_all();
        }
    }

    fn index(&self, device: *const Device) -> Option<usize> {
        self.devices.iter().position(|d| std::ptr::eq(d, device))
    }
}

impl State {
    fn poll(
        &mut self,
        devices: &[Device; DEVICES],
        one_pad: bool,
        pads: [Option<PadState>; PADS],
        keys: Vec<KeyState>,
        mouse: PadState,
    ) -> Vec<Event> {
        let now = now();
        let mut events = std::mem::take(&mut self.pending);
        let stand_in = merged(fallback(&keys), mouse);
        if one_pad {
            let pad = pads.into_iter().flatten().fold(stand_in, merged);
            self.update(devices, FALLBACK, Some(Value::Pad(pad)), now, &mut events);
            self.update(devices, KEYBOARD, Some(Value::Keys(keys)), now, &mut events);
            return events;
        }
        let any_pad = pads.iter().any(Option::is_some);
        for (slot, pad) in pads.into_iter().enumerate() {
            self.update(devices, slot, pad.map(Value::Pad), now, &mut events);
        }
        let fallback = (!any_pad).then_some(Value::Pad(stand_in));
        self.update(devices, FALLBACK, fallback, now, &mut events);
        self.update(devices, KEYBOARD, Some(Value::Keys(keys)), now, &mut events);
        events
    }

    /// Records a device's state: a reading when it changed, callbacks when
    /// the device came or went.
    fn update(
        &mut self,
        devices: &[Device; DEVICES],
        index: usize,
        value: Option<Value>,
        now: u64,
        events: &mut Vec<Event>,
    ) {
        let slot = &mut self.slots[index];
        let was = slot.connected;
        slot.connected = value.is_some();
        if let Some(value) = value
            && (!was || slot.history.back().is_none_or(|r| r.value != value))
        {
            slot.sequence += 1;
            if slot.history.len() == HISTORY {
                slot.history.pop_front();
            }
            slot.history.push_back(Ref::new(Reading {
                vtable: &READING,
                refs: AtomicU32::new(1),
                device: &devices[index],
                sequence: slot.sequence,
                timestamp: now,
                value,
            }));
        }
        if was != slot.connected {
            tracing::info!(device = index, connected = !was, "input device");
            let (current, previous) = if was {
                (0, STATUS_CONNECTED)
            } else {
                (STATUS_CONNECTED, 0)
            };
            events.extend(
                self.callbacks
                    .iter()
                    .filter(|r| r.matches(devices, index) && r.status & STATUS_CONNECTED != 0)
                    .map(|r| r.event(index, now, current, previous)),
            );
        }
    }
}

#[cfg(windows)]
fn host() -> Box<dyn Source> {
    Box::new(host::Host::default())
}

#[cfg(not(windows))]
fn host() -> Box<dyn Source> {
    struct Nothing;
    impl Source for Nothing {
        fn pad(&mut self, _: usize) -> Option<PadState> {
            None
        }
        fn keys(&mut self) -> Vec<KeyState> {
            Vec::new()
        }
        fn rumble(&mut self, _: usize, _: u16, _: u16) {}
    }
    Box::new(Nothing)
}

static HUB: LazyLock<&'static Hub> = LazyLock::new(|| Hub::start(host()));

type This = *const Object;
type Out = *mut *const c_void;

/// The DLL's only export (ordinal 1): the input object, static and shared.
pub extern "system" fn GameInputCreate(out: *mut This) -> HRESULT {
    tracing::info!("GameInputCreate");
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes room for a pointer.
    unsafe { out.write(&HUB.object) };
    S_OK
}

fn hub(this: This) -> &'static Hub {
    // SAFETY: `this` is a hub's object; hubs are never freed.
    unsafe { &*(*this).hub }
}

/// Clears a COM out pointer and returns `hr`.
fn fail(out: Out, hr: HRESULT) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(std::ptr::null()) };
    }
    hr
}

/// Gives the title a reference to `reading`, or fails as with none.
fn hand(out: Out, reading: Option<&Ref>) -> HRESULT {
    match reading {
        _ if out.is_null() => E_INVALIDARG,
        Some(reading) => {
            // SAFETY: checked non-null; the title passes room for a pointer.
            unsafe { out.write(reading.share().cast()) };
            S_OK
        }
        None => fail(out, READING_NOT_FOUND),
    }
}

extern "system" fn no_interface(_: *const c_void, _iid: *const c_void, out: Out) -> HRESULT {
    tracing::warn!("input QueryInterface not implemented");
    fail(out, E_NOINTERFACE)
}
/// The input object and devices live as long as the process.
extern "system" fn add_ref(_: *const c_void) -> u32 {
    1
}

extern "system" fn timestamp(_: This) -> u64 {
    now()
}

extern "system" fn current_reading(
    this: This,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    let hub = hub(this);
    let state = hub.state();
    let newest = |i: usize| {
        state.slots[i]
            .history
            .back()
            .filter(|r| r.kind() & kind != 0)
    };
    let found = if device.is_null() {
        (0..DEVICES)
            .filter(|&i| state.slots[i].connected)
            .filter_map(newest)
            .max_by_key(|r| r.timestamp)
    } else {
        match hub.index(device) {
            None => return fail(out, E_INVALIDARG),
            Some(i) if !state.slots[i].connected => return fail(out, DEVICE_DISCONNECTED),
            Some(i) => newest(i),
        }
    };
    tracing::trace!(
        kind = format_args!("{kind:#x}"),
        device = ?hub.index(device),
        sequence = found.map(|r| r.sequence),
        "current reading"
    );
    hand(out, found)
}

/// The reading after (`forward`) or before `reference` on its device.
fn relative(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
    forward: bool,
) -> HRESULT {
    if reference.is_null() {
        return fail(out, E_INVALIDARG);
    }
    let hub = hub(this);
    // SAFETY: a reading we handed out and the title still holds.
    let reference = unsafe { &*reference };
    // shortcut: with no device given only the reference's device is walked,
    // not every device's readings in time order; the title walks
    // only keyboard readings (one device) and the current pad's previous one.
    let Some(index) = hub.index(reference.device) else {
        return fail(out, E_INVALIDARG);
    };
    if !device.is_null() && !std::ptr::eq(device, reference.device) {
        return fail(out, E_INVALIDARG);
    }
    let state = hub.state();
    let history = &state.slots[index].history;
    if history
        .front()
        .is_none_or(|oldest| reference.sequence < oldest.sequence)
    {
        return fail(out, REFERENCE_TOO_OLD);
    }
    let wanted = |r: &&Ref| r.kind() & kind != 0;
    let found = if forward {
        history
            .iter()
            .filter(|r| r.sequence > reference.sequence)
            .find(wanted)
    } else {
        history
            .iter()
            .rev()
            .filter(|r| r.sequence < reference.sequence)
            .find(wanted)
    };
    hand(out, found)
}
extern "system" fn next_reading(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    relative(this, reference, kind, device, out, true)
}
extern "system" fn previous_reading(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    relative(this, reference, kind, device, out, false)
}
/// The device's reading at `time`, among those still kept.
extern "system" fn temporal_reading(
    this: This,
    time: u64,
    device: *const Device,
    out: Out,
) -> HRESULT {
    let hub = hub(this);
    let Some(index) = hub.index(device) else {
        return fail(out, E_INVALIDARG);
    };
    let state = hub.state();
    let history = &state.slots[index].history;
    hand(out, history.iter().rev().find(|r| r.timestamp <= time))
}

static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);

fn token(out: *mut u64) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(NEXT_TOKEN.fetch_add(1, Ordering::Relaxed)) };
    }
    S_OK
}

// shortcut: reading callbacks never run; the title registers none
// (it polls).
extern "system" fn register_reading(
    _: This,
    _device: *const c_void,
    _kind: u32,
    _threshold: f32,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    tracing::warn!("input reading callbacks are never called");
    token(out)
}

/// Device callbacks run on our poll thread when a device comes or goes.
/// Enumeration reports the devices already there: blocking on the caller's
/// thread before we return (the title registers holding a lock its callback
/// takes again), asynchronous on the next poll.
extern "system" fn register_device(
    this: This,
    device: *const Device,
    kind: u32,
    status: u32,
    enumeration: u32,
    context: *mut c_void,
    callback: Option<DeviceCallback>,
    out: *mut u64,
) -> HRESULT {
    let Some(callback) = callback else {
        return E_INVALIDARG;
    };
    let hub = hub(this);
    let registration = Registration {
        token: NEXT_TOKEN.fetch_add(1, Ordering::Relaxed),
        device: device as usize,
        kind,
        status,
        context: context as usize,
        callback,
    };
    let mut found = Vec::new();
    {
        let mut state = hub.state();
        if enumeration != 0 && status & STATUS_CONNECTED != 0 {
            let now = now();
            found = (0..DEVICES)
                .filter(|&i| state.slots[i].connected && registration.matches(&hub.devices, i))
                .map(|i| registration.event(i, now, STATUS_CONNECTED, 0))
                .collect();
        }
        tracing::info!(
            kind = format_args!("{kind:#x}"),
            enumeration,
            devices = found.len(),
            "input device callback"
        );
        state.callbacks.push(registration);
        if enumeration == ASYNC_ENUMERATION {
            state.pending.append(&mut found);
        }
    }
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(registration.token) };
    }
    hub.deliver(found);
    S_OK
}
/// Guide button and keyboard layout callbacks: neither ever changes here.
extern "system" fn register_other(
    _: This,
    _device: *const c_void,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    token(out)
}

fn forget(this: This, token: u64) {
    let mut state = hub(this).state();
    state.callbacks.retain(|r| r.token != token);
    state.pending.retain(|e| e.registration.token != token);
}
extern "system" fn stop_callback(this: This, token: u64) {
    forget(this, token);
}
/// Stops the callback, then waits up to `timeout` µs for a call of it that
/// is running; false on time-out, or from inside that callback (it cannot
/// wait for itself), as documented. Either way it is never called again.
extern "system" fn unregister_callback(this: This, token: u64, timeout: u64) -> bool {
    forget(this, token);
    let hub = hub(this);
    let me = std::thread::current().id();
    let deadline = Instant::now().checked_add(Duration::from_micros(timeout));
    let mut state = hub.state();
    loop {
        let running = state.running.iter().filter(|r| r.0 == token);
        if running.clone().any(|r| r.1 == me) {
            return false;
        }
        if running.count() == 0 {
            return true;
        }
        state = match deadline {
            None => hub.returned.wait(state).unwrap_or_else(PoisonError::into_inner),
            Some(deadline) => {
                let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                    return false;
                };
                let waited = hub.returned.wait_timeout(state, left);
                waited.unwrap_or_else(PoisonError::into_inner).0
            }
        };
    }
}

/// Dispatcher and aggregate device: no title of ours asks for them.
extern "system" fn create_dispatcher(_: This, out: Out) -> HRESULT {
    tracing::warn!("input dispatcher not implemented");
    fail(out, E_NOTIMPL)
}
extern "system" fn create_aggregate(_: This, _kind: u32, out: Out) -> HRESULT {
    tracing::warn!("aggregate input device not implemented");
    fail(out, E_NOTIMPL)
}
extern "system" fn find_by_id(this: This, id: *const [u8; 32], out: Out) -> HRESULT {
    if id.is_null() || out.is_null() {
        return fail(out, E_INVALIDARG);
    }
    // SAFETY: checked non-null; the title passes a device id.
    let id = unsafe { &*id };
    match hub(this).devices.iter().find(|d| d.info.id == *id) {
        Some(device) => {
            // SAFETY: checked non-null.
            unsafe { out.write((device as *const Device).cast()) };
            S_OK
        }
        None => fail(out, DEVICE_NOT_FOUND),
    }
}
/// Lookup by object, platform handle or platform string: our devices have
/// none of these.
extern "system" fn find_device(_: This, _value: *const c_void, out: Out) -> HRESULT {
    fail(out, DEVICE_NOT_FOUND)
}
extern "system" fn enable_oem_device(
    _: This,
    _vendor: u16,
    _product: u16,
    _interface: u8,
    _collection: u8,
) -> HRESULT {
    S_OK
}
extern "system" fn set_focus_policy(_: This, _policy: u32) {}

static INPUT: Table<22> = Table([
    no_interface as *const (),        // 0x00
    add_ref as *const (),             // 0x08 AddRef
    add_ref as *const (),             // 0x10 Release
    timestamp as *const (),           // 0x18
    current_reading as *const (),     // 0x20
    next_reading as *const (),        // 0x28
    previous_reading as *const (),    // 0x30
    temporal_reading as *const (),    // 0x38
    register_reading as *const (),    // 0x40
    register_device as *const (),     // 0x48
    register_other as *const (),      // 0x50 guide button
    register_other as *const (),      // 0x58 keyboard layout
    stop_callback as *const (),       // 0x60
    unregister_callback as *const (), // 0x68
    create_dispatcher as *const (),   // 0x70
    create_aggregate as *const (),    // 0x78
    find_by_id as *const (),          // 0x80
    find_device as *const (),         // 0x88 by object
    find_device as *const (),         // 0x90 by platform handle
    find_device as *const (),         // 0x98 by platform string
    enable_oem_device as *const (),   // 0xa0
    set_focus_policy as *const (),    // 0xa8
]);

extern "system" fn device_info(this: *const Device) -> *const DeviceInfo {
    // SAFETY: one of our devices.
    unsafe { &(*this).info }
}
extern "system" fn device_status(this: *const Device) -> u32 {
    // SAFETY: one of our devices.
    let device = unsafe { &*this };
    if device.hub().state().slots[device.index].connected {
        STATUS_CONNECTED
    } else {
        0
    }
}
// shortcut: trigger motors are dropped (XInput has none). The host API that
// drives them without a redistributable is Windows.Gaming.Input (WinRT
// `Gamepad.Vibration`), which needs WinRT bindings this crate lacks outside
// diagnostics builds; the title sends trigger levels in slot 0x50.
extern "system" fn set_rumble(this: *const Device, params: *const [f32; 4]) {
    // SAFETY: one of our devices.
    let device = unsafe { &*this };
    let one_pad = device.hub().one_pad;
    if device.index >= PADS && !(one_pad && device.index == FALLBACK) {
        return;
    }
    let [low, high, ..] = if params.is_null() {
        [0.0; 4]
    } else {
        // SAFETY: checked non-null; four motor levels.
        unsafe { *params }
    };
    let speed = |level: f32| (level.clamp(0.0, 1.0) * f32::from(u16::MAX)) as u16;
    let mut source = lock(&device.hub().source);
    if one_pad {
        // The one pad is every host pad.
        for slot in 0..PADS {
            if source.pad(slot).is_some() {
                source.rumble(slot, speed(low), speed(high));
            }
        }
    } else {
        source.rumble(device.index, speed(low), speed(high));
    }
}
extern "system" fn unsupported<const SLOT: usize>(_: *const c_void) -> HRESULT {
    tracing::warn!(
        slot = format_args!("{SLOT:#x}"),
        "input device method not implemented"
    );
    E_NOTIMPL
}

static DEVICE: Table<21> = Table([
    no_interface as *const (),        // 0x00
    add_ref as *const (),             // 0x08 AddRef
    add_ref as *const (),             // 0x10 Release
    device_info as *const (),         // 0x18
    device_status as *const (),       // 0x20
    unsupported::<0x28> as *const (), // battery
    unsupported::<0x30> as *const (), // force feedback
    unsupported::<0x38> as *const (), //
    unsupported::<0x40> as *const (), //
    unsupported::<0x48> as *const (), // haptics
    set_rumble as *const (),          // 0x50
    unsupported::<0x58> as *const (), // input synchronization
    unsupported::<0x60> as *const (), //
    unsupported::<0x68> as *const (), // power off
    unsupported::<0x70> as *const (), // raw device access
    unsupported::<0x78> as *const (), //
    unsupported::<0x80> as *const (), //
    unsupported::<0x88> as *const (), //
    unsupported::<0x90> as *const (), //
    unsupported::<0x98> as *const (), //
    unsupported::<0xa0> as *const (), //
]);

fn reading<'a>(this: *const Reading) -> &'a Reading {
    // SAFETY: a reading we handed out and the title still holds.
    unsafe { &*this }
}
extern "system" fn reading_add_ref(this: *const Reading) -> u32 {
    reading(this).refs.fetch_add(1, Ordering::Relaxed) + 1
}
extern "system" fn reading_release(this: *const Reading) -> u32 {
    let left = reading(this).refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference is gone; `Ref::new` boxed it.
        drop(unsafe { Box::from_raw(this.cast_mut()) });
    }
    left
}
extern "system" fn input_kind(this: *const Reading) -> u32 {
    reading(this).kind()
}
extern "system" fn sequence_number(this: *const Reading, kind: u32) -> u64 {
    let reading = reading(this);
    if reading.kind() & kind != 0 {
        reading.sequence
    } else {
        0
    }
}
extern "system" fn reading_timestamp(this: *const Reading) -> u64 {
    reading(this).timestamp
}
extern "system" fn reading_device(this: *const Reading, out: *mut *const Device) {
    if !out.is_null() {
        // SAFETY: checked non-null; devices need no reference.
        unsafe { out.write(reading(this).device) };
    }
}
extern "system" fn key_count(this: *const Reading) -> u32 {
    match &reading(this).value {
        Value::Keys(keys) => keys.len() as u32,
        Value::Pad(_) => 0,
    }
}
extern "system" fn key_state(this: *const Reading, count: u32, out: *mut KeyState) -> u32 {
    let Value::Keys(keys) = &reading(this).value else {
        return 0;
    };
    if out.is_null() {
        return 0;
    }
    let n = keys.len().min(count as usize);
    // SAFETY: the title passes room for `count` keys.
    unsafe { std::ptr::copy_nonoverlapping(keys.as_ptr(), out, n) };
    n as u32
}
extern "system" fn gamepad_state(this: *const Reading, out: *mut PadState) -> bool {
    match &reading(this).value {
        Value::Pad(state) if !out.is_null() => {
            // SAFETY: checked non-null.
            unsafe { out.write(*state) };
            true
        }
        _ => false,
    }
}
/// Kinds our devices do not have: no count, no state.
extern "system" fn nothing(_: *const c_void) -> usize {
    0
}

static READING: Table<25> = Table([
    no_interface as *const (),      // 0x00
    reading_add_ref as *const (),   // 0x08
    reading_release as *const (),   // 0x10
    input_kind as *const (),        // 0x18
    sequence_number as *const (),   // 0x20
    reading_timestamp as *const (), // 0x28
    reading_device as *const (),    // 0x30
    nothing as *const (),           // 0x38 raw report
    nothing as *const (),           // 0x40 controller axes, buttons, switches
    nothing as *const (),           // 0x48
    nothing as *const (),           // 0x50
    nothing as *const (),           // 0x58
    nothing as *const (),           // 0x60
    nothing as *const (),           // 0x68
    key_count as *const (),         // 0x70
    key_state as *const (),         // 0x78
    nothing as *const (),           // 0x80 mouse
    nothing as *const (),           // 0x88 touch
    nothing as *const (),           // 0x90
    nothing as *const (),           // 0x98 motion
    nothing as *const (),           // 0xa0 arcade stick
    nothing as *const (),           // 0xa8 flight stick
    gamepad_state as *const (),     // 0xb0
    nothing as *const (),           // 0xb8 racing wheel
    nothing as *const (),           // 0xc0 UI navigation
]);

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "gameinput",
        dlls: &["gameinput.dll"],
        // Titles import it by ordinal only.
        exports: vec![HleExport {
            name: "#1",
            address: GameInputCreate as *const () as usize,
        }],
    }
}

/// Host input: XInput pads, the keyboard while our process has focus.
#[cfg(windows)]
mod host {
    use std::time::{Duration, Instant};

    use windows_sys::Win32::Foundation::{HWND, POINT, RECT};
    use windows_sys::Win32::System::Threading::GetCurrentProcessId;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        GetAsyncKeyState, MAPVK_VK_TO_VSC_EX, MapVirtualKeyW,
    };
    use windows_sys::Win32::UI::Input::XboxController::{
        XINPUT_GAMEPAD, XINPUT_GAMEPAD_A, XINPUT_GAMEPAD_B, XINPUT_GAMEPAD_BACK,
        XINPUT_GAMEPAD_DPAD_DOWN, XINPUT_GAMEPAD_DPAD_LEFT, XINPUT_GAMEPAD_DPAD_RIGHT,
        XINPUT_GAMEPAD_DPAD_UP, XINPUT_GAMEPAD_LEFT_SHOULDER, XINPUT_GAMEPAD_LEFT_THUMB,
        XINPUT_GAMEPAD_RIGHT_SHOULDER, XINPUT_GAMEPAD_RIGHT_THUMB, XINPUT_GAMEPAD_START,
        XINPUT_GAMEPAD_X, XINPUT_GAMEPAD_Y, XINPUT_STATE, XINPUT_VIBRATION, XInputGetState,
        XInputSetState,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        ClipCursor, GetCursorPos, GetForegroundWindow, GetWindowInfo, GetWindowThreadProcessId,
        HTCLIENT, PostMessageW, SetCursorPos, WINDOWINFO, WM_MOUSEMOVE, WM_SETCURSOR,
    };

    use super::*;

    /// Asking XInput about an empty slot is slow; look again this often.
    const EMPTY_SLOT_RECHECK: Duration = Duration::from_secs(1);

    const BUTTONS: [(u16, u32); 14] = [
        (XINPUT_GAMEPAD_START, MENU),
        (XINPUT_GAMEPAD_BACK, VIEW),
        (XINPUT_GAMEPAD_A, A),
        (XINPUT_GAMEPAD_B, B),
        (XINPUT_GAMEPAD_X, X),
        (XINPUT_GAMEPAD_Y, Y),
        (XINPUT_GAMEPAD_DPAD_UP, UP),
        (XINPUT_GAMEPAD_DPAD_DOWN, DOWN),
        (XINPUT_GAMEPAD_DPAD_LEFT, LEFT),
        (XINPUT_GAMEPAD_DPAD_RIGHT, RIGHT),
        (XINPUT_GAMEPAD_LEFT_SHOULDER, LEFT_SHOULDER),
        (XINPUT_GAMEPAD_RIGHT_SHOULDER, RIGHT_SHOULDER),
        (XINPUT_GAMEPAD_LEFT_THUMB, LEFT_STICK),
        (XINPUT_GAMEPAD_RIGHT_THUMB, RIGHT_STICK),
    ];

    /// Raw values, no dead zone: titles apply their own.
    pub(super) fn convert(pad: &XINPUT_GAMEPAD) -> PadState {
        let stick = |v: i16| (f32::from(v) / 32767.0).max(-1.0);
        PadState {
            buttons: BUTTONS
                .iter()
                .filter(|(host, _)| pad.wButtons & host != 0)
                .fold(0, |all, (_, bit)| all | bit),
            left_trigger: f32::from(pad.bLeftTrigger) / 255.0,
            right_trigger: f32::from(pad.bRightTrigger) / 255.0,
            left_x: stick(pad.sThumbLX),
            left_y: stick(pad.sThumbLY),
            right_x: stick(pad.sThumbRX),
            right_y: stick(pad.sThumbRY),
        }
    }

    #[derive(Default)]
    pub(super) struct Host {
        empty_until: [Option<Instant>; PADS],
        mouse_locked: bool,
        relock_after_menu: bool,
        just_locked: bool,
        toggle_was_down: bool,
        anchor: (i32, i32),
        mouse_last_poll: Option<Instant>,
        mouse_look: MouseLook,
        mouse_buttons: MouseButtonGuard<5>,
    }

    impl Drop for Host {
        fn drop(&mut self) {
            if self.mouse_locked {
                vesper_gpu::live_controls::set_cursor_locked(false);
                // SAFETY: restore unconfined desktop cursor if host tears down while locked.
                unsafe { ClipCursor(std::ptr::null()) };
            }
        }
    }

    impl Host {
        fn set_mouse_locked(&mut self, locked: bool, hwnd: Option<HWND>) {
            let _ = crate::modules::lifecycle::take_raw_mouse_delta();
            if self.mouse_locked == locked {
                vesper_gpu::live_controls::set_cursor_locked(locked);
                return;
            }
            self.mouse_locked = locked;
            vesper_gpu::live_controls::set_cursor_locked(locked);
            if locked {
                if let Some((l, t, r, b)) = hwnd.and_then(client_rect_screen) {
                    let clip = RECT {
                        left: l + 8,
                        top: t + 8,
                        right: r - 8,
                        bottom: b - 8,
                    };
                    // SAFETY: confines cursor inside active foreground game client while locked.
                    unsafe { ClipCursor(&clip) };
                }
            } else {
                // SAFETY: releases cursor confinement immediately on unlock.
                unsafe { ClipCursor(std::ptr::null()) };
            }
            if let Some(hwnd) = hwnd {
                // Prompt the window's UI thread to run WM_SETCURSOR right away
                // so the cursor hides/reappears the instant `F2`/`Esc`/`P`
                // is pressed, even before moving the mouse.
                let lparam = (HTCLIENT as isize) | ((WM_MOUSEMOVE as isize) << 16);
                // SAFETY: asynchronous post to our own process's foreground window.
                unsafe {
                    let _ = PostMessageW(hwnd, WM_SETCURSOR, hwnd as usize, lparam);
                }
            }
        }

        fn disarm_mouse(&mut self, hwnd: Option<HWND>, reason: &'static str) {
            if self.mouse_locked {
                self.set_mouse_locked(false, hwnd);
                tracing::info!(reason, "mouse look unlocked");
            }
            self.just_locked = false;
            self.mouse_look.reset();
            self.mouse_last_poll = None;
            self.toggle_was_down = false;
            self.mouse_buttons.reset();
        }
    }

    impl Source for Host {
        fn pad(&mut self, slot: usize) -> Option<PadState> {
            if self.empty_until[slot].is_some_and(|until| Instant::now() < until) {
                return None;
            }
            let mut state = XINPUT_STATE::default();
            // SAFETY: room for the state.
            if unsafe { XInputGetState(slot as u32, &mut state) } != 0 {
                self.empty_until[slot] = Some(Instant::now() + EMPTY_SLOT_RECHECK);
                return None;
            }
            self.empty_until[slot] = None;
            #[allow(unused_mut)]
            let mut pad = convert(&state.Gamepad);
            // The scripted keys (`VESPER_KEYS`) also press the first
            // pad's buttons, by the stand-in pad's table: with a real pad
            // connected the stand-in is not there, and a title that listens
            // to the pad (the title's start screen) saw nothing.
            if slot == 0 {
                for vk in scripted() {
                    if let Some(&(_, button)) = super::FALLBACK_BUTTONS.iter().find(|(key, _)| *key == vk) {
                        pad.buttons |= button;
                    }
                }
            }
            Some(pad)
        }

        fn keys(&mut self) -> Vec<KeyState> {
            if vesper_gpu::live_controls::menu_open() {
                return Vec::new();
            }
            let mut down = scripted();
            if focused() {
                // Left/right modifier keys only, as devices report them; no
                // mouse buttons (below 0x08).
                let held: Vec<u8> = (0x08..=0xFE_u8)
                    .filter(|vk| !(0x10..=0x12).contains(vk) && !down.contains(vk))
                    // SAFETY: plain queries.
                    .filter(|&vk| unsafe { GetAsyncKeyState(i32::from(vk)) } < 0)
                    .collect();
                down.extend(held);
            }
            down.into_iter()
                .map(|vk| KeyState {
                    // SAFETY: plain query.
                    scan_code: unsafe { MapVirtualKeyW(u32::from(vk), MAPVK_VK_TO_VSC_EX) },
                    virtual_key: vk,
                    // shortcut: no characters (code point 0);
                    // the title reads scan codes and virtual keys only.
                    ..Default::default()
                })
                .collect()
        }

        fn rumble(&mut self, slot: usize, low: u16, high: u16) {
            let speeds = XINPUT_VIBRATION {
                wLeftMotorSpeed: low,
                wRightMotorSpeed: high,
            };
            // SAFETY: a valid vibration; an empty slot just fails.
            unsafe { XInputSetState(slot as u32, &speeds) };
        }

        fn mouse_pad(&mut self, active: bool) -> PadState {
            if vesper_gpu::live_controls::menu_open() {
                if self.mouse_locked {
                    self.relock_after_menu = true;
                }
                self.disarm_mouse(foreground_window(), "menu open");
                return PadState::default();
            }
            if !pc_kbm() || !active {
                self.relock_after_menu = false;
                self.disarm_mouse(foreground_window(), "stand-in inactive");
                return PadState::default();
            }
            let Some(hwnd) = foreground_window() else {
                self.relock_after_menu = false;
                self.disarm_mouse(None, "focus lost");
                return PadState::default();
            };

            // Ensure the dedicated HWND_MESSAGE Raw Input mouse sink is running so
            // hardware mouse deltas arrive at native polling rate regardless of HWND owner.
            crate::modules::lifecycle::ensure_raw_input_sink();

            // Automatically restore mouse-look capture after closing the Vesper `~` menu
            // (e.g. right after adjusting the live Mouse Sensitivity slider).
            if self.relock_after_menu && !self.mouse_locked {
                self.relock_after_menu = false;
                self.set_mouse_locked(true, Some(hwnd));
                self.just_locked = true;
                self.mouse_look.reset();
                tracing::info!("mouse look re-locked after menu closed");
            }

            let key_down = |vk: i32| {
                // SAFETY: plain async key state query.
                unsafe { GetAsyncKeyState(vk) < 0 }
            };

            // Toggle mouse-look lock with F2 (0x71); `~` (VK_OEM_3) opens the Vesper Menu.
            let toggle_down = key_down(0x71);
            if toggle_down && !self.toggle_was_down {
                let next = !self.mouse_locked;
                self.relock_after_menu = false;
                self.set_mouse_locked(next, Some(hwnd));
                self.just_locked = next;
                self.mouse_look.reset();
                tracing::info!(locked = next, "mouse look toggled");
            }
            self.toggle_was_down = toggle_down;

            // Esc (0x1B) or P opens the pause menu and frees the mouse so the
            // user is never trapped in mouse-look mode.
            if self.mouse_locked && (key_down(0x1B) || key_down(i32::from(b'P'))) {
                self.relock_after_menu = false;
                self.set_mouse_locked(false, Some(hwnd));
                self.just_locked = false;
                self.mouse_look.reset();
                tracing::info!("mouse look unlocked (menu key)");
            }

            let Some((c_left, c_top, c_right, c_bottom)) = client_rect_screen(hwnd) else {
                self.disarm_mouse(Some(hwnd), "client unavailable");
                return PadState::default();
            };
            let mut pos = POINT::default();
            // SAFETY: valid pointer to our initialized POINT.
            if unsafe { GetCursorPos(&mut pos) } == 0 {
                self.disarm_mouse(Some(hwnd), "cursor query failed");
                return PadState::default();
            }

            let now = Instant::now();
            let dt = self
                .mouse_last_poll
                .replace(now)
                .map_or(POLL, |prev| now.saturating_duration_since(prev));

            let frame_hook = vesper_gpu::live_controls::frame_mouse_hook_active();
            let (right_x, right_y) = if self.mouse_locked && !cursor_locked() {
                self.set_mouse_locked(false, Some(hwnd));
                self.just_locked = false;
                self.mouse_look.reset();
                (0.0, 0.0)
            } else if self.mouse_locked && frame_hook {
                // Frame-synchronized native camera hook (`vesper_loader::mouse_look`) owns
                // raw mouse deltas directly on the title's per-frame pad/camera update.
                // Here we only maintain cursor confinement/recentering (plus GetCursorPos
                // fallback injection if Raw Input registration failed).
                let cx = c_left + (c_right - c_left) / 2;
                let cy = c_top + (c_bottom - c_top) / 2;
                if self.just_locked {
                    self.just_locked = false;
                    let _ = crate::modules::lifecycle::take_raw_mouse_delta();
                    if let Some(anchor) = recenter_cursor(cx, cy) {
                        self.anchor = anchor;
                    } else {
                        self.set_mouse_locked(false, Some(hwnd));
                        self.mouse_look.reset();
                        tracing::warn!("mouse look unlocked (cursor warp failed)");
                    }
                } else if crate::modules::lifecycle::raw_input_ready() {
                    if (pos.x - cx).abs() > 32 || (pos.y - cy).abs() > 32 {
                        let _ = recenter_cursor(cx, cy);
                    }
                } else {
                    let dx = pos.x - self.anchor.0;
                    let dy = pos.y - self.anchor.1;
                    if dx != 0 || dy != 0 {
                        if let Some(anchor) = recenter_cursor(cx, cy) {
                            self.anchor = anchor;
                            vesper_gpu::live_controls::push_raw_mouse_delta(dx, dy);
                        } else {
                            self.set_mouse_locked(false, Some(hwnd));
                            self.mouse_look.reset();
                            tracing::warn!("mouse look unlocked (cursor warp failed)");
                        }
                    }
                }
                (0.0, 0.0)
            } else if self.mouse_locked {
                let (raw_dx, raw_dy) = crate::modules::lifecycle::take_raw_mouse_delta();
                let cx = c_left + (c_right - c_left) / 2;
                let cy = c_top + (c_bottom - c_top) / 2;
                let (dx, dy) = if self.just_locked {
                    self.just_locked = false;
                    if let Some(anchor) = recenter_cursor(cx, cy) {
                        self.anchor = anchor;
                    } else {
                        self.set_mouse_locked(false, Some(hwnd));
                        self.mouse_look.reset();
                        tracing::warn!("mouse look unlocked (cursor warp failed)");
                    }
                    (0, 0)
                } else if crate::modules::lifecycle::raw_input_ready() {
                    if (pos.x - cx).abs() > 32 || (pos.y - cy).abs() > 32 {
                        let _ = recenter_cursor(cx, cy);
                    }
                    (raw_dx, raw_dy)
                } else {
                    let dx = pos.x - self.anchor.0;
                    let dy = pos.y - self.anchor.1;
                    if dx != 0 || dy != 0 {
                        if let Some(anchor) = recenter_cursor(cx, cy) {
                            self.anchor = anchor;
                            (dx, dy)
                        } else {
                            self.set_mouse_locked(false, Some(hwnd));
                            self.mouse_look.reset();
                            tracing::warn!("mouse look unlocked (cursor warp failed)");
                            (0, 0)
                        }
                    } else {
                        (0, 0)
                    }
                };
                if self.mouse_locked {
                    self.mouse_look
                        .step(dx, dy, dt, mouse_sens(), mouse_invert_y())
                } else {
                    (0.0, 0.0)
                }
            } else {
                let _ = crate::modules::lifecycle::take_raw_mouse_delta();
                self.mouse_look.reset();
                (0.0, 0.0)
            };

            let in_client =
                (c_left..c_right).contains(&pos.x) && (c_top..c_bottom).contains(&pos.y);
            let [lmb, rmb, mmb, xb1, xb2] = self.mouse_buttons.update(
                [
                    key_down(0x01),
                    key_down(0x02),
                    key_down(0x04),
                    key_down(0x05),
                    key_down(0x06),
                ],
                self.mouse_locked || in_client,
            );
            let mut pad = PadState {
                right_x,
                right_y,
                ..Default::default()
            };
            if lmb {
                pad.right_trigger = 1.0; // LMB: Shoot / Attack / Gas (RT)
            }
            if rmb {
                pad.left_trigger = 1.0; // RMB: Aim / Brake-Reverse (LT)
            }
            if mmb {
                pad.buttons |= RIGHT_STICK; // MMB: Look behind / Special (R3)
            }
            if xb1 {
                pad.buttons |= B; // Mouse4: Cancel / Melee (B)
            }
            if xb2 {
                pad.buttons |= RIGHT_SHOULDER; // Mouse5: Cover / Handbrake (RB)
            }
            pad
        }
    }

    /// Debugging aid: `VESPER_KEYS=<seconds>:<key>,...` holds each key for
    /// 0.2 s that long after input starts (`<from>-<to>:<key>`: all that
    /// time), with or without focus. A key is a
    /// letter, a digit, or `Enter`, `Esc`, `Tab`, `Back`, `Up`, `Down`,
    /// `Left`, `Right` (the stand-in pad's table maps them to buttons).
    fn scripted() -> Vec<u8> {
        static SCRIPT: LazyLock<(Instant, Vec<(Duration, Duration, u8)>)> = LazyLock::new(|| {
            let list = std::env::var("VESPER_KEYS").unwrap_or_default();
            let keys = list.split(',').filter_map(|entry| {
                let (at, key) = entry.split_once(':')?;
                let vk = match key.trim() {
                    "Enter" => 0x0D,
                    "Esc" => 0x1B,
                    "Tab" => 0x09,
                    "Back" => 0x08,
                    "Up" => 0x26,
                    "Down" => 0x28,
                    "Left" => 0x25,
                    "Right" => 0x27,
                    k if k.len() == 1 && k.as_bytes()[0].is_ascii_alphanumeric() => {
                        k.as_bytes()[0].to_ascii_uppercase()
                    }
                    _ => return None,
                };
                let time = |t: &str| Duration::try_from_secs_f64(t.trim().parse().ok()?).ok();
                let (from, to) = match at.split_once('-') {
                    Some((from, to)) => (time(from)?, time(to)?),
                    None => (time(at)?, time(at)? + Duration::from_millis(200)),
                };
                Some((from, to, vk))
            });
            (Instant::now(), keys.collect())
        });
        let (start, keys) = &*SCRIPT;
        if keys.is_empty() {
            return Vec::new();
        }
        let now = start.elapsed();
        keys.iter()
            .filter(|&&(from, to, _)| (from..to).contains(&now))
            .map(|&(_, _, vk)| vk)
            .collect()
    }

    /// The foreground window if it belongs to our process.
    fn foreground_window() -> Option<HWND> {
        let mut process = 0;
        // SAFETY: plain queries; a null window gives process 0.
        unsafe {
            let hwnd = GetForegroundWindow();
            if hwnd.is_null() {
                return None;
            }
            GetWindowThreadProcessId(hwnd, &mut process);
            (process == GetCurrentProcessId()).then_some(hwnd)
        }
    }

    /// The foreground window is one of ours (the title's or our fallback).
    fn focused() -> bool {
        foreground_window().is_some()
    }

    /// Recenters the cursor at `(cx, cy)` and reads back its actual screen
    /// position so fractional DPI scaling never introduces phantom drift.
    /// Returns `None` if either Win32 call fails.
    fn recenter_cursor(cx: i32, cy: i32) -> Option<(i32, i32)> {
        // SAFETY: recenters the cursor inside our own foreground window.
        if unsafe { SetCursorPos(cx, cy) } == 0 {
            return None;
        }
        let mut settled = POINT::default();
        // SAFETY: valid pointer to our initialized POINT.
        if unsafe { GetCursorPos(&mut settled) } == 0 {
            return None;
        }
        Some((settled.x, settled.y))
    }

    /// Client area in screen coordinates directly from Win32 `GetWindowInfo`.
    fn client_rect_screen(hwnd: HWND) -> Option<(i32, i32, i32, i32)> {
        let mut info = WINDOWINFO {
            cbSize: size_of::<WINDOWINFO>() as u32,
            ..Default::default()
        };
        // SAFETY: valid initialized WINDOWINFO with cbSize set.
        if unsafe { GetWindowInfo(hwnd, &mut info) } == 0 {
            return None;
        }
        let rc = info.rcClient;
        if rc.right - rc.left < 64 || rc.bottom - rc.top < 64 {
            return None;
        }
        Some((rc.left, rc.top, rc.right, rc.bottom))
    }

    #[test]
    fn host_pads_convert_to_console_pads() {
        let pad = XINPUT_GAMEPAD {
            wButtons: XINPUT_GAMEPAD_A | XINPUT_GAMEPAD_START | XINPUT_GAMEPAD_DPAD_LEFT,
            bLeftTrigger: 255,
            sThumbLX: -32768,
            sThumbLY: 32767,
            ..Default::default()
        };
        let state = convert(&pad);
        assert_eq!(state.buttons, A | MENU | LEFT);
        assert_eq!(
            (
                state.left_trigger,
                state.left_x,
                state.left_y,
                state.right_x
            ),
            (1.0, -1.0, 1.0, 0.0)
        );
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::HleResolver;
    use crate::HostPolicy;
    use vesper_loader::Provenance;
    use vesper_pe::ImportSymbol;

    #[derive(Default)]
    struct FakeHost {
        pads: [Option<PadState>; PADS],
        keys: Vec<KeyState>,
        mouse: PadState,
        mouse_active_log: Vec<bool>,
        rumble: Vec<(usize, u16, u16)>,
    }

    struct Fake(Arc<Mutex<FakeHost>>);

    impl Source for Fake {
        fn pad(&mut self, slot: usize) -> Option<PadState> {
            self.0.lock().unwrap().pads[slot]
        }
        fn keys(&mut self) -> Vec<KeyState> {
            self.0.lock().unwrap().keys.clone()
        }
        fn rumble(&mut self, slot: usize, low: u16, high: u16) {
            self.0.lock().unwrap().rumble.push((slot, low, high));
        }
        fn mouse_pad(&mut self, active: bool) -> PadState {
            let mut host = self.0.lock().unwrap();
            host.mouse_active_log.push(active);
            if active {
                host.mouse
            } else {
                PadState::default()
            }
        }
    }

    fn fake() -> (&'static Hub, Arc<Mutex<FakeHost>>) {
        fake_with(false)
    }

    fn fake_with(one_pad: bool) -> (&'static Hub, Arc<Mutex<FakeHost>>) {
        let host = Arc::new(Mutex::new(FakeHost::default()));
        let hub = Hub::new(Box::new(Fake(Arc::clone(&host))), one_pad);
        hub.poll();
        (hub, host)
    }

    fn key(virtual_key: u8) -> KeyState {
        KeyState {
            scan_code: u32::from(virtual_key) + 0x100,
            virtual_key,
            ..Default::default()
        }
    }

    fn slot<F: Copy, T>(object: *const T, offset: usize) -> F {
        // SAFETY: our objects start with their table, which has the slot.
        let f = unsafe { *(*(object as *const *const *const ())).add(offset / 8) };
        // SAFETY: the caller names the slot's signature.
        unsafe { std::mem::transmute_copy(&f) }
    }

    /// Device callbacks seen: device index, current and previous status.
    type Log = Mutex<Vec<(usize, u32, u32)>>;

    extern "system" fn record(
        _token: u64,
        context: *mut c_void,
        device: *const Device,
        _timestamp: u64,
        current: u32,
        previous: u32,
    ) {
        // SAFETY: the test passes its log and one of the hub's devices.
        let (log, index) = unsafe { (&*(context as *const Log), (*device).index) };
        log.lock().unwrap().push((index, current, previous));
    }

    fn register(hub: &Hub, kind: u32, enumeration: u32, log: &Log) -> u64 {
        type Register = extern "system" fn(
            This,
            *const Device,
            u32,
            u32,
            u32,
            *mut c_void,
            Option<DeviceCallback>,
            *mut u64,
        ) -> HRESULT;
        let mut token = 0;
        let context = log as *const Log as *mut c_void;
        let register = slot::<Register, _>(&hub.object, 0x48);
        let hr = register(
            &hub.object,
            std::ptr::null(),
            kind,
            1,
            enumeration,
            context,
            Some(record),
            &mut token,
        );
        assert_eq!(hr, S_OK);
        assert_ne!(token, 0);
        token
    }

    fn result(hr: HRESULT, out: *const c_void) -> Result<*const Reading, HRESULT> {
        if hr == S_OK {
            Ok(out.cast())
        } else {
            assert!(out.is_null());
            Err(hr)
        }
    }

    fn current(hub: &Hub, kind: u32, device: usize) -> Result<*const Reading, HRESULT> {
        type Current = extern "system" fn(This, u32, *const Device, Out) -> HRESULT;
        let mut out = std::ptr::null();
        let hr = slot::<Current, _>(&hub.object, 0x20)(
            &hub.object,
            kind,
            &hub.devices[device],
            &mut out,
        );
        result(hr, out)
    }

    fn walk(hub: &Hub, offset: usize, from: *const Reading) -> Result<*const Reading, HRESULT> {
        type Walk = extern "system" fn(This, *const Reading, u32, *const Device, Out) -> HRESULT;
        let mut out = std::ptr::null();
        let device = reading(from).device;
        let hr =
            slot::<Walk, _>(&hub.object, offset)(&hub.object, from, GAMEPAD_KIND, device, &mut out);
        result(hr, out)
    }

    fn pad(reading: *const Reading) -> PadState {
        let mut state = PadState::default();
        let get =
            slot::<extern "system" fn(*const Reading, *mut PadState) -> bool, _>(reading, 0xb0);
        assert!(get(reading, &mut state));
        state
    }

    fn stamp(reading: *const Reading) -> (u64, u64) {
        let time = slot::<extern "system" fn(*const Reading) -> u64, _>(reading, 0x28);
        let sequence = slot::<extern "system" fn(*const Reading, u32) -> u64, _>(reading, 0x20);
        (time(reading), sequence(reading, GAMEPAD_KIND))
    }

    fn release(reading: *const Reading) {
        slot::<extern "system" fn(*const Reading) -> u32, _>(reading, 0x10)(reading);
    }

    #[test]
    fn ordinal_one_resolves_to_create() {
        let r = HleResolver::new(HostPolicy::none());
        assert_eq!(
            r.classify("GameInput.dll", &ImportSymbol::Ordinal(1)),
            Some(Provenance::Hle)
        );
        assert_eq!(r.classify("GameInput.dll", &ImportSymbol::Ordinal(2)), None);
    }

    #[test]
    fn pads_connect_report_and_disconnect() {
        let (hub, host) = fake();
        let log = Log::default();
        register(hub, GAMEPAD_KIND, 2, &log);
        // Blocking enumeration ran before registration returned: with no
        // host pad the keyboard's stand-in is the only one.
        assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);

        host.lock().unwrap().pads[1] = Some(PadState {
            buttons: A,
            left_x: 0.5,
            ..Default::default()
        });
        hub.poll();
        assert_eq!(
            log.lock().unwrap()[1..],
            [(1, STATUS_CONNECTED, 0), (FALLBACK, 0, STATUS_CONNECTED)]
        );

        let first = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(pad(first).buttons, A);
        assert_eq!(pad(first).left_x, 0.5);
        // No change, no new reading.
        hub.poll();
        let again = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(again, first);
        release(again);

        std::thread::sleep(Duration::from_millis(2));
        host.lock().unwrap().pads[1].as_mut().unwrap().buttons = B;
        hub.poll();
        let second = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(pad(second).buttons, B);
        let (t1, s1) = stamp(first);
        let (t2, s2) = stamp(second);
        assert!(t2 > t1 && s2 == s1 + 1);
        assert!(t2 <= now());

        // The title's edge check: previous of current, and back again.
        assert_eq!(walk(hub, 0x30, second), Ok(first));
        assert_eq!(walk(hub, 0x28, first), Ok(second));
        assert_eq!(walk(hub, 0x28, second), Err(READING_NOT_FOUND));
        assert_eq!(walk(hub, 0x30, first), Err(READING_NOT_FOUND));
        for r in [first, first, second, second] {
            release(r);
        }

        host.lock().unwrap().pads[1] = None;
        hub.poll();
        assert_eq!(
            log.lock().unwrap()[3..],
            [(1, 0, STATUS_CONNECTED), (FALLBACK, STATUS_CONNECTED, 0)]
        );
        assert_eq!(current(hub, GAMEPAD_KIND, 1), Err(DEVICE_DISCONNECTED));
        // The stand-in is back, at rest.
        let rest = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(rest), PadState::default());
        release(rest);
    }

    #[test]
    fn keys_feed_the_keyboard_and_the_stand_in_pad() {
        let (hub, host) = fake();
        let log = Log::default();
        register(hub, KEYBOARD_KIND, 2, &log);
        assert_eq!(*log.lock().unwrap(), [(KEYBOARD, STATUS_CONNECTED, 0)]);

        let keys = vec![key(b'W'), key(0x0D), key(b'L'), key(b'C')];
        host.lock().unwrap().keys = keys.clone();
        hub.poll();
        let r = current(hub, KEYBOARD_KIND, KEYBOARD).unwrap();
        let count = slot::<extern "system" fn(*const Reading) -> u32, _>(r, 0x70);
        let state =
            slot::<extern "system" fn(*const Reading, u32, *mut KeyState) -> u32, _>(r, 0x78);
        assert_eq!(count(r), 4);
        let mut got = [KeyState::default(); 8];
        assert_eq!(state(r, 8, got.as_mut_ptr()), 4);
        assert_eq!(got[..4], keys[..]);
        release(r);

        let r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(
            pad(r),
            PadState {
                buttons: A,
                left_y: 1.0,
                right_x: 1.0,
                right_trigger: 1.0,
                ..Default::default()
            }
        );
        release(r);
        // A keyboard reading is no gamepad reading.
        assert_eq!(current(hub, GAMEPAD_KIND, KEYBOARD), Err(READING_NOT_FOUND));
    }

    #[test]
    fn a_host_pad_feeds_the_one_pad_which_never_goes() {
        let (hub, host) = fake_with(true);
        let log = Log::default();
        register(hub, GAMEPAD_KIND, 2, &log);
        assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);
        let pad = |hub: &Hub| match &hub.state().slots[FALLBACK].history.back().unwrap().value {
            Value::Pad(p) => *p,
            Value::Keys(_) => unreachable!(),
        };
        host.lock().unwrap().keys = vec![key(b'D')];
        hub.poll();
        assert_eq!(pad(hub).left_x, 1.0);
        // A pad is switched on, in any slot: its input arrives, beside the
        // keyboard's, and no device comes or goes.
        host.lock().unwrap().pads[2] = Some(PadState { buttons: A, left_y: -0.5, ..Default::default() });
        hub.poll();
        let p = pad(hub);
        assert_eq!((p.buttons, p.left_x, p.left_y), (A, 1.0, -0.5));
        let device: *const Device = &hub.devices[FALLBACK];
        set_rumble(device, &[1.0, 0.0, 0.0, 0.0]);
        assert_eq!(host.lock().unwrap().rumble, [(2, u16::MAX, 0)]);
        // And off again.
        host.lock().unwrap().pads[2] = None;
        host.lock().unwrap().keys.clear();
        hub.poll();
        assert_eq!(pad(hub), PadState::default());
        assert_eq!(log.lock().unwrap().len(), 1);
        assert!(!hub.state().slots[2].connected);
    }

    #[test]
    fn async_enumeration_waits_for_the_poll_and_unregistering_stops_callbacks() {
        let (hub, host) = fake();
        let log = Log::default();
        let token = register(hub, GAMEPAD_KIND, ASYNC_ENUMERATION, &log);
        assert!(log.lock().unwrap().is_empty());
        hub.poll();
        assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);

        let unregister = slot::<extern "system" fn(This, u64, u64) -> bool, _>(&hub.object, 0x68);
        assert!(unregister(&hub.object, token, 5000));
        host.lock().unwrap().pads[0] = Some(PadState::default());
        hub.poll();
        assert_eq!(log.lock().unwrap().len(), 1);
    }

    #[test]
    fn unregistering_waits_for_a_running_callback() {
        use std::sync::atomic::AtomicBool;
        static INSIDE: AtomicBool = AtomicBool::new(false);
        static LEAVE: AtomicBool = AtomicBool::new(false);
        static FROM_INSIDE: AtomicU32 = AtomicU32::new(0);
        extern "system" fn slow(
            token: u64,
            context: *mut c_void,
            _: *const Device,
            _: u64,
            _: u32,
            _: u32,
        ) {
            // From inside its own callback, unregistering fails at once.
            let unregister = slot::<extern "system" fn(This, u64, u64) -> bool, _>(context, 0x68);
            if !unregister(context.cast(), token, 0) {
                FROM_INSIDE.fetch_add(1, Ordering::SeqCst);
            }
            INSIDE.store(true, Ordering::SeqCst);
            while !LEAVE.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        let (hub, host) = fake();
        type Register = extern "system" fn(
            This,
            *const Device,
            u32,
            u32,
            u32,
            *mut c_void,
            Option<DeviceCallback>,
            *mut u64,
        ) -> HRESULT;
        let register = slot::<Register, _>(&hub.object, 0x48);
        let mut token = 0;
        let context = (&raw const hub.object).cast_mut().cast();
        assert_eq!(
            register(&hub.object, std::ptr::null(), GAMEPAD_KIND, 1, 0, context, Some(slow), &mut token),
            S_OK
        );
        host.lock().unwrap().pads[1] = Some(PadState::default());
        let poller = std::thread::spawn(|| hub.poll());
        while !INSIDE.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(1));
        }
        let unregister = slot::<extern "system" fn(This, u64, u64) -> bool, _>(&hub.object, 0x68);
        assert!(!unregister(&hub.object, token, 5000), "times out while it runs");
        let leave = std::thread::spawn(|| {
            std::thread::sleep(Duration::from_millis(50));
            LEAVE.store(true, Ordering::SeqCst);
        });
        let start = Instant::now();
        assert!(unregister(&hub.object, token, u64::MAX), "waits for it");
        assert!(start.elapsed() >= Duration::from_millis(40));
        assert_eq!(FROM_INSIDE.load(Ordering::SeqCst), 1);
        poller.join().unwrap();
        leave.join().unwrap();
    }

    #[test]
    fn devices_are_found_by_id_and_rumble_reaches_the_host() {
        let (hub, host) = fake();
        host.lock().unwrap().pads[2] = Some(PadState::default());
        hub.poll();
        let device = &hub.devices[2] as *const Device;
        let info = slot::<extern "system" fn(*const Device) -> *const u8, _>(device, 0x18);
        // SAFETY: the info has the id at +0x20.
        let id = unsafe { *(info(device).add(0x20) as *const [u8; 32]) };
        assert_ne!(id, [0; 32]);

        type Find = extern "system" fn(This, *const [u8; 32], Out) -> HRESULT;
        let find = slot::<Find, _>(&hub.object, 0x80);
        let mut out = std::ptr::null();
        assert_eq!(find(&hub.object, &id, &mut out), S_OK);
        assert_eq!(out, device.cast());
        assert_eq!(find(&hub.object, &[1; 32], &mut out), DEVICE_NOT_FOUND);
        assert!(out.is_null());

        type Rumble = extern "system" fn(*const Device, *const [f32; 4]);
        let rumble = slot::<Rumble, _>(device, 0x50);
        rumble(device, &[0.5, 1.0, 1.0, 1.0]);
        rumble(&hub.devices[FALLBACK], &[1.0; 4]);
        rumble(device, std::ptr::null());
        assert_eq!(host.lock().unwrap().rumble, [(2, 32767, 65535), (2, 0, 0)]);
    }

    #[test]
    fn pc_kbm_maps_pc_style_keys_and_smooths_mouse_look() {
        let keys = vec![
            key(b'W'),
            key(0xA0), // Left Shift -> A (Sprint)
            key(0x20), // Space -> X (Jump)
            key(b'R'), // R -> B (Reload)
            key(b'F'), // F -> Y (Enter/Exit vehicle)
            key(0x09), // Tab -> LB (Weapon wheel)
            key(b'Q'), // Q -> RB (Cover)
            key(0xA2), // Left Ctrl -> L3 (Crouch)
            key(b'C'), // C -> R3 (Look behind), not RT
            key(b'E'), // E -> D-pad Right (Interact)
            key(b'Z'), // Z -> D-pad Down (Minimap), not LT
            key(b'V'), // V -> View (Camera)
            key(0x1B), // Esc -> Menu
        ];
        let mapped = fallback_for(&keys, true);
        assert_eq!(
            mapped.buttons,
            A | X
                | B
                | Y
                | LEFT_SHOULDER
                | RIGHT_SHOULDER
                | LEFT_STICK
                | RIGHT_STICK
                | RIGHT
                | DOWN
                | VIEW
                | MENU
        );
        assert_eq!(mapped.left_y, 1.0);
        assert_eq!(mapped.left_trigger, 0.0);
        assert_eq!(mapped.right_trigger, 0.0);

        // Mouse pad merges cleanly into the stand-in pad.
        let (hub, host) = fake_with(true);
        {
            let mut h = host.lock().unwrap();
            h.keys = vec![key(b'W')];
            h.mouse = PadState {
                buttons: RIGHT_STICK,
                left_trigger: 1.0,
                right_trigger: 1.0,
                right_x: 0.75,
                right_y: -0.25,
                ..Default::default()
            };
        }
        hub.poll();
        let r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        let got = pad(r);
        assert_eq!(got.buttons, RIGHT_STICK);
        assert_eq!(
            (
                got.left_y,
                got.left_trigger,
                got.right_trigger,
                got.right_x,
                got.right_y
            ),
            (1.0, 1.0, 1.0, 0.75, -0.25)
        );
        release(r);

        let mut look = MouseLook::default();
        let (rx, ry) = look.step(20, -10, POLL, 1.0, false);
        assert!(
            (0.3..=1.0).contains(&rx),
            "mouse right should push +right_x, got {rx}"
        );
        assert!(
            (0.15..=1.0).contains(&ry),
            "mouse up (-dy) should push +right_y, got {ry}"
        );
        // Inverted Y flips the vertical axis.
        look.reset();
        let (_, ry_inv) = look.step(0, -10, POLL, 1.0, true);
        assert!(ry_inv < -0.15, "invert_y should flip right_y, got {ry_inv}");
        // Decays back to zero when the mouse stops moving.
        for _ in 0..40 {
            look.step(0, 0, POLL, 1.0, false);
        }
        assert_eq!(look.step(0, 0, POLL, 1.0, false), (0.0, 0.0));
        // Low-sensitivity 1-count movement clears the title's 0.25 radial deadzone.
        let (fine_x, _) = look.step(1, 0, POLL, 0.3, false);
        assert!(
            fine_x > 0.25,
            "1px low-sens motion should clear radial deadzone (>0.25), got {fine_x}"
        );
        // Diagonal flicks preserve angular ratio radially without axis clipping.
        look.reset();
        let (diag_x, diag_y) = look.step(200, -100, POLL, 1.0, false);
        assert!(
            (diag_x.hypot(diag_y) - 1.0).abs() < 1e-4,
            "saturated flick should lie on unit circle, got ({diag_x}, {diag_y})"
        );
        assert!(
            (diag_x / diag_y - 2.0).abs() < 0.05,
            "diagonal ratio should stay ~2:1, got ({diag_x}, {diag_y})"
        );

        // Strict boolean env parsing rejects "false", "0", " 0 ", and "".
        assert!(parse_env_flag("1"));
        assert!(parse_env_flag(" true "));
        assert!(parse_env_flag("YES"));
        assert!(!parse_env_flag("0"));
        assert!(!parse_env_flag(" 0 "));
        assert!(!parse_env_flag("false"));
        assert!(!parse_env_flag(""));

        // Dragging a held button from outside (chrome / another app) into the
        // client area must not fire triggers until released and pressed fresh.
        let mut buttons = MouseButtons::default();
        assert_eq!(buttons.update([true, false, false], true), [false; 3]);
        assert_eq!(buttons.update([true, false, false], true), [false; 3]);
        assert_eq!(buttons.update([false, false, false], true), [false; 3]);
        assert_eq!(buttons.update([true, false, false], false), [false; 3]);
        assert_eq!(buttons.update([true, false, false], true), [false; 3]);
        assert_eq!(buttons.update([false, false, false], true), [false; 3]);
        assert_eq!(
            buttons.update([true, false, true], true),
            [true, false, true]
        );
        assert_eq!(
            buttons.update([true, false, true], false),
            [true, false, true]
        );
        assert_eq!(buttons.update([false, false, false], false), [false; 3]);
    }

    #[test]
    fn physical_controller_takeover_disarms_mouse_pad_when_not_one_pad() {
        let (hub, host) = fake_with(false);
        host.lock().unwrap().pads[0] = Some(PadState {
            buttons: A,
            ..Default::default()
        });
        hub.poll();
        assert_eq!(host.lock().unwrap().mouse_active_log.last(), Some(&false));

        host.lock().unwrap().pads[0] = None;
        hub.poll();
        assert_eq!(host.lock().unwrap().mouse_active_log.last(), Some(&true));
    }

    #[test]
    fn input_record_and_replay_roundtrip_with_gameplay_anchoring() {
        let dir = tempfile::tempdir().unwrap();
        let csv_path = dir.path().join("input_script.csv");
        let t0 = Instant::now();

        let p_menu = PadState {
            buttons: A,
            ..Default::default()
        };
        let p_drive = PadState {
            buttons: RIGHT_SHOULDER,
            right_trigger: 1.0,
            left_x: -0.35,
            ..Default::default()
        };
        let p_brake = PadState {
            left_trigger: 0.75,
            left_x: 0.5,
            ..Default::default()
        };

        {
            let mut rec = script::InputRecorder::create(&csv_path).unwrap();
            rec.observe(None, PadState::default(), t0 + Duration::from_millis(10));
            rec.observe(None, p_menu, t0 + Duration::from_millis(120));
            // Duplicate state should be delta-compressed away.
            rec.observe(None, p_menu, t0 + Duration::from_millis(200));
            rec.observe(Some(0), PadState::default(), t0 + Duration::from_millis(400));
            rec.observe(Some(500), p_drive, t0 + Duration::from_millis(900));
            rec.observe(Some(2000), p_brake, t0 + Duration::from_millis(2400));
        }

        let text = std::fs::read_to_string(&csv_path).unwrap();
        let mut rep = script::InputReplayer::parse(&text).unwrap();

        // Menu phase: feeds recorded menu event, then pulses A after menu window expires.
        let r0 = rep.sample(None, t0);
        assert_eq!(r0, PadState::default());
        let r_menu = rep.sample(None, t0 + Duration::from_millis(130));
        assert_eq!(r_menu.buttons, A);
        // Past last_menu_ms + 1500 ms -> pulses A at start of 3500 ms cycle.
        let r_tap = rep.sample(None, t0 + Duration::from_millis(120 + 1550));
        assert_eq!(r_tap.buttons, A);
        let r_rest = rep.sample(None, t0 + Duration::from_millis(120 + 1800));
        assert_eq!(r_rest, PadState::default());

        // Play phase anchored to gameplay_ms = Some(ms).
        assert_eq!(rep.sample(Some(600), t0 + Duration::from_secs(9)), p_drive);
        assert_eq!(rep.sample(Some(2100), t0 + Duration::from_secs(11)), p_brake);
        assert!(!rep.finish_logged);
        // Past last_play_ms + 3000 ms -> finishes cleanly and releases sticks/triggers.
        assert_eq!(
            rep.sample(Some(5100), t0 + Duration::from_secs(14)),
            PadState::default()
        );
        assert!(rep.finish_logged);
    }
}
