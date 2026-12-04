//! Frame-synchronized native PC mouse camera handler for `VESPER_KBM_PC`.
//!
//! Routing mouse deltas through a background gamepad poll loop introduces two
//! structural defects:
//! 1. Beat-frequency jitter and exponential-decay loss between the poll timer
//!    and the title's variable frame cadence.
//! 2. The title's right-stick pipeline applies an inner radial deadzone, a
//!    non-linear stick response curve, and a hard `1.0` angular velocity cap
//!    that swallows small mouse adjustments and makes high sensitivity settings
//!    hit the same turn-rate ceiling.
//!
//! This module verifies and hooks two exact call sites inside the mapped title
//! image:
//! - The per-frame right-stick processor (`PAD_RIGHT_STICK_CALL_RVA`), where
//!   accumulated hardware Raw Input mouse counts are drained once per frame,
//!   converted to frame-rate-independent velocity, and written directly to the
//!   post-deadzone stick axes (`pad + 0x40` / `pad + 0x44`) whenever mouse
//!   motion occurred.
//! - The camera control parameter updater (`CAM_HELPER_UPDATE_CALL_RVA`),
//!   where the camera inner deadzone output (`helper + 0x108`) is cleared and
//!   high-speed mouse flicks lift the output angular velocity vector
//!   (`helper + 0x80..0x8c`) above the `1.0` stick ceiling without perturbing
//!   internal spring state.

use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
#[cfg(windows)]
use std::time::Instant;

/// Runtime image hook addresses and expected bytes (verified for the Scarlett build).
#[cfg(windows)]
mod sites {
    /// Per-frame call `call Pad_RightStick_Writer` inside the pad update loop.
    pub const PAD_RIGHT_STICK_CALL_RVA: usize = 0x007a_4689;
    pub const PAD_RIGHT_STICK_TARGET_RVA: usize = 0x020c_d2b0;
    pub const PAD_RIGHT_STICK_BYTES: [u8; 5] = [0xe8, 0x22, 0x8c, 0x92, 0x01];

    /// Per-frame call `call camControlHelper::UpdateParams`.
    pub const CAM_HELPER_UPDATE_CALL_RVA: usize = 0x009f_1075;
    pub const CAM_HELPER_UPDATE_TARGET_RVA: usize = 0x009f_10b0;
    pub const CAM_HELPER_UPDATE_BYTES: [u8; 5] = [0xe8, 0x36, 0x00, 0x00, 0x00];

    /// Post-deadzone right-stick float outputs on the title's pad object.
    pub const PAD_RX_OUT_OFF: usize = 0x40;
    pub const PAD_RY_OUT_OFF: usize = 0x44;

    /// Output look-velocity vec4 and inner deadzone float on `camControlHelper`.
    pub const CAM_LOOK_VEL_VEC4_OFF: usize = 0x80;
    pub const CAM_INNER_DEADZONE_OFF: usize = 0x108;
}

/// Host runtime callbacks polled lock-free by the per-frame title mouse hooks.
#[derive(Clone, Copy)]
pub struct MouseCallbacks {
    pub kbm_enabled: fn() -> bool,
    pub cursor_locked: fn() -> bool,
    pub menu_open: fn() -> bool,
    pub mouse_sens: fn() -> f32,
    pub mouse_invert_y: fn() -> bool,
    pub take_raw_delta: fn() -> (i32, i32),
}

/// Summary of which native mouse camera hooks were installed into the title image.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MouseHookReport {
    pub pad_right_stick: bool,
    pub cam_helper: bool,
}

impl MouseHookReport {
    /// Returns true when both the per-frame pad hook and camera helper hook are armed.
    pub fn all_hooked(self) -> bool {
        self.pad_right_stick && self.cam_helper
    }
}

/// Counts-to-unit-velocity scaling constant (at `sens = 1.0`):
/// `vel = counts * COUNTS_TO_VEL_SEC * sens / dt_secs`.
/// Because angular displacement is `angular_vel * boost * dt_secs`, `dt_secs`
/// cancels cleanly for `mag >= 1.0`, giving frame-rate-independent 1:1 mouse aim.
const COUNTS_TO_VEL_SEC: f32 = 0.00095;
/// Sub-unit inverse-curve exponent (`r = mag^INV_CURVE_EXP` for `mag <= 1.0`)
/// that counteracts the title's camera stick response curve on 1-count micro-aim
/// while joining continuously (`r = 1.0`) with the uncapped boost regime.
const INV_CURVE_EXP: f32 = 0.55;
/// Maximum angular-velocity multiplier applied to `camControlHelper` on rapid flicks.
const MAX_SPEED_BOOST: f32 = 12.0;
const MIN_DT_SECS: f32 = 0.004;
const MAX_DT_SECS: f32 = 0.100;

static IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);
static CB_KBM_ENABLED: AtomicUsize = AtomicUsize::new(0);
static CB_CURSOR_LOCKED: AtomicUsize = AtomicUsize::new(0);
static CB_MENU_OPEN: AtomicUsize = AtomicUsize::new(0);
static CB_MOUSE_SENS: AtomicUsize = AtomicUsize::new(0);
static CB_MOUSE_INVERT_Y: AtomicUsize = AtomicUsize::new(0);
static CB_TAKE_RAW_DELTA: AtomicUsize = AtomicUsize::new(0);

/// Live per-frame velocity boost (`f32` bits, `>= 1.0`) shared between the
/// per-frame pad writer hook and the camera helper update hook.
static LIVE_SPEED_BOOST: AtomicU32 = AtomicU32::new(1.0_f32.to_bits());
/// Monotonic timestamp (nanoseconds since first frame) for measuring frame `dt`.
static LAST_FRAME_NS: AtomicU64 = AtomicU64::new(0);

/// Converts one frame's accumulated relative hardware mouse counts `(dx, dy)`
/// into `(stick_x, stick_y, speed_boost)` in the title's internal pad axis sign
/// convention (`+X` = right, `+Y` = down when `invert_y == false`, matching the
/// Y-negation already performed by the title's pad reader before `0x7a4689`).
pub fn compute_frame_look(
    dx: i32,
    dy: i32,
    dt_secs: f32,
    sens: f32,
    invert_y: bool,
) -> (f32, f32, f32) {
    if dx == 0 && dy == 0 {
        return (0.0, 0.0, 1.0);
    }
    let dt = if dt_secs.is_finite() {
        dt_secs.clamp(MIN_DT_SECS, MAX_DT_SECS)
    } else {
        1.0 / 30.0
    };
    let s = if sens.is_finite() {
        sens.clamp(0.1, 5.0)
    } else {
        1.0
    };
    let scale = (COUNTS_TO_VEL_SEC * s) / dt;
    let y_sign = if invert_y { -1.0 } else { 1.0 };
    let vx = dx as f32 * scale;
    let vy = dy as f32 * scale * y_sign;
    let mag = vx.hypot(vy);
    if !mag.is_finite() || mag <= f32::EPSILON {
        return (0.0, 0.0, 1.0);
    }
    let nx = vx / mag;
    let ny = vy / mag;
    if mag <= 1.0 {
        let r = mag.powf(INV_CURVE_EXP).min(1.0);
        (nx * r, ny * r, 1.0)
    } else {
        let boost = mag.clamp(1.0, MAX_SPEED_BOOST);
        (nx, ny, boost)
    }
}

#[cfg(windows)]
mod win {
    use super::*;
    use std::sync::OnceLock;
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{
        PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, VirtualProtect,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    static EPOCH: OnceLock<Instant> = OnceLock::new();

    #[inline]
    fn call_bool(slot: &AtomicUsize) -> bool {
        let raw = slot.load(Ordering::Acquire);
        if raw == 0 {
            return false;
        }
        // SAFETY: `raw` was stored from a valid `fn() -> bool` host callback.
        let f: fn() -> bool = unsafe { std::mem::transmute(raw) };
        f()
    }

    #[inline]
    fn is_mouse_look_active() -> bool {
        call_bool(&CB_KBM_ENABLED) && call_bool(&CB_CURSOR_LOCKED) && !call_bool(&CB_MENU_OPEN)
    }

    #[inline]
    fn current_sens() -> f32 {
        let raw = CB_MOUSE_SENS.load(Ordering::Acquire);
        if raw == 0 {
            return 1.0;
        }
        // SAFETY: `raw` was stored from a valid `fn() -> f32` host callback.
        let f: fn() -> f32 = unsafe { std::mem::transmute(raw) };
        f()
    }

    #[inline]
    fn take_raw_delta() -> (i32, i32) {
        let raw = CB_TAKE_RAW_DELTA.load(Ordering::Acquire);
        if raw == 0 {
            return (0, 0);
        }
        // SAFETY: `raw` was stored from a valid `fn() -> (i32, i32)` host callback.
        let f: fn() -> (i32, i32) = unsafe { std::mem::transmute(raw) };
        f()
    }

    fn frame_dt_secs() -> f32 {
        let epoch = EPOCH.get_or_init(Instant::now);
        let now_ns = epoch.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        let prev_ns = LAST_FRAME_NS.swap(now_ns, Ordering::AcqRel);
        if prev_ns == 0 || now_ns <= prev_ns {
            return 1.0 / 30.0;
        }
        ((now_ns - prev_ns) as f64 * 1e-9) as f32
    }

    unsafe extern "win64" fn pad_right_stick_cb(pad: *mut u8, raw_rx: f32, raw_ry: f32) {
        let base = IMAGE_BASE.load(Ordering::Acquire);
        type OrigFn = unsafe extern "win64" fn(*mut u8, f32, f32);
        // SAFETY: verified `Pad_RightStick_Writer` entry point inside mapped title image.
        let orig: OrigFn = unsafe { std::mem::transmute(base + sites::PAD_RIGHT_STICK_TARGET_RVA) };

        if !pad.is_null() && is_mouse_look_active() {
            let dt = frame_dt_secs();
            let (dx, dy) = take_raw_delta();
            if dx != 0 || dy != 0 {
                let (sx, sy, boost) = compute_frame_look(
                    dx,
                    dy,
                    dt,
                    current_sens(),
                    call_bool(&CB_MOUSE_INVERT_Y),
                );
                LIVE_SPEED_BOOST.store(boost.to_bits(), Ordering::Release);
                // SAFETY: `pad` is the live title pad struct passed to `Pad_RightStick_Writer`,
                // whose post-deadzone right-stick float outputs live at `+0x40` and `+0x44`.
                unsafe {
                    pad.add(sites::PAD_RX_OUT_OFF).cast::<f32>().write(sx);
                    pad.add(sites::PAD_RY_OUT_OFF).cast::<f32>().write(sy);
                }
                return;
            }
        } else {
            LAST_FRAME_NS.store(0, Ordering::Release);
        }

        LIVE_SPEED_BOOST.store(1.0_f32.to_bits(), Ordering::Release);
        // SAFETY: forwards original arguments untouched for keyboard/gamepad input or idle mouse.
        unsafe { orig(pad, raw_rx, raw_ry) };
    }

    unsafe extern "win64" fn cam_helper_update_cb(helper: *mut u8) {
        let base = IMAGE_BASE.load(Ordering::Acquire);
        type OrigFn = unsafe extern "win64" fn(*mut u8);
        // SAFETY: verified `camControlHelper::UpdateParams` entry point inside mapped title image.
        let orig: OrigFn =
            unsafe { std::mem::transmute(base + sites::CAM_HELPER_UPDATE_TARGET_RVA) };

        // SAFETY: always run the title's own parameter update first so internal springs stay valid.
        unsafe { orig(helper) };

        if helper.is_null() || !is_mouse_look_active() {
            return;
        }

        // SAFETY: `helper` is the live `camControlHelper` instance; `+0x108` is its inner
        // deadzone output float and `+0x80..+0x90` is its output look-velocity vec4.
        unsafe {
            helper
                .add(sites::CAM_INNER_DEADZONE_OFF)
                .cast::<f32>()
                .write(0.0);

            let boost = f32::from_bits(LIVE_SPEED_BOOST.load(Ordering::Acquire));
            if boost.is_finite() && boost > 1.0 {
                let vel_ptr = helper.add(sites::CAM_LOOK_VEL_VEC4_OFF).cast::<f32>();
                for lane in 0..4 {
                    let cur = vel_ptr.add(lane).read();
                    if cur.is_finite() && cur > 0.0 {
                        vel_ptr.add(lane).write(cur * boost);
                    }
                }
            }
        }
    }

    fn build_abs_jmp_trampoline(target: usize) -> [u8; 12] {
        // `mov rax, imm64 ; jmp rax` — preserves all Win64 argument registers and stack alignment.
        let mut buf = [0u8; 12];
        buf[0] = 0x48;
        buf[1] = 0xb8;
        buf[2..10].copy_from_slice(&(target as u64).to_le_bytes());
        buf[10] = 0xff;
        buf[11] = 0xe0;
        buf
    }

    unsafe fn patch_rx_site(at: usize, bytes: &[u8]) -> Result<(), &'static str> {
        // SAFETY: caller ensures `at..at+bytes.len()` belongs to mapped executable `.text`.
        unsafe {
            let mut old = 0u32;
            if VirtualProtect(at as *const _, bytes.len(), PAGE_EXECUTE_READWRITE, &mut old) == 0 {
                return Err("VirtualProtect RWX failed");
            }
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len());
            let _ = VirtualProtect(at as *const _, bytes.len(), old, &mut old);
            let _ = FlushInstructionCache(GetCurrentProcess(), at as *const _, bytes.len());
        }
        Ok(())
    }

    unsafe fn seal_near_stub(stub_addr: usize, code: &[u8]) -> Result<(), &'static str> {
        // SAFETY: `stub_addr` comes from `console_insn::near` private RWX allocation.
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), stub_addr as *mut u8, code.len());
            let mut old = 0u32;
            let _ = VirtualProtect(stub_addr as *const _, code.len(), PAGE_EXECUTE_READ, &mut old);
            let _ = FlushInstructionCache(GetCurrentProcess(), stub_addr as *const _, code.len());
        }
        Ok(())
    }

    unsafe fn install_call_redirect(
        base: usize,
        size: usize,
        call_rva: usize,
        expected: [u8; 5],
        target_fn: usize,
        label: &'static str,
    ) -> Result<bool, &'static str> {
        if call_rva + 5 > size {
            return Ok(false);
        }
        let at = base + call_rva;
        // SAFETY: caller guarantees `[base, base + size)` is readable mapped `.text`.
        let actual = unsafe { std::slice::from_raw_parts(at as *const u8, 5) };
        if actual != expected {
            return Ok(false);
        }
        let stub = crate::console_insn::near(at).ok_or(label)?;
        let call = crate::bench_hook::encode_call_rel32(at, stub).ok_or(label)?;
        let tramp = build_abs_jmp_trampoline(target_fn);
        // SAFETY: verified 5-byte `call rel32` site and private near trampoline block.
        unsafe {
            seal_near_stub(stub, &tramp)?;
            patch_rx_site(at, &call)?;
        }
        Ok(true)
    }

    /// Installs verified per-frame mouse camera hooks into `[base, base + size)`.
    ///
    /// # Safety
    /// `base..base + size` must be a mapped title image that has not started running code yet.
    pub unsafe fn apply(
        base: usize,
        size: usize,
        cbs: MouseCallbacks,
    ) -> Result<MouseHookReport, &'static str> {
        IMAGE_BASE.store(base, Ordering::Release);
        CB_KBM_ENABLED.store(cbs.kbm_enabled as usize, Ordering::Release);
        CB_CURSOR_LOCKED.store(cbs.cursor_locked as usize, Ordering::Release);
        CB_MENU_OPEN.store(cbs.menu_open as usize, Ordering::Release);
        CB_MOUSE_SENS.store(cbs.mouse_sens as usize, Ordering::Release);
        CB_MOUSE_INVERT_Y.store(cbs.mouse_invert_y as usize, Ordering::Release);
        CB_TAKE_RAW_DELTA.store(cbs.take_raw_delta as usize, Ordering::Release);
        LIVE_SPEED_BOOST.store(1.0_f32.to_bits(), Ordering::Release);
        LAST_FRAME_NS.store(0, Ordering::Release);

        // SAFETY: image is mapped and idle prior to title execution.
        let pad_right_stick = unsafe {
            install_call_redirect(
                base,
                size,
                sites::PAD_RIGHT_STICK_CALL_RVA,
                sites::PAD_RIGHT_STICK_BYTES,
                pad_right_stick_cb as *const () as usize,
                "mouse pad right-stick hook out of range",
            )?
        };
        let cam_helper = unsafe {
            install_call_redirect(
                base,
                size,
                sites::CAM_HELPER_UPDATE_CALL_RVA,
                sites::CAM_HELPER_UPDATE_BYTES,
                cam_helper_update_cb as *const () as usize,
                "mouse camera helper hook out of range",
            )?
        };

        Ok(MouseHookReport {
            pad_right_stick,
            cam_helper,
        })
    }
}

/// Installs verified per-frame PC mouse camera hooks inside `[base, base + size)`.
///
/// # Safety
/// `base..base + size` must be a mapped executable image whose code has not yet run.
#[cfg(windows)]
pub unsafe fn apply(
    base: usize,
    size: usize,
    cbs: MouseCallbacks,
) -> Result<MouseHookReport, &'static str> {
    // SAFETY: forwarded directly to Windows installer with identical contract.
    unsafe { win::apply(base, size, cbs) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_delta_returns_rest_and_unit_boost() {
        assert_eq!(compute_frame_look(0, 0, 1.0 / 30.0, 1.0, false), (0.0, 0.0, 1.0));
        assert_eq!(compute_frame_look(0, 0, 1.0 / 60.0, 3.0, true), (0.0, 0.0, 1.0));
    }

    #[test]
    fn single_count_micro_motion_is_responsive_and_sign_accurate() {
        let (sx, sy, boost) = compute_frame_look(1, -1, 1.0 / 30.0, 1.0, false);
        assert!(sx > 0.05, "1-count right move should register clearly, got {sx}");
        assert!(sy < -0.05, "1-count up move (-dy) should produce negative pad Y, got {sy}");
        assert_eq!(boost, 1.0);

        let (_, sy_inv, _) = compute_frame_look(0, -1, 1.0 / 30.0, 1.0, true);
        assert!(sy_inv > 0.05, "invert_y should flip vertical output, got {sy_inv}");
    }

    #[test]
    fn sensitivity_scales_effective_turn_rate_linearly_above_unit_stick() {
        let dt = 1.0 / 30.0;
        let (sx1, _, b1) = compute_frame_look(60, 0, dt, 1.0, false);
        let (sx3, _, b3) = compute_frame_look(60, 0, dt, 3.0, false);
        assert!((sx1 - 1.0).abs() < 1e-4 && (sx3 - 1.0).abs() < 1e-4);
        assert!(b1 > 1.0 && b3 > b1);
        assert!(
            ((b3 / b1) - 3.0).abs() < 0.02,
            "3x sensitivity should produce 3x velocity boost, got b1={b1} b3={b3}"
        );
    }

    #[test]
    fn displacement_per_count_is_framerate_independent_in_boost_regime() {
        // Effective angular displacement per frame is proportional to `boost * dt`.
        let (_, _, b30) = compute_frame_look(80, 0, 1.0 / 30.0, 1.0, false);
        let (_, _, b60) = compute_frame_look(80, 0, 1.0 / 60.0, 1.0, false);
        let disp30 = b30 * (1.0 / 30.0);
        let disp60 = b60 * (1.0 / 60.0);
        assert!(
            (disp30 - disp60).abs() < 1e-4,
            "80 counts should rotate the same angle at 30fps and 60fps: {disp30} vs {disp60}"
        );
    }

    #[test]
    fn continuous_across_unit_magnitude_boundary() {
        // Choose dt so dx=100 sits right below/above mag=1.0.
        let dt = 100.0 * COUNTS_TO_VEL_SEC;
        let (sx_lo, _, b_lo) = compute_frame_look(99, 0, dt, 1.0, false);
        let (sx_hi, _, b_hi) = compute_frame_look(101, 0, dt, 1.0, false);
        assert!((sx_lo - 1.0).abs() < 0.02 && (b_lo - 1.0).abs() < 1e-5);
        assert!((sx_hi - 1.0).abs() < 1e-5 && (b_hi - 1.01).abs() < 0.01);
    }

    #[cfg(windows)]
    #[test]
    fn non_matching_buffer_is_a_safe_noop() {
        let mut fake = [0u8; 4096];
        let cbs = MouseCallbacks {
            kbm_enabled: || true,
            cursor_locked: || true,
            menu_open: || false,
            mouse_sens: || 1.0,
            mouse_invert_y: || false,
            take_raw_delta: || (0, 0),
        };
        // SAFETY: non-matching dummy buffer.
        let report = unsafe { win::apply(fake.as_mut_ptr() as usize, fake.len(), cbs) };
        assert_eq!(report, Ok(MouseHookReport::default()));
    }
}
