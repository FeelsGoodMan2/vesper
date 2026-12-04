//! Visual console-to-PC input prompt translation for `VESPER_KBM_PC`.
//!
//! When PC keyboard and mouse emulation is active, the title still requests
//! Scarlett gamepad glyphs through two UI paths:
//! 1. Inline rich-text markup (`~INPUT_*~` / `~ACTION_*~`) formatted into HTML
//!    text blocks.
//! 2. Standalone UI prompt widgets (`Main_Button_%d` / `InputIcon*`) attached
//!    as AS3 display objects on menus and HUD prompt bars.
//!
//! This module verifies exact site bytes inside the mapped title image and
//! redirects both paths to render matching native-style PC keycaps:
//! - Standalone prompts attach a `flash.display.Sprite` container with a
//!   GPU-tessellated Scaleform vector rounded-rectangle keycap drawn directly
//!   via the title's own Scaleform graphics helper (`SF_DRAW_ROUND_RECT`) and
//!   a centered child `flash.text.TextField` label.
//! - Companion layout-measurement hooks (`ICON_MEASURE` and `OUT_SIZE_STORE`)
//!   report the exact pixel width of wide PC keycaps (`SPACE`, `ENTER`, `BKSP`,
//!   `TAB`, `CTRL`, `LMB`, `RMB`, `ESC`, `WASD`, `MOUSE`) so adjacent icons and
//!   text labels never overlap.
//! - Map/radar `BLIP_` icons remain untouched, and all translations toggle live
//!   via the supplied predicate without restarting.

#![allow(clippy::too_many_arguments)]

#[cfg(windows)]
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

/// Runtime image hook addresses and expected bytes (verified for the Scarlett build).
#[cfg(windows)]
mod sites {
    /// Post-call capture site where `ICON_MGR` looks up the active Scaleform font name.
    pub const FONT_LOOKUP_CALL_RVA: usize = 0x0156_21f4;
    pub const FONT_LOOKUP_TARGET_RVA: usize = 0x04da_8040;
    pub const FONT_LOOKUP_BYTES: [u8; 5] = [0xe8, 0x47, 0x5e, 0x84, 0x03];

    /// Inline token formatting hook inside `ICON_MGR` (`lea rax, [rsp+0x180]`, 8 bytes).
    pub const INLINE_TOKEN_RVA: usize = 0x0156_26f8;
    pub const INLINE_TOKEN_CONT_RVA: usize = 0x0156_2700;
    pub const INLINE_TOKEN_SKIP_RVA: usize = 0x0156_286e;
    pub const INLINE_TOKEN_BYTES: [u8; 8] = [0x48, 0x8d, 0x84, 0x24, 0x80, 0x01, 0x00, 0x00];

    /// HTML text append helper `StringBuilder::append_cstr(builder, cstr)`.
    pub const APPEND_CSTR_RVA: usize = 0x04f8_dc00;

    /// Token-to-button parser helpers for `~INPUT_*~` / `~ACTION_*~` strings.
    pub const ICON_SINGLETON_RVA: usize = 0x0156_1e10;
    pub const PARSED_BUF_INIT_RVA: usize = 0x01a6_80e0;
    pub const TOKEN_PARSER_RVA: usize = 0x05b6_c900;

    /// Standalone AS3 input icon attachment call inside `INPUT_ICON_MAIN_BTN`.
    pub const STANDALONE_ATTACH_CALL_RVA: usize = 0x02a5_2fbc;
    pub const STANDALONE_ATTACH_TARGET_RVA: usize = 0x0059_ab40;
    pub const STANDALONE_ATTACH_BYTES: [u8; 5] = [0xe8, 0x7f, 0x7b, 0xb4, 0xfd];

    /// Standalone icon layout-width measurement call (`call ICON_MEASURE_1be4230`).
    pub const ICON_MEASURE_CALL_RVA: usize = 0x01be_3c62;
    pub const ICON_MEASURE_TARGET_RVA: usize = 0x01be_4230;
    pub const ICON_MEASURE_BYTES: [u8; 5] = [0xe8, 0xc9, 0x05, 0x00, 0x00];

    /// Per-icon output size store inside `INPUT_ICON_MAIN_BTN` (`vmovlps [rsi+rax*8], xmm6`).
    pub const OUT_SIZE_STORE_RVA: usize = 0x02a5_30ca;
    pub const OUT_SIZE_STORE_BYTES: [u8; 5] = [0xc5, 0xf8, 0x13, 0x34, 0xc6];

    /// AS3 object slot lifecycle helpers (16-byte `[vtable, ptr]` wrapper).
    pub const AS3_SLOT_INIT_RVA: usize = 0x0052_fcf0;
    pub const AS3_SLOT_DROP_RVA: usize = 0x0052_fa20;
    pub const AS3_SLOT_VALID_RVA: usize = 0x0530_d6f0;

    /// AS3 `DisplayObject` / `TextField` property readers & writers.
    pub const AS3_SET_STR_RVA: usize = 0x010d_b4c0;
    pub const AS3_SET_BOOL_RVA: usize = 0x0059_b680;
    pub const AS3_SET_NUM_RVA: usize = 0x0059_49f0;
    pub const AS3_GET_NUM_RVA: usize = 0x0059_4b00;

    /// Native Scaleform vector rounded-rectangle style & draw helpers.
    pub const SF_MAKE_STYLE_RVA: usize = 0x01a3_2b80;
    pub const SF_DRAW_ROUND_RECT_RVA: usize = 0x01a3_2c90;

    /// Default HUD font name hash observed in `TEXT_1561B30`.
    pub const DEFAULT_FONT_HASH: u32 = 0x0a97_1d5e;
}

static IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);
static ACTIVE_FN: AtomicUsize = AtomicUsize::new(0);
static FONT_READY: AtomicBool = AtomicBool::new(false);
/// Width (in 64-unit icon space, `f32` bits) of the most recently attached standalone PC keycap,
/// consumed and atomically reset to `64.0` by the `OUT_SIZE_STORE` stub.
static LAST_KEYCAP_W_BITS: AtomicU32 = AtomicU32::new(64.0_f32.to_bits());

#[cfg(windows)]
static mut CAPTURED_FONT_BUF: [u8; 64] = [0; 64];
#[cfg(windows)]
static mut CAPTURED_FONT_LEN: usize = 0;

/// Summary of which PC prompt hooks were installed into the title image.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PromptHookReport {
    pub font_capture: bool,
    pub inline_tokens: bool,
    pub standalone_icons: bool,
    pub icon_measure: bool,
    pub out_size_store: bool,
}

impl PromptHookReport {
    /// Returns true if all verified prompt and layout-width sites matched and were hooked.
    pub fn all_hooked(self) -> bool {
        self.font_capture
            && self.inline_tokens
            && self.standalone_icons
            && self.icon_measure
            && self.out_size_store
    }

    /// Returns true if at least one prompt hook was installed.
    pub fn any_hooked(self) -> bool {
        self.font_capture
            || self.inline_tokens
            || self.standalone_icons
            || self.icon_measure
            || self.out_size_store
    }
}

/// Geometry and typography metrics for one standalone vector PC keycap inside
/// the title's standard 64-unit icon coordinate box (`[0..slot_w] x [0..64]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeycapMetrics {
    pub slot_w: f32,
    pub pill_x: f32,
    pub pill_y: f32,
    pub pill_w: f32,
    pub pill_h: f32,
    pub corner_r: f32,
    pub font_size: u32,
    pub text_y: f32,
}

fn is_pc_active() -> bool {
    let raw = ACTIVE_FN.load(Ordering::Acquire);
    if raw == 0 {
        return false;
    }
    // SAFETY: `raw` is a `fn() -> bool` supplied by the host runtime.
    let f: fn() -> bool = unsafe { std::mem::transmute(raw) };
    f()
}

/// Maps a resolved Scarlett gamepad button ID (`4..=39, 58, 59`) to a compact
/// NUL-terminated PC keycap label (1-5 chars) for standalone badge slots.
pub fn pc_keycap_for_button(button_id: u32) -> Option<&'static [u8]> {
    let bytes: &'static [u8] = match button_id {
        4 => b"UP\0",
        5 => b"DOWN\0",
        6 => b"LEFT\0",
        7 => b"E\0",
        9 => b"ARW\0",
        10 => b"U/D\0",
        11 => b"L/R\0",
        12 => b"W\0",
        13 => b"S\0",
        14 => b"A\0",
        15 => b"D\0",
        16 => b"CTRL\0",
        17..=20 => b"WASD\0",
        21..=24 => b"MOUSE\0",
        25 => b"C\0",
        26..=29 => b"MOUSE\0",
        30 => b"ENTER\0",
        31 => b"BKSP\0",
        32 => b"SPACE\0",
        33 => b"F\0",
        34 => b"TAB\0",
        35 => b"RMB\0",
        36 => b"Q\0",
        37 => b"LMB\0",
        38 => b"ESC\0",
        39 => b"V\0",
        58 => b"V\0",
        59 => b"TAB\0",
        _ => return None,
    };
    Some(bytes)
}

/// Computes native-proportioned vector keycap box and centered text metrics
/// inside the title's 64-unit vertical icon cell (`y = 0..64`, center `y = 32`).
pub fn keycap_metrics(label: &[u8]) -> KeycapMetrics {
    let n = label.iter().take_while(|&&b| b != 0).count();
    let (slot_w, font_size, text_y) = match n {
        0..=1 => (56.0, 26, 15.0),
        2 => (66.0, 24, 16.5),
        3 => (84.0, 22, 17.5),
        4 => (98.0, 21, 18.0),
        _ => (114.0, 20, 18.5),
    };
    let pill_x = 4.0;
    let pill_y = 9.0;
    let pill_w = slot_w - 8.0;
    let pill_h = 46.0;
    KeycapMetrics {
        slot_w,
        pill_x,
        pill_y,
        pill_w,
        pill_h,
        corner_r: 8.0,
        font_size,
        text_y,
    }
}

/// Returns the reserved layout width (in 64-unit icon space) for a button ID.
pub fn pc_keycap_slot_width(button_id: u32) -> f32 {
    pc_keycap_for_button(button_id).map_or(64.0, |lbl| keycap_metrics(lbl).slot_w)
}

/// Maps a resolved Scarlett gamepad button ID (`4..=39, 58, 59`) to a bracketed
/// NUL-terminated inline text prompt (`[Enter]`, `[Space]`, etc.).
pub fn inline_pc_label_for_button(button_id: u32) -> Option<&'static [u8]> {
    let bytes: &'static [u8] = match button_id {
        4 => b"[Up]\0",
        5 => b"[Down]\0",
        6 => b"[Left]\0",
        7 => b"[E]\0",
        9 => b"[Arrows]\0",
        10 => b"[Up/Down]\0",
        11 => b"[Left/Right]\0",
        12 => b"[W]\0",
        13 => b"[S]\0",
        14 => b"[A]\0",
        15 => b"[D]\0",
        16 => b"[L-Ctrl]\0",
        17..=20 => b"[WASD]\0",
        21..=24 | 26..=29 => b"[Mouse]\0",
        25 => b"[C]\0",
        30 => b"[Enter]\0",
        31 => b"[Backspace]\0",
        32 => b"[Space]\0",
        33 => b"[F]\0",
        34 => b"[Tab]\0",
        35 => b"[RMB]\0",
        36 => b"[Q]\0",
        37 => b"[LMB]\0",
        38 => b"[Esc]\0",
        39 => b"[V]\0",
        58 => b"[V]\0",
        59 => b"[Tab]\0",
        _ => return None,
    };
    Some(bytes)
}

/// Maps well-known `~INPUT_*~` / `~ACTION_*~` token names to context-accurate
/// NUL-terminated inline PC key strings so shared console buttons (e.g. `A`
/// mapped to both `Shift` for sprint and `Enter` for confirm) show the right key.
///
/// Returns `None` for non-input tokens such as `BLIP_*` / `DBLIP_*` or when the
/// caller should fall back to runtime button-ID resolution.
pub fn inline_pc_label_for_token(token: &str) -> Option<&'static [u8]> {
    if !(token.starts_with("INPUT") || token.starts_with("ACTION")) {
        return None;
    }
    let upper = token.to_ascii_uppercase();
    let has = |needle: &str| upper.contains(needle);

    let out: &'static [u8] = if has("FRONTEND_ACCEPT")
        || has("CURSOR_ACCEPT")
        || has("SKIP_CUTSCENE")
    {
        b"[Enter]\0"
    } else if has("FRONTEND_CANCEL") || has("PHONE_CANCEL") {
        b"[Backspace]\0"
    } else if has("FRONTEND_PAUSE") {
        b"[Esc]\0"
    } else if has("FRONTEND_LB")
        || has("SELECT_WEAPON")
        || has("WEAPON_WHEEL")
        || has("HUD_SPECIAL")
    {
        b"[Tab]\0"
    } else if has("FRONTEND_RB") || has("COVER") || has("HANDBRAKE") {
        b"[Q]\0"
    } else if has("FRONTEND_LT") || has("VEH_BRAKE") || has("AIM") {
        b"[RMB]\0"
    } else if has("FRONTEND_RT")
        || has("VEH_ACCELERATE")
        || has("ATTACK")
        || has("FIRE")
    {
        b"[LMB]\0"
    } else if has("FRONTEND_LS") || has("DUCK") || has("STEALTH") || has("HORN") {
        b"[L-Ctrl]\0"
    } else if has("FRONTEND_RS") || has("LOOK_BEHIND") || has("SPECIAL_ABILITY") {
        b"[C]\0"
    } else if has("FRONTEND_X") || has("JUMP") {
        b"[Space]\0"
    } else if has("FRONTEND_Y") || has("VEH_EXIT") {
        b"[F]\0"
    } else if has("SPRINT") {
        b"[L-Shift]\0"
    } else if has("RELOAD") || has("MELEE") {
        b"[R]\0"
    } else if has("CONTEXT")
        || has("TALK")
        || has("PICKUP")
        || has("INTERACT")
        || has("FRONTEND_RIGHT")
    {
        b"[E]\0"
    } else if has("THROW")
        || has("DETONATE")
        || has("DROP_WEAPON")
        || has("FRONTEND_LEFT")
    {
        b"[G]\0"
    } else if has("CELLPHONE") || has("PHONE") {
        b"[M]\0"
    } else if has("FRONTEND_UP") {
        b"[Up]\0"
    } else if has("CHARACTER_WHEEL") || has("MULTIPLAYER_INFO") {
        b"[Z]\0"
    } else if has("FRONTEND_DOWN") {
        b"[Down]\0"
    } else if has("NEXT_CAMERA") || has("CAMERA") {
        b"[V]\0"
    } else if has("LOOK_LR") || has("LOOK_UD") || has("LOOK_UP") || has("LOOK_DOWN") {
        b"[Mouse]\0"
    } else if has("MOVE_LR") {
        b"[A/D]\0"
    } else if has("MOVE_UD") {
        b"[W/S]\0"
    } else if has("MOVE_") {
        b"[WASD]\0"
    } else {
        return None;
    };
    Some(out)
}

/// Chooses keycap font size in pixels based on label character length.
pub fn keycap_font_size(label: &[u8]) -> u32 {
    keycap_metrics(label).font_size
}

/// Formats bold HTML for an AS3 `flash.text.TextField` inside our vector
/// rounded-rect keycap sprite, using `font_name` when available (embedded SWF
/// `FontLib` font).
pub fn format_keycap_html(label: &[u8], font_name: Option<&str>, out: &mut [u8]) -> usize {
    use std::io::Write;
    let text = std::str::from_utf8(label.split(|&b| b == 0).next().unwrap_or(b"")).unwrap_or("");
    let size = keycap_font_size(label);
    let limit = out.len().saturating_sub(1);
    let mut cursor = std::io::Cursor::new(&mut out[..limit]);
    let res = match font_name {
        Some(face) if !face.is_empty() => write!(
            cursor,
            "<FONT FACE='{face}' SIZE='{size}' COLOR='#F5F7FA'><b>{text}</b></FONT>"
        ),
        _ => write!(
            cursor,
            "<FONT SIZE='{size}' COLOR='#F5F7FA'><b>{text}</b></FONT>"
        ),
    };
    let written = if res.is_ok() {
        cursor.position() as usize
    } else {
        0
    };
    out[written] = 0;
    written
}

#[cfg(windows)]
mod win {
    use super::*;
    use std::ffi::CStr;
    use std::sync::{Mutex, OnceLock};
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{
        PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, VirtualProtect,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    #[repr(C, align(16))]
    struct ParsedTokenBuf([u8; 0x100]);

    #[repr(C, align(8))]
    struct As3Slot {
        vtable: usize,
        obj_ptr: usize,
    }

    // SAFETY: `As3Slot` holds an opaque Scaleform object handle accessed only on the UI thread
    // under the `RETAINED_LABELS` mutex.
    unsafe impl Send for As3Slot {}

    /// Owns attached child `TextField` handles keyed by parent icon-pool `out_slot` address.
    ///
    /// Dropping an `As3Slot` (`AS3_SLOT_DROP_RVA`) emits a Scaleform release command that
    /// removes the attached display object from the stage, so each child label handle must
    /// stay alive until its parent `out_slot` pool entry is recycled or becomes invalid.
    fn retained_labels() -> &'static Mutex<Vec<(usize, As3Slot)>> {
        static TABLE: OnceLock<Mutex<Vec<(usize, As3Slot)>>> = OnceLock::new();
        TABLE.get_or_init(|| Mutex::new(Vec::with_capacity(64)))
    }

    #[repr(C, align(8))]
    #[derive(Default)]
    struct SfFillStyle {
        color_abgr: u32,
        _pad: u32,
        complex_ptr: usize,
    }

    #[repr(C, align(8))]
    #[derive(Default)]
    struct SfLineStyle {
        width: f32,
        units: f32,
        flags: u32,
        miter: f32,
        color_abgr: u32,
        _pad: u32,
        complex_ptr: usize,
        dash_ptr: usize,
    }

    const _: () = assert!(size_of::<As3Slot>() == 16);
    const _: () = assert!(size_of::<SfFillStyle>() == 16);
    const _: () = assert!(size_of::<SfLineStyle>() == 40);

    fn store_font_if_needed(ptr: *const u8) {
        if ptr.is_null() || FONT_READY.load(Ordering::Acquire) {
            return;
        }
        // SAFETY: title returned a valid NUL-terminated font name pointer on this UI thread.
        let cstr = unsafe { CStr::from_ptr(ptr.cast()) };
        let bytes = cstr.to_bytes();
        if bytes.is_empty() || bytes.len() >= 63 {
            return;
        }
        // SAFETY: `FONT_READY` acts as a publish guard (`Acquire`/`Release`) on single write.
        unsafe {
            CAPTURED_FONT_BUF[..bytes.len()].copy_from_slice(bytes);
            CAPTURED_FONT_BUF[bytes.len()] = 0;
            CAPTURED_FONT_LEN = bytes.len();
        }
        FONT_READY.store(true, Ordering::Release);
    }

    fn captured_font_name() -> Option<&'static str> {
        if !FONT_READY.load(Ordering::Acquire) {
            let base = IMAGE_BASE.load(Ordering::Acquire);
            if base != 0 {
                type FontLookupFn = unsafe extern "win64" fn(u32, u32) -> *const u8;
                // SAFETY: verified `FUN_144da8040` font string table lookup inside image.
                let f: FontLookupFn =
                    unsafe { std::mem::transmute(base + sites::FONT_LOOKUP_TARGET_RVA) };
                // SAFETY: reads read-only/game-initialized table with default UI hash.
                let ptr = unsafe { f(1, sites::DEFAULT_FONT_HASH) };
                store_font_if_needed(ptr);
            }
        }
        if !FONT_READY.load(Ordering::Acquire) {
            return None;
        }
        // SAFETY: `FONT_READY == true` guarantees immutable initialized slice of `CAPTURED_FONT_BUF`.
        unsafe {
            let len = CAPTURED_FONT_LEN;
            std::str::from_utf8(&CAPTURED_FONT_BUF[..len]).ok()
        }
    }

    extern "C" fn record_font_cb(name: *const u8) -> *const u8 {
        store_font_if_needed(name);
        name
    }

    extern "C" fn resolve_inline_cb(token_cstr: *const u8) -> *const u8 {
        if !is_pc_active() || token_cstr.is_null() {
            return std::ptr::null();
        }
        // SAFETY: `ICON_MGR` guarantees a NUL-terminated token buffer on stack.
        let Ok(token) = unsafe { CStr::from_ptr(token_cstr.cast()) }.to_str() else {
            return std::ptr::null();
        };
        if !(token.starts_with("INPUT") || token.starts_with("ACTION")) {
            return std::ptr::null();
        }
        if let Some(lbl) = inline_pc_label_for_token(token) {
            return lbl.as_ptr();
        }

        // Fallback: ask the title's own token parser for its button ID (`4..=39`).
        let base = IMAGE_BASE.load(Ordering::Acquire);
        if base == 0 {
            return std::ptr::null();
        }
        type SingletonFn = unsafe extern "win64" fn() -> *mut c_void;
        type InitBufFn = unsafe extern "win64" fn(*mut u8);
        type ParseTokenFn = unsafe extern "win64" fn(*mut c_void, *const u8, *mut u8) -> u8;

        // SAFETY: verified helper entry points inside mapped title image.
        let singleton_fn: SingletonFn =
            unsafe { std::mem::transmute(base + sites::ICON_SINGLETON_RVA) };
        let init_buf_fn: InitBufFn =
            unsafe { std::mem::transmute(base + sites::PARSED_BUF_INIT_RVA) };
        let parse_fn: ParseTokenFn =
            unsafe { std::mem::transmute(base + sites::TOKEN_PARSER_RVA) };

        // SAFETY: invokes engine's parser on thread-local stack buffer.
        let singleton = unsafe { singleton_fn() };
        if singleton.is_null() {
            return std::ptr::null();
        }
        let mut buf = ParsedTokenBuf([0; 0x100]);
        // SAFETY: `buf` is 256 bytes aligned to 16 bytes, matching `auStack_4f8`.
        unsafe { init_buf_fn(buf.0.as_mut_ptr()) };
        let ok = unsafe { parse_fn(singleton, token_cstr, buf.0.as_mut_ptr()) };
        if ok == 0 {
            return std::ptr::null();
        }
        let count = u32::from_le_bytes(buf.0[0x18..0x1c].try_into().unwrap_or([0; 4]));
        if count == 0 {
            return std::ptr::null();
        }
        let button_id = u32::from_le_bytes(buf.0[0x00..0x04].try_into().unwrap_or([0; 4]));
        inline_pc_label_for_button(button_id).map_or(std::ptr::null(), <[u8]>::as_ptr)
    }

    unsafe extern "win64" fn icon_measure_cb(
        mgr: *mut c_void,
        token_cstr: *const u8,
        out_w: *mut i32,
        out_h: *mut i32,
        out_pad_x: *mut i32,
        out_pad_y: *mut i32,
        flag1: u8,
        flag2: u8,
    ) -> u8 {
        let base = IMAGE_BASE.load(Ordering::Acquire);
        type OrigMeasureFn = unsafe extern "win64" fn(
            *mut c_void,
            *const u8,
            *mut i32,
            *mut i32,
            *mut i32,
            *mut i32,
            u8,
            u8,
        ) -> u8;
        // SAFETY: verified `ICON_MEASURE_1be4230` entry point inside mapped title image.
        let orig: OrigMeasureFn =
            unsafe { std::mem::transmute(base + sites::ICON_MEASURE_TARGET_RVA) };
        let ok = unsafe { orig(mgr, token_cstr, out_w, out_h, out_pad_x, out_pad_y, flag1, flag2) };
        if ok == 0
            || !is_pc_active()
            || mgr.is_null()
            || token_cstr.is_null()
            || out_w.is_null()
            || out_h.is_null()
        {
            return ok;
        }
        // Only adjust standalone button icon strips (always height == 64 in native icon space).
        // SAFETY: checked non-null; `orig` populated `*out_h`.
        if unsafe { *out_h } != 64 {
            return ok;
        }
        // SAFETY: `token_cstr` is a NUL-terminated icon markup string passed by the title.
        let Ok(raw_token) = unsafe { CStr::from_ptr(token_cstr.cast()) }.to_str() else {
            return ok;
        };
        let trimmed = raw_token.strip_prefix('~').unwrap_or(raw_token);
        if !(trimmed.starts_with("INPUT") || trimmed.starts_with("ACTION")) {
            return ok;
        }

        type InitBufFn = unsafe extern "win64" fn(*mut u8);
        type ParseTokenFn = unsafe extern "win64" fn(*mut c_void, *const u8, *mut u8) -> u8;
        // SAFETY: verified token parser entry points inside mapped title image.
        let init_buf_fn: InitBufFn =
            unsafe { std::mem::transmute(base + sites::PARSED_BUF_INIT_RVA) };
        let parse_fn: ParseTokenFn =
            unsafe { std::mem::transmute(base + sites::TOKEN_PARSER_RVA) };

        let mut buf = ParsedTokenBuf([0; 0x100]);
        // SAFETY: 256-byte 16-byte-aligned stack buffer matching `FUN_141be3da0`.
        unsafe { init_buf_fn(buf.0.as_mut_ptr()) };
        if unsafe { parse_fn(mgr, token_cstr, buf.0.as_mut_ptr()) } == 0 {
            return ok;
        }
        let count = u32::from_le_bytes(buf.0[0x18..0x1c].try_into().unwrap_or([0; 4])) as usize;
        let kind = u32::from_le_bytes(buf.0[0x1c..0x20].try_into().unwrap_or([0; 4]));
        if kind != 5 || count == 0 || count > 6 {
            return ok;
        }
        let mut total_w = 0.0_f32;
        for i in 0..count {
            let off = i * 4;
            let btn_id = u32::from_le_bytes(buf.0[off..off + 4].try_into().unwrap_or([0; 4]));
            total_w += pc_keycap_slot_width(btn_id);
        }
        let pad_x = if out_pad_x.is_null() {
            0
        } else {
            // SAFETY: checked non-null.
            unsafe { *out_pad_x }
        };
        if count > 1 {
            total_w += ((count - 1) as i32 * (pad_x + 8)) as f32;
        }
        // SAFETY: checked non-null.
        unsafe { *out_w = total_w.round().max(1.0) as i32 };
        ok
    }

    extern "C" fn attach_pc_keycap_cb(
        parent_mc: *mut c_void,
        out_slot: *mut c_void,
        orig_class_name: *const u8,
        args: *const c_void,
        button_id: u32,
        _is_complex: u32,
    ) -> u8 {
        LAST_KEYCAP_W_BITS.store(64.0_f32.to_bits(), Ordering::Release);

        let base = IMAGE_BASE.load(Ordering::Acquire);
        type AttachFn = unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            *const u8,
            *const c_void,
            i32,
            i32,
            i64,
        ) -> u8;
        // SAFETY: verified `AS3_ATTACH_59AB40` entry point inside title image.
        let orig_attach: AttachFn =
            unsafe { std::mem::transmute(base + sites::STANDALONE_ATTACH_TARGET_RVA) };

        if !is_pc_active() {
            return unsafe { orig_attach(parent_mc, out_slot, orig_class_name, args, 1, 0, 0) };
        }
        let Some(keycap) = pc_keycap_for_button(button_id) else {
            return unsafe { orig_attach(parent_mc, out_slot, orig_class_name, args, 1, 0, 0) };
        };

        // Attach a `flash.display.Sprite` container at `out_slot` so the title's
        // `SetDisplayMatrix` moves and scales the vector pill and label together.
        // SAFETY: invokes the title's own Scaleform AS3 object creation helper.
        let ok = unsafe {
            orig_attach(
                parent_mc,
                out_slot,
                c"flash.display.Sprite".as_ptr().cast(),
                args,
                1,
                0,
                0,
            )
        };
        if ok == 0 {
            return unsafe { orig_attach(parent_mc, out_slot, orig_class_name, args, 1, 0, 0) };
        }

        let metrics = keycap_metrics(keycap);
        LAST_KEYCAP_W_BITS.store(metrics.slot_w.to_bits(), Ordering::Release);

        type SetStrFn = unsafe extern "win64" fn(*mut c_void, *const i8, *const u8, u8) -> u8;
        type SetBoolFn = unsafe extern "win64" fn(*mut c_void, *const i8, u8, u8);
        type SetNumFn = unsafe extern "win64" fn(*mut c_void, *const i8, f64, u8);
        type GetNumFn = unsafe extern "win64" fn(*mut c_void, *const i8, *mut f64) -> u8;
        type SlotInitFn = unsafe extern "win64" fn(*mut As3Slot);
        type SlotDropFn = unsafe extern "win64" fn(*mut As3Slot);
        type SlotValidFn = unsafe extern "win64" fn(*mut As3Slot) -> u8;
        type SfMakeStyleFn = unsafe extern "win64" fn(
            *mut SfFillStyle,
            *mut SfLineStyle,
            u32,
            f32,
            f32,
            u32,
            f32,
        );
        type SfDrawRoundRectFn = unsafe extern "win64" fn(
            *mut c_void,
            *const [f32; 2],
            *const [f32; 2],
            *const SfFillStyle,
            *const SfLineStyle,
            f32,
            f32,
            f32,
            f32,
        );

        // SAFETY: verified Scaleform AS3 and vector drawing helper entry points inside image.
        let set_str: SetStrFn = unsafe { std::mem::transmute(base + sites::AS3_SET_STR_RVA) };
        let set_bool: SetBoolFn = unsafe { std::mem::transmute(base + sites::AS3_SET_BOOL_RVA) };
        let set_num: SetNumFn = unsafe { std::mem::transmute(base + sites::AS3_SET_NUM_RVA) };
        let get_num: GetNumFn = unsafe { std::mem::transmute(base + sites::AS3_GET_NUM_RVA) };
        let slot_init: SlotInitFn = unsafe { std::mem::transmute(base + sites::AS3_SLOT_INIT_RVA) };
        let slot_drop: SlotDropFn = unsafe { std::mem::transmute(base + sites::AS3_SLOT_DROP_RVA) };
        let slot_valid: SlotValidFn =
            unsafe { std::mem::transmute(base + sites::AS3_SLOT_VALID_RVA) };
        let sf_make_style: SfMakeStyleFn =
            unsafe { std::mem::transmute(base + sites::SF_MAKE_STYLE_RVA) };
        let sf_draw_round_rect: SfDrawRoundRectFn =
            unsafe { std::mem::transmute(base + sites::SF_DRAW_ROUND_RECT_RVA) };

        // SAFETY: draws the rounded-rect keycap directly onto `out_slot.graphics` (always behind
        // display-list children), attaches a centered child `TextField`, and retains the child
        // handle in `retained_labels()` so Scaleform never removes it prematurely.
        unsafe {
            set_bool(out_slot, c"mouseEnabled".as_ptr(), 0, 1);
            set_bool(out_slot, c"mouseChildren".as_ptr(), 0, 1);

            let mut fill = SfFillStyle::default();
            let mut line = SfLineStyle::default();
            // Dark charcoal translucent fill (`#14161B` @ 92%) + crisp off-white keycap rim
            // (`#E6E9EF` @ 95%, 44 twips = 2.2 units in 64-unit icon space).
            sf_make_style(&mut fill, &mut line, 0xFF14_161B, 92.0, 44.0, 0xFFE6_E9EF, 95.0);
            let pos = [metrics.pill_x, metrics.pill_y];
            let size = [metrics.pill_w, metrics.pill_h];
            sf_draw_round_rect(
                out_slot,
                &pos,
                &size,
                &fill,
                &line,
                metrics.corner_r,
                metrics.corner_r,
                -1.0,
                -1.0,
            );

            let mut tf_slot = As3Slot {
                vtable: 0,
                obj_ptr: 0,
            };
            slot_init(&mut tf_slot);
            let tf_ptr: *mut c_void = (&mut tf_slot as *mut As3Slot).cast();
            let tf_ok = orig_attach(
                out_slot,
                tf_ptr,
                c"flash.text.TextField".as_ptr().cast(),
                c"lbl".as_ptr().cast(),
                1,
                0,
                0,
            );
            if tf_ok != 0 {
                set_bool(tf_ptr, c"selectable".as_ptr(), 0, 1);
                set_bool(tf_ptr, c"mouseEnabled".as_ptr(), 0, 1);
                set_bool(tf_ptr, c"wordWrap".as_ptr(), 0, 1);
                set_bool(tf_ptr, c"background".as_ptr(), 0, 1);
                set_bool(tf_ptr, c"border".as_ptr(), 0, 1);
                set_str(tf_ptr, c"autoSize".as_ptr(), c"left".as_ptr().cast(), 1);
                set_num(tf_ptr, c"textColor".as_ptr(), f64::from(0xF5F7FAu32), 1);

                let font = captured_font_name();
                if font.is_some() {
                    set_bool(tf_ptr, c"embedFonts".as_ptr(), 1, 1);
                }
                let mut html_buf = [0u8; 256];
                let written = format_keycap_html(keycap, font, &mut html_buf);
                if written > 0 {
                    set_str(tf_ptr, c"htmlText".as_ptr(), html_buf.as_ptr(), 1);
                } else {
                    set_str(tf_ptr, c"text".as_ptr(), keycap.as_ptr(), 1);
                }

                let mut w = 0.0_f64;
                let mut h = 0.0_f64;
                let mut tw = 0.0_f64;
                let mut th = 0.0_f64;
                let got_w = get_num(tf_ptr, c"width".as_ptr(), &mut w) != 0 && w > 1.0 && w < 400.0;
                let got_h = get_num(tf_ptr, c"height".as_ptr(), &mut h) != 0 && h > 1.0 && h < 200.0;
                let got_tw =
                    get_num(tf_ptr, c"textWidth".as_ptr(), &mut tw) != 0 && tw > 1.0 && tw < 400.0;
                let got_th =
                    get_num(tf_ptr, c"textHeight".as_ptr(), &mut th) != 0 && th > 1.0 && th < 200.0;

                let char_n = keycap.iter().take_while(|&&b| b != 0).count().max(1) as f64;
                let eff_w = if got_tw {
                    tw + 4.0
                } else if got_w {
                    w
                } else {
                    char_n * f64::from(metrics.font_size) * 0.60 + 6.0
                };
                let eff_h = if got_th {
                    th + 4.0
                } else if got_h {
                    h
                } else {
                    f64::from(metrics.font_size) * 1.25 + 4.0
                };
                let tx = (f64::from(metrics.slot_w) - eff_w) * 0.5;
                // Optical +1.5 offset compensates for unused descender room in all-caps labels.
                let ty = (64.0 - eff_h) * 0.5 + 1.5;
                set_num(tf_ptr, c"x".as_ptr(), tx, 1);
                set_num(tf_ptr, c"y".as_ptr(), ty, 1);

                // Retain `tf_slot` by parent `out_slot` pool address, releasing any prior handle
                // for that slot or any expired handles whose parent movie was torn down.
                let key = out_slot as usize;
                if let Ok(mut table) = retained_labels().lock() {
                    if let Some(pos) = table.iter().position(|(k, _)| *k == key) {
                        let (_, mut old) = table.swap_remove(pos);
                        slot_drop(&mut old);
                    }
                    if table.len() >= 256 {
                        let mut i = 0;
                        while i < table.len() {
                            if slot_valid(&mut table[i].1) == 0 {
                                let (_, mut dead) = table.swap_remove(i);
                                slot_drop(&mut dead);
                            } else {
                                i += 1;
                            }
                        }
                    }
                    table.push((key, tf_slot));
                } else {
                    // Fallback: avoid dropping live child handle on poisoned lock.
                    std::mem::forget(tf_slot);
                }

                static LOG_COUNT: AtomicU32 = AtomicU32::new(0);
                if LOG_COUNT.fetch_add(1, Ordering::Relaxed) < 6 {
                    let lbl = std::str::from_utf8(
                        keycap.split(|&b| b == 0).next().unwrap_or(b""),
                    )
                    .unwrap_or("?");
                    tracing::info!(
                        label = lbl,
                        font = font.unwrap_or("<none>"),
                        tw,
                        th,
                        tx,
                        ty,
                        slot_w = metrics.slot_w,
                        "pc_prompts: attached retained vector keycap"
                    );
                }
            } else {
                slot_drop(&mut tf_slot);
            }
        }
        1
    }

    unsafe fn patch_rx_site(at: usize, bytes: &[u8]) -> Result<(), &'static str> {
        // SAFETY: caller ensures `at..at+bytes.len()` belongs to the mapped executable `.text`.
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
        // SAFETY: `stub_addr` comes from `console_insn::near` RWX allocation.
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), stub_addr as *mut u8, code.len());
            let mut old = 0u32;
            let _ = VirtualProtect(stub_addr as *const _, code.len(), PAGE_EXECUTE_READ, &mut old);
            let _ = FlushInstructionCache(GetCurrentProcess(), stub_addr as *const _, code.len());
        }
        Ok(())
    }

    fn encode_jmp_rel32(at: usize, to: usize) -> Option<[u8; 5]> {
        let delta = (to as i128) - (at as i128) - 5;
        let rel = i32::try_from(delta).ok()?;
        let b = rel.to_le_bytes();
        Some([0xe9, b[0], b[1], b[2], b[3]])
    }

    fn push_abs_jmp(buf: &mut Vec<u8>, target: usize) {
        buf.extend_from_slice(&[0xff, 0x25, 0x00, 0x00, 0x00, 0x00]);
        buf.extend_from_slice(&(target as u64).to_le_bytes());
    }

    fn build_abs_jmp_trampoline(target: usize) -> [u8; 12] {
        // `mov rax, imm64 ; jmp rax` — preserves all Win64 argument regs & stack args.
        let mut buf = [0u8; 12];
        buf[0] = 0x48;
        buf[1] = 0xb8;
        buf[2..10].copy_from_slice(&(target as u64).to_le_bytes());
        buf[10] = 0xff;
        buf[11] = 0xe0;
        buf
    }

    fn build_font_post_call_stub(orig_fn: usize, record_cb: usize) -> [u8; 36] {
        let mut buf = [0u8; 36];
        buf[0..4].copy_from_slice(&[0x48, 0x83, 0xec, 0x28]);
        buf[4..6].copy_from_slice(&[0x48, 0xb8]);
        buf[6..14].copy_from_slice(&(orig_fn as u64).to_le_bytes());
        buf[14..16].copy_from_slice(&[0xff, 0xd0]);
        buf[16..19].copy_from_slice(&[0x48, 0x89, 0xc1]);
        buf[19..21].copy_from_slice(&[0x48, 0xb8]);
        buf[21..29].copy_from_slice(&(record_cb as u64).to_le_bytes());
        buf[29..31].copy_from_slice(&[0xff, 0xd0]);
        buf[31..35].copy_from_slice(&[0x48, 0x83, 0xc4, 0x28]);
        buf[35] = 0xc3;
        buf
    }

    fn build_inline_token_stub(
        resolve_cb: usize,
        append_fn: usize,
        cont_addr: usize,
        skip_addr: usize,
    ) -> Vec<u8> {
        let mut b = Vec::with_capacity(128);
        // rcx = &cStack_378 ([rsp + 0x180])
        b.extend_from_slice(&[0x48, 0x8d, 0x8c, 0x24, 0x80, 0x01, 0x00, 0x00]);
        // Preserve rbp ("~%d~" fmt ptr) & align RSP to 16B for Win64 C call
        b.extend_from_slice(&[0x55, 0x48, 0x89, 0xe5, 0x48, 0x83, 0xec, 0x20, 0x48, 0x83, 0xe4, 0xf0]);
        b.extend_from_slice(&[0x48, 0xb8]);
        b.extend_from_slice(&(resolve_cb as u64).to_le_bytes());
        b.extend_from_slice(&[0xff, 0xd0]);
        b.extend_from_slice(&[0x48, 0x89, 0xec, 0x5d]);
        // test rax, rax ; jz orig_path
        b.extend_from_slice(&[0x48, 0x85, 0xc0, 0x74, 0x00]);
        let jz_disp_pos = b.len() - 1;
        // PC key matched -> append_cstr(rsi, rax)
        b.extend_from_slice(&[0x48, 0x89, 0xf1, 0x48, 0x89, 0xc2]);
        b.extend_from_slice(&[0x55, 0x48, 0x89, 0xe5, 0x48, 0x83, 0xec, 0x20, 0x48, 0x83, 0xe4, 0xf0]);
        b.extend_from_slice(&[0x48, 0xb8]);
        b.extend_from_slice(&(append_fn as u64).to_le_bytes());
        b.extend_from_slice(&[0xff, 0xd0]);
        b.extend_from_slice(&[0x48, 0x89, 0xec, 0x5d]);
        b.extend_from_slice(&[0xeb, 0x00]);
        let jmp_skip_disp_pos = b.len() - 1;

        // orig_path (non-input tokens e.g. BLIP_): execute displaced `lea rax, [rsp+0x180]`
        let orig_label = b.len();
        b.extend_from_slice(&[0x48, 0x8d, 0x84, 0x24, 0x80, 0x01, 0x00, 0x00]);
        push_abs_jmp(&mut b, cont_addr);

        let skip_label = b.len();
        push_abs_jmp(&mut b, skip_addr);

        b[jz_disp_pos] = (orig_label - (jz_disp_pos + 1)) as u8;
        b[jmp_skip_disp_pos] = (skip_label - (jmp_skip_disp_pos + 1)) as u8;
        b
    }

    fn build_standalone_attach_stub(attach_cb: usize) -> [u8; 34] {
        let mut buf = [0u8; 34];
        buf[0..4].copy_from_slice(&[0x48, 0x83, 0xec, 0x38]);
        buf[4..9].copy_from_slice(&[0x44, 0x89, 0x6c, 0x24, 0x20]);
        buf[9..13].copy_from_slice(&[0x40, 0x0f, 0xb6, 0xc5]);
        buf[13..17].copy_from_slice(&[0x89, 0x44, 0x24, 0x28]);
        buf[17..19].copy_from_slice(&[0x48, 0xb8]);
        buf[19..27].copy_from_slice(&(attach_cb as u64).to_le_bytes());
        buf[27..29].copy_from_slice(&[0xff, 0xd0]);
        buf[29..33].copy_from_slice(&[0x48, 0x83, 0xc4, 0x38]);
        buf[33] = 0xc3;
        buf
    }

    fn build_out_size_store_stub(width_bits_ptr: usize) -> [u8; 30] {
        // Replaces `vmovlps [rsi + rax*8], xmm6` (`0x2a530ca`):
        // 1. Executes original `vmovlps` (writes `(64.0f, 64.0f)` so height lane is untouched).
        // 2. Atomically reads `LAST_KEYCAP_W_BITS` and resets it to `64.0f`.
        // 3. Overwrites the width lane `[rsi + rax*8]` with the exact keycap slot width.
        // Preserves all general registers, XMM registers, and EFLAGS.
        let mut buf = [0u8; 30];
        buf[0..5].copy_from_slice(&[0xc5, 0xf8, 0x13, 0x34, 0xc6]); // vmovlps [rsi+rax*8], xmm6
        buf[5] = 0x51; // push rcx
        buf[6] = 0x52; // push rdx
        buf[7..9].copy_from_slice(&[0x48, 0xb9]); // mov rcx, imm64
        buf[9..17].copy_from_slice(&(width_bits_ptr as u64).to_le_bytes());
        buf[17..22].copy_from_slice(&[0xba, 0x00, 0x00, 0x80, 0x42]); // mov edx, 0x42800000 (64.0f)
        buf[22..24].copy_from_slice(&[0x87, 0x11]); // xchg [rcx], edx
        buf[24..27].copy_from_slice(&[0x89, 0x14, 0xc6]); // mov [rsi+rax*8], edx
        buf[27] = 0x5a; // pop rdx
        buf[28] = 0x59; // pop rcx
        buf[29] = 0xc3; // ret
        buf
    }

    /// Installs verified inline, standalone, and layout-measurement PC prompt hooks
    /// into `[base, base + size)`.
    ///
    /// # Safety
    /// `base..base + size` must be a mapped title image that has not started running code yet.
    pub unsafe fn apply(
        base: usize,
        size: usize,
        active: fn() -> bool,
    ) -> Result<PromptHookReport, &'static str> {
        IMAGE_BASE.store(base, Ordering::Release);
        ACTIVE_FN.store(active as usize, Ordering::Release);
        LAST_KEYCAP_W_BITS.store(64.0_f32.to_bits(), Ordering::Release);

        let mut report = PromptHookReport::default();

        // 1. Font capture post-call hook
        if sites::FONT_LOOKUP_CALL_RVA + 5 <= size {
            let at = base + sites::FONT_LOOKUP_CALL_RVA;
            // SAFETY: readable mapped `.text`.
            let actual = unsafe { std::slice::from_raw_parts(at as *const u8, 5) };
            if actual == sites::FONT_LOOKUP_BYTES {
                let stub = crate::console_insn::near(at)
                    .ok_or("no near page for font capture hook")?;
                let call = crate::bench_hook::encode_call_rel32(at, stub)
                    .ok_or("font capture hook out of rel32 range")?;
                let code = build_font_post_call_stub(
                    base + sites::FONT_LOOKUP_TARGET_RVA,
                    record_font_cb as *const () as usize,
                );
                // SAFETY: verified call site and private RWX near block.
                unsafe {
                    seal_near_stub(stub, &code)?;
                    patch_rx_site(at, &call)?;
                }
                report.font_capture = true;
            }
        }

        // 2. Inline `~INPUT_*~` / `~ACTION_*~` prompt hook
        if sites::INLINE_TOKEN_RVA + 8 <= size {
            let at = base + sites::INLINE_TOKEN_RVA;
            // SAFETY: readable mapped `.text`.
            let actual = unsafe { std::slice::from_raw_parts(at as *const u8, 8) };
            if actual == sites::INLINE_TOKEN_BYTES {
                let stub = crate::console_insn::near(at)
                    .ok_or("no near page for inline prompt hook")?;
                let jmp5 = encode_jmp_rel32(at, stub)
                    .ok_or("inline prompt hook out of rel32 range")?;
                let mut patch = [0x90u8; 8];
                patch[..5].copy_from_slice(&jmp5);
                let code = build_inline_token_stub(
                    resolve_inline_cb as *const () as usize,
                    base + sites::APPEND_CSTR_RVA,
                    base + sites::INLINE_TOKEN_CONT_RVA,
                    base + sites::INLINE_TOKEN_SKIP_RVA,
                );
                // SAFETY: verified 8-byte instruction boundary and private near block.
                unsafe {
                    seal_near_stub(stub, &code)?;
                    patch_rx_site(at, &patch)?;
                }
                report.inline_tokens = true;
            }
        }

        // 3. Standalone HUD / Pause Menu vector keycap hook
        if sites::STANDALONE_ATTACH_CALL_RVA + 5 <= size {
            let at = base + sites::STANDALONE_ATTACH_CALL_RVA;
            // SAFETY: readable mapped `.text`.
            let actual = unsafe { std::slice::from_raw_parts(at as *const u8, 5) };
            if actual == sites::STANDALONE_ATTACH_BYTES {
                let stub = crate::console_insn::near(at)
                    .ok_or("no near page for standalone icon hook")?;
                let call = crate::bench_hook::encode_call_rel32(at, stub)
                    .ok_or("standalone icon hook out of rel32 range")?;
                let code = build_standalone_attach_stub(attach_pc_keycap_cb as *const () as usize);
                // SAFETY: verified call site and private near block.
                unsafe {
                    seal_near_stub(stub, &code)?;
                    patch_rx_site(at, &call)?;
                }
                report.standalone_icons = true;
            }
        }

        // 4. Standalone icon strip width-reservation hook (`ICON_MEASURE_1be4230`)
        if sites::ICON_MEASURE_CALL_RVA + 5 <= size {
            let at = base + sites::ICON_MEASURE_CALL_RVA;
            // SAFETY: readable mapped `.text`.
            let actual = unsafe { std::slice::from_raw_parts(at as *const u8, 5) };
            if actual == sites::ICON_MEASURE_BYTES {
                let stub = crate::console_insn::near(at)
                    .ok_or("no near page for icon measure hook")?;
                let call = crate::bench_hook::encode_call_rel32(at, stub)
                    .ok_or("icon measure hook out of rel32 range")?;
                let code = build_abs_jmp_trampoline(icon_measure_cb as *const () as usize);
                // SAFETY: verified 5-byte call site and private near block.
                unsafe {
                    seal_near_stub(stub, &code)?;
                    patch_rx_site(at, &call)?;
                }
                report.icon_measure = true;
            }
        }

        // 5. Per-button output width store hook (`OUT_SIZE_STORE_RVA`)
        if sites::OUT_SIZE_STORE_RVA + 5 <= size {
            let at = base + sites::OUT_SIZE_STORE_RVA;
            // SAFETY: readable mapped `.text`.
            let actual = unsafe { std::slice::from_raw_parts(at as *const u8, 5) };
            if actual == sites::OUT_SIZE_STORE_BYTES {
                let stub = crate::console_insn::near(at)
                    .ok_or("no near page for icon out-size store hook")?;
                let call = crate::bench_hook::encode_call_rel32(at, stub)
                    .ok_or("icon out-size store hook out of rel32 range")?;
                let code =
                    build_out_size_store_stub((&raw const LAST_KEYCAP_W_BITS) as usize);
                // SAFETY: verified 5-byte `vmovlps` instruction and private near block.
                unsafe {
                    seal_near_stub(stub, &code)?;
                    patch_rx_site(at, &call)?;
                }
                report.out_size_store = true;
            }
        }

        Ok(report)
    }
}

/// Installs visual PC key prompt replacements inside the mapped title image
/// (`[base, base + size)`). Only active when `active()` returns `true`.
///
/// # Safety
/// `base..base + size` must be a mapped executable image whose code has not yet run.
#[cfg(windows)]
pub unsafe fn apply(
    base: usize,
    size: usize,
    active: fn() -> bool,
) -> Result<PromptHookReport, &'static str> {
    // SAFETY: forwarded directly to Windows installer with same safety contract.
    unsafe { win::apply(base, size, active) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_every_standard_xbox_button_id_to_pc_keycap() {
        assert_eq!(pc_keycap_for_button(30), Some(&b"ENTER\0"[..]));
        assert_eq!(pc_keycap_for_button(31), Some(&b"BKSP\0"[..]));
        assert_eq!(pc_keycap_for_button(32), Some(&b"SPACE\0"[..]));
        assert_eq!(pc_keycap_for_button(33), Some(&b"F\0"[..]));
        assert_eq!(pc_keycap_for_button(34), Some(&b"TAB\0"[..]));
        assert_eq!(pc_keycap_for_button(35), Some(&b"RMB\0"[..]));
        assert_eq!(pc_keycap_for_button(36), Some(&b"Q\0"[..]));
        assert_eq!(pc_keycap_for_button(37), Some(&b"LMB\0"[..]));
        assert_eq!(pc_keycap_for_button(38), Some(&b"ESC\0"[..]));
        assert_eq!(pc_keycap_for_button(39), Some(&b"V\0"[..]));
        assert_eq!(pc_keycap_for_button(16), Some(&b"CTRL\0"[..]));
        assert_eq!(pc_keycap_for_button(25), Some(&b"C\0"[..]));
        assert_eq!(pc_keycap_for_button(17), Some(&b"WASD\0"[..]));
        assert_eq!(pc_keycap_for_button(26), Some(&b"MOUSE\0"[..]));
        assert_eq!(pc_keycap_for_button(7), Some(&b"E\0"[..]));
        assert_eq!(pc_keycap_for_button(999), None);
    }

    #[test]
    fn keycap_metrics_center_vertically_and_scale_width_by_label_length() {
        let m1 = keycap_metrics(b"F\0");
        let m3 = keycap_metrics(b"TAB\0");
        let m5 = keycap_metrics(b"SPACE\0");
        // Every rounded keycap pill is vertically centered at y = 32 inside the 64-unit cell.
        for m in [m1, m3, m5] {
            let center_y = m.pill_y + m.pill_h * 0.5;
            assert!((center_y - 32.0).abs() < 1e-4, "expected center 32.0, got {center_y}");
            assert!(m.pill_w < m.slot_w);
        }
        assert!(m1.slot_w < m3.slot_w && m3.slot_w < m5.slot_w);
        assert_eq!(pc_keycap_slot_width(32), m5.slot_w);
        assert_eq!(pc_keycap_slot_width(999), 64.0);
    }

    #[test]
    fn maps_inline_tokens_by_context_and_leaves_blips_untouched() {
        assert_eq!(
            inline_pc_label_for_token("INPUT_FRONTEND_ACCEPT"),
            Some(&b"[Enter]\0"[..])
        );
        assert_eq!(
            inline_pc_label_for_token("INPUT_SPRINT"),
            Some(&b"[L-Shift]\0"[..])
        );
        assert_eq!(
            inline_pc_label_for_token("INPUT_JUMP"),
            Some(&b"[Space]\0"[..])
        );
        assert_eq!(
            inline_pc_label_for_token("INPUT_ATTACK"),
            Some(&b"[LMB]\0"[..])
        );
        assert_eq!(
            inline_pc_label_for_token("INPUT_AIM"),
            Some(&b"[RMB]\0"[..])
        );
        assert_eq!(
            inline_pc_label_for_token("INPUT_VEH_EXIT"),
            Some(&b"[F]\0"[..])
        );
        assert_eq!(
            inline_pc_label_for_token("INPUT_RELOAD"),
            Some(&b"[R]\0"[..])
        );
        assert_eq!(
            inline_pc_label_for_token("INPUT_CONTEXT"),
            Some(&b"[E]\0"[..])
        );
        assert_eq!(
            inline_pc_label_for_token("ACTION_STEALTH"),
            Some(&b"[L-Ctrl]\0"[..])
        );
        assert_eq!(inline_pc_label_for_token("BLIP_OBJECTIVE"), None);
        assert_eq!(inline_pc_label_for_token("DBLIP_PLAYER"), None);
    }

    #[test]
    fn keycap_html_formats_bold_with_and_without_font() {
        let mut buf = [0u8; 256];
        let n1 = format_keycap_html(b"ENTER\0", Some("$Font2"), &mut buf);
        assert_eq!(
            &buf[..n1],
            b"<FONT FACE='$Font2' SIZE='20' COLOR='#F5F7FA'><b>ENTER</b></FONT>"
        );
        assert_eq!(buf[n1], 0);

        let n2 = format_keycap_html(b"E\0", None, &mut buf);
        assert_eq!(
            &buf[..n2],
            b"<FONT SIZE='26' COLOR='#F5F7FA'><b>E</b></FONT>"
        );
        assert_eq!(buf[n2], 0);
    }

    #[cfg(windows)]
    #[test]
    fn unreadable_image_buffer_is_a_safe_noop() {
        let mut fake = [0u8; 4096];
        let always_on: fn() -> bool = || true;
        // SAFETY: tests a small dummy buffer with non-matching site bytes.
        let report = unsafe { win::apply(fake.as_mut_ptr() as usize, fake.len(), always_on) };
        assert_eq!(report, Ok(PromptHookReport::default()));
    }
}
