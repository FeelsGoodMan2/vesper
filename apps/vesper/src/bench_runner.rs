//! Clean-room, TOML-driven multi-scene in-engine benchmark runner.
//!
//! Activated exclusively when `VESPER_BENCH_SCRIPT=<path-to-suite.toml>` is set.
//! All build-specific RVAs, native entry points, and scenario coordinates live
//! outside the repository in the external TOML suite file so this runner stays
//! completely title-agnostic.

use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use serde::Deserialize;
use vesper_hle::{BenchPad, bench_telemetry, set_bench_pad};
use vesper_loader::bench_hook::{CallHookSite, apply_verified_patch, install_post_call_hook};

/// 16-byte aligned script native invocation context matching the title VM ABI.
#[repr(C, align(16))]
struct NativeCallContext {
    args: *mut u64,
    ret: *mut u64,
    arg_count: i32,
    ret_count: i32,
}

type NativeHandlerFn = unsafe extern "C" fn(*mut NativeCallContext);

/// Packs world-space `(x, y, z)` coordinates into the 128-bit packed world
/// vector format `[f32 x, f32 y, f32 z, i16 sector_x, i16 sector_y]` (32 m sectors).
pub fn pack_world_vec(x: f32, y: f32, z: f32) -> [u64; 2] {
    let sx = (x / 32.0).trunc() as i32 as i16;
    let sy = (y / 32.0).trunc() as i32 as i16;
    let lo = (x.to_bits() as u64) | ((y.to_bits() as u64) << 32);
    let sector_word = ((sx as u16) as u32) | (((sy as u16) as u32) << 16);
    let hi = (z.to_bits() as u64) | ((sector_word as u64) << 32);
    [lo, hi]
}

/// Unpacks a 128-bit world vector back into `(x, y, z)`.
pub fn unpack_world_vec(v: [u64; 2]) -> (f32, f32, f32) {
    let x = f32::from_bits(v[0] as u32);
    let y = f32::from_bits((v[0] >> 32) as u32);
    let z = f32::from_bits(v[1] as u32);
    (x, y, z)
}

#[derive(Debug, Deserialize)]
struct SuiteConfig {
    #[serde(default = "default_warmup_ms")]
    warmup_ms: u64,
    #[serde(default)]
    exit_on_complete: bool,
    hook: HookConfig,
    #[serde(default)]
    patches: Vec<ImagePatchConfig>,
    natives: NativesConfig,
    #[serde(default)]
    registry: Option<RegistryConfig>,
    scenes: Vec<SceneConfig>,
}

#[derive(Debug, Clone, Deserialize)]
struct ImagePatchConfig {
    #[serde(default)]
    label: String,
    rva: u64,
    expected_bytes: Vec<u8>,
    patch_bytes: Vec<u8>,
}

fn default_warmup_ms() -> u64 {
    3000
}

#[derive(Debug, Deserialize)]
struct HookConfig {
    call_rva: u64,
    target_rva: u64,
    expected_bytes: [u8; 5],
}

#[derive(Debug, Deserialize)]
struct NativesConfig {
    player_ped_id: u64,
    get_entity_coords: u64,
    get_entity_speed: u64,
    does_entity_exist: u64,
    set_entity_coords: u64,
    set_ped_into_vehicle: u64,
    request_model: u64,
    #[serde(default)]
    set_model_as_no_longer_needed: u64,
    new_load_scene_start: u64,
    new_load_scene_stop: u64,
    #[serde(default)]
    is_new_load_scene_loaded: u64,
    create_vehicle: u64,
    #[serde(default)]
    spawn_vehicle_direct: u64,
    #[serde(default)]
    entity_ptr_to_guid: u64,
    #[allow(dead_code)]
    #[serde(default)]
    get_closest_vehicle: u64,
    task_wander_standard: u64,
    task_vehicle_drive_to_coord: u64,
    #[allow(dead_code)]
    #[serde(default)]
    task_plane_mission: u64,
    #[allow(dead_code)]
    #[serde(default)]
    task_boat_mission: u64,
    #[serde(default)]
    set_vehicle_engine_on: u64,
    #[serde(default)]
    control_landing_gear: u64,
    #[allow(dead_code)]
    #[serde(default)]
    delete_vehicle: u64,
    #[serde(default)]
    clear_ped_tasks_immediately: u64,
    #[serde(default)]
    freeze_entity_position: u64,
    #[serde(default)]
    set_entity_can_be_damaged: u64,
    #[serde(default)]
    set_entity_proofs: u64,
    #[serde(default)]
    set_entity_invincible: u64,
    #[serde(default)]
    set_entity_velocity: u64,
    get_game_timer: u64,
    #[serde(default)]
    set_clock_time: u64,
}

#[derive(Debug, Deserialize)]
struct RegistryConfig {
    array_ptr_rva: u64,
    stride_rva: u64,
    bitmap_rva: u64,
    #[serde(default = "default_bucket_count_rva")]
    bucket_count_rva: u64,
    #[serde(default = "default_bucket_table_rva")]
    bucket_table_rva: u64,
    #[serde(default = "default_hash_offset")]
    hash_offset: usize,
    #[serde(default = "default_type_offset")]
    type_offset: usize,
    #[serde(default = "default_vehicle_type_value")]
    vehicle_type_value: u8,
    #[serde(default = "default_class_offset")]
    class_offset: usize,
}

fn default_bucket_count_rva() -> u64 {
    0
}
fn default_bucket_table_rva() -> u64 {
    0
}
fn default_hash_offset() -> usize {
    0x60
}
fn default_type_offset() -> usize {
    0x99
}
fn default_vehicle_type_value() -> u8 {
    5
}
fn default_class_offset() -> usize {
    0x1dc
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "snake_case")]
enum SceneMode {
    Drive,
    Walk,
    Fly,
    Boat,
    Scout,
}

#[derive(Debug, Clone, Deserialize)]
struct SceneConfig {
    id: String,
    label: String,
    mode: SceneMode,
    start_pos: [f32; 3],
    #[serde(default)]
    dest_pos: Option<[f32; 3]>,
    #[serde(default)]
    heading_deg: f32,
    #[serde(default)]
    model_hash: u64,
    #[serde(default)]
    vehicle_class: Option<u32>,
    #[serde(default)]
    fallback_vehicle_class: Option<u32>,
    #[serde(default)]
    min_length: Option<f32>,
    #[serde(default)]
    max_length: Option<f32>,
    #[serde(default)]
    exclude_jetski: bool,
    #[serde(default)]
    snap_to_road: bool,
    #[serde(default = "default_cruise_speed")]
    cruise_speed: f32,
    #[serde(default = "default_driving_style")]
    driving_style: u32,
    #[serde(default = "default_stream_radius")]
    stream_radius: f32,
    #[serde(default = "default_stream_wait_ms")]
    stream_wait_ms: u64,
    #[serde(default = "default_max_stream_wait_ms")]
    max_stream_wait_ms: u64,
    #[serde(default = "default_target_due_textures")]
    target_due_textures: u64,
    #[serde(default = "default_motion_settle_ms")]
    motion_settle_ms: u64,
    #[serde(default = "default_duration_ms")]
    duration_ms: u64,
    #[serde(default)]
    clock_hour: Option<u32>,
    #[serde(default)]
    clock_minute: Option<u32>,
}

fn default_cruise_speed() -> f32 {
    20.0
}
fn default_driving_style() -> u32 {
    786_603
}
fn default_stream_radius() -> f32 {
    220.0
}
fn default_stream_wait_ms() -> u64 {
    3500
}
fn default_max_stream_wait_ms() -> u64 {
    22_000
}
fn default_target_due_textures() -> u64 {
    350
}
fn default_motion_settle_ms() -> u64 {
    1800
}
fn default_duration_ms() -> u64 {
    20_000
}

/// Computes deterministic evenly-spaced screenshot capture offsets (in ms)
/// across a scene's active measurement duration.
fn compute_shot_offsets_ms(duration_ms: u64, count: usize) -> Vec<u64> {
    if count == 0 || duration_ms == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(count);
    for k in 0..count {
        let num = (duration_ms as u128) * (2 * k as u128 + 1);
        let den = (2 * count) as u128;
        let ms = ((num / den) as u64).clamp(500, duration_ms.saturating_sub(250).max(500));
        out.push(ms);
    }
    out
}

/// Parses `VESPER_BENCH_BURST_CHECKPOINTS`:
/// - `Some("all")` => empty vec (meaning all checkpoints burst)
/// - `Some("2,4")` => `[2, 4]` (1-based shot indices)
/// - `None` or blank => `[2, 4]` when `shots_per_scene >= 4`, else empty (all)
fn parse_burst_checkpoints(spec: Option<&str>, shots_per_scene: usize) -> Vec<usize> {
    if let Some(raw) = spec.map(str::trim).filter(|s| !s.is_empty()) {
        if raw.eq_ignore_ascii_case("all") || raw == "*" {
            return Vec::new();
        }
        let parsed: Vec<usize> = raw
            .split(',')
            .filter_map(|part| part.trim().parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .collect();
        if !parsed.is_empty() {
            return parsed;
        }
    }
    if shots_per_scene >= 4 {
        vec![2, 4]
    } else {
        Vec::new()
    }
}

/// Returns true when checkpoint `shot_num` (1-based) should capture a
/// consecutive-frame burst instead of a single frame.
fn should_burst_checkpoint(
    shot_num: usize,
    shots_per_scene: usize,
    burst_frames: usize,
    checkpoints: &[usize],
) -> bool {
    if burst_frames <= 1 || shot_num == 0 || shot_num > shots_per_scene {
        return false;
    }
    checkpoints.is_empty() || checkpoints.contains(&shot_num)
}

/// Spawns a lightweight background thread that advances boot/title prompts
/// immediately once frames begin presenting, stopping as soon as 3D gameplay
/// starts (so no time is wasted sitting idle waiting on hardcoded key timers).
fn spawn_boot_auto_advancer(total_scenes: u32) {
    let _ = std::thread::Builder::new()
        .name("vesper-bench-boot".into())
        .spawn(move || {
            while !bench_telemetry::in_gameplay() && bench_telemetry::presented_frames() < 8 {
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            if bench_telemetry::in_gameplay() {
                return;
            }
            bench_telemetry::set_bench_status(
                0,
                total_scenes,
                "LOADING WORLD ASSETS",
                "Advancing title screens and streaming initial world...",
                15,
            );
            const PAD_A: u32 = 0x4;
            while !bench_telemetry::in_gameplay() {
                set_bench_pad(Some(BenchPad {
                    buttons: PAD_A,
                    ..Default::default()
                }));
                std::thread::sleep(std::time::Duration::from_millis(120));
                set_bench_pad(None);
                for _ in 0..16 {
                    if bench_telemetry::in_gameplay() {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(50));
                }
            }
            set_bench_pad(None);
            tracing::info!("benchmark boot auto-advancer stopped (gameplay active)");
        });
}

#[derive(Debug, Clone, Copy)]
enum RunnerStage {
    WaitForWorld {
        gameplay_seen_at: Option<Instant>,
    },
    SetupScene {
        index: usize,
    },
    StreamWait {
        index: usize,
        started_at: Instant,
        model_hash: u64,
        load_scene_ready_at: Option<Instant>,
        last_waiting: u64,
        quiet_ticks: u32,
        last_ui_at: Instant,
    },
    SpawnPoll {
        index: usize,
        started_at: Instant,
        model_hash: u64,
        retries: u8,
    },
    MotionSettle {
        index: usize,
        started_at: Instant,
        model_hash: u64,
        veh: [u64; 2],
        engage_count: u8,
    },
    Measure {
        index: usize,
        started_at: Instant,
        start_csv_ms: f64,
        last_sample_at: Instant,
        model_hash: u64,
        veh: [u64; 2],
        next_shot_idx: usize,
        samples: u32,
        speed_sum: f64,
        max_speed: f32,
        last_pos: [f32; 3],
        stall_ticks: u32,
    },
    Complete,
}

struct RunnerState {
    base: usize,
    image_size: usize,
    config: SuiteConfig,
    events_path: Option<PathBuf>,
    shots_dir: Option<PathBuf>,
    shots_per_scene: usize,
    burst_frames: usize,
    burst_checkpoints: Vec<usize>,
    loading_shot_taken: bool,
    last_game_timer: u32,
    catalog_logged: bool,
    active_veh: [u64; 2],
    active_model_hash: u64,
    pending_delete_veh: [u64; 2],
    pending_release_model: u64,
    prev_ctrl_at: Instant,
    prev_ctrl_pos: [f32; 3],
    ctrl_initialized: bool,
    last_invincible_at: Option<Instant>,
    stage: RunnerStage,
}

static RUNNER: OnceLock<Mutex<RunnerState>> = OnceLock::new();
static IN_TICK: AtomicBool = AtomicBool::new(false);
static SPAWNED_VEH_PTR: AtomicUsize = AtomicUsize::new(0);
static SPAWNED_REQ_ID: AtomicI32 = AtomicI32::new(-1);

extern "C" fn on_spawn_done(_ctx: usize, req_id: i32, veh_ptr: usize) {
    if veh_ptr != 0 {
        SPAWNED_REQ_ID.store(req_id, Ordering::Release);
        SPAWNED_VEH_PTR.store(veh_ptr, Ordering::Release);
    }
}

extern "C" fn on_spawn_noop() {}

/// Reads `VESPER_BENCH_SCRIPT`, validates the hook site, and installs the
/// script-tick post-call trampoline if configured.
pub fn maybe_install(base: usize, image_size: usize) {
    let Ok(script_path) = std::env::var("VESPER_BENCH_SCRIPT") else {
        return;
    };
    let script_path = script_path.trim();
    if script_path.is_empty() {
        return;
    }

    let raw = match std::fs::read_to_string(script_path) {
        Ok(s) => s,
        Err(e) => {
            tracing::error!(path = %script_path, error = %e, "failed reading VESPER_BENCH_SCRIPT");
            return;
        }
    };
    let config: SuiteConfig = match toml::from_str(&raw) {
        Ok(c) => c,
        Err(e) => {
            tracing::error!(path = %script_path, error = %e, "failed parsing VESPER_BENCH_SCRIPT TOML");
            return;
        }
    };
    if config.scenes.is_empty() {
        tracing::warn!(path = %script_path, "VESPER_BENCH_SCRIPT contains zero scenes");
        return;
    }

    let site = CallHookSite {
        call_rva: config.hook.call_rva as usize,
        target_rva: config.hook.target_rva as usize,
        expected: config.hook.expected_bytes,
    };

    let events_path = std::env::var_os("VESPER_BENCH_EVENTS")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    if let Some(ref ep) = events_path {
        if let Some(parent) = ep.parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = std::fs::create_dir_all(parent);
        }
        let _ = std::fs::write(ep, "");
    }

    let shots_dir = std::env::var_os("VESPER_BENCH_SHOTS")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    if let Some(ref sd) = shots_dir {
        let _ = std::fs::create_dir_all(sd);
    }
    let shots_per_scene = std::env::var("VESPER_BENCH_SHOTS_PER_SCENE")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(10)
        .min(60);
    let burst_frames = std::env::var("VESPER_BENCH_BURST_FRAMES")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(1)
        .clamp(1, 12);
    let burst_checkpoints_env = std::env::var("VESPER_BENCH_BURST_CHECKPOINTS").ok();
    let burst_checkpoints =
        parse_burst_checkpoints(burst_checkpoints_env.as_deref(), shots_per_scene);

    let patches = config.patches.clone();
    let scene_count = config.scenes.len();
    let state = RunnerState {
        base,
        image_size,
        config,
        events_path,
        shots_dir,
        shots_per_scene,
        burst_frames,
        burst_checkpoints,
        loading_shot_taken: false,
        last_game_timer: u32::MAX,
        catalog_logged: false,
        active_veh: [0, 0],
        active_model_hash: 0,
        pending_delete_veh: [0, 0],
        pending_release_model: 0,
        prev_ctrl_at: Instant::now(),
        prev_ctrl_pos: [0.0; 3],
        ctrl_initialized: false,
        last_invincible_at: None,
        stage: RunnerStage::WaitForWorld {
            gameplay_seen_at: None,
        },
    };
    let _ = RUNNER.set(Mutex::new(state));

    // SAFETY: image is mapped and not yet executing script threads.
    match unsafe { install_post_call_hook(base, image_size, site, on_script_tick) } {
        Ok(true) => {
            for p in &patches {
                // SAFETY: image is mapped and not yet executing script threads;
                // `apply_verified_patch` validates bounds and exact expected bytes.
                match unsafe {
                    apply_verified_patch(
                        base,
                        image_size,
                        p.rva as usize,
                        &p.expected_bytes,
                        &p.patch_bytes,
                    )
                } {
                    Ok(true) => tracing::info!(
                        label = %p.label,
                        rva = format_args!("{:#x}", p.rva),
                        len = p.patch_bytes.len(),
                        "benchmark image patch applied"
                    ),
                    Ok(false) => tracing::warn!(
                        label = %p.label,
                        rva = format_args!("{:#x}", p.rva),
                        "benchmark image patch bytes did not match; skipped"
                    ),
                    Err(e) => tracing::error!(
                        label = %p.label,
                        rva = format_args!("{:#x}", p.rva),
                        error = e,
                        "benchmark image patch failed"
                    ),
                }
            }
            bench_telemetry::set_bench_mode(true);
            bench_telemetry::set_bench_scene(0, false);
            bench_telemetry::set_bench_status(
                0,
                scene_count as u32,
                "BOOTING ENGINE",
                "Skipping splash screens and streaming world assets...",
                10,
            );
            spawn_boot_auto_advancer(scene_count as u32);
            tracing::info!(
                path = %script_path,
                scenes = scene_count,
                call_rva = format_args!("{:#x}", site.call_rva),
                "in-engine multi-scene benchmark runner armed"
            );
            println!(
                "benchmark runner: armed with {scene_count} scenes from {script_path}"
            );
        }
        Ok(false) => {
            tracing::warn!(
                call_rva = format_args!("{:#x}", site.call_rva),
                "benchmark tick hook bytes did not match target image; runner disabled"
            );
        }
        Err(e) => {
            tracing::error!(error = e, "failed installing benchmark tick hook");
        }
    }
}

extern "C" fn on_script_tick() {
    if IN_TICK
        .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    struct ResetGuard;
    impl Drop for ResetGuard {
        fn drop(&mut self) {
            IN_TICK.store(false, Ordering::Release);
        }
    }
    let _guard = ResetGuard;

    let Some(lock) = RUNNER.get() else {
        return;
    };
    let Ok(mut state) = lock.try_lock() else {
        return;
    };
    state.step();
}

impl RunnerState {
    fn invoke(&self, rva: u64, args: &[u64], ret_count: i32) -> [u64; 4] {
        let mut out = [0u64; 4];
        if rva == 0 || (rva as usize) >= self.image_size {
            return out;
        }
        let mut arg_buf = [0u64; 32];
        let argc = args.len().min(arg_buf.len());
        arg_buf[..argc].copy_from_slice(&args[..argc]);

        let mut ctx = NativeCallContext {
            args: arg_buf.as_mut_ptr(),
            ret: out.as_mut_ptr(),
            arg_count: argc as i32,
            ret_count,
        };
        // SAFETY: `rva` is verified inside the mapped title image and called on
        // the title's own script thread with active TLS context.
        unsafe {
            let func: NativeHandlerFn = std::mem::transmute(self.base + rva as usize);
            func(&mut ctx as *mut NativeCallContext);
        }
        out
    }

    fn write_event(&self, json_line: &str) {
        if let Some(ref path) = self.events_path
            && let Ok(mut f) = OpenOptions::new().create(true).append(true).open(path)
        {
            let _ = writeln!(f, "{json_line}");
            let _ = f.flush();
        }
    }

    fn scan_vehicle_catalog(&self) -> BTreeMap<u32, Vec<(u64, f32, f32, f32, bool, u32, String)>> {
        let mut by_class: BTreeMap<u32, Vec<(u64, f32, f32, f32, bool, u32, String)>> =
            BTreeMap::new();
        let Some(ref reg) = self.config.registry else {
            return by_class;
        };
        if reg.bucket_count_rva == 0
            || reg.bucket_table_rva == 0
            || (reg.array_ptr_rva as usize) + 8 > self.image_size
            || (reg.stride_rva as usize) + 4 > self.image_size
            || (reg.bitmap_rva as usize) + 8 > self.image_size
            || (reg.bucket_count_rva as usize) + 4 > self.image_size
        {
            return by_class;
        }
        // SAFETY: reading title's loaded model-info registry header inside mapped image.
        let (arr_ptr, stride, bmp_ptr, bucket_count) = unsafe {
            let arr = *((self.base + reg.array_ptr_rva as usize) as *const usize);
            let st = *((self.base + reg.stride_rva as usize) as *const u32) as usize;
            let bmp = *((self.base + reg.bitmap_rva as usize) as *const usize);
            let bc = *((self.base + reg.bucket_count_rva as usize) as *const u32) as usize;
            (arr, st, bmp, bc)
        };
        if arr_ptr == 0 || bmp_ptr == 0 || stride == 0 || stride > 0x1000 || bucket_count == 0 || bucket_count > 1_000_000 {
            return by_class;
        }

        let bucket_base = self.base + reg.bucket_table_rva as usize;
        for b in 0..bucket_count {
            let entry = bucket_base + b * 0x58;
            if entry + 0x20 > self.base + self.image_size {
                break;
            }
            // SAFETY: bucket table layout matches FUN_1400bf810 (+0x04 count, +0x18 u32* indices).
            let (count, idx_ptr) = unsafe {
                let c = *((entry + 0x04) as *const u32) as usize;
                let ip = *((entry + 0x18) as *const usize);
                (c, ip)
            };
            if count == 0 || count > 4096 || idx_ptr < 0x10000 {
                continue;
            }
            for i in 0..count {
                // SAFETY: `i < count` within the bucket's index array.
                let raw_idx = unsafe { *((idx_ptr + i * 4) as *const u32) };
                let idx = raw_idx & 0x3f_ffff;
                if idx == 0x3f_ffff {
                    continue;
                }
                // SAFETY: bitmap bit check matches FUN_1400bf810.
                let present = unsafe {
                    let byte = *((bmp_ptr + (idx as usize >> 3)) as *const u8);
                    ((byte >> (idx & 7)) & 1) != 0
                };
                if !present {
                    continue;
                }
                // SAFETY: present slot holds a valid model-info pointer.
                let info_ptr = unsafe { *((arr_ptr + (idx as usize) * stride) as *const usize) };
                if info_ptr < 0x10000 {
                    continue;
                }
                // SAFETY: reading model type, hash, vehicle class, bbox (+0x30..+0x48),
                // name key (+0x118), jetski bit (+0x408), and inline ASCII strings.
                let (mtype, hash64, vclass, length_m, width_m, height_m, is_jetski, name_hash, ascii_hint) =
                    unsafe {
                        let mt = *((info_ptr + reg.type_offset) as *const u8) & 7;
                        let h = *((info_ptr + reg.hash_offset) as *const u64);
                        if mt == reg.vehicle_type_value {
                            let vc = *((info_ptr + reg.class_offset) as *const u32);
                            let min_x = *((info_ptr + 0x30) as *const f32);
                            let min_y = *((info_ptr + 0x34) as *const f32);
                            let min_z = *((info_ptr + 0x38) as *const f32);
                            let max_x = *((info_ptr + 0x40) as *const f32);
                            let max_y = *((info_ptr + 0x44) as *const f32);
                            let max_z = *((info_ptr + 0x48) as *const f32);
                            let wid = (max_x - min_x).abs();
                            let len = (max_y - min_y).abs();
                            let hgt = (max_z - min_z).abs();
                            let js = (*((info_ptr + 0x408) as *const u8) >> 7) != 0;
                            let nh = *((info_ptr + 0x118) as *const u32);
                            let slice = std::slice::from_raw_parts((info_ptr + 0x100) as *const u8, 0x300);
                            let mut hints = Vec::new();
                            let mut pos = 0usize;
                            while pos < slice.len() {
                                if slice[pos].is_ascii_alphabetic() {
                                    let start = pos;
                                    while pos < slice.len()
                                        && (slice[pos].is_ascii_alphanumeric() || slice[pos] == b'_')
                                        && (pos - start) < 24
                                    {
                                        pos += 1;
                                    }
                                    if pos - start >= 4
                                        && pos < slice.len()
                                        && slice[pos] == 0
                                        && let Ok(s) = std::str::from_utf8(&slice[start..pos])
                                    {
                                        hints.push(s.to_owned());
                                        if hints.len() >= 3 {
                                            break;
                                        }
                                    }
                                }
                                pos += 1;
                            }
                            (mt, h, vc, len, wid, hgt, js, nh, hints.join("/"))
                        } else {
                            (mt, h, u32::MAX, 0.0, 0.0, 0.0, false, 0, String::new())
                        }
                    };
                if mtype == reg.vehicle_type_value && hash64 != 0 && vclass < 32 {
                    let list = by_class.entry(vclass).or_default();
                    if list.len() < 48 {
                        list.push((
                            hash64, length_m, width_m, height_m, is_jetski, name_hash, ascii_hint,
                        ));
                    }
                }
            }
        }
        for list in by_class.values_mut() {
            list.sort_by(|a, b| a.1.total_cmp(&b.1));
        }
        by_class
    }

    fn resolve_scene_model(&mut self, scene: &SceneConfig) -> u64 {
        let catalog = if !self.catalog_logged || scene.model_hash == 0 {
            Some(self.scan_vehicle_catalog())
        } else {
            None
        };
        if let Some(ref cat) = catalog
            && !self.catalog_logged
        {
            self.catalog_logged = true;
            let summary: Vec<String> = cat
                .iter()
                .map(|(k, v)| {
                    format!(
                        "\"{k}\":{{\"count\":{},\"min_len\":{:.1},\"max_len\":{:.1},\"sample\":\"{:#x}\"}}",
                        v.len(),
                        v.first().map(|x| x.1).unwrap_or(0.0),
                        v.last().map(|x| x.1).unwrap_or(0.0),
                        v[0].0
                    )
                })
                .collect();
            self.write_event(&format!(
                "{{\"event\":\"vehicle_catalog\",\"classes\":{{{}}}}}",
                summary.join(",")
            ));
            for &vc in &[1u32, 9u32] {
                if let Some(list) = cat.get(&vc) {
                    let items: Vec<String> = list
                        .iter()
                        .map(|(h, len, wid, hgt, js, nh, hint)| {
                            format!(
                                "{{\"hash\":\"{h:#x}\",\"len\":{len:.1},\"wid\":{wid:.1},\"hgt\":{hgt:.1},\"js\":{js},\"nh\":\"{nh:#x}\",\"hint\":\"{hint}\"}}"
                            )
                        })
                        .collect();
                    self.write_event(&format!(
                        "{{\"event\":\"vehicle_list\",\"class\":{vc},\"items\":[{}]}}",
                        items.join(",")
                    ));
                }
            }
        }
        if scene.model_hash != 0 {
            return scene.model_hash;
        }
        let Some(catalog) = catalog else {
            return 0;
        };
        let pick_from = |list: &[(u64, f32, f32, f32, bool, u32, String)]| -> Option<u64> {
            let min_l = scene.min_length.unwrap_or(0.0);
            let max_l = scene.max_length.unwrap_or(1000.0);
            list.iter()
                .find(|(_, len, _, _, js, _, _)| {
                    *len >= min_l && *len <= max_l && (!scene.exclude_jetski || !*js)
                })
                .or_else(|| list.first())
                .map(|(h, ..)| *h)
        };
        if let Some(vc) = scene.vehicle_class
            && let Some(list) = catalog.get(&vc)
            && let Some(h) = pick_from(list)
        {
            return h;
        }
        if let Some(vc) = scene.fallback_vehicle_class
            && let Some(list) = catalog.get(&vc)
            && let Some(h) = pick_from(list)
        {
            return h;
        }
        catalog.get(&0).and_then(|v| v.first().map(|x| x.0)).unwrap_or(0)
    }

    fn spawn_vehicle_request(&self, scene: &SceneConfig, mh: u64) {
        if self.config.natives.spawn_vehicle_direct != 0
            && (self.config.natives.spawn_vehicle_direct as usize) < self.image_size
        {
            SPAWNED_VEH_PTR.store(0, Ordering::Release);
            SPAWNED_REQ_ID.store(-1, Ordering::Release);
            #[repr(C, align(16))]
            struct AlignedCallbacks([u64; 12]);
            #[repr(C, align(16))]
            struct AlignedSpawnParams([u8; 0xc0]);
            let done_cb = on_spawn_done as *const () as usize as u64;
            let cb = on_spawn_noop as *const () as usize as u64;
            let callbacks = AlignedCallbacks([0, done_cb, cb, cb, 0, cb, cb, cb, 0, cb, cb, cb]);
            // Exact nose-first yaw in radians (0 = +Y North, +PI/2 = -X West).
            let yaw_rad: f32 = if let Some(dest) = scene.dest_pos {
                let dx = dest[0] - scene.start_pos[0];
                let dy = dest[1] - scene.start_pos[1];
                (-dx).atan2(dy)
            } else {
                scene.heading_deg.to_radians()
            };
            let mut params_aligned = AlignedSpawnParams([0u8; 0xc0]);
            let params = &mut params_aligned.0;
            params[0x00..0x08].copy_from_slice(&mh.to_le_bytes());
            params[0x20..0x24].copy_from_slice(&scene.start_pos[0].to_le_bytes());
            params[0x24..0x28].copy_from_slice(&scene.start_pos[1].to_le_bytes());
            params[0x28..0x2c].copy_from_slice(&scene.start_pos[2].to_le_bytes());
            // Both 2D heading (+0x30) and 3D yaw (+0xa8) in radians.
            params[0x30..0x34].copy_from_slice(&yaw_rad.to_le_bytes());
            params[0x3a] = u8::from(matches!(scene.mode, SceneMode::Drive) && scene.snap_to_road);
            params[0x48] = 1;
            params[0xa8..0xac].copy_from_slice(&yaw_rad.to_le_bytes());
            params[0xb8..0xbc].copy_from_slice(&scene.cruise_speed.to_le_bytes());
            let mut status: u32 = 0;
            type DirectSpawnFn = unsafe extern "C" fn(*const u8, *const u64, *mut u32) -> i32;
            // SAFETY: RVA verified inside mapped title image; called on script thread.
            let req_id = unsafe {
                let func: DirectSpawnFn = std::mem::transmute(
                    self.base + self.config.natives.spawn_vehicle_direct as usize,
                );
                func(
                    params.as_ptr(),
                    callbacks.0.as_ptr(),
                    &mut status as *mut u32,
                )
            };
            self.write_event(&format!(
                "{{\"event\":\"spawn_direct\",\"id\":\"{}\",\"model\":\"{mh:#x}\",\"req_id\":{req_id},\"status\":{status}}}",
                scene.id
            ));
        } else {
            let mut params = [0u64; 14];
            params[0] = mh;
            params[4] = (scene.start_pos[0].to_bits() as u64)
                | ((scene.start_pos[1].to_bits() as u64) << 32);
            params[5] = scene.start_pos[2].to_bits() as u64;
            params[13] = 0x8000_0000;
            self.invoke(self.config.natives.create_vehicle, &params, 1);
        }
    }

    fn pin_aircraft_at_start(&self, scene: &SceneConfig, veh: [u64; 2]) {
        if veh[0] == 0 {
            return;
        }
        let yaw_deg = if let Some(dest) = scene.dest_pos {
            let dx = dest[0] - scene.start_pos[0];
            let dy = dest[1] - scene.start_pos[1];
            (-dx).atan2(dy).to_degrees().rem_euclid(360.0)
        } else {
            scene.heading_deg
        };
        let tp_pos = pack_world_vec(scene.start_pos[0], scene.start_pos[1], scene.start_pos[2]);
        self.invoke(
            self.config.natives.set_entity_coords,
            &[
                veh[0],
                veh[1],
                tp_pos[0],
                tp_pos[1],
                yaw_deg.to_bits() as u64,
                1,
                0,
                0,
            ],
            0,
        );
    }

    fn engage_vehicle_autopilot(&self, scene: &SceneConfig, ped: [u64; 2], veh: [u64; 2]) {
        // Start vehicle engine immediately (`SET_VEHICLE_ENGINE_ON(veh, true, true)`).
        if self.config.natives.set_vehicle_engine_on != 0 {
            self.invoke(
                self.config.natives.set_vehicle_engine_on,
                &[veh[0], veh[1], 1, 1],
                0,
            );
        }
        let dest = scene.dest_pos.unwrap_or([
            scene.start_pos[0] + 1200.0,
            scene.start_pos[1] + 1200.0,
            scene.start_pos[2],
        ]);
        let dvec = pack_world_vec(dest[0], dest[1], dest[2]);
        let dx = dest[0] - scene.start_pos[0];
        let dy = dest[1] - scene.start_pos[1];
        let dist = (dx * dx + dy * dy).sqrt().max(1.0);
        let vx = (dx / dist) * scene.cruise_speed;
        let vy = (dy / dist) * scene.cruise_speed;
        let vel_lo = (vx.to_bits() as u64) | ((vy.to_bits() as u64) << 32);

        match scene.mode {
            SceneMode::Drive => {
                self.invoke(
                    self.config.natives.task_vehicle_drive_to_coord,
                    &[
                        ped[0],
                        ped[1],
                        dvec[0],
                        dvec[1],
                        scene.cruise_speed.to_bits() as u64,
                        veh[0],
                        veh[1],
                        0,
                        scene.driving_style as u64,
                        15.0f32.to_bits() as u64,
                    ],
                    0,
                );
            }
            SceneMode::Fly => {
                // Retract landing gear immediately (`CONTROL_LANDING_GEAR(veh, 3)`).
                if self.config.natives.control_landing_gear != 0 {
                    self.invoke(
                        self.config.natives.control_landing_gear,
                        &[veh[0], veh[1], 3],
                        0,
                    );
                }
                if self.config.natives.set_entity_velocity != 0 {
                    self.invoke(
                        self.config.natives.set_entity_velocity,
                        &[veh[0], veh[1], vel_lo, 0],
                        0,
                    );
                }
                // Engage full live throttle (afterburner) via virtual Xbox controller.
                set_bench_pad(Some(BenchPad {
                    right_trigger: 1.0,
                    ..Default::default()
                }));
            }
            SceneMode::Boat => {
                // Engage full live marine throttle via virtual Xbox controller.
                set_bench_pad(Some(BenchPad {
                    right_trigger: 1.0,
                    ..Default::default()
                }));
            }
            SceneMode::Walk | SceneMode::Scout => {}
        }
    }

    fn step_live_pad_control(&mut self, scene: &SceneConfig, veh: [u64; 2], now: Instant) {
        if veh[0] == 0 || !matches!(scene.mode, SceneMode::Fly | SceneMode::Boat) {
            return;
        }
        let c = self.invoke(
            self.config.natives.get_entity_coords,
            &[veh[0], veh[1], 1],
            2,
        );
        let (x, y, z) = unpack_world_vec([c[0], c[1]]);
        let (vx, vy, vz) = if self.ctrl_initialized {
            let dt = now.duration_since(self.prev_ctrl_at).as_secs_f32();
            if (0.008..=0.5).contains(&dt) {
                (
                    (x - self.prev_ctrl_pos[0]) / dt,
                    (y - self.prev_ctrl_pos[1]) / dt,
                    (z - self.prev_ctrl_pos[2]) / dt,
                )
            } else {
                (0.0, 0.0, 0.0)
            }
        } else {
            (0.0, 0.0, 0.0)
        };
        self.prev_ctrl_at = now;
        self.prev_ctrl_pos = [x, y, z];
        self.ctrl_initialized = true;

        match scene.mode {
            SceneMode::Fly => {
                // Hold full afterburner (RT=1.0) and smoothly trim pitch stick
                // (`left_y < 0` pulls nose up to climb, `left_y > 0` levels off).
                let target_z = scene.start_pos[2];
                let err_z = target_z - z;
                let left_y = (-(err_z * 0.018 - vz * 0.032)).clamp(-0.55, 0.35);
                set_bench_pad(Some(BenchPad {
                    right_trigger: 1.0,
                    left_y,
                    ..Default::default()
                }));
            }
            SceneMode::Boat => {
                // Hold full outboard throttle (RT=1.0) and gently steer along the
                // straight open-ocean corridor `start_pos -> dest_pos`.
                let dest = scene.dest_pos.unwrap_or([
                    scene.start_pos[0],
                    scene.start_pos[1] + 2500.0,
                    scene.start_pos[2],
                ]);
                let dx = dest[0] - scene.start_pos[0];
                let dy = dest[1] - scene.start_pos[1];
                let len = (dx * dx + dy * dy).sqrt().max(1.0);
                let (rx, ry) = (dy / len, -dx / len);
                let off_right = (x - scene.start_pos[0]) * rx + (y - scene.start_pos[1]) * ry;
                let v_right = vx * rx + vy * ry;
                let left_x = (-(off_right * 0.012 + v_right * 0.06)).clamp(-0.35, 0.35);
                set_bench_pad(Some(BenchPad {
                    right_trigger: 1.0,
                    left_x,
                    ..Default::default()
                }));
            }
            _ => {}
        }
    }

    fn player_ped(&self) -> [u64; 2] {
        let r = self.invoke(self.config.natives.player_ped_id, &[], 2);
        [r[0], r[1]]
    }

    fn entity_exists(&self, ent: [u64; 2]) -> bool {
        if ent[0] == 0 {
            return false;
        }
        (self.invoke(self.config.natives.does_entity_exist, &[ent[0], ent[1]], 1)[0] & 1) != 0
    }

    fn entity_speed(&self, ent: [u64; 2]) -> Option<f32> {
        if !self.entity_exists(ent) {
            return None;
        }
        let bits = self.invoke(self.config.natives.get_entity_speed, &[ent[0], ent[1]], 1)[0] as u32;
        Some(f32::from_bits(bits))
    }

    fn set_entity_frozen(&self, ent: [u64; 2], frozen: bool) {
        if ent[0] != 0 && self.config.natives.freeze_entity_position != 0 {
            self.invoke(
                self.config.natives.freeze_entity_position,
                &[ent[0], ent[1], u64::from(frozen)],
                0,
            );
        }
    }

    /// Grants full damage immunity (master `bNotDamagedByAnything` bit + all
    /// damage proofs) to an entity.
    fn make_entity_invincible(&self, ent: [u64; 2]) {
        if ent[0] == 0 {
            return;
        }
        if self.config.natives.set_entity_can_be_damaged != 0 {
            self.invoke(
                self.config.natives.set_entity_can_be_damaged,
                &[ent[0], ent[1], 0],
                0,
            );
        }
        if self.config.natives.set_entity_proofs != 0 {
            self.invoke(
                self.config.natives.set_entity_proofs,
                &[ent[0], ent[1], 0xFF, 1],
                0,
            );
        }
        if self.config.natives.set_entity_invincible != 0 {
            self.invoke(
                self.config.natives.set_entity_invincible,
                &[ent[0], ent[1], 1],
                0,
            );
        }
    }

    /// Enforces invincibility on the player ped and active benchmark vehicle
    /// (if present). Safe to call repeatedly across stages and simulation ticks.
    fn enforce_invincibility(&mut self, ped: [u64; 2], veh: [u64; 2], now: Instant) {
        self.make_entity_invincible(ped);
        if veh[0] != 0 && self.entity_exists(veh) {
            self.make_entity_invincible(veh);
        }
        self.last_invincible_at = Some(now);
    }

    fn step(&mut self) {
        if matches!(self.stage, RunnerStage::Complete) {
            return;
        }
        // Run at most once per game simulation tick.
        let timer = self.invoke(self.config.natives.get_game_timer, &[], 1)[0] as u32;
        if timer == self.last_game_timer {
            return;
        }
        self.last_game_timer = timer;

        let now = Instant::now();
        // Continuously re-assert player & active-vehicle invincibility throughout
        // the entire benchmark (from first gameplay tick through every scene
        // transition and measurement) so mission/world scripts can never clear it.
        if bench_telemetry::in_gameplay()
            && self
                .last_invincible_at
                .is_none_or(|t| now.duration_since(t).as_millis() >= 500)
        {
            let ped = self.player_ped();
            if ped[0] != 0 {
                let veh = self.active_veh;
                self.enforce_invincibility(ped, veh, now);
            }
        }
        match self.stage {
            RunnerStage::WaitForWorld { mut gameplay_seen_at } => {
                if !bench_telemetry::in_gameplay() {
                    return;
                }
                let ped = self.player_ped();
                if ped[0] == 0 {
                    return;
                }
                if gameplay_seen_at.is_none() {
                    self.enforce_invincibility(ped, [0, 0], now);
                }
                let seen = *gameplay_seen_at.get_or_insert(now);
                self.stage = RunnerStage::WaitForWorld { gameplay_seen_at };
                if seen.elapsed().as_millis() as u64 >= self.config.warmup_ms {
                    self.write_event(&format!(
                        "{{\"event\":\"suite_start\",\"scenes\":{},\"csv_ms\":{:.2}}}",
                        self.config.scenes.len(),
                        bench_telemetry::csv_elapsed_ms().unwrap_or(0.0)
                    ));
                    self.stage = RunnerStage::SetupScene { index: 0 };
                }
            }
            RunnerStage::SetupScene { index: idx } => {
                if idx >= self.config.scenes.len() {
                    self.stage = RunnerStage::Complete;
                    return;
                }
                let scene = self.config.scenes[idx].clone();
                let scene_num = (idx + 1) as u32;
                let total_scenes = self.config.scenes.len() as u32;
                let base_pct = ((idx as u32 * 100) / total_scenes.max(1)).min(95);
                // Release any virtual gamepad override before transitioning scenes.
                set_bench_pad(None);
                self.ctrl_initialized = false;
                // Immediately raise full-screen opaque Vesper loading screen before
                // touching any entities or streaming the next area.
                bench_telemetry::set_bench_scene(scene_num, false);
                bench_telemetry::set_bench_status(
                    scene_num,
                    total_scenes,
                    &scene.label,
                    "Streaming world geometry and preparing scene...",
                    base_pct + 5,
                );

                // Cleanly tear down previous scene's AI tasks, move the player ped
                // out to the next scene FIRST, and only then delete the old vehicle
                // so the ped is never seated inside a vehicle being deleted.
                let ped = self.player_ped();
                if ped[0] != 0 {
                    self.enforce_invincibility(ped, [0, 0], now);
                }
                if ped[0] != 0 && self.config.natives.clear_ped_tasks_immediately != 0 {
                    self.invoke(
                        self.config.natives.clear_ped_tasks_immediately,
                        &[ped[0], ped[1]],
                        0,
                    );
                }
                self.set_entity_frozen(ped, false);

                if let Some(hour) = scene.clock_hour
                    && self.config.natives.set_clock_time != 0
                {
                    let min = scene.clock_minute.unwrap_or(0);
                    self.invoke(
                        self.config.natives.set_clock_time,
                        &[hour as u64, min as u64, 0, 0],
                        0,
                    );
                }

                // Stop any lingering load scene before starting the next area so
                // streaming focus and previously pinned world chunks release cleanly.
                if self.config.natives.new_load_scene_stop != 0 {
                    self.invoke(self.config.natives.new_load_scene_stop, &[], 0);
                }

                let stream_z = if scene.start_pos[2] <= -100.0 {
                    12.0
                } else {
                    scene.start_pos[2]
                };
                let pos = pack_world_vec(scene.start_pos[0], scene.start_pos[1], stream_z);
                self.invoke(
                    self.config.natives.new_load_scene_start,
                    &[pos[0], pos[1], scene.stream_radius.to_bits() as u64, 0],
                    1,
                );

                // Teleport player near the target spawn point behind the opaque
                // Vesper loading screen. For Fly scenes, park frozen ped low
                // (`Z = 15 m`) well below the spawning aircraft so it can never
                // collide with an in-flight jet or take lethal fall damage before
                // `SET_PED_INTO_VEHICLE` warps the player into the cockpit.
                if ped[0] != 0 {
                    let tp_z = match scene.mode {
                        SceneMode::Drive => stream_z + 1.5,
                        SceneMode::Boat => stream_z + 4.0,
                        SceneMode::Walk => stream_z + 0.5,
                        SceneMode::Fly => 15.0,
                        SceneMode::Scout => stream_z,
                    };
                    let tp_pos = pack_world_vec(scene.start_pos[0], scene.start_pos[1], tp_z);
                    self.invoke(
                        self.config.natives.set_entity_coords,
                        &[
                            ped[0],
                            ped[1],
                            tp_pos[0],
                            tp_pos[1],
                            scene.heading_deg.to_bits() as u64,
                            1,
                            0,
                            0,
                        ],
                        0,
                    );
                    self.set_entity_frozen(ped, true);
                    self.enforce_invincibility(ped, [0, 0], now);
                }
                // Defer vehicle deletion and model release until StreamWait has
                // ticked >= 1.5 s after CLEAR_PED_TASKS_IMMEDIATELY + teleport;
                // deleting a vehicle on the same tick the ped is ejected can
                // race with RAGE's ped-seat task update (null veh + 0xd0 read).
                if self.active_veh[0] != 0 {
                    self.pending_delete_veh = self.active_veh;
                    self.active_veh = [0, 0];
                }
                if self.active_model_hash != 0 {
                    self.pending_release_model = self.active_model_hash;
                    self.active_model_hash = 0;
                }

                let model_hash = if matches!(scene.mode, SceneMode::Walk | SceneMode::Scout) {
                    if !self.catalog_logged {
                        let _ = self.resolve_scene_model(&scene);
                    }
                    0
                } else {
                    let h = self.resolve_scene_model(&scene);
                    if h != 0 {
                        self.invoke(self.config.natives.request_model, &[h], 0);
                    }
                    h
                };

                tracing::info!(
                    scene = %scene.id,
                    label = %scene.label,
                    model = format_args!("{model_hash:#x}"),
                    "benchmark scene setup started"
                );
                self.stage = RunnerStage::StreamWait {
                    index: idx,
                    started_at: now,
                    model_hash,
                    load_scene_ready_at: None,
                    last_waiting: u64::MAX,
                    quiet_ticks: 0,
                    last_ui_at: now,
                };
            }
            RunnerStage::StreamWait {
                index: idx,
                started_at,
                model_hash: mh,
                mut load_scene_ready_at,
                mut last_waiting,
                mut quiet_ticks,
                mut last_ui_at,
            } => {
                let scene = self.config.scenes[idx].clone();
                if !self.loading_shot_taken
                    && started_at.elapsed().as_millis() >= 600
                    && let Some(ref sd) = self.shots_dir
                {
                    self.loading_shot_taken = true;
                    bench_telemetry::request_bench_shot(sd.join("00_loading.png"));
                }
                let elapsed = started_at.elapsed().as_millis() as u64;
                // Release the previous scene's model reference once streaming has
                // moved away, but do NOT force-delete the previous vehicle via
                // DELETE_VEHICLE: ripping a vehicle out from under RAGE's seat/task
                // update causes a null-vehicle dereference; RAGE despawns distant
                // vehicles safely on its own once we teleport across the map.
                if elapsed >= 1500
                    && (self.pending_delete_veh[0] != 0 || self.pending_release_model != 0)
                {
                    self.pending_delete_veh = [0, 0];
                    if self.pending_release_model != 0
                        && self.config.natives.set_model_as_no_longer_needed != 0
                    {
                        let old_mh = self.pending_release_model;
                        self.pending_release_model = 0;
                        if old_mh != mh {
                            self.invoke(
                                self.config.natives.set_model_as_no_longer_needed,
                                &[old_mh],
                                0,
                            );
                        }
                    }
                }
                let (due, waiting) = bench_telemetry::bench_texture_queue();
                if load_scene_ready_at.is_none() {
                    let loaded = if self.config.natives.is_new_load_scene_loaded != 0 {
                        (self.invoke(self.config.natives.is_new_load_scene_loaded, &[], 1)[0] & 1)
                            != 0
                    } else {
                        elapsed >= scene.stream_wait_ms
                    };
                    if loaded || elapsed >= 10_000 {
                        load_scene_ready_at = Some(now);
                        // Stop CLoadScene immediately once loaded so RAGE releases
                        // its load-scene streaming override and normal ped/world
                        // task initialization resumes cleanly.
                        if self.config.natives.new_load_scene_stop != 0 {
                            self.invoke(self.config.natives.new_load_scene_stop, &[], 0);
                        }
                    }
                }
                let post_load_ms = load_scene_ready_at
                    .map(|t| t.elapsed().as_millis() as u64)
                    .unwrap_or(0);
                let scene_loaded = load_scene_ready_at.is_some();
                // After CLoadScene finishes and stops, hold the opaque loading
                // screen for >= 3.5 s so newly streamed textures enter the upload
                // queue and drain at loading-screen speed (`bench_loading`), then
                // require `due` to remain at or below `target_due_textures` for
                // 6 consecutive ticks.
                if scene_loaded && elapsed >= scene.stream_wait_ms && post_load_ms >= 3500 {
                    if due <= scene.target_due_textures {
                        quiet_ticks = quiet_ticks.saturating_add(1);
                    } else {
                        quiet_ticks = 0;
                    }
                } else {
                    quiet_ticks = 0;
                }
                let _ = last_waiting;
                last_waiting = waiting;
                let max_wait = scene.max_stream_wait_ms.max(scene.stream_wait_ms);
                let ready = elapsed >= scene.stream_wait_ms
                    && ((scene_loaded && post_load_ms >= 3500 && quiet_ticks >= 6)
                        || elapsed >= max_wait);
                if !ready {
                    if last_ui_at.elapsed().as_millis() >= 450 {
                        last_ui_at = now;
                        let total_scenes = self.config.scenes.len() as u32;
                        let base_pct = ((idx as u32 * 100) / total_scenes.max(1)).min(95);
                        let detail = if !scene_loaded {
                            format!(
                                "Streaming world chunks from disk ({waiting} pending)..."
                            )
                        } else if due > scene.target_due_textures {
                            format!(
                                "Uploading world textures ({due} due, {waiting} pending)..."
                            )
                        } else {
                            format!(
                                "Finalizing world textures and lighting ({waiting} pending)..."
                            )
                        };
                        bench_telemetry::set_bench_status(
                            (idx + 1) as u32,
                            total_scenes,
                            &scene.label,
                            &detail,
                            base_pct + 8,
                        );
                    }
                    self.stage = RunnerStage::StreamWait {
                        index: idx,
                        started_at,
                        model_hash: mh,
                        load_scene_ready_at,
                        last_waiting,
                        quiet_ticks,
                        last_ui_at,
                    };
                    return;
                }
                self.write_event(&format!(
                    "{{\"event\":\"stream_done\",\"id\":\"{}\",\"elapsed_ms\":{elapsed},\"load_scene_loaded\":{scene_loaded},\"post_load_ms\":{post_load_ms},\"due_textures\":{due},\"waiting_textures\":{waiting}}}",
                    scene.id
                ));
                if self.config.natives.new_load_scene_stop != 0 {
                    self.invoke(self.config.natives.new_load_scene_stop, &[], 0);
                }

                if matches!(scene.mode, SceneMode::Scout) {
                    self.stage = RunnerStage::MotionSettle {
                        index: idx,
                        started_at: now,
                        model_hash: 0,
                        veh: [0, 0],
                        engage_count: 3,
                    };
                    return;
                }

                if matches!(scene.mode, SceneMode::Walk) || mh == 0 {
                    let ped = self.player_ped();
                    if ped[0] != 0 {
                        self.enforce_invincibility(ped, [0, 0], now);
                        self.set_entity_frozen(ped, false);
                        self.invoke(
                            self.config.natives.task_wander_standard,
                            &[ped[0], ped[1], 10.0f32.to_bits() as u64, 0],
                            0,
                        );
                    }
                    self.stage = RunnerStage::MotionSettle {
                        index: idx,
                        started_at: now,
                        model_hash: mh,
                        veh: [0, 0],
                        engage_count: 3,
                    };
                    return;
                }

                self.spawn_vehicle_request(&scene, mh);

                let total_scenes = self.config.scenes.len() as u32;
                let base_pct = ((idx as u32 * 100) / total_scenes.max(1)).min(95);
                bench_telemetry::set_bench_status(
                    (idx + 1) as u32,
                    total_scenes,
                    &scene.label,
                    "Spawning vehicle and engaging autopilot...",
                    base_pct + 12,
                );
                self.stage = RunnerStage::SpawnPoll {
                    index: idx,
                    started_at: now,
                    model_hash: mh,
                    retries: 0,
                };
            }
            RunnerStage::SpawnPoll {
                index: idx,
                started_at,
                model_hash: mh,
                retries,
            } => {
                let elapsed = started_at.elapsed().as_millis() as u64;
                let scene = self.config.scenes[idx].clone();
                let mut veh = [0u64; 2];
                let ptr = SPAWNED_VEH_PTR.swap(0, Ordering::AcqRel);
                if ptr != 0
                    && self.config.natives.entity_ptr_to_guid != 0
                    && (self.config.natives.entity_ptr_to_guid as usize) < self.image_size
                {
                    type PtrToGuidFn = unsafe extern "C" fn(usize, *mut u64, u32);
                    // SAFETY: `ptr` came directly from the factory completion callback and
                    // `entity_ptr_to_guid` is verified inside the mapped title image.
                    unsafe {
                        let func: PtrToGuidFn = std::mem::transmute(
                            self.base + self.config.natives.entity_ptr_to_guid as usize,
                        );
                        func(ptr, veh.as_mut_ptr(), 2);
                    }
                    let req = SPAWNED_REQ_ID.load(Ordering::Acquire);
                    self.write_event(&format!(
                        "{{\"event\":\"spawn_ready\",\"id\":\"{}\",\"req_id\":{req},\"veh_ptr\":\"{ptr:#x}\",\"guid\":[\"{:#x}\",\"{:#x}\"],\"elapsed_ms\":{elapsed}}}",
                        scene.id, veh[0], veh[1]
                    ));
                }
                let timed_out = elapsed >= 6000;
                if veh[0] == 0 && !timed_out {
                    return;
                }
                if veh[0] == 0 && retries < 2 {
                    self.write_event(&format!(
                        "{{\"event\":\"spawn_retry\",\"id\":\"{}\",\"model\":\"{mh:#x}\",\"attempt\":{}}}",
                        scene.id,
                        retries + 2
                    ));
                    self.invoke(self.config.natives.request_model, &[mh], 0);
                    self.spawn_vehicle_request(&scene, mh);
                    self.stage = RunnerStage::SpawnPoll {
                        index: idx,
                        started_at: now,
                        model_hash: mh,
                        retries: retries + 1,
                    };
                    return;
                }

                let ped = self.player_ped();
                if ped[0] != 0 && veh[0] != 0 {
                    self.active_veh = veh;
                    self.active_model_hash = mh;
                    // Grant full damage immunity to both ped and newly spawned vehicle
                    // BEFORE seating/unfreezing so neither can ever take spawn damage.
                    self.enforce_invincibility(ped, veh, now);
                    // Seat player FIRST while still frozen, then unfreeze so the ped
                    // can never drop and take fall damage before entering the vehicle.
                    self.invoke(
                        self.config.natives.set_ped_into_vehicle,
                        &[ped[0], ped[1], veh[0], veh[1], (-1i32) as u32 as u64],
                        0,
                    );
                    self.set_entity_frozen(ped, false);
                    self.set_entity_frozen(veh, false);
                    if matches!(scene.mode, SceneMode::Fly) {
                        // Hold aircraft at start altitude while turbine/afterburner ignites
                        // during MotionSettle; launching at cruise speed happens once engines
                        // are fully spooled up so the jet never stalls or dives into buildings.
                        self.pin_aircraft_at_start(&scene, veh);
                        if self.config.natives.set_vehicle_engine_on != 0 {
                            self.invoke(
                                self.config.natives.set_vehicle_engine_on,
                                &[veh[0], veh[1], 1, 1],
                                0,
                            );
                        }
                        if self.config.natives.control_landing_gear != 0 {
                            self.invoke(
                                self.config.natives.control_landing_gear,
                                &[veh[0], veh[1], 3],
                                0,
                            );
                        }
                        set_bench_pad(Some(BenchPad {
                            right_trigger: 1.0,
                            ..Default::default()
                        }));
                    } else {
                        self.engage_vehicle_autopilot(&scene, ped, veh);
                    }
                } else if ped[0] != 0 {
                    self.enforce_invincibility(ped, [0, 0], now);
                    self.set_entity_frozen(ped, false);
                    self.write_event(&format!(
                        "{{\"event\":\"spawn_failed\",\"id\":\"{}\",\"model\":\"{mh:#x}\"}}",
                        scene.id
                    ));
                    self.invoke(
                        self.config.natives.task_wander_standard,
                        &[ped[0], ped[1], 10.0f32.to_bits() as u64, 0],
                        0,
                    );
                }

                self.stage = RunnerStage::MotionSettle {
                    index: idx,
                    started_at: now,
                    model_hash: mh,
                    veh,
                    engage_count: if veh[0] == 0 { 3 } else { 0 },
                };
            }
            RunnerStage::MotionSettle {
                index: idx,
                started_at,
                model_hash: mh,
                veh: v,
                mut engage_count,
            } => {
                let scene = self.config.scenes[idx].clone();
                let elapsed_ms = started_at.elapsed().as_millis() as u64;
                if matches!(scene.mode, SceneMode::Fly) && v[0] != 0 {
                    // Phase 1 (0..2600ms): keep the jet pinned level at start_pos behind
                    // the loading screen with engine ON and full afterburner while the
                    // turbine ignites and reaches full thrust (zero altitude loss).
                    const FLY_SPOOL_HOLD_MS: u64 = 2600;
                    if elapsed_ms < FLY_SPOOL_HOLD_MS {
                        self.pin_aircraft_at_start(&scene, v);
                        set_bench_pad(Some(BenchPad {
                            right_trigger: 1.0,
                            ..Default::default()
                        }));
                        let reassert_engine = (engage_count == 0 && elapsed_ms >= 400)
                            || (engage_count == 1 && elapsed_ms >= 1500);
                        if reassert_engine {
                            engage_count = engage_count.saturating_add(1);
                            let ped = self.player_ped();
                            if ped[0] != 0 {
                                self.enforce_invincibility(ped, v, now);
                                self.invoke(
                                    self.config.natives.set_ped_into_vehicle,
                                    &[ped[0], ped[1], v[0], v[1], (-1i32) as u32 as u64],
                                    0,
                                );
                            }
                            if self.config.natives.set_vehicle_engine_on != 0 {
                                self.invoke(
                                    self.config.natives.set_vehicle_engine_on,
                                    &[v[0], v[1], 1, 1],
                                    0,
                                );
                            }
                            if self.config.natives.control_landing_gear != 0 {
                                self.invoke(
                                    self.config.natives.control_landing_gear,
                                    &[v[0], v[1], 3],
                                    0,
                                );
                            }
                            self.stage = RunnerStage::MotionSettle {
                                index: idx,
                                started_at,
                                model_hash: mh,
                                veh: v,
                                engage_count,
                            };
                        }
                        return;
                    }
                    // Phase 2 (at >= 2600ms): release from exact start_pos (zeroing
                    // residual velocity so `set_entity_velocity` always applies cleanly)
                    // and launch directly into full cruise airspeed with engines spooled.
                    if engage_count < 2 {
                        engage_count = 2;
                        let ped = self.player_ped();
                        if ped[0] != 0 {
                            self.enforce_invincibility(ped, v, now);
                            self.set_entity_frozen(ped, false);
                            self.set_entity_frozen(v, false);
                            self.pin_aircraft_at_start(&scene, v);
                            self.engage_vehicle_autopilot(&scene, ped, v);
                        }
                        self.ctrl_initialized = false;
                        self.stage = RunnerStage::MotionSettle {
                            index: idx,
                            started_at,
                            model_hash: mh,
                            veh: v,
                            engage_count,
                        };
                        return;
                    }
                    // Safety re-boost if airspeed did not stick on the first release tick.
                    if engage_count == 2
                        && elapsed_ms >= FLY_SPOOL_HOLD_MS + 500
                        && self.entity_speed(v).unwrap_or(0.0) < 45.0
                    {
                        engage_count = 3;
                        let ped = self.player_ped();
                        if ped[0] != 0 {
                            self.pin_aircraft_at_start(&scene, v);
                            self.engage_vehicle_autopilot(&scene, ped, v);
                        }
                        self.ctrl_initialized = false;
                        self.stage = RunnerStage::MotionSettle {
                            index: idx,
                            started_at,
                            model_hash: mh,
                            veh: v,
                            engage_count,
                        };
                        return;
                    }
                    self.step_live_pad_control(&scene, v, now);
                    let fly_ready_ms = (FLY_SPOOL_HOLD_MS + 1200).max(scene.motion_settle_ms);
                    if elapsed_ms < fly_ready_ms {
                        return;
                    }
                } else {
                    // Re-assert seating + engine ON + autopilot after ~400ms (and again
                    // at 1400ms / 2400ms for driving scenes if still stationary) so boot
                    // scripts or streaming delays during Scene 1 can never drop the task.
                    let should_reengage = if v[0] == 0 {
                        false
                    } else if engage_count == 0 && elapsed_ms >= 400 {
                        true
                    } else if matches!(scene.mode, SceneMode::Drive)
                        && ((engage_count == 1 && elapsed_ms >= 1400)
                            || (engage_count == 2 && elapsed_ms >= 2400))
                    {
                        self.entity_speed(v).unwrap_or(0.0) < 0.5
                    } else {
                        false
                    };
                    if should_reengage {
                        engage_count = engage_count.saturating_add(1);
                        let ped = self.player_ped();
                        if ped[0] != 0 {
                            self.enforce_invincibility(ped, v, now);
                            self.set_entity_frozen(ped, false);
                            self.set_entity_frozen(v, false);
                            self.invoke(
                                self.config.natives.set_ped_into_vehicle,
                                &[ped[0], ped[1], v[0], v[1], (-1i32) as u32 as u64],
                                0,
                            );
                            self.engage_vehicle_autopilot(&scene, ped, v);
                        }
                        self.stage = RunnerStage::MotionSettle {
                            index: idx,
                            started_at,
                            model_hash: mh,
                            veh: v,
                            engage_count,
                        };
                    }
                    self.step_live_pad_control(&scene, v, now);
                }
                let (due_now, _) = bench_telemetry::bench_texture_queue();
                let extra_tex_wait = if matches!(scene.mode, SceneMode::Fly) {
                    1500
                } else {
                    3500
                };
                let min_settle_ms = if matches!(scene.mode, SceneMode::Fly) && v[0] != 0 {
                    3800u64.max(scene.motion_settle_ms)
                } else {
                    scene.motion_settle_ms
                };
                let drive_still_stopped = matches!(scene.mode, SceneMode::Drive)
                    && v[0] != 0
                    && self.entity_speed(v).unwrap_or(0.0) < 0.5
                    && elapsed_ms < min_settle_ms + 3000;
                if elapsed_ms < min_settle_ms
                    || drive_still_stopped
                    || (due_now > scene.target_due_textures
                        && elapsed_ms < min_settle_ms + extra_tex_wait)
                {
                    return;
                }
                let ped = self.player_ped();
                if ped[0] != 0 {
                    self.enforce_invincibility(ped, v, now);
                }
                if v[0] != 0 && self.config.natives.set_vehicle_engine_on != 0 {
                    self.invoke(
                        self.config.natives.set_vehicle_engine_on,
                        &[v[0], v[1], 1, 1],
                        0,
                    );
                }
                let scene_num = (idx + 1) as u32;
                let start_csv_ms = bench_telemetry::csv_elapsed_ms().unwrap_or(0.0);
                bench_telemetry::set_bench_scene(scene_num, true);
                self.write_event(&format!(
                    "{{\"event\":\"scene_start\",\"scene_num\":{scene_num},\"id\":\"{}\",\"label\":\"{}\",\"model\":\"{mh:#x}\",\"veh_spawned\":{},\"due_textures\":{due_now},\"csv_ms\":{start_csv_ms:.2}}}",
                    scene.id,
                    scene.label,
                    v[0] != 0
                ));
                self.stage = RunnerStage::Measure {
                    index: idx,
                    started_at: now,
                    start_csv_ms,
                    last_sample_at: now,
                    model_hash: mh,
                    veh: v,
                    next_shot_idx: 0,
                    samples: 0,
                    speed_sum: 0.0,
                    max_speed: 0.0,
                    last_pos: scene.start_pos,
                    stall_ticks: 0,
                };
            }
            RunnerStage::Measure {
                index: idx,
                started_at,
                start_csv_ms,
                mut last_sample_at,
                model_hash,
                veh,
                mut next_shot_idx,
                mut samples,
                mut speed_sum,
                mut max_speed,
                mut last_pos,
                mut stall_ticks,
            } => {
                let scene = self.config.scenes[idx].clone();
                self.step_live_pad_control(&scene, veh, now);
                if matches!(scene.mode, SceneMode::Scout) {
                    let ped = self.player_ped();
                    if ped[0] != 0 {
                        let tp_pos = pack_world_vec(
                            scene.start_pos[0],
                            scene.start_pos[1],
                            scene.start_pos[2],
                        );
                        self.invoke(
                            self.config.natives.set_entity_coords,
                            &[
                                ped[0],
                                ped[1],
                                tp_pos[0],
                                tp_pos[1],
                                scene.heading_deg.to_bits() as u64,
                                1,
                                0,
                                0,
                            ],
                            0,
                        );
                    }
                }
                if let Some(ref sd) = self.shots_dir
                    && self.shots_per_scene > 0
                {
                    let offsets = compute_shot_offsets_ms(scene.duration_ms, self.shots_per_scene);
                    let elapsed_ms = started_at.elapsed().as_millis() as u64;
                    if next_shot_idx < offsets.len() && elapsed_ms >= offsets[next_shot_idx] {
                        let offset_ms = offsets[next_shot_idx];
                        let shot_num = next_shot_idx + 1;
                        let sec = (offset_ms + 500) / 1000;
                        if should_burst_checkpoint(
                            shot_num,
                            self.shots_per_scene,
                            self.burst_frames,
                            &self.burst_checkpoints,
                        ) {
                            let group = format!("{:02}_{}_{:02}_t{:02}s", idx + 1, scene.id, shot_num, sec);
                            for b in 0..self.burst_frames {
                                let fname = format!("{group}_b{b:02}.png");
                                bench_telemetry::request_bench_shot(sd.join(&fname));
                                self.write_event(&format!(
                                    "{{\"event\":\"shot_queued\",\"scene_num\":{},\"id\":\"{}\",\"shot\":{shot_num},\"offset_ms\":{offset_ms},\"file\":\"{fname}\",\"burst_group\":\"{group}\",\"burst_idx\":{b},\"burst_len\":{}}}",
                                    idx + 1,
                                    scene.id,
                                    self.burst_frames
                                ));
                            }
                        } else {
                            let fname = format!(
                                "{:02}_{}_{:02}_t{:02}s.png",
                                idx + 1,
                                scene.id,
                                shot_num,
                                sec
                            );
                            bench_telemetry::request_bench_shot(sd.join(&fname));
                            self.write_event(&format!(
                                "{{\"event\":\"shot_queued\",\"scene_num\":{},\"id\":\"{}\",\"shot\":{shot_num},\"offset_ms\":{offset_ms},\"file\":\"{fname}\"}}",
                                idx + 1,
                                scene.id
                            ));
                        }
                        next_shot_idx += 1;
                    }
                }
                if last_sample_at.elapsed().as_millis() >= 1000 {
                    last_sample_at = now;
                    let ent = if veh[0] != 0 { veh } else { self.player_ped() };
                    if ent[0] != 0 {
                        let exists =
                            self.invoke(self.config.natives.does_entity_exist, &ent, 1)[0] != 0;
                        if exists {
                            let spd = f32::from_bits(
                                self.invoke(self.config.natives.get_entity_speed, &ent, 1)[0]
                                    as u32,
                            );
                            if matches!(scene.mode, SceneMode::Walk) && spd < 0.2 {
                                let ped = self.player_ped();
                                if ped[0] != 0 {
                                    self.invoke(
                                        self.config.natives.task_wander_standard,
                                        &[ped[0], ped[1], 10.0f32.to_bits() as u64, 0],
                                        0,
                                    );
                                }
                            } else if veh[0] != 0
                                && matches!(
                                    scene.mode,
                                    SceneMode::Drive | SceneMode::Fly | SceneMode::Boat
                                )
                            {
                                let min_spd = if matches!(scene.mode, SceneMode::Fly) {
                                    5.0
                                } else {
                                    0.5
                                };
                                if spd < min_spd {
                                    stall_ticks = stall_ticks.saturating_add(1);
                                    if stall_ticks >= 2 && stall_ticks % 2 == 0 {
                                        let ped = self.player_ped();
                                        if ped[0] != 0 {
                                            self.enforce_invincibility(ped, veh, now);
                                            self.set_entity_frozen(ped, false);
                                            self.set_entity_frozen(veh, false);
                                            self.invoke(
                                                self.config.natives.set_ped_into_vehicle,
                                                &[
                                                    ped[0],
                                                    ped[1],
                                                    veh[0],
                                                    veh[1],
                                                    (-1i32) as u32 as u64,
                                                ],
                                                0,
                                            );
                                            self.engage_vehicle_autopilot(&scene, ped, veh);
                                            self.write_event(&format!(
                                                "{{\"event\":\"vehicle_stall_recover\",\"id\":\"{}\",\"stall_ticks\":{stall_ticks},\"speed_mps\":{spd:.2}}}",
                                                scene.id
                                            ));
                                        }
                                    }
                                } else {
                                    stall_ticks = 0;
                                }
                            }
                            let c = self.invoke(
                                self.config.natives.get_entity_coords,
                                &[ent[0], ent[1], 1],
                                2,
                            );
                            let (x, y, z) = unpack_world_vec([c[0], c[1]]);
                            last_pos = [x, y, z];
                            samples += 1;
                            speed_sum += spd as f64;
                            if spd > max_speed {
                                max_speed = spd;
                            }
                            self.write_event(&format!(
                                "{{\"event\":\"scene_sample\",\"id\":\"{}\",\"speed_mps\":{spd:.2},\"pos\":[{x:.1},{y:.1},{z:.1}],\"csv_ms\":{:.2}}}",
                                scene.id,
                                bench_telemetry::csv_elapsed_ms().unwrap_or(0.0)
                            ));
                        }
                    }
                }

                if (started_at.elapsed().as_millis() as u64) >= scene.duration_ms {
                    set_bench_pad(None);
                    let scene_num = (idx + 1) as u32;
                    let end_csv_ms = bench_telemetry::csv_elapsed_ms().unwrap_or(0.0);
                    bench_telemetry::set_bench_scene(0, false);
                    let avg_spd = if samples > 0 {
                        speed_sum / (samples as f64)
                    } else {
                        0.0
                    };
                    self.write_event(&format!(
                        "{{\"event\":\"scene_end\",\"scene_num\":{scene_num},\"id\":\"{}\",\"label\":\"{}\",\"model\":\"{model_hash:#x}\",\"start_csv_ms\":{start_csv_ms:.2},\"end_csv_ms\":{end_csv_ms:.2},\"avg_speed_mps\":{avg_spd:.2},\"max_speed_mps\":{max_speed:.2}}}",
                        scene.id, scene.label
                    ));
                    if idx + 1 < self.config.scenes.len() {
                        self.stage = RunnerStage::SetupScene { index: idx + 1 };
                    } else {
                        self.write_event(&format!(
                            "{{\"event\":\"suite_complete\",\"scenes\":{},\"csv_ms\":{end_csv_ms:.2}}}",
                            self.config.scenes.len()
                        ));
                        self.stage = RunnerStage::Complete;
                        if self.config.exit_on_complete {
                            tracing::info!("benchmark suite complete; flushing screenshots and exiting cleanly");
                            bench_telemetry::flush_bench_shots(20_000);
                            std::thread::sleep(std::time::Duration::from_millis(250));
                            std::process::exit(0);
                        }
                    }
                } else {
                    self.stage = RunnerStage::Measure {
                        index: idx,
                        started_at,
                        start_csv_ms,
                        last_sample_at,
                        model_hash,
                        veh,
                        next_shot_idx,
                        samples,
                        speed_sum,
                        max_speed,
                        last_pos,
                        stall_ticks,
                    };
                }
            }
            RunnerStage::Complete => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_shot_offsets_is_deterministic_and_spaced() {
        let offsets = compute_shot_offsets_ms(40_000, 10);
        assert_eq!(
            offsets,
            vec![2000, 6000, 10000, 14000, 18000, 22000, 26000, 30000, 34000, 38000]
        );
        assert!(compute_shot_offsets_ms(40_000, 0).is_empty());
    }

    #[test]
    fn burst_checkpoint_selection_respects_config_and_defaults() {
        let def = parse_burst_checkpoints(None, 5);
        assert_eq!(def, vec![2, 4]);
        assert!(!should_burst_checkpoint(1, 5, 6, &def));
        assert!(should_burst_checkpoint(2, 5, 6, &def));
        assert!(!should_burst_checkpoint(3, 5, 6, &def));
        assert!(should_burst_checkpoint(4, 5, 6, &def));
        assert!(!should_burst_checkpoint(2, 5, 1, &def));

        let all = parse_burst_checkpoints(Some("all"), 5);
        assert!(all.is_empty());
        assert!(should_burst_checkpoint(1, 5, 6, &all));
        assert!(should_burst_checkpoint(5, 5, 6, &all));

        let custom = parse_burst_checkpoints(Some("1, 3, 5"), 5);
        assert_eq!(custom, vec![1, 3, 5]);
        assert!(should_burst_checkpoint(3, 5, 4, &custom));
        assert!(!should_burst_checkpoint(2, 5, 4, &custom));
    }

    #[test]
    #[allow(clippy::excessive_precision)]
    fn pack_and_unpack_world_vec_matches_live_format() {
        let packed = pack_world_vec(-1976.4929, -5266.90625, 4.986421);
        assert_eq!(packed[0], 0xc5a4_9740_c4f7_0fc6);
        assert_eq!(packed[1], 0xff5c_ffc3_409f_90c3);
        let (x, y, z) = unpack_world_vec(packed);
        assert!((x + 1976.4929).abs() < 1e-3);
        assert!((y + 5266.90625).abs() < 1e-3);
        assert!((z - 4.986421).abs() < 1e-4);
    }

    #[test]
    fn parse_minimal_suite_toml() {
        let sample = r#"
warmup_ms = 2000
exit_on_complete = true

[hook]
call_rva = 0x029d17ef
target_rva = 0x03de1000
expected_bytes = [0xe8, 0x0c, 0xf8, 0x40, 0x01]

[natives]
player_ped_id = 0x04504480
get_entity_coords = 0x03c09d00
get_entity_speed = 0x03c0a900
does_entity_exist = 0x03c07510
set_entity_coords = 0x03c135b0
set_entity_can_be_damaged = 0x03c13310
set_entity_proofs = 0x03c14ac0
set_ped_into_vehicle = 0x04bf8ea0
request_model = 0x04461060
new_load_scene_start = 0x04460840
new_load_scene_stop = 0x04460770
create_vehicle = 0x04a80260
get_closest_vehicle = 0x04a824c0
task_wander_standard = 0x044ca780
task_vehicle_drive_to_coord = 0x044c5ef0
task_plane_mission = 0x044c5e10
get_game_timer = 0x03e85810
set_clock_time = 0x03cd69a0

[[scenes]]
id = "city_drive"
label = "City Driving"
mode = "drive"
start_pos = [-1976.5, -5266.9, 5.5]
dest_pos = [-1500.0, -4900.0, 6.0]
duration_ms = 15000
"#;
        let cfg: SuiteConfig = toml::from_str(sample).expect("valid TOML");
        assert_eq!(cfg.scenes.len(), 1);
        assert_eq!(cfg.scenes[0].id, "city_drive");
        assert_eq!(cfg.natives.set_entity_can_be_damaged, 0x03c13310);
        assert_eq!(cfg.natives.set_entity_proofs, 0x03c14ac0);
        assert!(cfg.exit_on_complete);
    }
}
