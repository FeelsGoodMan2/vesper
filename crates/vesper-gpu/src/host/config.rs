//! Consolidated hardware and preset configuration (`VESPER_PRESET`).
//!
//! Resolves target-hardware defaults (AMD Radeon RX 9070 XT / RDNA4 /
//! 16 GiB VRAM / 32 GiB RAM, plus `auto` / `default` / explicit presets)
//! cleanly in one struct instead of ad-hoc scattered `OnceLock` defaults.
//! Every individual `VESPER_*` environment variable still overrides the
//! preset value.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

/// Hardware / profile preset name (`VESPER_PRESET`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Preset {
    /// Conservative baseline defaults (no hardware-specific tuning beyond toggles).
    Baseline,
    /// AMD RDNA4 / Radeon RX 9070 XT (16 GiB VRAM, 32 GiB system RAM).
    Rx9070Xt,
    /// Explicit 16 GiB VRAM / 32 GiB RAM balanced tuning on any GPU.
    Vram16Ram32,
}

impl Preset {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Baseline => "default",
            Self::Rx9070Xt => "rx9070xt",
            Self::Vram16Ram32 => "16gb_32gb",
        }
    }
}

/// Consolidated runtime configuration for the host GPU layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GpuArchConfig {
    pub(crate) preset: Preset,
    pub(crate) vram_mb: u64,
    pub(crate) ram_mb: u64,
    pub(crate) is_amd: bool,
    pub(crate) vram_keep_percent: u64,
    pub(crate) defer_free_frames: u64,
    pub(crate) bury_lag: u64,
    pub(crate) card_compare_every: Option<u64>,
    pub(crate) multi_flight: usize,
    pub(crate) frames_ahead: usize,
    pub(crate) async_wait: bool,
    pub(crate) gpu_detile: bool,
    pub(crate) reaper: bool,
    pub(crate) pipeline_wait_once: bool,
    pub(crate) dead_sweep_ms: u64,
    pub(crate) texback_free: bool,
    pub(crate) table_batch: bool,
    pub(crate) sync_at_submit: bool,
    pub(crate) relaxed_cast: bool,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct HardwareProbe {
    pub(crate) vendor_id: u32,
    pub(crate) device_id: u32,
    pub(crate) vram_mb: u64,
    pub(crate) ram_mb: u64,
}

impl Default for HardwareProbe {
    fn default() -> Self {
        Self {
            vendor_id: 0,
            device_id: 0,
            vram_mb: 16 * 1024,
            ram_mb: 32 * 1024,
        }
    }
}

const VENDOR_AMD: u32 = 0x1002;
const RDNA4_DEVICE_PREFIX: u32 = 0x7500;

impl GpuArchConfig {
    /// Builds a configuration from an explicit preset string (`VESPER_PRESET`)
    /// and a probed hardware summary, without consulting override env vars.
    pub(crate) fn from_probe(preset_env: Option<&str>, hw: HardwareProbe) -> Self {
        let is_amd = hw.vendor_id == VENDOR_AMD;
        let looks_rdna4 = is_amd && (hw.device_id & 0xff00) == RDNA4_DEVICE_PREFIX;
        let preset = match preset_env.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("default" | "baseline" | "off") => Preset::Baseline,
            Some("rx9070xt" | "9070xt" | "rdna4") => Preset::Rx9070Xt,
            Some("16gb" | "32gb" | "16gb_32gb" | "balanced") => Preset::Vram16Ram32,
            Some("auto") | None => {
                if (looks_rdna4 || is_amd) && hw.vram_mb >= 14 * 1024 && hw.ram_mb >= 24 * 1024 {
                    Preset::Rx9070Xt
                } else if hw.vram_mb >= 12 * 1024 && hw.ram_mb >= 24 * 1024 {
                    Preset::Vram16Ram32
                } else {
                    Preset::Baseline
                }
            }
            Some(_) => {
                if is_amd {
                    Preset::Rx9070Xt
                } else {
                    Preset::Baseline
                }
            }
        };

        let (vram_keep_percent, bury_lag, multi_flight, card_compare_every) = match preset {
            Preset::Rx9070Xt => {
                // 16 GiB dedicated VRAM / 32 GiB system RAM: keep 82% of VRAM budget
                // (~13.1 GiB), tight bury lag so retired command allocators and staging
                // buffers release promptly instead of pinning gigabytes of private RAM.
                let lag = if hw.ram_mb <= 36 * 1024 { 8 } else { 16 };
                (82, lag, 4, Some(30))
            }
            Preset::Vram16Ram32 => {
                let lag = if hw.ram_mb <= 36 * 1024 { 8 } else { 16 };
                (80, lag, 3, Some(30))
            }
            Preset::Baseline => {
                let lag = if hw.ram_mb <= 16 * 1024 { 8 } else { 12 };
                (75, lag, 2, Some(30))
            }
        };

        Self {
            preset,
            vram_mb: hw.vram_mb,
            ram_mb: hw.ram_mb,
            is_amd,
            vram_keep_percent,
            defer_free_frames: 2,
            bury_lag,
            card_compare_every,
            multi_flight,
            frames_ahead: 2,
            async_wait: true,
            gpu_detile: true,
            reaper: true,
            pipeline_wait_once: true,
            dead_sweep_ms: 30_000,
            texback_free: true,
            table_batch: true,
            sync_at_submit: true,
            relaxed_cast: true,
        }
    }
}

fn probe_hardware() -> HardwareProbe {
    let ram_mb = {
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
            let mut status = MEMORYSTATUSEX {
                dwLength: size_of::<MEMORYSTATUSEX>() as u32,
                ..Default::default()
            };
            // SAFETY: initialized `dwLength` and valid output struct.
            if unsafe { GlobalMemoryStatusEx(&mut status) } != 0 {
                status.ullTotalPhys >> 20
            } else {
                32 * 1024
            }
        }
        #[cfg(not(windows))]
        {
            32 * 1024
        }
    };

    let (vendor_id, device_id, vram_mb) = {
        #[cfg(windows)]
        {
            probe_dxgi_adapter().unwrap_or((VENDOR_AMD, 0, 16 * 1024))
        }
        #[cfg(not(windows))]
        {
            (0, 0, 16 * 1024)
        }
    };

    HardwareProbe {
        vendor_id,
        device_id,
        vram_mb,
        ram_mb,
    }
}

#[cfg(windows)]
fn probe_dxgi_adapter() -> Option<(u32, u32, u64)> {
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIFactory1};
    // SAFETY: creating a temporary DXGI factory to inspect hardware adapter metadata.
    unsafe {
        let factory: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
        let mut i = 0u32;
        while let Ok(adapter) = factory.EnumAdapters1(i) {
            i += 1;
            let Ok(desc) = adapter.GetDesc1() else {
                continue;
            };
            if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0 {
                continue;
            }
            return Some((
                desc.VendorId,
                desc.DeviceId,
                (desc.DedicatedVideoMemory as u64) >> 20,
            ));
        }
        None
    }
}

/// Process-wide resolved [`GpuArchConfig`].
pub(crate) fn current() -> &'static GpuArchConfig {
    static CONFIG: OnceLock<GpuArchConfig> = OnceLock::new();
    CONFIG.get_or_init(|| {
        let hw = probe_hardware();
        let preset_env = std::env::var("VESPER_PRESET").ok();
        let cfg = GpuArchConfig::from_probe(preset_env.as_deref(), hw);
        tracing::info!(
            preset = cfg.preset.as_str(),
            vram_mb = cfg.vram_mb,
            ram_mb = cfg.ram_mb,
            amd = cfg.is_amd,
            keep_pct = cfg.vram_keep_percent,
            bury_lag = cfg.bury_lag,
            multi_flight = cfg.multi_flight,
            frames_ahead = cfg.frames_ahead,
            card_compare_every = ?cfg.card_compare_every,
            "resolved Vesper GPU architecture config (VESPER_PRESET)"
        );
        cfg
    })
}

/// Concurrent async submissions allowed (`VESPER_MULTI_FLIGHT`, 1..=8).
#[allow(dead_code)]
pub(crate) fn multi_flight() -> usize {
    static MAX: OnceLock<usize> = OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("VESPER_MULTI_FLIGHT")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or_else(|| current().multi_flight)
            .clamp(1, 8)
    })
}

/// Whether `timeline` / queue wait offloading (`VESPER_ASYNC_WAIT`) is on.
#[allow(dead_code)]
pub(crate) fn async_wait() -> bool {
    crate::toggled!("VESPER_ASYNC_WAIT")
}

/// Number of async frames permitted ahead of presentation (`VESPER_FRAMES_AHEAD`,
/// default from [`current`], clamped 1..=4). Exposed for `queue`/`timeline` integration.
#[allow(dead_code)]
pub(crate) fn frames_ahead() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VESPER_FRAMES_AHEAD")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or_else(|| current().frames_ahead)
            .clamp(1, 4)
    })
}

/// Token guard representing an in-flight queued frame slot in [`FrameLimit`].
/// Dropping it releases the pacing slot (used by `Flight` / async present).
#[allow(dead_code)]
pub(crate) struct FrameSlot<'a> {
    limit: &'a FrameLimit,
    released: AtomicBool,
}

#[allow(dead_code)]
impl FrameSlot<'_> {
    pub(crate) fn release(&self) {
        if !self.released.swap(true, Ordering::AcqRel) {
            let mut active = self.limit.active.lock().unwrap_or_else(|e| e.into_inner());
            *active = active.saturating_sub(1);
            self.limit.cv.notify_one();
        }
    }
}

impl Drop for FrameSlot<'_> {
    fn drop(&mut self) {
        self.release();
    }
}

/// Bounds async present-ahead depth (2 frames ahead by default on RX 9070 XT)
/// without stalling `Host::present` when the queue has capacity.
#[allow(dead_code)]
pub(crate) struct FrameLimit {
    max: AtomicUsize,
    active: Mutex<usize>,
    cv: Condvar,
}

#[allow(dead_code)]
impl FrameLimit {
    pub(crate) const fn new(max: usize) -> Self {
        Self {
            max: AtomicUsize::new(max),
            active: Mutex::new(0),
            cv: Condvar::new(),
        }
    }

    pub(crate) fn max(&self) -> usize {
        self.max.load(Ordering::Relaxed).max(1)
    }

    pub(crate) fn active(&self) -> usize {
        *self.active.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn acquire(&self) -> FrameSlot<'_> {
        let max = self.max();
        let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        while *active >= max {
            active = self.cv.wait(active).unwrap_or_else(|e| e.into_inner());
        }
        *active += 1;
        FrameSlot {
            limit: self,
            released: AtomicBool::new(false),
        }
    }

    pub(crate) fn try_acquire(&self) -> Option<FrameSlot<'_>> {
        let max = self.max();
        let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        if *active >= max {
            return None;
        }
        *active += 1;
        Some(FrameSlot {
            limit: self,
            released: AtomicBool::new(false),
        })
    }
}

/// Process-wide async-present frame limit (`VESPER_FRAMES_AHEAD` / preset).
#[allow(dead_code)]
pub(crate) static FRAME_LIMIT: OnceLock<FrameLimit> = OnceLock::new();

#[allow(dead_code)]
pub(crate) fn frame_limit() -> &'static FrameLimit {
    FRAME_LIMIT.get_or_init(|| FrameLimit::new(frames_ahead()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rx9070xt_preset_resolves_target_defaults() {
        let hw = HardwareProbe {
            vendor_id: VENDOR_AMD,
            device_id: 0x7550,
            vram_mb: 16 * 1024,
            ram_mb: 32 * 1024,
        };
        let cfg = GpuArchConfig::from_probe(Some("auto"), hw);
        assert_eq!(cfg.preset, Preset::Rx9070Xt);
        assert_eq!(cfg.vram_keep_percent, 82);
        assert_eq!(cfg.bury_lag, 8);
        assert_eq!(cfg.defer_free_frames, 2);
        assert_eq!(cfg.multi_flight, 4);
        assert_eq!(cfg.frames_ahead, 2);
        assert_eq!(cfg.card_compare_every, Some(30));
        assert!(cfg.gpu_detile);
        assert!(cfg.reaper);
        assert!(cfg.pipeline_wait_once);
        assert!(cfg.texback_free);
        assert!(cfg.table_batch);
        assert!(cfg.sync_at_submit);
        assert!(cfg.relaxed_cast);
    }

    #[test]
    fn small_vram_rdna4_does_not_receive_16gb_preset() {
        let hw = HardwareProbe {
            vendor_id: VENDOR_AMD,
            device_id: 0x7590, // RX 9060 XT 8 GB
            vram_mb: 8 * 1024,
            ram_mb: 16 * 1024,
        };
        let cfg = GpuArchConfig::from_probe(Some("auto"), hw);
        assert_eq!(cfg.preset, Preset::Baseline);
        assert_eq!(cfg.vram_keep_percent, 75);
    }

    #[test]
    fn explicit_baseline_preset_respected() {
        let hw = HardwareProbe {
            vendor_id: VENDOR_AMD,
            device_id: 0x7550,
            vram_mb: 16 * 1024,
            ram_mb: 32 * 1024,
        };
        let cfg = GpuArchConfig::from_probe(Some("default"), hw);
        assert_eq!(cfg.preset, Preset::Baseline);
        assert_eq!(cfg.vram_keep_percent, 75);
        assert_eq!(cfg.multi_flight, 2);
    }

    #[test]
    fn frame_limit_enforces_bounded_ahead_depth() {
        let limit = FrameLimit::new(2);
        let s1 = limit.try_acquire().expect("slot 1");
        let s2 = limit.try_acquire().expect("slot 2");
        assert!(limit.try_acquire().is_none(), "3rd slot must block at max=2");
        assert_eq!(limit.active(), 2);
        drop(s1);
        assert_eq!(limit.active(), 1);
        let s3 = limit.try_acquire().expect("slot 3 after release");
        drop(s2);
        drop(s3);
        assert_eq!(limit.active(), 0);
    }
}
