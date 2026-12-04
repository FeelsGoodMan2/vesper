<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/hero-dark.svg?v=8">
  <source media="(prefers-color-scheme: light)" srcset="docs/media/hero-light.svg?v=8">
  <img src="docs/media/hero-dark.svg?v=8" alt="Vesper v0.9.3 - AMD Radeon DirectX 12 Compatibility Runtime for Windows x64">
</picture>

<div align="center">

**[Join the Vesper community on Fluxer](https://fluxer.gg/vn3HEm5r)** for project updates, setup help, and AMD Radeon benchmark reports.

[![Release: v0.9.3](https://img.shields.io/badge/Release-v0.9.3-DC3E42?style=flat-square&labelColor=101216)](https://github.com/monte-alt/vesper/releases/latest)
[![GPU: AMD Radeon RDNA 2+](https://img.shields.io/badge/GPU-AMD%20Radeon%20(RDNA%202%2B)-DC3E42?style=flat-square&labelColor=101216)](#current-scope--requirements)
[![Target: Native 1440p 30 FPS](https://img.shields.io/badge/Target-Native%201440p%2030%20FPS-16191F?style=flat-square&labelColor=101216)](#benchmarks-v092-vs-v093)
[![City Stress Avg: 20.53 FPS (+20.8% 1% Low)](https://img.shields.io/badge/City%20Stress-20.53%20FPS%20(%2B20.8%25%201%25%20Low)-2EC27E?style=flat-square&labelColor=101216)](#benchmarks-v092-vs-v093)
[![License: GPL-3.0](https://img.shields.io/badge/License-GPL--3.0-2EC27E?style=flat-square&labelColor=101216)](LICENSE)

**Clean-room Windows x64 DirectX 12 compatibility and renderer-porting runtime for Xbox Series ("Scarlett") titles, built in Rust for AMD Radeon GPUs.**

[Download v0.9.3](https://github.com/monte-alt/vesper/releases/latest) · [Current Scope](#current-scope--requirements) · [v0.9.2 vs v0.9.3 Benchmarks](#benchmarks-v092-vs-v093) · [Build From Source](#build-from-source) · [Submit Telemetry](https://github.com/monte-alt/vesper/issues/new?template=telemetry_report.yml)

</div>

---

> [!IMPORTANT]
> **Bring Your Own Lawful Dump.** Vesper ships zero game files, proprietary executables, decrypted assets, keys, or downloads. Everything runs locally against user-supplied files under strict static clean-room checks (`cargo test -p xtask`). See [docs/asset-policy.md](docs/asset-policy.md).

---

## Current Scope & Requirements

Read this before downloading or opening an issue:

- **AMD Radeon port:** Vesper targets **AMD Radeon RDNA 2, RDNA 3, and RDNA 4 GPUs** (RX 6000, RX 7000, and RX 9000 series). The runtime relies on AMD hardware BVH ray-node intersection (`VESPER_HW_BVH=1`), Shader Model 6.6, and hardware Mesh Shaders. RDNA 1 (RX 5000 series, no hardware mesh shaders), NVIDIA, and Intel GPUs are not targeted right now.
- **Native 1440p 30 FPS primary target + FSR 4.1:** Core renderer and benchmark tuning targets locked **native 1440p (`2560x1440`, `VESPER_RENDER_SCALE=1.0`, HW RT) at 30 FPS**. **FSR 4.1** upscaling is now supported (default on the **4K (FSR Quality)** preset and selectable in the launcher's Graphics tab); frame generation stays deferred until native 1440p 30 FPS is locked.
- **High-spec AMD systems targeted:** Active testing targets **16 GB+ VRAM**, **32 GB+ system RAM**, an **AVX2 CPU**, and **PCIe Resizable BAR / SAM enabled**. Series S and low-end configs are not officially supported, though `VesperLauncher.exe` automatically clamps VRAM/RAM budgets when `< 14 GB` VRAM or `< 24 GB` RAM is detected to prevent out-of-memory crashes.

| Requirement | Current Target |
|---|---|
| **OS** | Windows 11 x64 (24H2+ recommended; 23H2 requires Developer Mode for `GPU_UPLOAD` heaps) |
| **GPU** | AMD Radeon RX 6000 / 7000 / 9000 series (RDNA 2+, Mesh Shaders, SM 6.6, **16 GB+ VRAM**, SAM/ReBAR ON) |
| **CPU / RAM** | Modern AVX2 x64 CPU, **32 GB+ system RAM**, NVMe SSD |
| **Runtime** | DirectX 12 Agility SDK `1.614.1` (bundled in release ZIPs under `D3D12\`) |

---

## What's New in `v0.9.3`

### Performance
- **Higher FPS, smoother frame pacing, and nearly half as many severe hitches:** On identical 4-scene Native 1440p HW RT runs (`v0.9.2` vs `v0.9.3`), composite average rose from `19.11` to **`20.53 FPS`** (`+7.4%`, Open Streaming Pass **`27.86 FPS`**), 1% lows jumped from `7.51` to **`9.07 FPS`** (`+20.8%`), 0.1% lows jumped from `5.84` to **`7.45 FPS`** (`+27.6%`), worst spikes dropped from `196.8` to **`141.0 ms`** (`-28.4%`), >=100 ms hitches fell from `149` to **`78`** (`-47.7%`), and boot-to-gameplay dropped from `47.5 s` to **`35.6 s`** (`-25.0%`).
- **Faster RDNA 4 shader compiler (`v15`, `VESPER_SHADER_OPT=3071`) & GPU pipeline:** Deferred shader fault tracking to epilogues, added safe CFG simplification and selective non-BVH wide loads, moved the BVH arena into a unified `1,984 MiB` high-residency allocation, vectorized indirect clamping, and removed release budget drains to cut Active GPU frame time by `~2 ms`.
- **Faster CPU submission (`VESPER_SUBMIT_FRAMES=2`, `VESPER_SUBMIT_DEPTH=128`):** Eliminated present wait stalls (`17.1 -> 0.0 ms`), switched read-only buffer uploads to read straight from title memory, reduced write-watch overhead, and pooled command-list preludes to cut average CPU frame prep from `31.28 ms` to **`26.37 ms`** (`-15.7%`).

### FSR 4.1 & Launcher (`VesperLauncher.exe`)
- **FSR 4.1 upscaling support:** Added **FSR 4.1** upscaling controls (`Off`, `Quality`, `Balanced`, `Performance`) in the Graphics tab, and updated the **4K (FSR Quality) · HW RT** preset to render internally at 1440p with full `v0.9.3` tuning and upscale to 4K via FSR 4.1 Quality.
- **Synced presets & hardware tuning:** Updated all 3 presets (**4K FSR Quality**, **1440p Native**, **1080p Native**) to `v0.9.3` defaults (`VESPER_SHADER_OPT=3071`, `VESPER_SUBMIT_FRAMES=2/128`, `VESPER_MEMORY_CARD_MB=2048`), enabled `VESPER_MESH_LAUNCH=1` on AMD RDNA 4 (`RX 9000`) while keeping RDNA 3 (`RX 7000`) safely at `0`, and capped cache warmup jobs at `8`.
- **One-time shader cache rebuild (`v15`):** Upgrading from `v0.9.2` bumps the shader translator to `v15` (`opt=3071`); `VesperLauncher.exe` will prompt you to run **Step 2: Build Cache** once after updating.

### Bug Fixes & Stability
- **Long-session RAM & Shared GPU memory leaks fixed (`VSP-19`):** Deduplicated descriptor shape tables (`28.7x` smaller across an 8.8-minute 3-loop soak: `880 -> 28.6 MB`) and added background unpinning for idle dynamic descriptors, cutting peak private commit by **`-3.14 GB`** (`35.6 -> 32.5 GB`), Shared GPU RAM by **`-2.24 GB`** (`9.43 -> 7.19 GB`), raising minimum free physical RAM **`4.8x`** (`445 -> 2,132 MB`), and eliminating `no_pages` events.
- **In-game UI scaling fixed at 1440p and 1080p:** Pause, Settings, HUD, and Map now lay out cleanly at native proportions on non-4K outputs without clipping or overlapping panes.
- **Automatic VRAM/RAM clamping on lower-memory GPUs:** `VesperLauncher.exe` now detects `< 14 GB` VRAM or `< 24 GB` system RAM and automatically clamps memory budgets and submit depth to prevent out-of-memory crashes (`16 GB+` VRAM / `32 GB+` RAM stays unchanged).
- **Texture flicker, RTGI shadow, and launcher fixes:** Fixed TV-static/flickering placed textures (`VESPER_PLACED_SOURCE_GUARD=1` default-ON), guarded GPU-written shadows against premature eviction (preserving RTGI lighting under memory pressure), fixed texture pool eviction and barrier sync (`60/60 Visual QA PASS`), fixed the Graphics tab shader-opt mask input (`0-4095`), and automatically migrated saved `3007` overrides to `3071`.

---

## Getting Started

1. Download **`Vesper-v0.9.3-win64.zip`** from [GitHub Releases](https://github.com/monte-alt/vesper/releases/latest) and verify its checksum against **`SHA256SUMS.txt`**:
   ```powershell
   Get-FileHash .\Vesper-v0.9.3-win64.zip -Algorithm SHA256
   ```
   *(Already on `v0.9.0`-`v0.9.2`? Open **Updates -> Check for Updates -> Download & Apply Update** inside `VesperLauncher.exe`.)*
2. Extract the ZIP anywhere **outside** a git repository (for example, `D:\Vesper\`).
3. Run **`VesperLauncher.exe`**. It manages its own portable `vesper\` directory (`cache\`, `data\`, `telemetry\`, `launcher.json`) alongside `vesper.exe` and DirectX 12 Agility SDK `1.614.1`.
4. Point **Paths** at your own lawful title directory, clear any red items in **Step 1: System Prechecks**, finish **Step 2: Build Cache**, and launch **Play** or **Benchmark**.

> **In-Game Hotkeys:** `~` Control Center · `F3` Cycle Telemetry HUD (or Peek during loading) · `F2` Mouse Look

---

## Benchmarking & Submitting Telemetry

> [!TIP]
> **Finish cache preparation before recording benchmarks.** Cold shader translation and driver PSO compilation cause heavy CPU spikes that skew p95 frame times and 1% lows. Re-run **Build Cache** after updating to `v0.9.3` (shader translator `v15`) or after any AMD driver update.

1. **Prepare cache:** Complete **Step 2: Build Cache** in `VesperLauncher.exe`. Stopping midway preserves completed pipelines and resumes on the next run.
2. **Verify prechecks:** Confirm **SAM / Resizable BAR**, **WDDM 3.1+**, **Windows Developer Mode** (required on Win11 23H2), and **Agility SDK `1.614.1`** are green.
3. **Run native Series X tests:**
   - **Benchmark (`Benchmark` tab):** Runs the automated in-engine suite on your selected HW RT preset and writes a composite scorecard.
   - **Open-World Drive (`Home` tab):** Use **1440p Native · HW RT** with telemetry enabled and drive for 5-10 minutes.
4. **Share results:** Telemetry is local-only and never auto-uploads. Open a [Telemetry & Benchmark Report](https://github.com/monte-alt/vesper/issues/new?template=telemetry_report.yml), paste `summary.txt`, and attach your `vesper_report_*.zip`.

---

## Benchmarks: `v0.9.2` vs `v0.9.3`

All measurements below were captured head-to-head on the exact same machine, driver, and standardized city stress suite (**Windows 11 Pro**, **AMD Ryzen 7 5800X3D (8C/16T)**, **32 GB DDR4**, **AMD Radeon RX 9070 XT 16 GB**, **SAM/ReBAR ON**, **DirectX 12 Agility SDK `1.614.1`**) at **Native Series X `2560x1440` (`VESPER_RENDER_SCALE=1.0`, HW RT)** with zero upscaling, zero frame generation, `TDR=0`, and **100% Visual QA PASS** on both builds.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/perf-progression-dark.svg?v=7">
  <source media="(prefers-color-scheme: light)" srcset="docs/media/perf-progression-light.svg?v=7">
  <img src="docs/media/perf-progression-dark.svg?v=7" alt="Vesper v0.9.2 vs v0.9.3 Native 1440p HW RT Benchmark Comparison">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/cpu-ram-dark.svg?v=7">
  <source media="(prefers-color-scheme: light)" srcset="docs/media/cpu-ram-light.svg?v=7">
  <img src="docs/media/cpu-ram-dark.svg?v=7" alt="Vesper v0.9.2 vs v0.9.3 Memory, Leak, and CPU Improvements">
</picture>

### Head-to-Head Summary (`1440p Native · HW RT` Standardized Foreground Suite)

| Metric | `v0.9.2` Control | **`v0.9.3`** | Change |
|---|---:|---:|---:|
| **Composite Avg FPS** | `19.11 FPS` | **`20.53 FPS`** | **`+7.4%` (`+1.42 FPS`)** |
| **Median (p50) FPS / Frame Time** | `22.08 FPS` (`45.3 ms`) | **`22.71 FPS` (`44.0 ms`)** | **`+2.9%`** |
| **1% Low (p99 Frame Time)** | `7.51 FPS` (`133.2 ms`) | **`9.07 FPS` (`110.2 ms`)** | **`+20.8%` (`-23.0 ms`)** |
| **0.1% Low (p99.9 Frame Time)** | `5.84 FPS` (`171.1 ms`) | **`7.45 FPS` (`134.2 ms`)** | **`+27.6%` (`-36.9 ms`)** |
| **Max Frame Time Spike** | `196.8 ms` | **`141.0 ms`** | **`-28.4%` (`-55.8 ms`)** |
| **Hitches >= 100 ms** | `149` | **`78`** | **`-47.7%` (`-71`)** |
| **Avg CPU Frame Prep** | `31.28 ms` | **`26.37 ms`** | **`-15.7%` (`-4.91 ms`)** |
| **Boot to Gameplay** | `47.5 s` | **`35.6 s`** | **`-25.0%` (`-11.9 s`)** |
| **Peak Private Commit RAM** | `35.59 GB` | **`32.45 GB`** | **`-3.14 GB (-8.8%)`** |
| **Peak Shared GPU Memory (GTT)** | `9.43 GB` | **`7.19 GB`** | **`-2.24 GB (-23.8%)`** |
| **Min Free Physical RAM** | `445 MB` | **`2,132 MB`** | **`4.8x` (`+1,687 MB`)** |
| **Memory `no_pages` Events** | `1` | **`0`** | **Eliminated** |
| **Visual QA** | `PASS (20/20)` | **`PASS (60/60)`** | **Lossless** |

### Per-Scene Breakdown (`v0.9.2` vs `v0.9.3`, `1440p Native · HW RT`)

| Scene | `v0.9.2` Avg (1% Low / >=100 ms) | **`v0.9.3` Avg (1% Low / >=100 ms)** | Avg FPS / Hitch Delta |
|---|---:|---:|---:|
| 1 · Open Streaming Pass | `24.86 FPS` (`7.31` / `8`) | **`27.86 FPS`** (`11.88` / **`1`**) | **`+12.1%`** / **`-87.5%`** |
| 2 · Urban Sunset (RT) | `19.51 FPS` (`7.57` / `41`) | **`21.51 FPS`** (`9.68` / **`12`**) | **`+10.3%`** / **`-70.7%`** |
| 3 · Dense City Driving (Midday) | `17.85 FPS` (`7.38` / `62`) | **`18.17 FPS`** (`8.25` / **`49`**) | `+1.8%` / `-21.0%` |
| 4 · Night Reflections (Twilight) | `18.34 FPS` (`8.14` / `38`) | **`19.81 FPS`** (`9.43` / **`16`**) | **`+8.0%`** / **`-57.9%`** |
| **Composite (All 4 Scenes)** | **`19.11 FPS` (`7.51` / `149`)** | **`20.53 FPS` (`9.07` / `78`)** | **`+7.4%`** / **`-47.7%`** |

### Long-Session Stability: 8.8-Minute 3-Loop Continuous City Soak

Automated unattended 10-stage continuous drive (`325 s` active driving, 3 consecutive city loops):

| Soak Metric | Pre-Pass Soak Baseline | **`v0.9.3` Soak** | Change |
|---|---:|---:|---:|
| **Composite Avg / 1% / 0.1% Low** | `17.69` / `7.71` / `5.87 FPS` | **`18.21` / `8.10` / `6.34 FPS`** | **`+2.9%` / `+5.1%` / `+8.0%`** |
| **Hitches >= 100 ms / Max Spike** | `576` / `299.3 ms` | **`476` / `231.4 ms`** | **`-17.4%` / `-22.7%`** |
| **Peak Private Commit RAM** | `35.95 GB` | **`32.77 GB`** | **`-3.18 GB`** |
| **Peak Shared GPU Memory (GTT)** | `9.68 GB` | **`7.41 GB`** | **`-2.27 GB`** |
| **Shared GPU Trend Slope** | `+76.0 MB/min` *(climbing)* | **`-261.0 MB/min`** *(bounded)* | **Leak eliminated** |
| **Min Free Physical RAM** | `285 MB` | **`1,265 MB`** | **`4.4x` headroom** |
| **Descriptor `VIEWS.shapes` (Loop 3)** | `879.6 MB` (`2.48M` entries) | **`28.6 MB` (`86.3k` entries)** | **`28.7x` smaller (`-96.7%`)** |
| **TDR / OOM / Visual QA** | `0 / 0 / 20/20 PASS` | **`0 / 0 / 150/150 PASS`** | **Rock-solid** |

---

## Build From Source

### 1. Toolchain & Prerequisites
- **OS & Hardware:** Windows 11 x64, AVX2 CPU, AMD Radeon RDNA 2+ GPU (16 GB+ VRAM / 32 GB+ RAM recommended), SAM/ReBAR enabled.
- **Rust:** [rustup](https://rustup.rs/) (`rust-toolchain.toml` pins **`1.98.1-x86_64-pc-windows-msvc`**) + Visual Studio C++ Build Tools.
- **DirectX 12 Agility SDK `1.614.1`:** Place `D3D12Core.dll` under `D3D12\` next to `vesper.exe`.

### 2. Clone, Configure & Build
```powershell
git clone https://github.com/monte-alt/vesper.git
cd vesper

# Copy example config and point `game_dir` at your lawful dump (outside the repo)
Copy-Item vesper.example.toml vesper.toml

# Build optimized native release binary
$env:RUSTFLAGS = "-C target-cpu=native"
cargo +1.98.1-x86_64-pc-windows-msvc build --release --locked --bin vesper
```

### 3. Verify Policy & Tests
```powershell
cargo +1.98.1-x86_64-pc-windows-msvc test -p xtask --locked
cargo +1.98.1-x86_64-pc-windows-msvc test --workspace --locked
```

### 4. Launcher Presets (`VesperLauncher.exe`)

| Preset | Target & Resolution | Ray Tracing | Notes |
|---|---|---|---|
| **4K (FSR Quality) · HW RT** | Series X · `2560x1440 -> 3840x2160` (`0.6667x`) | **HW RT** (`VESPER_HW_BVH=1`, `VESPER_BVH_BUILDER=1`) | Uses full `v0.9.3` 1440p tuning internally with FSR 4.1 Quality 4K output |
| **1440p Native · HW RT** | Series X · `2560x1440`, `1.0x` | **HW RT** (`VESPER_HW_BVH=1`, `VESPER_BVH_BUILDER=1`) | **Primary target** for benchmarking and tuning (FSR 4.1 optional in Graphics) |
| **1080p Native · HW RT** | Series X · `1920x1080`, `1.0x` | **HW RT** (`VESPER_HW_BVH=1`, `VESPER_BVH_BUILDER=1`) | Lower pixel-load Series X profile (launcher auto-clamps VRAM/RAM budgets on `< 14 GB` GPUs) |

*Ray tracing and telemetry logging can be toggled directly in the launcher (`Graphics` and `Telemetry` tabs). On AMD RDNA 4 (`RX 9000`) and RDNA 2 GPUs, `VESPER_MESH_LAUNCH=1` is enabled automatically; RDNA 3 (`RX 7000`) stays on the safe `VESPER_MESH_LAUNCH=0` path.*

<details>
<summary>Verified <code>VESPER_*</code> runtime switches emitted by the launcher</summary>

All switches below are checked against Rust sources by `cargo test -p xtask`:

- **Display, HUD & Loading:** `VESPER_PRESET=rx9070xt`, `VESPER_RENDER_SCALE=1.0`, `VESPER_OUTPUT=2560x1440` (`3840x2160` / `1920x1080`), `VESPER_FSR`, `VESPER_FSR_4K`, `VESPER_BORDERLESS=1`, `VESPER_PANEL=1`, `VESPER_KBM_PC=1`, `VESPER_METER_OCCLUDED=1`, `VESPER_SKIP_INTRO=1`, `VESPER_LOADING_SCREEN=1` (set `0` for stock loading screen), `VESPER_STREAM_DIAG`
- **Ray Tracing & Ambient:** `VESPER_HW_BVH`, `VESPER_BVH_BUILDER`, `VESPER_BVH_NO_HIT`, `VESPER_BVH_INPUT_SKIP=0`, `VESPER_BVH_MAX_MB=1792`, `VESPER_AMBIENT`, `VESPER_AMBIENT_AIR`, `VESPER_AMBIENT_REFLECT`, `VESPER_AMBIENT_FLOOR`, `VESPER_HDR_SCRUB=1`
- **Command Lists, Barriers & Indirects:** `VESPER_MESH_LAUNCH=1` (`0` on RDNA 3), `VESPER_ENHANCED_CLAMP=1`, `VESPER_COALESCE_BARRIERS=1`, `VESPER_DISPATCH_RUNS=1`, `VESPER_INDIRECT_MERGE=0`, `VESPER_INDIRECT_BATCH=2`, `VESPER_INDIRECT_WINDOW=1`, `VESPER_PARALLEL_LISTS=1`, `VESPER_THIN_BAKE=1`, `VESPER_TABLE_BATCH=1`, `VESPER_LIST_THREADS=8`, `VESPER_LANE_CORE=0`, `VESPER_MERGE_LISTS=192`, `VESPER_LIST_POOL_MAX=384`, `VESPER_SUBMIT_FRAMES=2`, `VESPER_SUBMIT_DEPTH=128`, `VESPER_COPY_QUEUE=0`, `VESPER_JOIN_PARTS=16`, `VESPER_DSTORAGE_IO=direct`, `VESPER_DSTORAGE_THREADS`
- **Memory, ReBAR & Renderer Porting:** `VESPER_REBAR_STAGING=1`, `VESPER_REBAR_WINDOW_MB=0`, `VESPER_REBAR_UPLOAD=0`, `VESPER_INPLACE=0`, `VESPER_PORT_EXPAND=1`, `VESPER_INPLACE_HOT=1`, `VESPER_INPLACE_HOT_MB=512`, `VESPER_PORT_CONSTANTS=1`, `VESPER_PORT_DESCRIPTORS=1`, `VESPER_PORT_CBV=1`, `VESPER_PORT_JOURNAL=1`, `VESPER_PORT_RT=1`, `VESPER_PORT_GUARD=1`, `VESPER_GPU_ONLY_COPYBACK=2`, `VESPER_MAP_THREADS=1`, `VESPER_GPU_DETILE=1`, `VESPER_PARTIAL_DETILE=1`, `VESPER_PLACED_SOURCE_GUARD=1`, `VESPER_TEXBACK_FREE=1`, `VESPER_SECTION_MB`, `VESPER_SEND_OWN`, `VESPER_SEND_OWN_SLAB_MB`
- **Residency & Anti-Stutter Pacing:** `VESPER_RESIDENCY=1`, `VESPER_PRESSURE_PHYSICAL=1`, `VESPER_PRESSURE_FREE_MB=1536`, `VESPER_WAIT_RESIDENT=textures`, `VESPER_TEXTURE_NO_WAIT=1`, `VESPER_TEXTURE_STAGE_MS=6`, `VESPER_TEXTURE_STAGE_MB=64`, `VESPER_TEXTURE_CATCHUP=1`, `VESPER_TEXTURE_ROOM_PERCENT=88`, `VESPER_TEXTURE_KEEP_PERCENT=85`, `VESPER_SPECULATIVE_EARLY`, `VESPER_MEMORY_CARD_MB=2048`, `VESPER_CARD_WINDOWS_MB=1536`, `VESPER_WINDOW_BUDGET_MB=1024`
- **Shader Tuning & Diagnostics:** `VESPER_RDNA_WAVE32=2`, `VESPER_NARROW_BARRIER=1`, `VESPER_LDS_INIT_HOIST=1`, `VESPER_FAST_RCP=1`, `VESPER_SHADER_OPT=3071`, `VESPER_D3D12_DRED=light`, `VESPER_PIX_MARKERS=1`, `VESPER_GPU_TIMINGS`, `VESPER_MEM_BREAKDOWN`, `VESPER_FRAME_CSV`, `VESPER_BENCH_SCRIPT`, `VESPER_INPUT_RECORD`, `VESPER_INPUT_PLAY`

</details>

---

## Reporting Issues & Contributing

- **Benchmarks & Telemetry (AMD Radeon):** [Telemetry & Benchmark Report](https://github.com/monte-alt/vesper/issues/new?template=telemetry_report.yml)
- **Launcher Bug (`VesperLauncher.exe`):** [Launcher Bug Report](https://github.com/monte-alt/vesper/issues/new?template=bug_launcher.yml)
- **Runtime / In-Game Bug (`vesper.exe`):** [Runtime Bug Report](https://github.com/monte-alt/vesper/issues/new?template=bug_runtime.yml)
- **Claim a Roadmap Task:** Check [ROADMAP.md](ROADMAP.md) and open a [Task Claim](https://github.com/monte-alt/vesper/issues/new?template=claim_task.yml)

### Docs
- [docs/architecture.md](docs/architecture.md) - Crate map, memory layout, and renderer-porting pipeline
- [docs/ray-tracing.md](docs/ray-tracing.md) - Hardware BVH4 ray-tracing architecture
- [docs/replay.md](docs/replay.md) - Single-frame GPU capture & replay debugging
- [docs/asset-policy.md](docs/asset-policy.md) - Clean-room repository rules
- [docs/brand/BRAND.md](docs/brand/BRAND.md) - Brand tokens and SVG marks
- [CONTRIBUTING.md](CONTRIBUTING.md) · [ROADMAP.md](ROADMAP.md) · [LICENSE](LICENSE) (GPL-3.0)
