# Vesper Roadmap & Claimable Tasks

> **Goal:** Move from our current **`v0.9.3`** baseline (**`20.53 FPS` avg / `22.71 FPS` p50 / `9.07 FPS` 1% low / `7.45 FPS` 0.1% low / `78` >=100 ms hitches / `32.45 GB` Peak Priv / `7.19 GB` Shared GPU RAM / `2,132 MB` Min Free RAM** across the standardized 4-scene native 1440p HW RT city stress suite on RX 9070 XT 16 GB + Ryzen 7 5800X3D) to a stable **native `30.0 FPS` (`33.3 ms`)** on **Xbox Series X (`2560x1440`, `VESPER_RENDER_SCALE=1.0`, HW RT)** with visually lossless output.
>
> **Scope Policy:**
> - **AMD Radeon port first:** Current development and testing target AMD Radeon RX 6000, RX 7000, and RX 9000 series GPUs (RDNA 2+, 16 GB+ VRAM, 32 GB+ RAM).
> - **Native 1440p primary target (FSR 4.1 supported):** Core optimization PRs target locked native 1440p 30 FPS first. FSR 4.1 upscaling is now supported in the runtime and launcher, while frame generation waits until native 1440p 30 FPS is reached.
> - **High-spec AMD builds targeted:** Series S / low-end tuning and RDNA 1 (RX 5000) are not officially supported at this stage (`VesperLauncher.exe` includes automatic VRAM/RAM budget clamping as a crash-prevention safeguard on `< 14 GB` VRAM / `< 24 GB` RAM systems).

---

## How Contributors Can Help Today

1. **Submit AMD Radeon Native 1440p Telemetry (#1 Priority):** Download `v0.9.3` or build `main`, finish **Step 2: Build Cache** in **`VesperLauncher.exe`** (note: `v0.9.3` bumps the shader translator to `v15` / `opt=3071`, triggering a one-time cache rebuild), run **Benchmark** or **Play** (**1440p Native · HW RT**), and open a [Telemetry & Benchmark Report](.github/ISSUE_TEMPLATE/telemetry_report.yml) with `summary.txt` and `vesper_report_<run>.zip`.
2. **Test on AMD Radeon GPUs:** [#14](https://github.com/monte-alt/vesper/issues/14) tracks Series X native 1440p driving runs on Radeon RX 6000, 7000, and 9000 series cards. Include the build, driver version, and resolved preset. No task claim is needed for hardware test runs.
3. **Independent Peer Review:** Audit open PRs against the [6-Point Peer Review Rubric](CONTRIBUTING.md#3-the-3-independent-peer-review-gate). **3 independent `APPROVED` reviews** are required before maintainer review (`@monte-alt`).

### Claiming Rules
- **Claim first:** Open a `Task Claim` issue naming `VSP-XX` before writing code.
- **One active claim per contributor** at a time; claims release automatically after **72 hours** without a linked draft PR or measurable progress update.
- **Strict file-scope lock:** Modify only the files listed under your task's scope.

---

## Maintainer Active Queue (Do Not Claim)

> [!WARNING]
> **Hands-Off Files:** Active Phase 2B / Phase 3 work by `@monte-alt` is underway in the files below. Do not claim tasks or open PRs touching these files right now; overlapping PRs will be closed to avoid merge conflicts.

| Area | Active Files (Locked to Maintainer Queue) | Current Focus |
|---|---|---|
| Copy-Skip Hardening (Phase 2B/3) | `crates/vesper-gpu/src/shadow.rs`, `crates/vesper-gpu/src/host.rs`, `crates/vesper-gpu/src/watch.rs` | Removing redundant host/GPU shadow copies and refining watch invalidation safely |
| `list::thin` CPU Submit Path | `crates/vesper-gpu/src/list/thin.rs` | Cutting per-draw CPU translation and command-list submit overhead toward `33.3 ms` |

---

## Community Tasks

| Task | Where help is useful |
|---|---|
| **VSP-21 · AMD Radeon testing** ([#14](https://github.com/monte-alt/vesper/issues/14)) | Collect a warmed Series X native 1440p HW RT baseline on an AMD Radeon RX 6000/7000/9000 GPU (16 GB+ VRAM). Compare one setting at a time on the same route. Record p50, p99, frames over 100 ms, and any visual errors. |
| **VSP-17 · Convolution audio** ([claim #21](https://github.com/monte-alt/vesper/issues/21), [PR #23](https://github.com/monte-alt/vesper/pull/23)) | Claimed. Verify a previously silent caller on the same scene before and after the patch. Scope is `crates/vesper-hle/src/modules/dsp.rs`. |
| **VSP-19 · Descriptor memory growth** ([claim #24](https://github.com/monte-alt/vesper/issues/24), [PR #25](https://github.com/monte-alt/vesper/pull/25)) | **Resolved in `v0.9.3`:** Canonicalized placed-view shape hashing (`16.7x`-`28.7x` smaller `VIEWS.shapes`, `880 MB -> 28.6 MB` over 8.8 min) and off-thread `vesper-sweep` dynamic descriptor slot unpinning (`-2.27 GB` Shared GPU RAM). |

### Deferred / Out of Scope Right Now

- **VSP-18 · Streaming-pool discard.** Closed on `v0.9.3` (long-session telemetry confirmed zero guest `XMemFreePhysicalPages` churn; real RAM/GTT growth came from descriptor shapes and pinned dynamic COM refs, now fixed).
- **VSP-20 · Warmup diagnostics.** Revisit if a warmed profile on `v0.9.3` reproducibly misses its cache. Black-screen reports belong in #2.
- **VSP-22 · Frame pacer.** Revisit once a repeatable drive sustains the 33.3 ms budget and still shows alternating 33/66 ms frames.
- **VSP-23 · Low-end / Series S tuning.** Out of scope right now. Low-end builds and Series S tuning are not supported while native Series X 1440p 30 FPS on AMD Radeon is the priority.

---

## Earlier Roadmap Items (`VSP-01` - `VSP-16` + `v0.9.2` / `v0.9.3`)

- **Landed on `main` (`v0.5.0` -> `v0.9.3`):** Enhanced barrier summarization & coalescing, `SEND_OWN` pre-warmed `128 MiB` slab (`04e1a70`), `xmem` contiguous page coalescing (`52bda3b`), O(log N) port alias map & zero-alloc `memory_ready` (`94799de`), release DRED `light`/faults (`45635f9`), BVH/VRAM deadlock fixes & O(1) `CleanCache` (`710a73f`), isolated AMD shader disk cache (`5aea462`), memory-pressure idle snapshot & dirty-mip / sparse shadow fixes (`v0.9.1`), **`VSP-03` lazy section splitting ([PR #17](https://github.com/monte-alt/vesper/pull/17))**, loading-screen stall fix & Streaming Feed HUD (`9b53a5e`), the **`v0.9.2` RAM/CPU/GPU optimization pass (`4549a57`)**, and the **`v0.9.3` stability, shader-compiler `v15` (`opt=3071`), `VESPER_SUBMIT_FRAMES=2`, unified Reserved BVH arena, and descriptor/RAM soak pass (`ab7a4f0`, `+20.8%` 1% lows, `+27.6%` 0.1% lows, `-47.7%` >=100 ms hitches, `-3.14 GB` peak private commit, `-2.24 GB` shared GPU RAM, `28.7x` smaller descriptor shape table)**.
- **Moved to Maintainer Active Queue:** Copy-skip hardening (`shadow.rs`, `host.rs`, `watch.rs`) and `list::thin` CPU submit path (`list/thin.rs`).
- **Deferred:** Frame generation is deferred until native 1440p 30 FPS is achieved (FSR 4.1 upscaling landed in `v0.9.3`).
