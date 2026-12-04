//! Release-safe, pipeline-run coalesced GPU timestamp profiler (`VESPER_GPU_TIMINGS=1`;
//! off by default with zero allocation and a single relaxed `OnceLock` check).
//!
//! Each `HostList` lazily creates one small timestamp `ID3D12QueryHeap` and a
//! persistently mapped `READBACK` buffer when `VESPER_GPU_TIMINGS=1`. Timestamps
//! are emitted only on pipeline/tag transitions (not per draw), keeping query
//! counts low (~300–600 spans/frame) and avoiding per-draw end-of-pipe bubbles.
//! Results are harvested asynchronously on `HostList::reset` / `Drop` after GPU
//! completion and summarized every few seconds into category totals and the
//! slowest PSOs per frame.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

/// Maximum timestamp queries per command list (`MAX_QUERIES - 1` spans).
const MAX_QUERIES: u32 = 512;

/// Reject obviously bogus intervals (clock wrap or multi-second stalls).
const MAX_SPAN_NS: u64 = 500_000_000;

/// Whether release GPU timestamp profiling is enabled (`VESPER_GPU_TIMINGS=1`).
#[inline]
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VESPER_GPU_TIMINGS").is_some_and(|v| v == "1"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
enum Cat {
    Compute = 0,
    Mesh = 1,
    Vertex = 2,
    HdrScrub = 3,
    IndirectClamp = 4,
    Epilogue = 5,
    Other = 6,
}

const NUM_CATS: usize = 7;

fn categorize(label: &str) -> Cat {
    match label {
        "hdr_scrub" => Cat::HdrScrub,
        "indirect_clamp" => Cat::IndirectClamp,
        "list_epilogue" => Cat::Epilogue,
        s if s.starts_with("[compute") => Cat::Compute,
        s if s.starts_with("[mesh") => Cat::Mesh,
        s if s.starts_with("[vertex") => Cat::Vertex,
        _ => Cat::Other,
    }
}

#[inline]
fn ticks_to_ns(ticks: u64, freq: u64) -> u64 {
    if ticks == 0 || freq == 0 {
        return 0;
    }
    ((u128::from(ticks) * 1_000_000_000u128) / u128::from(freq)) as u64
}

struct SpanState {
    labels: Vec<String>,
    resolved_queries: u32,
    submitted: bool,
}

/// Per-`HostList` GPU timestamp heap + persistently mapped readback buffer.
pub(crate) struct ListTimer {
    heap: ID3D12QueryHeap,
    readback: ID3D12Resource,
    mapped: usize,
    state: Mutex<SpanState>,
}

// SAFETY: `ID3D12QueryHeap` and `ID3D12Resource` are free-threaded D3D12 COM
// objects; `mapped` points to the persistently mapped `readback` buffer alive
// until `Drop` unmaps it, and `state` is guarded by a `Mutex`.
unsafe impl Send for ListTimer {}
unsafe impl Sync for ListTimer {}

impl Drop for ListTimer {
    fn drop(&mut self) {
        if self.mapped != 0 {
            // SAFETY: `readback` was mapped once in `ListTimer::new`.
            unsafe { self.readback.Unmap(0, None) };
            self.mapped = 0;
        }
    }
}

impl ListTimer {
    pub(crate) fn new(device: &ID3D12Device) -> Option<Self> {
        let mut heap: Option<ID3D12QueryHeap> = None;
        let mut readback: Option<ID3D12Resource> = None;
        let props = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: u64::from(MAX_QUERIES) * 8,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        // SAFETY: plain D3D12 query heap and readback buffer creation + persistent map.
        unsafe {
            device
                .CreateQueryHeap(
                    &D3D12_QUERY_HEAP_DESC {
                        Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                        Count: MAX_QUERIES,
                        NodeMask: 0,
                    },
                    &mut heap,
                )
                .ok()?;
            device
                .CreateCommittedResource(
                    &props,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .ok()?;
            let heap = heap?;
            let readback = readback?;
            let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
            let empty = D3D12_RANGE { Begin: 0, End: 0 };
            readback.Map(0, Some(&empty), Some(&mut ptr)).ok()?;
            Some(Self {
                heap,
                readback,
                mapped: ptr as usize,
                state: Mutex::new(SpanState {
                    labels: Vec::with_capacity(32),
                    resolved_queries: 0,
                    submitted: false,
                }),
            })
        }
    }

    /// Starts a new coalesced GPU timestamp span if `label` differs from the
    /// active span on this command list.
    pub(crate) fn mark(&self, list: &ID3D12GraphicsCommandList, label: &str) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.labels.last().is_some_and(|last| last == label) {
            return;
        }
        let idx = state.labels.len() as u32;
        if idx + 1 >= MAX_QUERIES {
            return;
        }
        // SAFETY: open command list and live timestamp query heap within bounds.
        unsafe { list.EndQuery(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, idx) };
        state.labels.push(label.to_owned());
    }

    /// Emits the closing timestamp and resolves all recorded queries into the
    /// persistently mapped readback buffer before `ID3D12GraphicsCommandList::Close`.
    pub(crate) fn finish(&self, list: &ID3D12GraphicsCommandList) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let n = state.labels.len() as u32;
        if n == 0 {
            state.resolved_queries = 0;
            return;
        }
        let total = n + 1;
        // SAFETY: open command list; `total <= MAX_QUERIES` and `readback` holds `MAX_QUERIES * 8` bytes.
        unsafe {
            list.EndQuery(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, n);
            list.ResolveQueryData(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, total, &self.readback, 0);
        }
        state.resolved_queries = total;
    }

    /// Notes that the owning `HostList` was submitted to the host Direct queue.
    pub(crate) fn mark_submitted(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.submitted = true;
    }

    /// Harvests completed GPU timestamps after the list has finished executing
    /// on the GPU (called from `HostList::reset` or `Drop`) and resets span state.
    pub(crate) fn harvest(&self, freq: u64, title_kind: u8) {
        let (labels, resolved, submitted) = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let labels = std::mem::take(&mut state.labels);
            let resolved = std::mem::replace(&mut state.resolved_queries, 0);
            let submitted = std::mem::replace(&mut state.submitted, false);
            (labels, resolved, submitted)
        };
        if !submitted || resolved < 2 || freq == 0 || self.mapped == 0 {
            return;
        }
        let count = (resolved as usize).min(MAX_QUERIES as usize);
        // SAFETY: GPU execution for this list has completed before `reset`/`Drop`,
        // and `mapped` is persistently mapped for `MAX_QUERIES` `u64` entries.
        let stamps = unsafe { std::slice::from_raw_parts(self.mapped as *const u64, count) };
        let mut agg = AGG.lock().unwrap_or_else(|e| e.into_inner());
        let agg = agg.get_or_insert_with(Aggregator::new);
        let spans = labels.len().min(count.saturating_sub(1));
        let mut list_ns = 0u64;
        for i in 0..spans {
            let ticks = stamps[i + 1].saturating_sub(stamps[i]);
            let ns = ticks_to_ns(ticks, freq);
            if ns == 0 || ns > MAX_SPAN_NS {
                continue;
            }
            let label = &labels[i];
            let cat = categorize(label);
            agg.cat_ns[cat as usize] += ns;
            agg.total_ns += ns;
            list_ns += ns;
            let entry = agg.by_pso.entry(label.clone()).or_insert((0, 0));
            entry.0 += ns;
            entry.1 += 1;
        }
        let k = (title_kind as usize).min(3);
        agg.kind_ns[k] += list_ns;
        agg.kind_lists[k] += 1;
        agg.lists_harvested += 1;
    }
}

struct Aggregator {
    cat_ns: [u64; NUM_CATS],
    kind_ns: [u64; 4],
    kind_lists: [u64; 4],
    total_ns: u64,
    lists_harvested: u64,
    frames_acc: f64,
    by_pso: HashMap<String, (u64, u64)>,
    last_report: Instant,
}

impl Aggregator {
    fn new() -> Self {
        Self {
            cat_ns: [0; NUM_CATS],
            kind_ns: [0; 4],
            kind_lists: [0; 4],
            total_ns: 0,
            lists_harvested: 0,
            frames_acc: 0.0,
            by_pso: HashMap::new(),
            last_report: Instant::now(),
        }
    }
}

static AGG: Mutex<Option<Aggregator>> = Mutex::new(None);

/// Periodically logs aggregated per-frame GPU pass times and the Top-25 slowest PSOs.
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let snapshot = {
        let mut guard = AGG.lock().unwrap_or_else(|e| e.into_inner());
        let agg = guard.get_or_insert_with(Aggregator::new);
        agg.frames_acc += frames;
        let elapsed = agg.last_report.elapsed().as_secs_f64();
        if elapsed < 5.0 && !(elapsed >= 3.0 && agg.frames_acc >= 60.0) {
            return;
        }
        if agg.lists_harvested == 0 || agg.frames_acc <= 0.0 {
            agg.last_report = Instant::now();
            return;
        }
        let snap = (
            agg.frames_acc,
            agg.lists_harvested,
            agg.total_ns,
            agg.cat_ns,
            agg.kind_ns,
            agg.kind_lists,
            std::mem::take(&mut agg.by_pso),
        );
        agg.cat_ns = [0; NUM_CATS];
        agg.kind_ns = [0; 4];
        agg.kind_lists = [0; 4];
        agg.total_ns = 0;
        agg.lists_harvested = 0;
        agg.frames_acc = 0.0;
        agg.last_report = Instant::now();
        snap
    };
    let (frames_acc, lists, total_ns, cats, kind_ns, kind_lists, by_pso) = snapshot;
    let to_ms = |ns: u64| (ns as f64) / (frames_acc * 1_000_000.0);
    tracing::info!(
        "gpu timings per frame (VESPER_GPU_TIMINGS=1, {:.1} lists/f): total {:.2} ms | compute {:.2}, mesh {:.2}, vertex {:.2}, hdr_scrub {:.2}, clamp {:.2}, epilogue {:.2}, other {:.2} ms",
        lists as f64 / frames_acc,
        to_ms(total_ns),
        to_ms(cats[Cat::Compute as usize]),
        to_ms(cats[Cat::Mesh as usize]),
        to_ms(cats[Cat::Vertex as usize]),
        to_ms(cats[Cat::HdrScrub as usize]),
        to_ms(cats[Cat::IndirectClamp as usize]),
        to_ms(cats[Cat::Epilogue as usize]),
        to_ms(cats[Cat::Other as usize]),
    );
    tracing::info!(
        "gpu timings by title queue kind (D/B/C/Cp): ms {:.2}/{:.2}/{:.2}/{:.2} | lists/f {:.1}/{:.1}/{:.1}/{:.1}",
        to_ms(kind_ns[0]),
        to_ms(kind_ns[1]),
        to_ms(kind_ns[2]),
        to_ms(kind_ns[3]),
        kind_lists[0] as f64 / frames_acc,
        kind_lists[1] as f64 / frames_acc,
        kind_lists[2] as f64 / frames_acc,
        kind_lists[3] as f64 / frames_acc,
    );
    let mut ranked: Vec<(String, u64, u64)> = by_pso.into_iter().map(|(k, (ns, c))| (k, ns, c)).collect();
    ranked.sort_unstable_by(|a, b| b.1.cmp(&a.1));
    let mut top = String::new();
    for (idx, (name, ns, calls)) in ranked.into_iter().take(25).enumerate() {
        if idx > 0 {
            top.push_str(" | ");
        }
        use std::fmt::Write;
        let _ = write!(top, "{}. {} {:.2}ms ({:.1}x)", idx + 1, name, to_ms(ns), calls as f64 / frames_acc);
    }
    tracing::info!("gpu timings top 25 PSOs (ms/frame): {top}");
}

#[cfg(test)]
mod tests {
    use super::{Cat, categorize, ticks_to_ns};

    #[test]
    fn categorize_and_convert_ticks_accurately() {
        assert_eq!(categorize("[compute abcdef]"), Cat::Compute);
        assert_eq!(categorize("[mesh 1234, pixel 5678]"), Cat::Mesh);
        assert_eq!(categorize("[vertex 1234, pixel 5678]"), Cat::Vertex);
        assert_eq!(categorize("hdr_scrub"), Cat::HdrScrub);
        assert_eq!(categorize("indirect_clamp"), Cat::IndirectClamp);
        assert_eq!(categorize("list_epilogue"), Cat::Epilogue);
        assert_eq!(categorize("misc"), Cat::Other);

        // 100 MHz clock: 100,000 ticks = 1 ms = 1,000,000 ns
        assert_eq!(ticks_to_ns(100_000, 100_000_000), 1_000_000);
        // 1 GHz clock with large 64-bit tick count (must not overflow u64 intermediate)
        assert_eq!(ticks_to_ns(25_000_000_000, 1_000_000_000), 25_000_000_000);
        assert_eq!(ticks_to_ns(0, 100_000_000), 0);
        assert_eq!(ticks_to_ns(100, 0), 0);
    }
}
