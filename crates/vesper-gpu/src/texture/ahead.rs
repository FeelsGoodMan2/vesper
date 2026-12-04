//! First uploads of textures picked by index on a copy queue of their own
//! (`VESPER_UPLOAD_AHEAD`): read, detiled and copied by threads of ours as
//! soon as the texture pass has made them, and the slots that wait for them
//! shown when the copy has run. Recorded into the pass's list, as every other
//! upload is, the copy ran with the frame that needs it, so a slot that shows
//! its texture only after its upload ([`crate::descriptor::host::show_after`])
//! was black or grey in that frame, and in the next.
//!
//! Only a texture that no list has used is taken: made in the last second,
//! in the common state, and never asked for an upload before
//! ([`crate::resource::HostTexture::ahead`]). It stays in the common state
//! (a copy queue's copies leave it there), from which the card's shaders read
//! it as any texture.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use super::Staging;
use crate::object::This;
use crate::resource::HostTexture;

/// [`HostTexture::ahead`]: no upload was asked for yet; one is on its way
/// here; it has run; one was recorded into a list.
pub(crate) const NONE: u8 = 0;
const PENDING: u8 = 1;
const DONE: u8 = 2;
pub(crate) const LISTED: u8 = 3;

/// Bytes of title memory on their way at most: past it uploads go into the
/// lists, as before.
const MOST: u64 = 96 << 20;
/// Bytes and textures of one submission at most.
const BATCH: (u64, usize) = (16 << 20, 64);

/// Whether it is on (`VESPER_UPLOAD_AHEAD`; off).
pub(crate) fn on() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VESPER_UPLOAD_AHEAD") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VESPER_UPLOAD_AHEAD").is_some_and(|v| v != "0"))
}

enum Outcome {
    Pending {
        then: Vec<Box<dyn FnOnce() + Send>>,
        on_empty: Vec<Box<dyn FnOnce() + Send>>,
    },
    Done,
    Aborted,
}

/// An upload on its way.
pub(crate) struct Job {
    staging: Arc<Staging>,
    copy: Arc<HostTexture>,
    asked: std::time::Instant,
    /// Completion state and callbacks (`Pending`, `Done`, or `Aborted`).
    outcome: Mutex<Outcome>,
}

impl Job {
    /// The host texture this upload fills.
    pub(crate) fn texture(&self) -> &ID3D12Resource {
        &self.copy.texture
    }

    /// Exact fingerprint of the detiled title slice (`0`: none) and whether
    /// that slice was all zeros.
    pub(crate) fn detiled_fingerprint(&self) -> (u64, bool) {
        self.staging.detiled_fingerprint()
    }

    /// Calls `f` when the copy has run and passed its fence: immediately if it
    /// already has, never if the job aborted.
    pub(crate) fn then(&self, f: impl FnOnce() + Send + 'static) {
        let mut outcome = self.outcome.lock().unwrap_or_else(|e| e.into_inner());
        match &mut *outcome {
            Outcome::Pending { then, .. } => then.push(Box::new(f)),
            Outcome::Done => {
                drop(outcome);
                f();
            }
            Outcome::Aborted => {}
        }
    }

    /// Calls `f` if the upload is aborted (unpopulated or failed copy):
    /// immediately if it already aborted, never if it succeeded.
    pub(crate) fn on_empty(&self, f: impl FnOnce() + Send + 'static) {
        let mut outcome = self.outcome.lock().unwrap_or_else(|e| e.into_inner());
        match &mut *outcome {
            Outcome::Pending { on_empty, .. } => on_empty.push(Box::new(f)),
            Outcome::Aborted => {
                drop(outcome);
                f();
            }
            Outcome::Done => {}
        }
    }
}

/// Verifies that a copy-queue fence reached `expected` and did not observe
/// device removal (`u64::MAX`).
pub(crate) fn verify_copy_fence(expected: u64, completed: u64) -> Result<(), &'static str> {
    if completed == u64::MAX {
        return Err("device removed while waiting for async texture copy fence");
    }
    if completed < expected {
        return Err("async texture copy fence did not reach target value");
    }
    Ok(())
}

/// What a texture asked for here gets.
pub(crate) enum Taken {
    /// A job of its own, to be [`send`] once what follows it is added.
    New(Arc<Job>),
    /// One already on its way, or that has run.
    Known(Arc<Job>),
}

static QUEUE: (Mutex<VecDeque<Arc<Job>>>, Condvar) = (Mutex::new(VecDeque::new()), Condvar::new());
/// Those on their way, by host copy ([`HostTexture::serial`]).
static ON_THEIR_WAY: Mutex<Vec<(u64, Arc<Job>)>> = Mutex::new(Vec::new());
static LANDED: Condvar = Condvar::new();
static BYTES: AtomicU64 = AtomicU64::new(0);
/// Since the start: uploads, bytes, microseconds from the asking until the
/// copy had run, the longest; askings turned down; waits of lists.
static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Takes the first upload of `resource`'s levels from `first` on, `there` of
/// whose bytes are mapped (`u64::MAX`: not known). `None`: the list's.
pub(crate) fn take(resource: This, first: u32, there: u64) -> Option<Taken> {
    if on() { claim(resource, first, there) } else { None }
}

/// Allows recycled (rested & GPU-fence-retired) `NON_RT_DS_TEXTURES` pool pieces
/// on the async upload-ahead path by default (`VESPER_AHEAD_REUSED=0` restricts
/// upload-ahead to virgin-only pieces).
fn allow_reused_ahead() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VESPER_AHEAD_REUSED").is_none_or(|v| v != "0"))
}

fn claim(resource: This, first: u32, there: u64) -> Option<Taken> {
    workers()?;
    let turned_down = || {
        STATS[4].fetch_add(1, Relaxed);
        None
    };
    let copy = crate::resource::host_copy(resource)?;
    if copy.ahead.load(Relaxed) == PENDING {
        let way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
        return way.iter().find(|(serial, _)| *serial == copy.serial).map(|(_, job)| Taken::Known(job.clone()));
    }
    // (`VESPER_RESIDENCY=1`: bounded on 32 GiB hosts, none while commit is short.)
    let most = if crate::residency::limited_host_ram() { 96 << 20 } else { MOST };
    if !crate::residency::allow_staging_growth(false)
        || BYTES.load(Relaxed) >= most
        || copy.flags() & 0x7 != 0
        || copy.state.load(Relaxed) != 0
        || copy.grown.load(Relaxed)
        || copy.tiled.is_some()
        || copy.holds.lock().unwrap_or_else(|e| e.into_inner()).is_some()
        // Only virgin (never-before-used) pooled pieces may upload on the async
        // COPY queue by default; `VESPER_AHEAD_REUSED=1` permits recycled pieces
        // that have already completed their safety rest and GPU submission fence.
        || !(if allow_reused_ahead() {
            crate::pool::fresh(&copy.texture)
        } else {
            crate::pool::fresh_unreused(&copy.texture)
        })
        || super::host_wrote(resource as usize)
        || crate::resource::alias_of(resource).is_some()
    {
        return turned_down();
    }
    if copy.ahead.compare_exchange(NONE, PENDING, Relaxed, Relaxed).is_err() {
        return turned_down();
    }
    super::PICKING.set(Some(there));
    let staging = super::staging(resource, &copy, first);
    super::PICKING.set(None);
    let Some(staging) = staging.filter(|s| {
        !s.on_demand && s.first == s.level0 && !s.uploaded.load(Relaxed) && s.once.load(Relaxed)
    }) else {
        copy.ahead.store(LISTED, Relaxed);
        // (A list that found it on its way here waits in `listed`.)
        let _way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
        LANDED.notify_all();
        return turned_down();
    };
    if super::no_wait() && super::fill_unlocked() {
        staging.expected.store(if there == u64::MAX { super::mapped_bytes(staging.memory, staging.read) } else { there }, Relaxed);
    }
    let job = Arc::new(Job {
        staging,
        copy,
        asked: std::time::Instant::now(),
        outcome: Mutex::new(Outcome::Pending { then: Vec::new(), on_empty: Vec::new() }),
    });
    BYTES.fetch_add(job.staging.read as u64, Relaxed);
    ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner()).push((job.copy.serial, job.clone()));
    Some(Taken::New(job))
}

/// Sends a job of [`take`] on its way.
pub(crate) fn send(job: &Arc<Job>) {
    QUEUE.0.lock().unwrap_or_else(|e| e.into_inner()).push_back(job.clone());
    QUEUE.1.notify_one();
}

/// A list is about to record an upload into `copy`: one on its way here runs
/// first, and no other is taken after it.
///
/// The wait is for the state, not for the job: [`claim`] marks the texture
/// on its way before its job exists (the staging buffer is made in between,
/// under the staging table's lock), and a list that looked for the job then
/// went on at once and recorded the same upload on the drawing queue while
/// the copy queue wrote the texture too (and the worker refreshed the
/// staging buffer the list's copy read). Up to 1 s used to be waited: past
/// it the same happened; now 10 s, said in the log.
pub(crate) fn listed(copy: &HostTexture) {
    if copy.ahead.compare_exchange(NONE, LISTED, Relaxed, Relaxed) != Err(PENDING) {
        return;
    }
    STATS[5].fetch_add(1, Relaxed);
    let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
    let started = std::time::Instant::now();
    while copy.ahead.load(Relaxed) == PENDING {
        if started.elapsed().as_secs() >= 10 {
            tracing::warn!("an upload ahead of the lists did not run in 10 s: the list's own goes beside it");
            return;
        }
        way = LANDED.wait_timeout(way, std::time::Duration::from_millis(50)).unwrap_or_else(|e| e.into_inner()).0;
    }
}

/// Waits until all queued/in-flight `VESPER_UPLOAD_AHEAD` texture copies have
/// finished on the copy queue and flipped their host descriptor slots.
/// Called before decoration bakes (`PS_BakeDecorations`) so a bake never
/// samples a texture whose async upload is still in flight.
pub(crate) fn wait_all() {
    if !on() {
        return;
    }
    let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
    if way.is_empty() {
        return;
    }
    let started = std::time::Instant::now();
    while !way.is_empty() {
        if started.elapsed().as_secs() >= 2 {
            tracing::warn!(
                remaining = way.len(),
                "bake waited 2 s for ahead texture uploads; continuing"
            );
            return;
        }
        way = LANDED
            .wait_timeout(way, std::time::Duration::from_millis(20))
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
}

/// The copy queue and its threads, made on first use.
fn workers() -> Option<&'static ID3D12CommandQueue> {
    /// Free-threaded.
    struct Queue(ID3D12CommandQueue);
    // SAFETY: a command queue is free-threaded.
    unsafe impl Send for Queue {}
    // SAFETY: as above.
    unsafe impl Sync for Queue {}
    static WORKERS: OnceLock<Option<Queue>> = OnceLock::new();
    WORKERS
        .get_or_init(|| {
            let host = crate::host::host()?;
            // SAFETY: plain object creation.
            let queue: ID3D12CommandQueue = unsafe {
                host.device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_COPY,
                        ..Default::default()
                    })
                    .ok()?
            };
            for n in 0..2 {
                let worker = Worker::new(&host.device, queue.clone()).ok()?;
                std::thread::Builder::new().name(format!("uploads ahead {n}")).spawn(move || worker.work()).ok()?;
            }
            Some(Queue(queue))
        })
        .as_ref()
        .map(|q| &q.0)
}

struct Worker {
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
}

// SAFETY: a worker's objects are its thread's own; the queue is free-threaded.
unsafe impl Send for Worker {}

impl Worker {
    fn new(device: &ID3D12Device, queue: ID3D12CommandQueue) -> windows::core::Result<Worker> {
        // SAFETY: plain object creation.
        unsafe {
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
            list.Close()?;
            Ok(Worker { queue, allocator, list, fence: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? })
        }
    }

    fn work(mut self) {
        let mut value = 0;
        loop {
            let mut jobs = Vec::new();
            {
                let mut queue = QUEUE.0.lock().unwrap_or_else(|e| e.into_inner());
                while queue.is_empty() {
                    queue = QUEUE.1.wait(queue).unwrap_or_else(|e| e.into_inner());
                }
                let mut bytes = 0;
                while bytes < BATCH.0 && jobs.len() < BATCH.1
                    && let Some(job) = queue.pop_front()
                {
                    bytes += job.staging.read as u64;
                    jobs.push(job);
                }
            }
            for job in &jobs {
                job.staging.refresh();
            }
            let guard_zero = crate::texture::guard_zero_flips();
            let (ready, empty): (Vec<Arc<Job>>, Vec<Arc<Job>>) = jobs
                .into_iter()
                .partition(|job| !should_abort_unpopulated(job.staging.is_populated(), guard_zero));
            if !empty.is_empty() {
                abort_batch(empty);
            }
            if ready.is_empty() {
                continue;
            }
            value += 1;
            match self.copy(&ready, value) {
                Ok(()) => finish(ready),
                Err(e) => {
                    tracing::warn!(error = %e, count = ready.len(), "uploads ahead did not run; aborting batch without flipping");
                    abort_batch(ready);
                }
            }
        }
    }

    fn record_batch(&self, jobs: &[Arc<Job>]) -> windows::core::Result<()> {
        // SAFETY: this worker's allocator and list, whose last submission has
        // run; the jobs hold what the list names until after the wait.
        unsafe {
            self.allocator.Reset()?;
            self.list.Reset(&self.allocator, None)?;
            for job in jobs {
                job.record(&self.list);
            }
            self.list.Close()?;
        }
        Ok(())
    }

    fn copy(&mut self, jobs: &[Arc<Job>], value: u64) -> windows::core::Result<()> {
        if let Err(first_err) = self.record_batch(jobs) {
            let device_ok = crate::host::host()
                .is_some_and(|h| unsafe { h.device.GetDeviceRemovedReason() }.is_ok());
            if !device_ok {
                crate::host::log_removal_context();
                return Err(first_err);
            }
            let Some(host) = crate::host::host() else {
                return Err(first_err);
            };
            tracing::warn!(error = %first_err, "uploads ahead command list reset failed; recreating worker and retrying once");
            *self = Worker::new(&host.device, self.queue.clone())?;
            self.record_batch(jobs)?;
        }
        // SAFETY: `self.list` was just closed after recording `jobs`, which
        // remain alive until after `SetEventOnCompletion` returns.
        unsafe {
            self.queue.ExecuteCommandLists(&[Some(self.list.cast()?)]);
            self.queue.Signal(&self.fence, value)?;
            // (Without an event: this waits.)
            self.fence.SetEventOnCompletion(value, windows::Win32::Foundation::HANDLE::default())?;
            let completed = self.fence.GetCompletedValue();
            if let Err(reason) = verify_copy_fence(value, completed) {
                tracing::error!(expected = value, completed, reason, "async texture copy fence check failed");
                if completed == u64::MAX {
                    crate::host::log_removal_context();
                }
                return Err(windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL));
            }
        }
        Ok(())
    }
}

impl Job {
    /// # Safety
    /// `list` is an open copy list, and the job lives until it has run.
    unsafe fn record(&self, list: &ID3D12GraphicsCommandList) {
        let (s, texture) = (&self.staging, &self.copy.texture);
        for (i, footprint) in s.footprints.iter().enumerate() {
            let to = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: a borrowed pointer the location never releases.
                pResource: unsafe { std::mem::transmute_copy(texture) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: s.subresource_index(i) },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(&s.buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: s.base + footprint.Offset, ..*footprint },
                },
            };
            // SAFETY: the caller's.
            unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        }
    }
}

/// Whether an unpopulated ahead upload job should be aborted without flipping.
/// Gated behind `VESPER_GUARD_ZERO_FLIPS` (`guard_zero`) so default runs never
/// loop neutral-placeholder requeues on partly-mapped zero-first-page textures.
#[inline]
fn should_abort_unpopulated(populated: bool, guard_zero: bool) -> bool {
    guard_zero && !populated
}

/// Aborts jobs whose refresh produced no real texels or whose copy failed:
/// never marks the texture uploaded or flips its descriptor slots, releases
/// `PENDING` back to `NONE`, and re-queues waiting slots to retry.
fn abort_batch(jobs: Vec<Arc<Job>>) {
    for job in &jobs {
        job.copy.ahead.store(NONE, Relaxed);
        BYTES.fetch_sub(job.staging.read as u64, Relaxed);
        crate::descriptor::host::read_short(job.staging.memory as u64);
    }
    for job in &jobs {
        let empty = {
            let mut outcome = job.outcome.lock().unwrap_or_else(|e| e.into_inner());
            match std::mem::replace(&mut *outcome, Outcome::Aborted) {
                Outcome::Pending { on_empty, .. } => on_empty,
                _ => Vec::new(),
            }
        };
        for f in empty {
            f();
        }
    }
    {
        let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
        way.retain(|(serial, _)| !jobs.iter().any(|job| job.copy.serial == *serial));
        LANDED.notify_all();
    }
}

/// The jobs' copies have run.
fn finish(jobs: Vec<Arc<Job>>) {
    for job in &jobs {
        job.staging.uploaded.store(true, Relaxed);
        job.staging.dirty.store(false, Relaxed);
        job.staging.note_held(&job.copy);
        job.copy.ahead.store(DONE, Relaxed);
        BYTES.fetch_sub(job.staging.read as u64, Relaxed);
    }
    for job in &jobs {
        let us = job.asked.elapsed().as_micros() as u64;
        let n = STATS[0].fetch_add(1, Relaxed) + 1;
        let bytes = STATS[1].fetch_add(job.staging.read as u64, Relaxed) + job.staging.read as u64;
        let all = STATS[2].fetch_add(us, Relaxed) + us;
        let most = STATS[3].fetch_max(us, Relaxed).max(us);
        if n == 1 || n.is_multiple_of(5000) {
            tracing::info!(
                "textures uploaded ahead of the lists (VESPER_UPLOAD_AHEAD=1), since the start: {n}, {} MB, {:.1} ms from the asking until they were there, the longest {:.0}; {} turned down, {} waited for by lists",
                bytes >> 20,
                all as f64 / n as f64 / 1e3,
                most as f64 / 1e3,
                STATS[4].load(Relaxed),
                STATS[5].load(Relaxed)
            );
        }
        let then = {
            let mut outcome = job.outcome.lock().unwrap_or_else(|e| e.into_inner());
            match std::mem::replace(&mut *outcome, Outcome::Done) {
                Outcome::Pending { then, .. } => then,
                _ => Vec::new(),
            }
        };
        for f in then {
            f();
        }
    }
    crate::descriptor::host::flip_now();
    {
        let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
        way.retain(|(serial, _)| !jobs.iter().any(|job| job.copy.serial == *serial));
        LANDED.notify_all();
    }
}

/// Whether `resource`'s host copy was filled here: no list still brings what
/// it shows.
pub(crate) fn there(resource: This) -> bool {
    crate::resource::made_copy(resource).is_some_and(|copy| copy.ahead.load(Relaxed) == DONE)
}

/// The state of [`HostTexture::ahead`] of a new host copy.
pub(crate) fn fresh() -> AtomicU8 {
    AtomicU8::new(NONE)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A list that records an upload of a texture while [`claim`] is still
    /// making its job (here: held at the staging table's lock, where it makes
    /// the staging buffer) waits until the copy queue has run it. Before, it
    /// found no job on its way, went on at once and recorded the same upload
    /// into its own list: the drawing queue and the copy queue then wrote the
    /// texture at the same time.
    #[test]
    fn a_list_waits_for_an_upload_still_being_taken() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        if crate::host::host().is_none() {
            return;
        }
        // 256x256 BC7, nine levels (as below).
        let desc = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = crate::resource::placed_bytes(&desc).unwrap() as usize;
        // SAFETY: memory of our own that stays.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        // SAFETY: as above.
        unsafe { (0..whole).for_each(|i| at.add(i).write((i * 7 + i / 311) as u8)) };
        let texture = crate::resource::texture_at(at as u64, &desc).unwrap();
        crate::resource::want_level(texture, 0);
        let copy = crate::resource::host_copy(texture).unwrap();
        if !crate::pool::fresh(&copy.texture) {
            return;
        }
        let held = super::super::STAGING.lock().unwrap_or_else(|e| e.into_inner());
        let raw = texture as usize;
        let taker = std::thread::spawn(move || match claim(raw as This, 0, u64::MAX) {
            Some(Taken::New(job)) => {
                send(&job);
                true
            }
            _ => false,
        });
        let started = std::time::Instant::now();
        while copy.ahead.load(Relaxed) != PENDING {
            assert!(started.elapsed().as_secs() < 10, "the claim never began");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        // A draw's list records an upload of it now, on another thread.
        let (told, heard) = std::sync::mpsc::channel();
        let lister = copy.clone();
        let list = std::thread::spawn(move || {
            listed(&lister);
            told.send(lister.ahead.load(Relaxed)).unwrap();
        });
        let early = heard.recv_timeout(std::time::Duration::from_millis(300));
        drop(held);
        assert!(taker.join().unwrap(), "taken ahead");
        let seen = early.or_else(|_| heard.recv_timeout(std::time::Duration::from_secs(20)));
        list.join().unwrap();
        assert_eq!(
            seen,
            Ok(DONE),
            "the list went on while the upload ahead was still on its way (state {seen:?}; 1: on its way, 2: run)"
        );
        assert!(there(texture));
    }

    /// The texels of a placed texture arrive by the copy queue, all levels of
    /// them, and what waits for them is called then; a second asking finds the
    /// first on its way, and a later one is the list's.
    #[test]
    fn a_placed_texture_is_filled_ahead_of_the_lists() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        let Some(host) = crate::host::host() else { return };
        // 256x256 BC7, nine levels.
        let desc = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = crate::resource::placed_bytes(&desc).unwrap() as usize;
        // SAFETY: memory of our own that stays.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        // SAFETY: as above.
        unsafe { (0..whole).for_each(|i| at.add(i).write((i * 13 + i / 509) as u8)) };
        let texture = crate::resource::texture_at(at as u64, &desc).unwrap();
        crate::resource::want_level(texture, 0);
        let copy = crate::resource::host_copy(texture).unwrap();
        if !crate::pool::fresh(&copy.texture) {
            return;
        }
        assert!(!there(texture));
        let Some(Taken::New(job)) = claim(texture, 0, u64::MAX) else { panic!("not taken") };
        let (told, heard) = std::sync::mpsc::channel();
        let also = told.clone();
        let Some(Taken::Known(same)) = claim(texture, 0, u64::MAX) else { panic!("not known") };
        assert!(Arc::ptr_eq(&job, &same));
        job.then(move || told.send(1).unwrap());
        same.then(move || also.send(2).unwrap());
        send(&job);
        let wait = std::time::Duration::from_secs(20);
        assert_eq!((heard.recv_timeout(wait), heard.recv_timeout(wait)), (Ok(1), Ok(2)));
        assert!(there(texture) && claim(texture, 0, u64::MAX).is_none());
        // Level 0 as the card has it, and as the layout says.
        let layout = crate::resource::texture_memory(texture)
            .and_then(|(_, d)| crate::resource::texture_layout(&d).map(|t| t.planes[0].layout.clone()))
            .unwrap();
        let (pitch, rows) = (1024usize, 64usize);
        let mut expected = vec![0u8; pitch * rows];
        // SAFETY: the memory above.
        let tiled = unsafe { std::slice::from_raw_parts(at, whole) };
        layout.detile(tiled, 0, 0, &mut expected, pitch, pitch * rows).unwrap();
        let back = host.read_back_buffer((pitch * rows) as u64).unwrap();
        let list = host.new_list().unwrap();
        list.close();
        list.reset();
        let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(98),
                Width: 256,
                Height: 256,
                Depth: 1,
                RowPitch: pitch as u32,
            },
        };
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(&back) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(&copy.texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        // SAFETY: an open list, live resources; the mapping spans the buffer.
        unsafe {
            list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            list.close();
            host.execute(&[&list]);
            let mut data = std::ptr::null_mut();
            back.Map(0, None, Some(&mut data)).unwrap();
            let seen = std::slice::from_raw_parts(data.cast::<u8>(), pitch * rows);
            assert!(seen == expected.as_slice(), "level 0's blocks");
            back.Unmap(0, None);
        }
    }

    #[test]
    fn verify_copy_fence_checks_target_and_device_removal() {
        assert!(verify_copy_fence(1, 0).is_err());
        assert!(verify_copy_fence(5, 4).is_err());
        assert!(verify_copy_fence(5, 5).is_ok());
        assert!(verify_copy_fence(5, 9).is_ok());
        assert!(verify_copy_fence(1, u64::MAX).is_err());
        assert!(verify_copy_fence(u64::MAX, u64::MAX).is_err());
    }

    #[test]
    fn unmapped_zero_ahead_job_aborts_without_flipping() {
        assert!(should_abort_unpopulated(false, true));
        assert!(!should_abort_unpopulated(true, true));
        assert!(!should_abort_unpopulated(false, false));
        assert!(!should_abort_unpopulated(true, false));
        use windows_sys::Win32::System::Memory::{MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree, MEM_RELEASE};
        if crate::host::host().is_none() {
            return;
        }
        // 256x256 BC7, nine levels: reserved (uncommitted) memory reads all zeros.
        let desc = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = crate::resource::placed_bytes(&desc).unwrap() as usize;
        // SAFETY: reserved-only address range of our own.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole, MEM_RESERVE, PAGE_NOACCESS) }.cast::<u8>();
        assert!(!at.is_null());
        let texture = crate::resource::texture_at(at as u64, &desc).unwrap();
        crate::resource::want_level(texture, 0);
        let copy = crate::resource::host_copy(texture).unwrap();
        if !crate::pool::fresh_unreused(&copy.texture) {
            unsafe { VirtualFree(at.cast(), 0, MEM_RELEASE) };
            return;
        }
        let Some(Taken::New(job)) = claim(texture, 0, 0) else {
            unsafe { VirtualFree(at.cast(), 0, MEM_RELEASE) };
            panic!("not taken");
        };
        let (tx, rx) = std::sync::mpsc::channel();
        let tx_done = tx.clone();
        job.then(move || {
            let _ = tx_done.send("then");
        });
        job.on_empty(move || {
            let _ = tx.send("empty");
        });
        // Directly verify `abort_batch` semantics regardless of `VESPER_GUARD_ZERO_FLIPS` env default.
        abort_batch(vec![job.clone()]);
        let got = rx.recv_timeout(std::time::Duration::from_secs(10));
        assert_eq!(got, Ok("empty"), "aborted ahead job must notify on_empty without flipping");
        assert!(!there(texture), "aborted texture must not report DONE");
        assert_eq!(copy.ahead.load(Relaxed), NONE, "aborted texture must reset to NONE");
        // Late `then` callback after abort must not run.
        let late_fired = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = late_fired.clone();
        job.then(move || flag.store(true, Relaxed));
        assert!(!late_fired.load(Relaxed), "late then after abort must be ignored");
        unsafe { VirtualFree(at.cast(), 0, MEM_RELEASE) };
    }
}
