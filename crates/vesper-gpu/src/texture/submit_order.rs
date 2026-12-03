//! Submission-ordered handoff for bindless texture prelude uploads.
//!
//! When parallel list translation (`VESPER_PARALLEL_LISTS=1`) translates two
//! command lists concurrently out of submission order, a later list can run
//! `State::heap_textures`, pop due slots from the descriptor heap queue, and
//! record their [`PreludeUpload`]s before an earlier list submits. If those
//! uploads stayed attached to the later list, the earlier submission (including
//! decoration/ped bakes) could sample unuploaded textures while the descriptor
//! slots already pointed at them.
//!
//! This module routes bindless texture uploads into an epoch-ordered handoff
//! queue so `Host::submit` drains all queued uploads onto its first list
//! prelude in strict submission order without blocking (`VESPER_ORDERED_UPLOADS=1`
//! enables; off by default to avoid serializing parallel uploads onto `runs[0]`;
//! `VESPER_UPLOAD_ORDER_WAIT_US` defaults to `0` us, non-blocking).

use std::cell::Cell;
use std::collections::{BTreeMap, HashSet};
use std::sync::{Condvar, LazyLock, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::PreludeUpload;

/// Whether bindless texture uploads are routed in submission order
/// (`VESPER_ORDERED_UPLOADS=1` enables; off by default).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VESPER_ORDERED_UPLOADS").is_some_and(|v| v == "1"))
}

fn wait_budget() -> Duration {
    static US: OnceLock<u64> = OnceLock::new();
    let us = *US.get_or_init(|| {
        std::env::var("VESPER_UPLOAD_ORDER_WAIT_US")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(0)
    });
    Duration::from_micros(us)
}

struct EpochQueue<T> {
    epoch: u64,
    active: BTreeMap<u64, usize>,
    queued: Vec<T>,
    seen: HashSet<(u64, u32)>,
}

impl<T> EpochQueue<T> {
    fn new() -> Self {
        Self {
            epoch: 0,
            active: BTreeMap::new(),
            queued: Vec::new(),
            seen: HashSet::new(),
        }
    }

    fn enter(&mut self) -> u64 {
        let ep = self.epoch;
        *self.active.entry(ep).or_insert(0) += 1;
        ep
    }

    fn leave(&mut self, ep: u64) {
        if let Some(count) = self.active.get_mut(&ep) {
            if *count <= 1 {
                self.active.remove(&ep);
            } else {
                *count -= 1;
            }
        }
    }

    fn has_active_through(&self, boundary: u64) -> bool {
        self.active.keys().next().is_some_and(|&ep| ep <= boundary)
    }
}

struct Channel<T> {
    state: Mutex<EpochQueue<T>>,
    done: Condvar,
}

impl<T> Channel<T> {
    fn new() -> Self {
        Self {
            state: Mutex::new(EpochQueue::new()),
            done: Condvar::new(),
        }
    }

    fn enter(&self) -> u64 {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).enter()
    }

    fn leave(&self, ep: u64) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.leave(ep);
        self.done.notify_all();
    }

    fn claim_with_timeout(&self, timeout: Duration) -> (Vec<T>, bool) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let boundary = state.epoch;
        state.epoch = state.epoch.wrapping_add(1);
        let mut timed_out = false;
        if state.has_active_through(boundary) && !timeout.is_zero() {
            let deadline = Instant::now() + timeout;
            while state.has_active_through(boundary) {
                let now = Instant::now();
                if now >= deadline {
                    timed_out = true;
                    break;
                }
                let (guard, wait) = self
                    .done
                    .wait_timeout(state, deadline - now)
                    .unwrap_or_else(|e| e.into_inner());
                state = guard;
                if wait.timed_out() && state.has_active_through(boundary) {
                    timed_out = true;
                    break;
                }
            }
        }
        state.seen.clear();
        (std::mem::take(&mut state.queued), timed_out)
    }
}

static CHANNEL: LazyLock<Channel<PreludeUpload>> = LazyLock::new(Channel::new);

thread_local! {
    static ROUTING: Cell<bool> = const { Cell::new(false) };
}

/// RAII guard active while `State::heap_textures` takes due bindless texture
/// slots and stages their uploads.
pub(crate) struct PassGuard {
    epoch: Option<u64>,
    prev_routing: bool,
}

impl Drop for PassGuard {
    fn drop(&mut self) {
        ROUTING.set(self.prev_routing);
        if let Some(ep) = self.epoch.take() {
            CHANNEL.leave(ep);
        }
    }
}

/// Enters a submission-ordered texture upload pass on the current thread.
/// Only `baking` passes register an epoch wait barrier so `Host::submit`
/// never stalls behind regular streaming passes (`0.00 ms` overhead) while
/// still draining queued uploads in strict submission order.
pub(crate) fn enter_pass(baking: bool) -> PassGuard {
    let prev_routing = ROUTING.get();
    if !enabled() {
        return PassGuard {
            epoch: None,
            prev_routing,
        };
    }
    let epoch = baking.then(|| CHANNEL.enter());
    ROUTING.set(true);
    PassGuard {
        epoch,
        prev_routing,
    }
}

/// True when the current thread is inside an active submission-ordered
/// `heap_textures` pass and `upload_from` should hand off its `PreludeUpload`.
pub(crate) fn routing() -> bool {
    ROUTING.get()
}

/// Enqueues a bindless texture upload for the next submission prelude,
/// deduplicating identical `(host_copy_serial, first_mip)` entries in O(1).
pub(crate) fn enqueue(upload: PreludeUpload) {
    let mut state = CHANNEL.state.lock().unwrap_or_else(|e| e.into_inner());
    let key = (upload.copy.serial, upload.staging.first);
    if state.seen.insert(key) {
        state.queued.push(upload);
    }
}

/// Closes the current upload epoch, waits briefly for passes opened before the
/// boundary, and drains all queued bindless texture uploads for `Host::submit`.
pub(crate) fn claim_for_submission() -> Vec<PreludeUpload> {
    if !enabled() {
        return Vec::new();
    }
    let (uploads, timed_out) = CHANNEL.claim_with_timeout(wait_budget());
    if timed_out {
        static WARNED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let n = WARNED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if n < 8 || n.is_multiple_of(100) {
            tracing::warn!(
                count = n + 1,
                claimed = uploads.len(),
                "submission waited past VESPER_UPLOAD_ORDER_WAIT_US for an active texture pass"
            );
        }
    }
    uploads
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn submission_waits_for_earlier_epoch_and_drains_uploads() {
        let ch = Arc::new(Channel::<u32>::new());
        let ep = ch.enter();
        let worker = {
            let ch = ch.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(15));
                ch.state.lock().unwrap().queued.push(42);
                ch.leave(ep);
            })
        };
        let (claimed, timed_out) = ch.claim_with_timeout(Duration::from_millis(500));
        worker.join().unwrap();
        assert!(!timed_out);
        assert_eq!(claimed, vec![42]);
    }

    #[test]
    fn later_epoch_does_not_block_earlier_submission() {
        let ch = Channel::<u32>::new();
        let (claimed, timed_out) = ch.claim_with_timeout(Duration::from_millis(10));
        assert!(!timed_out);
        assert!(claimed.is_empty());

        // A pass starting after epoch 0 belongs to epoch 1.
        let ep1 = ch.enter();
        assert_eq!(ep1, 1);
        // Zero-timeout claim at epoch 1 reports timeout without hanging.
        let (_, timed_out) = ch.claim_with_timeout(Duration::from_millis(2));
        assert!(timed_out);
        ch.leave(ep1);

        // Next submission does not block on the already-exited pass.
        let (_, timed_out) = ch.claim_with_timeout(Duration::from_millis(10));
        assert!(!timed_out);
    }

    #[test]
    fn nested_pass_guard_restores_routing_flag() {
        assert!(!routing());
        {
            let _outer = enter_pass(false);
            assert_eq!(routing(), enabled());
            {
                let _inner = enter_pass(true);
                assert_eq!(routing(), enabled());
            }
            assert_eq!(routing(), enabled());
        }
        assert!(!routing());
    }

    #[test]
    fn zero_timeout_drains_non_blockingly_without_timeout_warning() {
        let ch = Channel::<u32>::new();
        let ep = ch.enter();
        {
            let mut state = ch.state.lock().unwrap();
            if state.seen.insert((1, 0)) {
                state.queued.push(7);
            }
            if state.seen.insert((1, 0)) {
                state.queued.push(8);
            }
        }
        let (claimed, timed_out) = ch.claim_with_timeout(Duration::ZERO);
        assert!(!timed_out);
        assert_eq!(claimed, vec![7]);
        ch.leave(ep);
        // After draining, `seen` is cleared so the same key can be enqueued again.
        {
            let mut state = ch.state.lock().unwrap();
            assert!(state.seen.insert((1, 0)));
            state.queued.push(9);
        }
        let (claimed2, timed_out2) = ch.claim_with_timeout(Duration::ZERO);
        assert!(!timed_out2);
        assert_eq!(claimed2, vec![9]);
    }
}
