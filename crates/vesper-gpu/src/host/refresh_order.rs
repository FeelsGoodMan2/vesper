//! Submission-ordered handoff for bindless heap buffer refreshes (`State::heap_buffers`).
//!
//! `State::heap_buffers` refreshes all bindless buffer views once per frame.
//! Under `VESPER_PARALLEL_LISTS=1`, a list that executes later in the frame
//! can translate first, claim the per-frame pass, and attach all refreshes to
//! itself — leaving earlier submissions in that frame with stale material or
//! palette buffers. Routing the bindless buffer refresh pass through this
//! handoff attaches those refreshes to the first submission that enters
//! `Host::submit` after the pass starts.
//!
//! Controlled by `VESPER_ORDERED_HEAP_REFRESH=0` (enabled by default) and
//! `VESPER_REFRESH_ORDER_WAIT_US` (default `50000`).

use std::collections::BTreeMap;
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::aside::{Coming, Refresh};

/// Whether bindless heap buffer refreshes are routed in submission order
/// (`VESPER_ORDERED_HEAP_REFRESH=0` disables).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VESPER_ORDERED_HEAP_REFRESH").is_none_or(|v| v != "0"))
}

fn wait_budget() -> Duration {
    static US: OnceLock<u64> = OnceLock::new();
    let us = *US.get_or_init(|| {
        std::env::var("VESPER_REFRESH_ORDER_WAIT_US")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(50_000)
    });
    Duration::from_micros(us)
}

struct QueueState<R, C> {
    epoch: u64,
    active: BTreeMap<u64, usize>,
    ready: Vec<R>,
    coming: Vec<C>,
}

impl<R, C> QueueState<R, C> {
    const fn new() -> Self {
        Self {
            epoch: 0,
            active: BTreeMap::new(),
            ready: Vec::new(),
            coming: Vec::new(),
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

struct Handoff<R, C> {
    state: Mutex<QueueState<R, C>>,
    done: Condvar,
}

impl<R, C> Handoff<R, C> {
    const fn new() -> Self {
        Self {
            state: Mutex::new(QueueState::new()),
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

    fn push_ready(&self, items: Vec<R>) {
        if items.is_empty() {
            return;
        }
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .ready
            .extend(items);
    }

    fn push_coming(&self, item: C) {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .coming
            .push(item);
    }

    fn claim(&self, timeout: Duration) -> (Vec<R>, Vec<C>, bool) {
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
        } else if state.has_active_through(boundary) {
            timed_out = true;
        }
        let ready = std::mem::take(&mut state.ready);
        let coming = std::mem::take(&mut state.coming);
        (ready, coming, timed_out)
    }
}

static HANDOFF: Handoff<Refresh, Arc<Coming>> = Handoff::new();

/// RAII guard for synchronous `heap_buffer_pass` execution.
pub(crate) struct RefreshGuard {
    epoch: Option<u64>,
}

impl Drop for RefreshGuard {
    fn drop(&mut self) {
        if let Some(ep) = self.epoch.take() {
            HANDOFF.leave(ep);
        }
    }
}

/// Opens a submission-ordered buffer refresh epoch on the current thread.
pub(crate) fn enter_pass() -> RefreshGuard {
    if !enabled() {
        return RefreshGuard { epoch: None };
    }
    RefreshGuard {
        epoch: Some(HANDOFF.enter()),
    }
}

/// Enqueues synchronously computed bindless buffer refreshes.
pub(crate) fn enqueue_ready(refreshes: Vec<Refresh>) {
    HANDOFF.push_ready(refreshes);
}

/// Enqueues an in-flight background `aside::Coming` handle whose refreshes
/// will be joined by the next `Host::submit`.
pub(crate) fn enqueue_coming(coming: Arc<Coming>) {
    HANDOFF.push_coming(coming);
}

/// Claims all ready and background-computed bindless buffer refreshes for
/// `Host::submit` to prepend to its first command list.
pub(crate) fn claim_for_submission() -> Vec<Refresh> {
    if !enabled() {
        return Vec::new();
    }
    let (mut ready, coming, timed_out) = HANDOFF.claim(wait_budget());
    if timed_out {
        static WARNED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let n = WARNED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if n < 8 || n.is_multiple_of(100) {
            tracing::warn!(
                count = n + 1,
                "submission waited past VESPER_REFRESH_ORDER_WAIT_US for an active heap buffer pass"
            );
        }
    }
    for handle in coming {
        ready.extend(handle.wait());
    }
    ready
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handoff_waits_for_sync_pass_and_drains_ready_and_coming() {
        let handoff = Arc::new(Handoff::<u32, u32>::new());
        let ep = handoff.enter();
        handoff.push_coming(99);
        let worker = {
            let handoff = handoff.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(12));
                handoff.push_ready(vec![10, 20]);
                handoff.leave(ep);
            })
        };
        let (ready, coming, timed_out) = handoff.claim(Duration::from_millis(500));
        worker.join().unwrap();
        assert!(!timed_out);
        assert_eq!(ready, vec![10, 20]);
        assert_eq!(coming, vec![99]);
    }

    #[test]
    fn handoff_timeout_does_not_deadlock_submission() {
        let handoff = Handoff::<u32, u32>::new();
        let ep = handoff.enter();
        let (ready, coming, timed_out) = handoff.claim(Duration::from_millis(2));
        assert!(timed_out);
        assert!(ready.is_empty());
        assert!(coming.is_empty());
        handoff.leave(ep);
        let (_, _, timed_out) = handoff.claim(Duration::from_millis(10));
        assert!(!timed_out);
    }
}
