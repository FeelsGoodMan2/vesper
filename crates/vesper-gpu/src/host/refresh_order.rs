//! Submission-ordered handoff for bindless heap buffer refreshes (`State::heap_buffers`).
//!
//! `State::heap_buffers` refreshes all bindless buffer views once per frame.
//! Under `VESPER_PARALLEL_LISTS=1`, a list that executes later in the frame
//! can translate first, claim the per-frame pass, and attach all refreshes to
//! itself — leaving earlier submissions in that frame with stale material or
//! palette buffers. Routing completed refreshes through this non-blocking
//! handoff queue attaches them to the very next submission entering
//! `Host::submit` without ever stalling `vesper-submit` on view scans.
//!
//! Controlled by `VESPER_ORDERED_HEAP_REFRESH=1` (opt-in; off by default so
//! parallel buffer refreshes do not serialize onto `runs[0]`).

use std::sync::{Mutex, OnceLock};

use super::aside::Refresh;

/// Whether bindless heap buffer refreshes are routed in submission order
/// (`VESPER_ORDERED_HEAP_REFRESH=1` enables; off by default).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VESPER_ORDERED_HEAP_REFRESH").is_some_and(|v| v == "1"))
}

struct Queue<R> {
    ready: Mutex<Vec<R>>,
}

impl<R> Queue<R> {
    const fn new() -> Self {
        Self {
            ready: Mutex::new(Vec::new()),
        }
    }

    fn push(&self, items: Vec<R>) {
        if items.is_empty() {
            return;
        }
        self.ready
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .extend(items);
    }

    fn drain(&self) -> Vec<R> {
        let mut ready = self.ready.lock().unwrap_or_else(|e| e.into_inner());
        if ready.is_empty() {
            return Vec::new();
        }
        std::mem::take(&mut *ready)
    }
}

static QUEUE: Queue<Refresh> = Queue::new();

/// Enqueues completed bindless buffer refreshes for the next submission.
pub(crate) fn enqueue_ready(refreshes: Vec<Refresh>) {
    QUEUE.push(refreshes);
}

/// Non-blockingly drains all ready bindless buffer refreshes for `Host::submit`
/// to prepend to its first command list.
pub(crate) fn claim_for_submission() -> Vec<Refresh> {
    if !enabled() {
        return Vec::new();
    }
    QUEUE.drain()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queue_drains_in_fifo_order_and_resets() {
        let q = Queue::<u32>::new();
        assert!(q.drain().is_empty());
        q.push(vec![10, 20]);
        q.push(vec![30]);
        assert_eq!(q.drain(), vec![10, 20, 30]);
        assert!(q.drain().is_empty());
    }
}
