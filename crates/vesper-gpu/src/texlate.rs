//! How long textures take to be shown as the title asks (always counted; a
//! line every few seconds with the memory lines): from the moment a title
//! slot of a texture picked by index is written (or its memory is mapped or
//! written) to the moment the pass brought it up to date, apart for slots
//! whose memory was there at the first look and those that waited for it
//! (the title's streaming, or ours of its files); and from an upload's
//! recording to the slot that shows it being made from it, for a slot that
//! showed another level of the texture meanwhile (a sharper level arriving)
//! and for one that showed nothing of it (a texture new to the slot).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// What is timed.
#[derive(Clone, Copy)]
pub(crate) enum Kind {
    /// Slot written to brought up to date, its memory there at once.
    Ready = 0,
    /// The same, after waiting for its memory.
    Waited = 1,
    /// Upload recorded to the slot showing its sharper level.
    Sharper = 2,
    /// Upload recorded to the slot showing a texture new to it.
    New = 3,
    /// A texture first viewed from a smaller level to its first view of its
    /// whole level 0 (the title's streaming, ours of its files, and ours),
    /// or to a list that copied its larger levels from the store being sent.
    Full = 4,
    /// The last look that found a slot's memory away to its upload: how
    /// late its memory's arrival was noticed, at most.
    Noticed = 5,
}

const KINDS: usize = 6;
/// Upper bounds of the buckets, in ms (the last is open).
const BOUNDS: [u64; 14] = [16, 33, 66, 100, 166, 250, 500, 1000, 2000, 4000, 8000, 16000, 32000, u64::MAX];

static COUNTS: [[AtomicU64; BOUNDS.len()]; KINDS] =
    [const { [const { AtomicU64::new(0) }; BOUNDS.len()] }; KINDS];
static SUMS: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];

/// One of `kind` that took from `since` (`crate::host::now_ms`) to now.
pub(crate) fn note(kind: Kind, since: u64) {
    if since == 0 {
        return;
    }
    let ms = crate::host::now_ms().saturating_sub(since);
    let bucket = BOUNDS.iter().position(|&b| ms < b).unwrap_or(BOUNDS.len() - 1);
    COUNTS[kind as usize][bucket].fetch_add(1, Relaxed);
    SUMS[kind as usize].fetch_add(ms, Relaxed);
}

/// Maximum tracked partial-mip views before stale (`> PARTLY_STALE_MS`) entries
/// are pruned so long sessions cannot accumulate unbounded entries.
const PARTLY_CAP: usize = 16_384;
const PARTLY_STALE_MS: u64 = 60_000;
static PARTLY_DROPPED: AtomicU64 = AtomicU64::new(0);

/// Textures viewed from a level other than 0 so far: since when.
static PARTLY: std::sync::Mutex<Option<std::collections::HashMap<usize, u64>>> = std::sync::Mutex::new(None);

fn record_partly(
    partly: &mut std::collections::HashMap<usize, u64>,
    texture: usize,
    first: u32,
    now: u64,
) -> (Option<u64>, u64) {
    if first == 0 {
        return (partly.remove(&texture), 0);
    }
    let mut dropped = 0u64;
    if partly.len() >= PARTLY_CAP && !partly.contains_key(&texture) {
        let before = partly.len();
        partly.retain(|_, &mut since| now.saturating_sub(since) < PARTLY_STALE_MS);
        dropped = (before - partly.len()) as u64;
    }
    if partly.len() < PARTLY_CAP {
        partly.entry(texture).or_insert(now);
    }
    (None, dropped)
}

/// A view of placed texture `texture` from level `first` is made.
pub(crate) fn viewed(texture: usize, first: u32) {
    let now = crate::host::now_ms();
    let (since, dropped) = {
        let mut guard = PARTLY.lock().unwrap_or_else(|e| e.into_inner());
        let partly = guard.get_or_insert_with(std::collections::HashMap::new);
        record_partly(partly, texture, first, now)
    };
    if dropped > 0 {
        PARTLY_DROPPED.fetch_add(dropped, Relaxed);
    }
    if let Some(since) = since {
        note(Kind::Full, since);
    }
}

/// Texture `texture`'s larger levels were copied from the store (the list
/// that did it has been sent): shown whole from now on.
pub(crate) fn whole(texture: usize) {
    let since = PARTLY.lock().unwrap_or_else(|e| e.into_inner()).as_mut().and_then(|p| p.remove(&texture));
    if let Some(since) = since {
        note(Kind::Full, since);
    }
}

/// A texture is let go: no longer waited for.
pub(crate) fn gone(texture: usize) {
    if let Some(partly) = PARTLY.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        partly.remove(&texture);
    }
}

/// The bucket bound under which `share` of `counts` lie.
fn under(counts: &[u64], share: f64) -> String {
    let all: u64 = counts.iter().sum();
    if all == 0 {
        return "-".into();
    }
    let want = (all as f64 * share).ceil() as u64;
    let mut seen = 0;
    for (i, &c) in counts.iter().enumerate() {
        seen += c;
        if seen >= want {
            return match BOUNDS[i] {
                u64::MAX => ">32 s".into(),
                b => format!("<{b} ms"),
            };
        }
    }
    "-".into()
}

/// The line: per kind, how many since the start, their mean, and under
/// which bound half, nine tenths and 99 in 100 of them were.
pub(crate) fn line() -> String {
    const NAMES: [&str; KINDS] = [
        "written to shown up to date, memory there",
        "the same after waiting for memory",
        "upload to a sharper level shown",
        "upload to a new texture shown",
        "first viewed in part to shown whole",
        "last look that found the memory away to the upload",
    ];
    let mut parts = Vec::new();
    for (k, name) in NAMES.iter().enumerate() {
        let counts: Vec<u64> = COUNTS[k].iter().map(|c| c.load(Relaxed)).collect();
        let n: u64 = counts.iter().sum();
        let mean = SUMS[k].load(Relaxed) as f64 / n.max(1) as f64;
        parts.push(format!(
            "{name}: {n}, mean {mean:.0} ms, half {}, 90% {}, 99% {}",
            under(&counts, 0.5),
            under(&counts, 0.9),
            under(&counts, 0.99)
        ));
    }
    let dropped = PARTLY_DROPPED.load(Relaxed);
    if dropped > 0 {
        parts.push(format!("whole-view waits dropped after 60 s: {dropped}"));
    }
    parts.join("; ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shares_by_bucket() {
        let counts = [0, 5, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1];
        assert_eq!(under(&counts, 0.5), "<33 ms");
        assert_eq!(under(&counts, 0.9), "<100 ms");
        assert_eq!(under(&counts, 0.99), ">32 s");
        assert_eq!(under(&[0; 14], 0.5), "-");
    }

    #[test]
    fn partly_is_bounded_and_prunes_only_stale() {
        let mut map = std::collections::HashMap::new();
        // Fill half with stale timestamps (t=1000) and half with fresh timestamps (t=50_000).
        for i in 0..(PARTLY_CAP / 2) {
            let (since, dropped) = record_partly(&mut map, i + 1, 2, 1_000);
            assert_eq!((since, dropped), (None, 0));
        }
        for i in (PARTLY_CAP / 2)..PARTLY_CAP {
            let (since, dropped) = record_partly(&mut map, i + 1, 2, 50_000);
            assert_eq!((since, dropped), (None, 0));
        }
        assert_eq!(map.len(), PARTLY_CAP);

        // At t=70_000, the first half is 69s old (>=60s, stale) and the second half is 20s old (fresh).
        let (since, dropped) = record_partly(&mut map, PARTLY_CAP + 99, 2, 70_000);
        assert_eq!(since, None);
        assert_eq!(dropped, (PARTLY_CAP / 2) as u64);
        assert_eq!(map.len(), PARTLY_CAP / 2 + 1);
        assert!(!map.contains_key(&1));
        assert!(map.contains_key(&(PARTLY_CAP / 2 + 1)));
        assert!(map.contains_key(&(PARTLY_CAP + 99)));

        // When all entries are fresh and cap is full, new inserts are safely refused without growing past cap.
        for i in 0..(PARTLY_CAP / 2 - 1) {
            let (_, dropped) = record_partly(&mut map, PARTLY_CAP * 2 + i, 2, 70_000);
            assert_eq!(dropped, 0);
        }
        assert_eq!(map.len(), PARTLY_CAP);
        let (_, dropped) = record_partly(&mut map, PARTLY_CAP * 4, 2, 75_000);
        assert_eq!(dropped, 0);
        assert_eq!(map.len(), PARTLY_CAP);
        assert!(!map.contains_key(&(PARTLY_CAP * 4)));
    }
}
