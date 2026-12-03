//! What the indirect executions of a list ran, for the report of a removed
//! device: with `VESPER_D3D12_DRED=light` the lists carry no markers, and
//! the two device losses of 2026-11-25 (sessions play-1125-0203 and n02)
//! said only that a list of 814 (954) commands stopped at an indirect
//! execution. The pipeline of each was found hours later by finding the
//! same run of commands in a capture.
//!
//! Per list, in the order recorded: the pipeline (by its host object, whose
//! name is kept once) and the first root constants (user data) it had. The
//! report finds an indirect execution by how many the breadcrumbs' history
//! has before it. Nothing is kept without device-removed data.
//! `VESPER_D3D12_DRED=faults` and no data at all: nothing is noted.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// The kind of a direct mesh dispatch (`op 42 DISPATCHMESH`).
pub(crate) const DIRECT: u32 = u32::MAX;

/// The kind of a single-record indirect mesh dispatch launched by the
/// amplification stage (`crate::indirect::launch::record`, `op 42 DISPATCHMESH`).
pub(crate) const LAUNCHED: u32 = u32::MAX - 1;

/// The kind of a direct compute dispatch (`op 6 DISPATCH`).
pub(crate) const DISPATCH: u32 = u32::MAX - 2;

/// Which breadcrumb op bucket an entry belongs to.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Bucket {
    /// `D3D12_AUTO_BREADCRUMB_OP_EXECUTEINDIRECT` (`op 5`).
    Indirect,
    /// `D3D12_AUTO_BREADCRUMB_OP_DISPATCHMESH` (`op 42`).
    Mesh,
    /// `D3D12_AUTO_BREADCRUMB_OP_DISPATCH` (`op 6`).
    Dispatch,
}

/// Words of user data kept of each execution.
pub(crate) const WORDS: usize = 16;

/// One indirect execution, mesh dispatch, or direct compute dispatch.
#[derive(Clone, Copy)]
pub(crate) struct Ran {
    pipeline: usize,
    kind: u32,
    count: u32,
    arg_addr: u64,
    words: [u32; WORDS],
    used: u8,
}

#[derive(Default)]
pub(crate) struct Indirects {
    names: HashMap<usize, String>,
    ran: Vec<Ran>,
    /// The `DispatchMesh` commands (both direct and amplification-launched).
    meshes: Vec<Ran>,
    /// The direct compute `Dispatch` commands (`op 6`).
    dispatches: Vec<Ran>,
}

/// A list's, shared with the report's table of lists.
pub(crate) type Shared = Arc<Mutex<Indirects>>;

impl Indirects {
    /// An indirect execution of `kind` (the argument's type) of at most
    /// `count` records with `pipeline` (a host object) and user data.
    /// A direct mesh dispatch of `count` groups is of kind [`DIRECT`], an
    /// amplification-launched indirect mesh record is of kind [`LAUNCHED`]
    /// (both emit `op 42 DISPATCHMESH`), and a direct compute dispatch is of
    /// kind [`DISPATCH`] (`op 6 DISPATCH`).
    pub(crate) fn note(
        &mut self,
        pipeline: usize,
        name: &str,
        kind: u32,
        count: u32,
        arg_addr: u64,
        user: &[u32],
    ) {
        self.names.entry(pipeline).or_insert_with(|| name.to_owned());
        let used = user.len().min(WORDS);
        let mut words = [0; WORDS];
        words[..used].copy_from_slice(&user[..used]);
        let ran = Ran { pipeline, kind, count, arg_addr, words, used: used as u8 };
        if kind == DIRECT || kind == LAUNCHED {
            self.meshes.push(ran);
        } else if kind == DISPATCH {
            self.dispatches.push(ran);
        } else {
            self.ran.push(ran);
        }
    }

    pub(crate) fn clear(&mut self) {
        self.ran.clear();
        self.meshes.clear();
        self.dispatches.clear();
        if self.names.len() > 512 {
            self.names.clear();
        }
    }

    /// The `nth` execution (from 0) in `bucket`: its text and its user data.
    pub(crate) fn nth(&self, nth: usize, bucket: Bucket) -> Option<(String, &[u32])> {
        let ran = match bucket {
            Bucket::Indirect => self.ran.get(nth)?,
            Bucket::Mesh => self.meshes.get(nth)?,
            Bucket::Dispatch => self.dispatches.get(nth)?,
        };
        let name = self.names.get(&ran.pipeline).map_or("a pipeline", String::as_str);
        let words = &ran.words[..usize::from(ran.used)];
        Some((
            match bucket {
                Bucket::Mesh if ran.kind == LAUNCHED => format!(
                    "{name} (launched indirect mesh at {:#x}, the list's mesh {nth}, user data {words:x?})",
                    ran.arg_addr
                ),
                Bucket::Mesh => format!(
                    "{name} (a direct mesh dispatch of {} groups, the list's mesh {nth}, user data {words:x?})",
                    ran.count
                ),
                Bucket::Dispatch => {
                    let y = (ran.arg_addr >> 32) as u32;
                    let z = ran.arg_addr as u32;
                    format!(
                        "{name} (dispatch {}x{y}x{z}, the list's dispatch {nth}, user data {words:x?})",
                        ran.count
                    )
                }
                Bucket::Indirect => format!(
                    "{name} (indirect kind {} max {} at {:#x}, the list's indirect execution {nth}, user data {words:x?})",
                    ran.kind, ran.count, ran.arg_addr
                ),
            },
            words,
        ))
    }
}

/// How many indirect executions come before command `at` of a history of
/// breadcrumb operations (`is` tells them): which of a list's it is.
pub(crate) fn before<T>(history: &[T], at: usize, is: impl Fn(&T) -> bool) -> usize {
    history[..at.min(history.len())].iter().filter(|op| is(op)).count()
}

/// The heap slots the user data may name, for the report to describe: the
/// words that are slots as they are, and the slots from where a word is a
/// table's byte offset (32 bytes a descriptor), `table` of them.
#[cfg(any(feature = "diagnostics", test))]
pub(crate) fn slots(words: &[u32], count: u32, table: u32) -> Vec<(usize, u32)> {
    let mut out = Vec::new();
    for (i, &word) in words.iter().enumerate() {
        if word > 0 && word < count && word % 32 != 0 {
            out.push((i, word));
        }
        if word % 32 == 0 && word / 32 > 16 && word / 32 < count {
            out.extend((0..table).map(|k| (i, word / 32 + k)).filter(|s| s.1 < count));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The execution a breadcrumb history stops at is found by the ones
    /// before it, and its pipeline and user data are told.
    #[test]
    fn an_indirect_execution_is_found_by_its_place_in_the_history() {
        let mut all = Indirects::default();
        all.note(1, "[compute a]", 2, 1, 0x1000, &[0x2549f40, 0x20, 0x11]);
        all.note(2, "[compute b]", 2, 1, 0x2000, &[7; 20]);
        all.note(1, "another name of the same is not taken", 10, 4, 0x3000, &[]);
        // dispatch, indirect, barrier, indirect, indirect
        let history = [6, 5, 15, 5, 5];
        let nth = before(&history, 3, |op| *op == 5);
        assert_eq!(nth, 1);
        let (text, words) = all.nth(nth, Bucket::Indirect).unwrap();
        assert!(text.starts_with("[compute b] (indirect kind 2 max 1 at 0x2000"), "{text}");
        assert_eq!(words, [7; WORDS]);
        all.note(2, "[mesh b]", DIRECT, 9, 0, &[1]);
        all.note(3, "[mesh c, pixel d]", LAUNCHED, 1, 0xdead_beef, &[0x42]);
        all.note(4, "[compute d]", DISPATCH, 16, (8u64 << 32) | 1, &[0x99]);
        let (text, _) = all.nth(0, Bucket::Mesh).unwrap();
        assert!(text.starts_with("[compute b] (a direct mesh dispatch of 9 groups"), "{text}");
        let (text, words) = all.nth(1, Bucket::Mesh).unwrap();
        assert!(text.starts_with("[mesh c, pixel d] (launched indirect mesh at 0xdeadbeef"), "{text}");
        assert_eq!(words, &[0x42]);
        assert!(all.nth(2, Bucket::Mesh).is_none());
        let (text, words) = all.nth(0, Bucket::Dispatch).unwrap();
        assert!(text.starts_with("[compute d] (dispatch 16x8x1, the list's dispatch 0"), "{text}");
        assert_eq!(words, &[0x99]);
        let (text, words) = all.nth(2, Bucket::Indirect).unwrap();
        assert!(text.starts_with("[compute a] (indirect kind 10 max 4 at 0x3000"), "{text}");
        assert!(words.is_empty());
        assert!(all.nth(3, Bucket::Indirect).is_none());
        assert_eq!(before(&history, 99, |op| *op == 5), 3);
        all.clear();
        assert!(
            all.nth(0, Bucket::Indirect).is_none()
                && all.nth(0, Bucket::Mesh).is_none()
                && all.nth(0, Bucket::Dispatch).is_none()
        );
    }

    /// A table's byte offset names the slots from it on; a small word that
    /// is no multiple of a descriptor's bytes names its own slot.
    #[test]
    fn user_data_names_slots() {
        let words = [0, 0x2549f40, 0x20, 0x11, 0x26f1, 0xffff_ffff];
        let slots = slots(&words, 1_245_184, 2);
        assert_eq!(slots, [(1, 0x2549f40 / 32), (1, 0x2549f40 / 32 + 1), (3, 0x11), (4, 0x26f1)]);
    }
}
