//! Clean-up of a finished module before it is written: the lowering emits
//! one instruction after another as the console code names them, and
//! nothing stands between it and the driver's compiler. Every pass here is
//! exact: the module computes the same values and has the same effects for
//! every input.
//!
//! - [`DEAD`]: instructions without an effect whose result nothing reads
//!   are left out (the lowering computes every dword of every register a
//!   console instruction writes; a guarded write reads the register's old
//!   value whether anything reads the new one or not).
//! - [`FOLD`]: integer arithmetic on constants is done here, and identities
//!   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//!   and back, a join of one value) give their operand. Float arithmetic is
//!   left alone: `x + 0.0` and `x * 1.0` are not `x` for every `x`.
//! - [`REUSE`]: an instruction without an effect whose operands are those
//!   of an earlier one that every path to it has run gives that one's
//!   result (a descriptor handle made again in each block, an index clamped
//!   again, a register read as a float again).
//! - [`FACTS`]: in the blocks only one side of a branch leads to, the
//!   branch's condition is that side's constant, and so is what the
//!   condition was made of (both terms of an `and` that held, the opposite
//!   comparison). The lowering branches on a lane's condition and then
//!   guards each instruction behind the branch with the same condition.
//! - [`LOADS`]: within a block, a read of the same place as an earlier read
//!   gives that one's result while no store, atomic, barrier or other call
//!   with an effect stands between them (another thread's unsynchronised
//!   store may fall between any two reads or before both: the title's code
//!   cannot tell which).
//! - [`EXT_FOLD`]: extended algebraic, bitwise, shift, power-of-two strength
//!   reduction, comparison/select folds, and canonical comparison reuse and
//!   branch facts (skipping float `ONE`/`UEQ` operand swaps on RDNA).
//! - [`MEM_FWD`]: alias-aware forwarding and overwritten-store elimination for
//!   non-escaping private globals, plus non-aliasing shared (LDS) load reuse
//!   without store-to-load forwarding across lanes.
//! - [`LICM`]: opt-in pure loop-invariant code motion hoisting non-trapping
//!   invariants out of guaranteed loop blocks (plus in-bounds constant-table
//!   loads) to dominating preheaders.
//! - [`BARRIERS`]: adjacent covered and bounded read-after-read `dx.op.barrier`
//!   elimination within a block.
//! - [`SPEC_LICM`]: opt-in speculative hoisting of non-trapping ALU and pure
//!   math intrinsics out of conditional (non-guaranteed) loop blocks.
//!
//! Which passes run is `emit::shader_opt()` (`VESPER_SHADER_OPT`), part of
//! the translation and so of the shader cache's key.

use std::collections::HashMap;

use super::{
    Attr, Bin, Cast, Const, Func, MdDef, Module, Op, Term, Ty, TypeDef, V, for_each_operand, pred,
    successors,
};

/// Dead-code elimination.
pub const DEAD: u32 = 1;
/// Constants folded, identities removed.
pub const FOLD: u32 = 2;
/// One instruction for one value.
pub const REUSE: u32 = 4;
/// What a branch taken says about its condition.
pub const FACTS: u32 = 8;
/// One read for one place within a block, while nothing is stored.
pub const LOADS: u32 = 16;
/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`lower.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;
/// Not a pass over the module either: the lowering reads the dwords of one
/// console load (`s_buffer_load_dwordx2` to `x16` from an SRV, a
/// `global_load_dwordx2` to `x4`) by one call for every four of them, not
/// by a call each (`lower.rs`, `raw_dwords`). The same bytes are read.
/// From upstream c36971b2. On an RX 7900 XTX it is worth nothing:
/// the yard's frame replayed turn by turn, dispatches and draws 18.47 -> 18.45
/// ms (12 loops) and 18.23 -> 18.16 (5 loops): the driver joins the loads.
pub const WIDE: u32 = 64;
/// Reserved flag bit in `SHADER_OPT` (`3007` includes `191`); kept outside [`ALL`].
pub const FAST: u32 = 128;
/// Extended algebraic, bitwise, shift, compare/select folds, and canonical
/// comparison reuse and branch facts.
pub const EXT_FOLD: u32 = 256;
/// Alias-aware private-global forwarding, shared-memory load reuse, and
/// overwritten-store elimination.
pub const MEM_FWD: u32 = 512;
/// Opt-in pure loop-invariant code motion.
pub const LICM: u32 = 1024;
/// Adjacent and read-after-read redundant barrier elimination.
pub const BARRIERS: u32 = 2048;
/// Opt-in speculative loop-invariant hoisting of non-trapping ALU and pure
/// math intrinsics out of conditional (non-guaranteed) loop blocks.
pub const SPEC_LICM: u32 = 4096;
/// The passes over the module.
pub const MODULE: u32 =
    DEAD | FOLD | REUSE | FACTS | LOADS | EXT_FOLD | MEM_FWD | LICM | BARRIERS | SPEC_LICM;
/// Every pass (excluding [`FAST`]).
pub const ALL: u32 = MODULE | FIRST | WIDE;
/// Every known bit accepted by `VESPER_SHADER_OPT` (all passes plus [`FAST`]).
pub const KNOWN: u32 = ALL | FAST;
/// The passes that run when nothing says which: `3071` (`191 | WIDE | EXT_FOLD | MEM_FWD | BARRIERS`),
/// leaving [`LICM`] and [`SPEC_LICM`] off by default.
pub const DEFAULT: u32 = DEAD | FOLD | REUSE | FACTS | LOADS | FIRST | WIDE | FAST | EXT_FOLD | MEM_FWD | BARRIERS;

/// What the instructions a module writes use, of the features a shader
/// declares by flag (the validator's "flags must match usage").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    /// A wave or quad operation.
    pub wave_ops: bool,
    /// A rasterizer ordered view.
    pub rovs: bool,
    /// A 64-bit integer, as a result or an operand.
    pub int64: bool,
    /// A native 16-bit float or integer, as a result or an operand.
    pub native16: bool,
    /// A typed load of several components from a UAV.
    pub typed_uav_loads: bool,
    /// A handle from the view heap.
    pub heap_views: bool,
    /// A handle from the sampler heap.
    pub heap_samplers: bool,
    /// A 64-bit atomic.
    pub atomic64: bool,
}

/// What makes two instructions without an effect the same value.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Key {
    Bin(u8, u8, V, V),
    Cast(u8, Ty, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call(u32, Vec<V>),
    Gep(Ty, V, Vec<V>),
    Load(V),
}

/// The blocks reached from the entry, each after the blocks that dominate
/// it, and each block's children in the dominator tree.
struct Tree {
    order: Vec<usize>,
    children: Vec<Vec<usize>>,
    /// Per block: the reached blocks that branch to it, once per edge.
    preds: Vec<Vec<usize>>,
    /// Per block: immediate dominator (`usize::MAX` if unreachable).
    idom: Vec<usize>,
}

/// Whether block `a` dominates block `b` given immediate dominators `idom`.
fn dominates(idom: &[usize], a: usize, b: usize) -> bool {
    if b >= idom.len() || idom[b] == usize::MAX {
        return false;
    }
    let mut cur = b;
    loop {
        if cur == a {
            return true;
        }
        let next = idom[cur];
        if next == cur || next == usize::MAX {
            return false;
        }
        cur = next;
    }
}

/// The comparison that holds exactly when `p` does not (floats 0-15,
/// integers 32-41).
fn opposite(p: u8) -> u8 {
    match p {
        0..=15 => 15 - p,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        _ => pred::SGE,
    }
}

/// Canonical `(pred, a, b)` for comparison equivalence: symmetric predicates
/// order operands `a <= b`, and greater-than predicates flip to less-than by
/// swapping `(a, b)`. Explicitly skips float `ONE` and `UEQ` swaps to avoid an
/// `amdxc64.dll` JIT miscompilation on RDNA GPUs.
fn canonical_cmp(p: u8, a: V, b: V) -> (u8, V, V) {
    match p {
        pred::EQ
        | pred::NE
        | pred::OEQ
        | pred::UNE
        | pred::ORD
        | pred::UNO => {
            if b < a {
                (p, b, a)
            } else {
                (p, a, b)
            }
        }
        pred::IUGT => (pred::IULT, b, a),
        pred::IUGE => (pred::IULE, b, a),
        pred::SGT => (pred::SLT, b, a),
        pred::SGE => (pred::SLE, b, a),
        pred::OGT => (pred::OLT, b, a),
        pred::OGE => (pred::OLE, b, a),
        pred::UGT => (pred::ULT, b, a),
        pred::UGE => (pred::ULE, b, a),
        _ => (p, a, b),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum PtrRoot {
    ConstGlobal(u32),
    PrivateGlobal(u32),
    SharedGlobal(u32),
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum PtrPath {
    Const(Ty, Vec<u64>),
    Dynamic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WriteKind {
    OutputOnly,
    ResourceMemory,
    Barrier,
    All,
}

fn write_kind(f: &Func) -> WriteKind {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    if name == "barrier" {
        WriteKind::Barrier
    } else if name.starts_with("storeOutput")
        || name.starts_with("storeVertexOutput")
        || name.starts_with("storePrimitiveOutput")
        || matches!(
            name,
            "emitIndices" | "setMeshOutputCounts" | "emitStream" | "cutStream"
        )
    {
        WriteKind::OutputOnly
    } else if name.starts_with("bufferStore")
        || name.starts_with("rawBufferStore")
        || name.starts_with("textureStore")
        || name.starts_with("atomicBinOp")
        || name.starts_with("atomicCompareExchange")
    {
        WriteKind::ResourceMemory
    } else {
        WriteKind::All
    }
}

#[derive(Default, Clone)]
struct PrivateVals {
    const_vals: HashMap<(u32, Vec<u64>), V>,
    dyn_vals: HashMap<(u32, V, Ty), V>,
}

#[derive(Default)]
struct BarrierState {
    adj: Option<u64>,
    rar: RarState,
}

#[derive(Default, Clone, Copy)]
enum RarState {
    #[default]
    None,
    AfterAnchor {
        anchor_mode: u64,
        saw_lds_load: bool,
    },
    AfterMid {
        anchor_mode: u64,
        mid_mode: u64,
        mid_pos: usize,
        saw_lds_load: bool,
    },
    TailBeforeRet {
        mid_pos: usize,
    },
}

impl BarrierState {
    fn reset(&mut self) {
        self.adj = None;
        self.rar = RarState::None;
    }

    fn on_load(&mut self, root: PtrRoot) {
        self.adj = None;
        match root {
            PtrRoot::ConstGlobal(_) | PtrRoot::PrivateGlobal(_) => {}
            PtrRoot::SharedGlobal(_) => match &mut self.rar {
                RarState::AfterAnchor { saw_lds_load, .. }
                | RarState::AfterMid { saw_lds_load, .. } => *saw_lds_load = true,
                RarState::TailBeforeRet { .. } | RarState::None => {}
            },
            PtrRoot::Unknown => self.rar = RarState::None,
        }
    }

    fn on_non_lds_sink_store(&mut self) {
        self.adj = None;
        self.rar = match self.rar {
            RarState::AfterMid {
                mid_mode,
                mid_pos,
                saw_lds_load: true,
                ..
            } if (mid_mode & 1) != 0 && mid_mode & !(1 | 8) == 0 => {
                RarState::TailBeforeRet { mid_pos }
            }
            RarState::TailBeforeRet { mid_pos } => RarState::TailBeforeRet { mid_pos },
            _ => RarState::None,
        };
    }

    fn on_barrier(
        &mut self,
        mode: Option<u64>,
        kept: &mut [u32],
        dropped_kept: &mut bool,
        changed: &mut bool,
    ) -> bool {
        if let (Some(prev), Some(m)) = (self.adj, mode)
            && (prev & m) == m
        {
            *changed = true;
            return true;
        }
        if let Some(m) = mode {
            let next_pos = kept.len();
            self.rar = match self.rar {
                RarState::AfterAnchor {
                    anchor_mode,
                    saw_lds_load: true,
                } if (m & 9) != 0 && (anchor_mode & m) == m => RarState::AfterMid {
                    anchor_mode,
                    mid_mode: m,
                    mid_pos: next_pos,
                    saw_lds_load: false,
                },
                RarState::AfterMid {
                    anchor_mode,
                    mid_mode,
                    mid_pos,
                    saw_lds_load: true,
                } => {
                    if (m & 9) == 9 && (m & mid_mode) == mid_mode {
                        kept[mid_pos] = u32::MAX;
                        *dropped_kept = true;
                        *changed = true;
                        if (anchor_mode & m) == m {
                            RarState::AfterMid {
                                anchor_mode,
                                mid_mode: m,
                                mid_pos: next_pos,
                                saw_lds_load: false,
                            }
                        } else {
                            RarState::AfterAnchor {
                                anchor_mode: m,
                                saw_lds_load: false,
                            }
                        }
                    } else if (mid_mode & 9) == 9
                        && (m & 9) != 0
                        && (mid_mode & m) == m
                    {
                        RarState::AfterMid {
                            anchor_mode: mid_mode,
                            mid_mode: m,
                            mid_pos: next_pos,
                            saw_lds_load: false,
                        }
                    } else if (m & 9) == 9 {
                        RarState::AfterAnchor {
                            anchor_mode: m,
                            saw_lds_load: false,
                        }
                    } else {
                        RarState::None
                    }
                }
                _ if (m & 9) == 9 => RarState::AfterAnchor {
                    anchor_mode: m,
                    saw_lds_load: false,
                },
                _ => RarState::None,
            };
            self.adj = Some(m);
        } else {
            self.reset();
        }
        false
    }

    fn on_ret(&self, kept: &mut [u32], dropped_kept: &mut bool, changed: &mut bool) {
        match self.rar {
            RarState::AfterMid {
                mid_mode,
                mid_pos,
                saw_lds_load: true,
                ..
            } if (mid_mode & 1) != 0 && mid_mode & !(1 | 8) == 0 => {
                kept[mid_pos] = u32::MAX;
                *dropped_kept = true;
                *changed = true;
            }
            RarState::TailBeforeRet { mid_pos } => {
                kept[mid_pos] = u32::MAX;
                *dropped_kept = true;
                *changed = true;
            }
            _ => {}
        }
    }
}

struct NaturalLoop {
    header: usize,
    in_loop: Vec<bool>,
    size: usize,
}

/// What holds in the block being walked: values that are a known bit there,
/// and comparisons (by their operands) with a known outcome.
#[derive(Default)]
struct Facts {
    bits: HashMap<V, bool>,
    compares: HashMap<(u8, V, V), bool>,
}

/// The facts a block added, to forget when its part of the tree is done.
#[derive(Default)]
struct Learned {
    bits: Vec<V>,
    compares: Vec<(u8, V, V)>,
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

/// `x` of `bits` bits as a signed number.
fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

/// What `v` stands for after the replacements so far.
fn resolve(repl: &[Option<V>], mut v: V) -> V {
    while let V::Inst(i) = v {
        match repl[i as usize] {
            Some(r) => v = r,
            None => break,
        }
    }
    v
}

/// Replaces every value `op` reads by `f` of it.
fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| x.0 = f(x.0)),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
    }
}

/// What a call does besides returning its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, but the result depends on memory a store may change
    /// (buffer and texture reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave and quad operations).
    Lanes,
    /// Stores, atomics, barriers, outputs, discards: always kept.
    Writes,
}

pub(super) fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer or resize a resource.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy") || name.starts_with("getDimensions") =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
        _ => Effect::Writes,
    }
}

impl Module {
    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    pub(crate) fn optimise(&mut self, passes: u32) {
        if passes
            & (FOLD | REUSE | FACTS | LOADS | EXT_FOLD | MEM_FWD | LICM | BARRIERS | SPEC_LICM)
            != 0
        {
            for _ in 0..4 {
                let mut changed = false;
                if passes & (FOLD | REUSE | FACTS | LOADS | EXT_FOLD | MEM_FWD | BARRIERS) != 0 {
                    changed |= self.merge(passes);
                }
                if passes & (FOLD | EXT_FOLD) != 0 {
                    changed |= self.prune();
                }
                if passes & EXT_FOLD != 0 {
                    changed |= self.simplify_cfg();
                }
                if passes & (LICM | SPEC_LICM) != 0 {
                    changed |= self.licm(passes & LICM != 0, passes & SPEC_LICM != 0);
                }
                if !changed {
                    break;
                }
            }
        }
        if passes & DEAD != 0 {
            self.drop_dead();
            if passes & EXT_FOLD != 0 && self.simplify_cfg() {
                self.drop_dead();
            }
        }
    }

    /// Per function: what a call of it does.
    pub(super) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(effect).collect()
    }

    /// The blocks reached from the entry.
    pub(super) fn reached(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    }

    fn dominator_tree(&self) -> Tree {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        // Reverse postorder, as `write` lays the blocks out.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let order = post;
        let mut number = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            number[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        // Immediate dominators (Cooper, Harvey and Kennedy's iteration).
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = idom[x];
                        }
                        while number[y] > number[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let mut children = vec![Vec::new(); n];
        for &b in &order[1..] {
            children[idom[b]].push(b);
        }
        Tree {
            order,
            children,
            preds,
            idom,
        }
    }

    /// Notes that `v` (an i1) is `holds` in the block being walked, and what
    /// follows from it for the values `v` was made of.
    #[allow(clippy::too_many_arguments)]
    fn learn(
        &self,
        repl: &[Option<V>],
        v: V,
        holds: bool,
        facts: &mut Facts,
        learned: &mut Learned,
        depth: u32,
        ext_fold: bool,
    ) {
        let v = if ext_fold { resolve(repl, v) } else { v };
        let V::Inst(i) = v else { return };
        if facts.bits.contains_key(&v) {
            return;
        }
        facts.bits.insert(v, holds);
        learned.bits.push(v);
        if depth == 0 {
            return;
        }
        match self.insts[i as usize].op {
            // Both terms of an `and` that holds hold; neither of an `or`
            // that does not.
            Op::Bin(Bin::And, a, b) if holds => {
                self.learn(repl, a, true, facts, learned, depth - 1, ext_fold);
                self.learn(repl, b, true, facts, learned, depth - 1, ext_fold);
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.learn(repl, a, false, facts, learned, depth - 1, ext_fold);
                self.learn(repl, b, false, facts, learned, depth - 1, ext_fold);
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (a, b) = if ext_fold {
                    (resolve(repl, a), resolve(repl, b))
                } else {
                    (a, b)
                };
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn(repl, x, holds != (k != 0), facts, learned, depth - 1, ext_fold);
            }
            // The opposite comparison of the same operands.
            Op::Cmp(p, a, b) => {
                if ext_fold {
                    let (a, b) = (resolve(repl, a), resolve(repl, b));
                    for (key, val) in [
                        (canonical_cmp(p, a, b), holds),
                        (canonical_cmp(opposite(p), a, b), !holds),
                    ] {
                        if let std::collections::hash_map::Entry::Vacant(e) =
                            facts.compares.entry(key)
                        {
                            e.insert(val);
                            learned.compares.push(key);
                        }
                    }
                } else {
                    let key = (opposite(p), a, b);
                    if let std::collections::hash_map::Entry::Vacant(e) =
                        facts.compares.entry(key)
                    {
                        e.insert(!holds);
                        learned.compares.push(key);
                    }
                }
            }
            _ => {}
        }
    }

    fn int_bits(&self, ty: Ty) -> Option<u32> {
        match self.types[ty.0 as usize] {
            TypeDef::Int(bits) => Some(bits),
            _ => None,
        }
    }

    /// An integer constant's width and value (the bits of that width).
    pub(crate) fn int_k(&self, v: V) -> Option<(u32, u64)> {
        let V::Const(i) = v else { return None };
        let (ty, Const::Int(x)) = &self.consts[i as usize] else {
            return None;
        };
        let bits = self.int_bits(*ty)?;
        Some((bits, *x as u64 & mask(bits)))
    }

    /// The bits of a 32-bit float that is a constant, given as one or as a
    /// cast of an integer constant.
    pub(crate) fn float_k(&self, v: V) -> Option<f32> {
        let (v, cast) = match v {
            V::Inst(i) => match self.insts[i as usize].op {
                Op::Cast(Cast::Bitcast, x) => (x, true),
                _ => return None,
            },
            _ => (v, false),
        };
        let V::Const(i) = v else { return None };
        match &self.consts[i as usize].1 {
            Const::Float(bits) if !cast => Some(f32::from_bits(*bits)),
            Const::Int(_) if cast => {
                let (bits, x) = self.int_k(v)?;
                (bits == 32).then_some(f32::from_bits(x as u32))
            }
            _ => None,
        }
    }

    /// For a float that is a number and not an infinity whatever the program
    /// reads: a power of two its magnitude does not pass.
    pub(crate) fn bounded(&self, v: V, depth: u32) -> Option<f32> {
        let mut visiting = Vec::new();
        self.bounded_inner(v, depth, &mut visiting)
    }

    fn bounded_inner(&self, v: V, depth: u32, visiting: &mut Vec<u32>) -> Option<f32> {
        if let Some(k) = self.float_k(v) {
            return k.is_finite().then(|| k.abs().max(1e-30).log2().ceil());
        }
        let V::Inst(i) = v else { return None };
        if visiting.contains(&i) {
            return None;
        }
        let depth = depth.checked_sub(1)?;
        visiting.push(i);
        // (A power that overflows, or might with rounding, is no bound.)
        let held = |b: f32| (b < 126.0).then_some(b);
        let res = match &self.insts[i as usize].op {
            Op::Cast(Cast::UiToFp | Cast::SiToFp, _) => Some(32.0),
            Op::Cast(Cast::Bitcast, x) => {
                if self.int_bits(self.type_of(*x)) == Some(32) {
                    self.bounded_bits(*x, depth, visiting)
                } else if let V::Inst(j) = *x
                    && let Op::Cast(Cast::Bitcast, y) = self.insts[j as usize].op
                    && self.type_of(y) == self.type_of(v)
                {
                    self.bounded_inner(y, depth, visiting)
                } else {
                    None
                }
            }
            Op::Bin(Bin::Mul, a, b) => {
                let ba = self.bounded_inner(*a, depth, visiting)?;
                let bb = self.bounded_inner(*b, depth, visiting)?;
                held(ba + bb)
            }
            Op::Bin(Bin::Add | Bin::Sub, a, b) => {
                let ba = self.bounded_inner(*a, depth, visiting)?;
                let bb = self.bounded_inner(*b, depth, visiting)?;
                held(ba.max(bb) + 1.0)
            }
            Op::Select(_, a, b) => {
                let ba = self.bounded_inner(*a, depth, visiting)?;
                let bb = self.bounded_inner(*b, depth, visiting)?;
                Some(ba.max(bb))
            }
            Op::Phi(incoming) => {
                if incoming.is_empty() || incoming.len() > 8 {
                    None
                } else {
                    let mut bound = f32::NEG_INFINITY;
                    let mut ok = true;
                    for &(val, _) in incoming {
                        match self.bounded_inner(val, depth, visiting) {
                            Some(b) => bound = bound.max(b),
                            None => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    ok.then_some(bound)
                }
            }
            Op::Call(_, args) => (|| {
                let (_, code) = self.int_k(*args.first()?)?;
                match (code, &args[1..]) {
                    // Saturated, a fraction, a cosine or sine (of a number).
                    (7, [_]) => Some(0.0),
                    (6, [x]) => self.bounded_inner(*x, depth, visiting),
                    (22 | 12 | 13, [x]) => self.bounded_inner(*x, depth, visiting).map(|_| 0.0),
                    (26..=29, [x]) => held(self.bounded_inner(*x, depth, visiting)? + 1.0),
                    // Of two numbers; or one of them the other way round: the
                    // minimum (36) of a constant and a maximum of another.
                    (35 | 36, [a, b]) => match (
                        self.bounded_inner(*a, depth, visiting),
                        self.bounded_inner(*b, depth, visiting),
                    ) {
                        (Some(x), Some(y)) => Some(x.max(y)),
                        _ => {
                            let other = if code == 35 { 36 } else { 35 };
                            let (inner, k) =
                                if self.float_k(*b).is_some() { (*a, *b) } else { (*b, *a) };
                            let k = self
                                .float_k(k)
                                .and_then(|_| self.bounded_inner(k, depth, visiting))?;
                            let V::Inst(j) = inner else { return None };
                            let Op::Call(_, inner) = &self.insts[j as usize].op else {
                                return None;
                            };
                            let (_, code) = self.int_k(*inner.first()?)?;
                            let low = inner[1..].iter().find(|x| self.float_k(**x).is_some())?;
                            (code == other).then_some(())?;
                            Some(k.max(self.bounded_inner(*low, depth, visiting)?))
                        }
                    },
                    (46, [a, b, c]) => {
                        let ba = self.bounded_inner(*a, depth, visiting)?;
                        let bb = self.bounded_inner(*b, depth, visiting)?;
                        let bc = self.bounded_inner(*c, depth, visiting)?;
                        held((ba + bb).max(bc) + 1.0)
                    }
                    _ => None,
                }
            })(),
            _ => None,
        };
        visiting.pop();
        res
    }

    /// Cycle-safe finiteness bound for an `i32` value holding IEEE 754 `f32`
    /// bit patterns (VGPR merges through `phi i32` / `select i32` / sign-bit masks).
    fn bounded_bits(&self, v: V, depth: u32, visiting: &mut Vec<u32>) -> Option<f32> {
        if let Some((32, k)) = self.int_k(v) {
            let f = f32::from_bits(k as u32);
            return f.is_finite().then(|| f.abs().max(1e-30).log2().ceil());
        }
        let V::Inst(i) = v else { return None };
        if visiting.contains(&i) {
            return None;
        }
        let depth = depth.checked_sub(1)?;
        visiting.push(i);
        let res = match &self.insts[i as usize].op {
            Op::Cast(Cast::Bitcast, y)
                if self.types[self.type_of(*y).0 as usize] == TypeDef::Float =>
            {
                self.bounded_inner(*y, depth, visiting)
            }
            Op::Select(_, a, b) => {
                let ba = self.bounded_bits(*a, depth, visiting)?;
                let bb = self.bounded_bits(*b, depth, visiting)?;
                Some(ba.max(bb))
            }
            Op::Phi(incoming) => {
                if incoming.is_empty() || incoming.len() > 8 {
                    None
                } else {
                    let mut bound = f32::NEG_INFINITY;
                    let mut ok = true;
                    for &(val, _) in incoming {
                        match self.bounded_bits(val, depth, visiting) {
                            Some(b) => bound = bound.max(b),
                            None => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    ok.then_some(bound)
                }
            }
            // Bitwise sign-bit manipulation on IEEE 754 f32 bits (`fabs`/`fneg`/`-fabs`)
            // preserves exact finiteness and magnitude.
            Op::Bin(Bin::And, a, b) => {
                if self.int_k(*b).is_some_and(|(bits, k)| bits == 32 && (k as u32) == 0x7FFF_FFFF) {
                    self.bounded_bits(*a, depth, visiting)
                } else if self
                    .int_k(*a)
                    .is_some_and(|(bits, k)| bits == 32 && (k as u32) == 0x7FFF_FFFF)
                {
                    self.bounded_bits(*b, depth, visiting)
                } else {
                    None
                }
            }
            Op::Bin(Bin::Xor | Bin::Or, a, b) => {
                if self.int_k(*b).is_some_and(|(bits, k)| bits == 32 && (k as u32) == 0x8000_0000) {
                    self.bounded_bits(*a, depth, visiting)
                } else if self
                    .int_k(*a)
                    .is_some_and(|(bits, k)| bits == 32 && (k as u32) == 0x8000_0000)
                {
                    self.bounded_bits(*b, depth, visiting)
                } else {
                    None
                }
            }
            _ => None,
        };
        visiting.pop();
        res
    }

    fn legacy_guard_asked(&self, c: V) -> Option<V> {
        let V::Inst(ci) = c else { return None };
        let Op::Cmp(pred::OEQ, x, y) = self.insts[ci as usize].op else {
            return None;
        };
        if self.float_k(y) == Some(0.0) {
            Some(x)
        } else if self.float_k(x) == Some(0.0) {
            Some(y)
        } else {
            None
        }
    }

    fn is_fabs_of(&self, v: V, target: V) -> bool {
        let V::Inst(i) = v else { return false };
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        self.funcs[*f as usize].name == "dx.op.unary.f32"
            && args.len() == 2
            && self.int_k(args[0]) == Some((32, 6))
            && args[1] == target
    }

    fn matches_legacy_asked(&self, asked: V, a: V, b: V) -> bool {
        if asked == a || asked == b {
            return true;
        }
        let V::Inst(i) = asked else { return false };
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        self.funcs[*f as usize].name == "dx.op.binary.f32"
            && args.len() == 3
            && self.int_k(args[0]) == Some((32, 36))
            && ((self.is_fabs_of(args[1], a) && self.is_fabs_of(args[2], b))
                || (self.is_fabs_of(args[1], b) && self.is_fabs_of(args[2], a)))
    }

    /// Evaluates a constant integer expression (up to 64 bits) during lowering
    /// (before `FOLD` runs), such as `ZExt(And(Const(6), Const(63)))`.
    fn const_u64(&self, v: V, depth: u32) -> Option<u64> {
        if let Some((bits, k)) = self.int_k(v) {
            return (bits > 0 && bits <= 64).then_some(k);
        }
        let V::Inst(i) = v else { return None };
        let depth = depth.checked_sub(1)?;
        let inst = &self.insts[i as usize];
        let bits = self.int_bits(inst.ty)?;
        if bits == 0 || bits > 64 {
            return None;
        }
        let m = mask(bits);
        match &inst.op {
            Op::Bin(op, a, b) => {
                let x = self.const_u64(*a, depth)?;
                let y = self.const_u64(*b, depth)?;
                let r = match op {
                    Bin::Add => x.wrapping_add(y),
                    Bin::Sub => x.wrapping_sub(y),
                    Bin::Mul => x.wrapping_mul(y),
                    Bin::And => x & y,
                    Bin::Or => x | y,
                    Bin::Xor => x ^ y,
                    Bin::Shl if y < u64::from(bits) => x << y,
                    Bin::LShr if y < u64::from(bits) => x >> y,
                    _ => return None,
                };
                Some(r & m)
            }
            Op::Cast(Cast::ZExt | Cast::Trunc, a) => Some(self.const_u64(*a, depth)? & m),
            Op::Cast(Cast::SExt, a) => {
                let src_bits = self.int_bits(self.type_of(*a))?;
                let x = self.const_u64(*a, depth)?;
                Some((signed(src_bits, x) as u64) & m)
            }
            _ => None,
        }
    }

    /// Evaluates a 32-bit constant integer expression during lowering (before
    /// `FOLD` runs), such as `m31(Const(6))` = `And(6, 31)`.
    fn const_u32(&self, v: V, depth: u32) -> Option<u32> {
        (self.int_bits(self.type_of(v)) == Some(32))
            .then(|| self.const_u64(v, depth).map(|k| k as u32))
            .flatten()
    }

    /// Lower bound on the number of trailing zero bits of an integer value
    /// (`0..=bits`). Exact: if this returns `k`, then the low `k` bits of `v`
    /// are guaranteed zero for every runtime execution.
    pub(crate) fn known_low_zeros(&self, v: V, depth: u32) -> u32 {
        let Some(bits) = self.int_bits(self.type_of(v)) else {
            return 0;
        };
        if bits == 0 || bits > 64 {
            return 0;
        }
        if let Some(k) = self.const_u64(v, 4) {
            return k.trailing_zeros().min(bits);
        }
        let V::Inst(i) = v else { return 0 };
        let Some(depth) = depth.checked_sub(1) else {
            return 0;
        };
        let tz = |x: V| self.known_low_zeros(x, depth);
        match &self.insts[i as usize].op {
            Op::Bin(Bin::Shl, a, b) => match self.const_u64(*b, 4) {
                Some(s) if s < u64::from(bits) => tz(*a).saturating_add(s as u32).min(bits),
                _ => 0,
            },
            Op::Bin(Bin::And, a, b) => tz(*a).max(tz(*b)).min(bits),
            Op::Bin(Bin::Or | Bin::Xor | Bin::Add | Bin::Sub, a, b) => {
                tz(*a).min(tz(*b)).min(bits)
            }
            Op::Bin(Bin::Mul, a, b) => tz(*a).saturating_add(tz(*b)).min(bits),
            Op::Select(_, a, b) => tz(*a).min(tz(*b)).min(bits),
            Op::Cast(Cast::Trunc, a) => tz(*a).min(bits),
            Op::Cast(Cast::ZExt | Cast::SExt, a) => {
                let Some(src_bits) = self.int_bits(self.type_of(*a)) else {
                    return 0;
                };
                let t = tz(*a);
                if t >= src_bits { bits } else { t }
            }
            _ => 0,
        }
    }

    /// Canonical base of `lo` guaranteed to lie in the same 64 KiB page
    /// (`(lo >> 16) == (base >> 16)` unconditionally), peeling constant in-page
    /// `Or` offsets (`< 0x10000`) and proven-non-carrying aligned `Add` offsets.
    pub(crate) fn page_base(&self, mut lo: V, depth: u32) -> V {
        let mut remaining = depth;
        while remaining > 0 {
            remaining -= 1;
            let V::Inst(i) = lo else { break };
            match &self.insts[i as usize].op {
                Op::Bin(Bin::Or, a, b) => {
                    let next = match (self.const_u32(*a, 4), self.const_u32(*b, 4)) {
                        (Some(k), _) if k < 0x1_0000 => Some(*b),
                        (_, Some(k)) if k < 0x1_0000 => Some(*a),
                        _ => None,
                    };
                    let Some(base) = next else { break };
                    lo = base;
                }
                Op::Bin(Bin::Add, _, _) => {
                    // Collect chained constant addends `< 0x10000` and keep the
                    // deepest prefix whose total cannot carry past that base's
                    // trailing zeros (so `(base + 64) + 12` on a 64B-aligned
                    // `base` stops at `base + 64` rather than failing at `base`).
                    let mut cur = lo;
                    let mut sum: u64 = 0;
                    let mut best: Option<V> = None;
                    let mut steps = 0;
                    while steps < 8 {
                        let V::Inst(j) = cur else { break };
                        let Op::Bin(Bin::Add, a, b) = &self.insts[j as usize].op else {
                            break;
                        };
                        let pair = match (self.const_u32(*a, 4), self.const_u32(*b, 4)) {
                            (Some(k), _) if k < 0x1_0000 => Some((*b, u64::from(k))),
                            (_, Some(k)) if k < 0x1_0000 => Some((*a, u64::from(k))),
                            _ => None,
                        };
                        let Some((base, k)) = pair else { break };
                        sum += k;
                        cur = base;
                        steps += 1;
                        if sum < (1u64 << self.known_low_zeros(cur, 8).min(16)) {
                            best = Some(cur);
                        }
                    }
                    if let Some(base) = best {
                        lo = base;
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
        lo
    }

    #[cfg(test)]
    pub(crate) fn count_bin(&self, target: Bin) -> u32 {
        self.insts
            .iter()
            .filter(|inst| matches!(inst.op, Op::Bin(op, _, _) if op == target))
            .count() as u32
    }

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
    }

    /// If `v` is `xor(x, true)` or `xor(true, x)` on `i1`, returns `Some(x)`.
    fn is_bool_not(&self, v: V) -> Option<V> {
        let V::Inst(j) = v else { return None };
        let inst = &self.insts[j as usize];
        if self.int_bits(inst.ty) != Some(1) {
            return None;
        }
        let Op::Bin(Bin::Xor, a, b) = inst.op else {
            return None;
        };
        match (self.int_k(a), self.int_k(b)) {
            (None, Some((1, 1))) => Some(a),
            (Some((1, 1)), None) => Some(b),
            _ => None,
        }
    }

    fn negate_bool_in_place(&mut self, i: u32, x: V, changed: &mut bool) -> Option<V> {
        if let Some((1, k)) = self.int_k(x) {
            return Some(self.bool(k == 0));
        }
        if let Some(orig) = self.is_bool_not(x) {
            return Some(orig);
        }
        if let V::Inst(j) = x
            && let Op::Cmp(p, a, b) = self.insts[j as usize].op
            && (p <= pred::TRUE || (pred::EQ..=pred::SLE).contains(&p))
        {
            let opp = opposite(p);
            if opp == pred::FALSE {
                return Some(self.bool(false));
            }
            if opp == pred::TRUE {
                return Some(self.bool(true));
            }
            // Never emit `fcmp one` (`pred::ONE`): the AMD D3D12 driver
            // treats it as `une`.
            if opp != pred::ONE {
                self.insts[i as usize].op = Op::Cmp(opp, a, b);
                *changed = true;
                return None;
            }
        }
        let yes = self.bool(true);
        let already = matches!(
            self.insts[i as usize].op,
            Op::Bin(Bin::Xor, a, b) if (a == x && b == yes) || (a == yes && b == x)
        );
        if !already {
            self.insts[i as usize].op = Op::Bin(Bin::Xor, x, yes);
            *changed = true;
        }
        None
    }

    fn bin_with_const(&self, v: V, want: Bin) -> Option<(V, u64)> {
        let V::Inst(j) = v else { return None };
        let Op::Bin(op, a, b) = self.insts[j as usize].op else {
            return None;
        };
        if op != want {
            return None;
        }
        match (self.int_k(a), self.int_k(b)) {
            (None, Some((_, k))) => Some((a, k)),
            (Some((_, k)), None)
                if matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor) =>
            {
                Some((b, k))
            }
            _ => None,
        }
    }

    fn two_valued_int(&self, v: V, bits: u32) -> Option<(V, u64, u64)> {
        if bits == 1 && self.int_k(v).is_none() {
            return Some((v, 1, 0));
        }
        let V::Inst(j) = v else { return None };
        match self.insts[j as usize].op {
            Op::Select(c, t, f) => {
                let (_, k1) = self.int_k(t)?;
                let (_, k2) = self.int_k(f)?;
                Some((c, k1, k2))
            }
            Op::Cast(Cast::ZExt, b) if self.int_bits(self.type_of(b)) == Some(1) => {
                Some((b, 1, 0))
            }
            Op::Cast(Cast::SExt, b) if self.int_bits(self.type_of(b)) == Some(1) => {
                Some((b, mask(bits), 0))
            }
            _ => None,
        }
    }

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so).
    fn simplify(&mut self, i: u32, ext_fold: bool, changed: &mut bool) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        match self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                // Floats: `x + 0.0`, `x * 1.0` and the like are not `x` for
                // every `x` (a negative zero, a signalling NaN).
                let bits = self.int_bits(ty)?;
                let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                let all = mask(bits);
                if let (Some(x), Some(y)) = (ka, kb) {
                    // A shift by the width or more and a division by zero
                    // (or signed MIN / -1) have no defined result: left as they are.
                    let amount = u32::try_from(y).ok().filter(|&y| y < bits);
                    let r = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Shl => x << amount?,
                        Bin::LShr => x >> amount?,
                        Bin::AShr => (signed(bits, x) >> amount?) as u64,
                        Bin::UDiv if y != 0 => x / y,
                        Bin::SDiv
                            if ext_fold
                                && y != 0
                                && !(signed(bits, y) == -1 && x == (1u64 << (bits - 1))) =>
                        {
                            (signed(bits, x) / signed(bits, y)) as u64
                        }
                        Bin::URem if y != 0 => x % y,
                        _ => return None,
                    };
                    return Some(self.k(ty, bits, r));
                }
                match (op, ka, kb) {
                    (
                        Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                        _,
                        Some(0),
                    ) => return Some(a),
                    (Bin::Add | Bin::Or | Bin::Xor, Some(0), _) => return Some(b),
                    (Bin::Mul | Bin::UDiv, _, Some(1)) => return Some(a),
                    (Bin::SDiv, _, Some(1)) if ext_fold && bits > 1 => return Some(a),
                    (Bin::Mul, Some(1), _) => return Some(b),
                    (Bin::Mul | Bin::And, _, Some(0)) => return Some(b),
                    (Bin::Mul | Bin::And, Some(0), _) => return Some(a),
                    (Bin::URem, _, Some(1)) if ext_fold => return Some(self.k(ty, bits, 0)),
                    (Bin::And, _, Some(m)) if m == all => return Some(a),
                    (Bin::And, Some(m), _) if m == all => return Some(b),
                    (Bin::Or, _, Some(m)) if m == all => return Some(b),
                    (Bin::Or, Some(m), _) if m == all => return Some(a),
                    (Bin::And | Bin::Or, _, _) if a == b => return Some(a),
                    (Bin::Sub | Bin::Xor, _, _) if ext_fold && a == b => {
                        return Some(self.k(ty, bits, 0));
                    }
                    _ => {}
                }
                if !ext_fold {
                    return None;
                }
                match op {
                    Bin::Xor => {
                        if bits == 1 {
                            match (ka, kb) {
                                (None, Some(1)) => return self.negate_bool_in_place(i, a, changed),
                                (Some(1), None) => return self.negate_bool_in_place(i, b, changed),
                                _ => {}
                            }
                        }
                        let const_pair = match (ka, kb) {
                            (None, Some(c2)) => Some((a, c2)),
                            (Some(c2), None) => Some((b, c2)),
                            _ => None,
                        };
                        if let Some((other, c2)) = const_pair
                            && let Some((x, c1)) = self.bin_with_const(other, Bin::Xor)
                        {
                            let c = (c1 ^ c2) & all;
                            if c == 0 {
                                return Some(x);
                            }
                            let ck = self.k(ty, bits, c);
                            self.insts[i as usize].op = Op::Bin(Bin::Xor, x, ck);
                            *changed = true;
                            return None;
                        }
                        if let V::Inst(j) = a
                            && let Op::Bin(Bin::Xor, x, y) = self.insts[j as usize].op
                        {
                            if y == b {
                                return Some(x);
                            }
                            if x == b {
                                return Some(y);
                            }
                        }
                        if let V::Inst(j) = b
                            && let Op::Bin(Bin::Xor, x, y) = self.insts[j as usize].op
                        {
                            if y == a {
                                return Some(x);
                            }
                            if x == a {
                                return Some(y);
                            }
                        }
                        None
                    }
                    Bin::Add => {
                        let const_pair = match (ka, kb) {
                            (None, Some(c2)) => Some((a, c2)),
                            (Some(c2), None) => Some((b, c2)),
                            _ => None,
                        };
                        if let Some((other, c2)) = const_pair {
                            if let Some((x, c1)) = self.bin_with_const(other, Bin::Add) {
                                let c = c1.wrapping_add(c2) & all;
                                if c == 0 {
                                    return Some(x);
                                }
                                let ck = self.k(ty, bits, c);
                                self.insts[i as usize].op = Op::Bin(Bin::Add, x, ck);
                                *changed = true;
                                return None;
                            }
                            if let Some((x, c1)) = self.bin_with_const(other, Bin::Sub) {
                                let d = c2.wrapping_sub(c1) & all;
                                if d == 0 {
                                    return Some(x);
                                }
                                let dk = self.k(ty, bits, d);
                                self.insts[i as usize].op = Op::Bin(Bin::Add, x, dk);
                                *changed = true;
                                return None;
                            }
                        }
                        if let V::Inst(j) = a
                            && let Op::Bin(Bin::Sub, x, y) = self.insts[j as usize].op
                            && y == b
                        {
                            return Some(x);
                        }
                        if let V::Inst(j) = b
                            && let Op::Bin(Bin::Sub, x, y) = self.insts[j as usize].op
                            && y == a
                        {
                            return Some(x);
                        }
                        None
                    }
                    Bin::Sub => {
                        if let Some(c2) = kb {
                            if let Some((x, c1)) = self.bin_with_const(a, Bin::Sub) {
                                let c = c1.wrapping_add(c2) & all;
                                if c == 0 {
                                    return Some(x);
                                }
                                let ck = self.k(ty, bits, c);
                                self.insts[i as usize].op = Op::Bin(Bin::Sub, x, ck);
                                *changed = true;
                                return None;
                            }
                            if let Some((x, c1)) = self.bin_with_const(a, Bin::Add) {
                                let d = c1.wrapping_sub(c2) & all;
                                if d == 0 {
                                    return Some(x);
                                }
                                let dk = self.k(ty, bits, d);
                                self.insts[i as usize].op = Op::Bin(Bin::Add, x, dk);
                                *changed = true;
                                return None;
                            }
                        }
                        if let V::Inst(j) = a
                            && let Op::Bin(Bin::Add, x, y) = self.insts[j as usize].op
                        {
                            if y == b {
                                return Some(x);
                            }
                            if x == b {
                                return Some(y);
                            }
                        }
                        None
                    }
                    Bin::And => {
                        let const_pair = match (ka, kb) {
                            (None, Some(c2)) => Some((a, c2)),
                            (Some(c2), None) => Some((b, c2)),
                            _ => None,
                        };
                        if let Some((other, c2)) = const_pair {
                            if let Some((x, c1)) = self.bin_with_const(other, Bin::And) {
                                let c = c1 & c2;
                                if c == 0 {
                                    return Some(self.k(ty, bits, 0));
                                }
                                if c == c1 {
                                    return Some(other);
                                }
                                let ck = self.k(ty, bits, c);
                                self.insts[i as usize].op = Op::Bin(Bin::And, x, ck);
                                *changed = true;
                                return None;
                            }
                            if let V::Inst(z) = other
                                && let Op::Cast(Cast::ZExt, src) = self.insts[z as usize].op
                                && self.int_bits(self.type_of(src)) == Some(1)
                            {
                                return Some(if c2 & 1 != 0 {
                                    other
                                } else {
                                    self.k(ty, bits, 0)
                                });
                            }
                        }
                        None
                    }
                    Bin::Or => {
                        let const_pair = match (ka, kb) {
                            (None, Some(c2)) => Some((a, c2)),
                            (Some(c2), None) => Some((b, c2)),
                            _ => None,
                        };
                        if let Some((other, c2)) = const_pair
                            && let Some((x, c1)) = self.bin_with_const(other, Bin::Or)
                        {
                            let c = (c1 | c2) & all;
                            if c == all {
                                return Some(self.k(ty, bits, all));
                            }
                            if c == c1 {
                                return Some(other);
                            }
                            let ck = self.k(ty, bits, c);
                            self.insts[i as usize].op = Op::Bin(Bin::Or, x, ck);
                            *changed = true;
                            return None;
                        }
                        None
                    }
                    Bin::Shl | Bin::LShr | Bin::AShr => {
                        if let Some(c2) = kb
                            && c2 < u64::from(bits)
                            && let Some((x, c1)) = self.bin_with_const(a, op)
                            && c1 < u64::from(bits)
                            && let Some(sum) = c1.checked_add(c2)
                        {
                            if sum < u64::from(bits) {
                                let sk = self.k(ty, bits, sum);
                                self.insts[i as usize].op = Op::Bin(op, x, sk);
                                *changed = true;
                                return None;
                            }
                            if matches!(op, Bin::Shl | Bin::LShr) {
                                return Some(self.k(ty, bits, 0));
                            }
                            let max_s = u64::from(bits - 1);
                            if c1 == max_s {
                                return Some(a);
                            }
                            let sk = self.k(ty, bits, max_s);
                            self.insts[i as usize].op = Op::Bin(Bin::AShr, x, sk);
                            *changed = true;
                            return None;
                        }
                        None
                    }
                    Bin::Mul => {
                        let pow2 = match (ka, kb) {
                            (None, Some(c)) if c > 1 && c.is_power_of_two() => Some((a, c)),
                            (Some(c), None) if c > 1 && c.is_power_of_two() => Some((b, c)),
                            _ => None,
                        };
                        if let Some((x, c)) = pow2 {
                            let sh = self.k(ty, bits, u64::from(c.trailing_zeros()));
                            self.insts[i as usize].op = Op::Bin(Bin::Shl, x, sh);
                            *changed = true;
                        }
                        None
                    }
                    Bin::UDiv => {
                        if let Some(c) = kb
                            && c > 1
                            && c.is_power_of_two()
                        {
                            let sh = self.k(ty, bits, u64::from(c.trailing_zeros()));
                            self.insts[i as usize].op = Op::Bin(Bin::LShr, a, sh);
                            *changed = true;
                        }
                        None
                    }
                    Bin::URem => {
                        if let Some(c) = kb
                            && c > 1
                            && c.is_power_of_two()
                        {
                            let m = self.k(ty, bits, c - 1);
                            self.insts[i as usize].op = Op::Bin(Bin::And, a, m);
                            *changed = true;
                        }
                        None
                    }
                    _ => None,
                }
            }
            Op::Cmp(p, a, b) if p <= pred::TRUE => {
                if ext_fold {
                    if p == pred::FALSE {
                        return Some(self.bool(false));
                    }
                    if p == pred::TRUE {
                        return Some(self.bool(true));
                    }
                }
                // Two float constants compare one way (`v_mul_legacy` asks
                // whether its constant factor is zero).
                let (V::Const(x), V::Const(y)) = (a, b) else {
                    return None;
                };
                let (Const::Float(x), Const::Float(y)) =
                    (&self.consts[x as usize].1, &self.consts[y as usize].1)
                else {
                    return None;
                };
                let (x, y) = (f32::from_bits(*x), f32::from_bits(*y));
                let unordered = x.is_nan() || y.is_nan();
                // Bits 0-2 of a predicate: equal, greater, less; bit 3:
                // or unordered.
                let holds = if unordered {
                    p & 8 != 0
                } else {
                    (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                };
                Some(self.bool(holds))
            }
            Op::Cmp(p, a, b) => {
                if !(pred::EQ..=pred::SLE).contains(&p) {
                    return None;
                }
                let holds = |x: u64, y: u64, bits: u32| {
                    let (sx, sy) = (signed(bits, x), signed(bits, y));
                    match p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IUGT => x > y,
                        pred::IUGE => x >= y,
                        pred::IULT => x < y,
                        pred::IULE => x <= y,
                        pred::SGT => sx > sy,
                        pred::SGE => sx >= sy,
                        pred::SLT => sx < sy,
                        _ => sx <= sy,
                    }
                };
                if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.bool(holds(x, y, bits)));
                }
                if a == b {
                    return Some(self.bool(holds(0, 0, 32)));
                }
                if self.int_k(b).is_some_and(|(_, k)| k == 0) {
                    if p == pred::IULT {
                        return Some(self.bool(false));
                    }
                    if p == pred::IUGE {
                        return Some(self.bool(true));
                    }
                }
                if self.int_k(a).is_some_and(|(_, k)| k == 0) {
                    if p == pred::IUGT {
                        return Some(self.bool(false));
                    }
                    if p == pred::IULE {
                        return Some(self.bool(true));
                    }
                }
                if !ext_fold {
                    // A bit widened and tested again is the bit.
                    if p == pred::NE
                        && self.int_k(b).is_some_and(|k| k.1 == 0)
                        && let V::Inst(z) = a
                        && let Op::Cast(Cast::ZExt, x) = self.insts[z as usize].op
                        && self.type_of(x) == ty
                    {
                        return Some(x);
                    }
                    return None;
                }
                let reduced = if let Some((bits, k)) = self.int_k(b)
                    && let Some((c, k1, k2)) = self.two_valued_int(a, bits)
                {
                    Some((c, holds(k1, k, bits), holds(k2, k, bits)))
                } else if let Some((bits, k)) = self.int_k(a)
                    && let Some((c, k1, k2)) = self.two_valued_int(b, bits)
                {
                    Some((c, holds(k, k1, bits), holds(k, k2, bits)))
                } else {
                    None
                };
                if let Some((c, wt, wf)) = reduced {
                    return match (wt, wf) {
                        (true, true) => Some(self.bool(true)),
                        (false, false) => Some(self.bool(false)),
                        (true, false) => Some(c),
                        (false, true) => self.negate_bool_in_place(i, c, changed),
                    };
                }
                None
            }
            Op::Select(mut c, mut t, mut f) => {
                let mut inner = false;
                if ext_fold {
                    while let Some(not_c) = self.is_bool_not(c) {
                        c = not_c;
                        std::mem::swap(&mut t, &mut f);
                        inner = true;
                    }
                }
                if let Some((_, c)) = self.int_k(c) {
                    return Some(if c != 0 { t } else { f });
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
                while let V::Inst(x) = t
                    && let Op::Select(c2, t2, _) = self.insts[x as usize].op
                    && c2 == c
                {
                    (t, inner) = (t2, true);
                }
                while let V::Inst(x) = f
                    && let Op::Select(c2, _, f2) = self.insts[x as usize].op
                    && c2 == c
                {
                    (f, inner) = (f2, true);
                }
                if t == f {
                    return Some(t);
                }
                if self.int_bits(ty) == Some(1) {
                    if !ext_fold {
                        if self.int_k(t).is_some_and(|k| k.1 == 1)
                            && self.int_k(f).is_some_and(|k| k.1 == 0)
                        {
                            return Some(c);
                        }
                    } else {
                        let (kt, kf) = (self.int_k(t).map(|k| k.1), self.int_k(f).map(|k| k.1));
                        match (kt, kf) {
                            (Some(1), Some(0)) => return Some(c),
                            (Some(0), Some(1)) => return self.negate_bool_in_place(i, c, changed),
                            (Some(1), _) => {
                                if f == c {
                                    return Some(c);
                                }
                                self.insts[i as usize].op = Op::Bin(Bin::Or, c, f);
                                *changed = true;
                                return None;
                            }
                            (_, Some(0)) => {
                                if t == c {
                                    return Some(c);
                                }
                                self.insts[i as usize].op = Op::Bin(Bin::And, c, t);
                                *changed = true;
                                return None;
                            }
                            _ => {}
                        }
                        if t == c {
                            self.insts[i as usize].op = Op::Bin(Bin::Or, c, f);
                            *changed = true;
                            return None;
                        }
                        if f == c {
                            self.insts[i as usize].op = Op::Bin(Bin::And, c, t);
                            *changed = true;
                            return None;
                        }
                        if self.is_bool_not(t) == Some(f) {
                            self.insts[i as usize].op = Op::Bin(Bin::Xor, c, f);
                            *changed = true;
                            return None;
                        }
                    }
                } else if ext_fold
                    && self.types[ty.0 as usize] == TypeDef::Float
                    && let Some(asked) = self.legacy_guard_asked(c)
                {
                    // Post-FOLD legacy_mul guard elimination: `select(asked == 0.0, 0.0, a * b)`
                    // collapses to `a * b` once operands prove finite/non-zero after FOLD/FACTS.
                    if self.float_k(t) == Some(0.0)
                        && let V::Inst(fi) = f
                        && let Op::Bin(Bin::Mul, a, b) = self.insts[fi as usize].op
                        && self.matches_legacy_asked(asked, a, b)
                        && (a == b
                            || (self.bounded(a, 12).is_some() && self.bounded(b, 12).is_some())
                            || self.float_k(a).is_some_and(|k| k != 0.0 && k.is_finite())
                            || self.float_k(b).is_some_and(|k| k != 0.0 && k.is_finite()))
                    {
                        return Some(f);
                    }
                    // Post-FOLD legacy_fmad guard elimination: `select(asked == 0.0, 0.0 + add_c, fmad(a, b, add_c))`.
                    if let V::Inst(ti) = t
                        && let Op::Bin(Bin::Add, z0, z1) = self.insts[ti as usize].op
                        && let Some(add_c) = if self.float_k(z0) == Some(0.0) {
                            Some(z1)
                        } else if self.float_k(z1) == Some(0.0) {
                            Some(z0)
                        } else {
                            None
                        }
                        && let V::Inst(fi) = f
                        && let Op::Call(f_id, args) = &self.insts[fi as usize].op
                        && self.funcs[*f_id as usize].name == "dx.op.tertiary.f32"
                        && args.len() == 4
                        && self.int_k(args[0]) == Some((32, 46))
                        && args[3] == add_c
                        && self.matches_legacy_asked(asked, args[1], args[2])
                        && (args[1] == args[2]
                            || (self.bounded(args[1], 12).is_some()
                                && self.bounded(args[2], 12).is_some())
                            || self.float_k(args[1]).is_some_and(f32::is_normal)
                            || self.float_k(args[2]).is_some_and(f32::is_normal))
                    {
                        return Some(f);
                    }
                }
                if inner {
                    self.insts[i as usize].op = Op::Select(c, t, f);
                    *changed = true;
                }
                None
            }
            Op::Cast(op, x) => {
                let from = self.type_of(x);
                let through = match x {
                    V::Inst(y) => match self.insts[y as usize].op {
                        Op::Cast(op2, z) => Some((op2, z)),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    Cast::Bitcast => {
                        if from == ty {
                            return Some(x);
                        }
                        // There and back: the bits are the same.
                        if let Some((Cast::Bitcast, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        let V::Const(c) = x else { return None };
                        let to_float = matches!(self.types[ty.0 as usize], TypeDef::Float);
                        match self.consts[c as usize].1 {
                            Const::Int(bits) if to_float && self.int_bits(from) == Some(32) => {
                                Some(self.f32(bits as u32))
                            }
                            Const::Float(bits) if self.int_bits(ty) == Some(32) => {
                                Some(self.int_const(ty, i64::from(bits as i32)))
                            }
                            _ => None,
                        }
                    }
                    Cast::ZExt | Cast::SExt | Cast::Trunc => {
                        let to = self.int_bits(ty)?;
                        if let Some((bits, k)) = self.int_k(x) {
                            let k = if op == Cast::SExt {
                                signed(bits, k) as u64
                            } else {
                                k
                            };
                            return Some(self.k(ty, to, k));
                        }
                        // Widened and narrowed again.
                        if op == Cast::Trunc
                            && let Some((Cast::ZExt | Cast::SExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        None
                    }
                    _ => None,
                }
            }
            Op::Call(f, ref args) => {
                // Constant-fold `dx.op.unary.i32(30, k)` (`Bfrev(k)` -> `k.reverse_bits()`).
                if self.int_bits(ty) == Some(32)
                    && args.len() == 2
                    && self.funcs[f as usize].name == "dx.op.unary.i32"
                    && self.int_k(args[0]) == Some((32, 30))
                    && let Some((32, x)) = self.int_k(args[1])
                {
                    return Some(self.k(ty, 32, u64::from((x as u32).reverse_bits())));
                }
                None
            }
            _ => None,
        }
    }

    fn is_scalar_ty(&self, ty: Ty) -> bool {
        matches!(
            self.types[ty.0 as usize],
            TypeDef::Int(_) | TypeDef::Float | TypeDef::Double | TypeDef::Ptr(..)
        )
    }

    fn trace_ptr(&self, mut v: V, escaped: &[bool]) -> (PtrRoot, PtrPath) {
        let mut hops: Vec<(Ty, Ty, Vec<V>)> = Vec::new();
        for _ in 0..=self.insts.len() {
            match v {
                V::Global(g) => {
                    let global = &self.globals[g as usize];
                    let root = if global.constant {
                        PtrRoot::ConstGlobal(g)
                    } else if escaped.get(g as usize).copied().unwrap_or(true) {
                        PtrRoot::Unknown
                    } else if global.space == 0 {
                        PtrRoot::PrivateGlobal(g)
                    } else if global.space == 3 {
                        PtrRoot::SharedGlobal(g)
                    } else {
                        PtrRoot::Unknown
                    };
                    let mut cur_ty = global.ty;
                    let g_space = global.space;
                    let mut path: Vec<u64> = Vec::new();
                    let mut parent_array_len: Option<u32> = None;
                    for (gep_ty, res_ty, idx) in hops.into_iter().rev() {
                        if gep_ty != cur_ty || idx.is_empty() {
                            return (root, PtrPath::Dynamic);
                        }
                        let mut consts = Vec::with_capacity(idx.len());
                        for ix in idx {
                            let Some((bits, k)) = self.int_k(ix) else {
                                return (root, PtrPath::Dynamic);
                            };
                            if bits == 0 {
                                return (root, PtrPath::Dynamic);
                            }
                            consts.push(signed(bits, k));
                        }
                        let s0 = consts[0];
                        if s0 != 0 {
                            let (Some(len), Some(last)) = (parent_array_len, path.last_mut())
                            else {
                                return (root, PtrPath::Dynamic);
                            };
                            let next = i128::from(*last) + i128::from(s0);
                            if next < 0 || next >= i128::from(len) {
                                return (root, PtrPath::Dynamic);
                            }
                            *last = next as u64;
                        }
                        for &s in &consts[1..] {
                            if s < 0 {
                                return (root, PtrPath::Dynamic);
                            }
                            match &self.types[cur_ty.0 as usize] {
                                TypeDef::Array(len, elem) if (s as u64) < u64::from(*len) => {
                                    path.push(s as u64);
                                    parent_array_len = Some(*len);
                                    cur_ty = *elem;
                                }
                                TypeDef::Struct(_, fields) if (s as u64) < fields.len() as u64 => {
                                    path.push(s as u64);
                                    parent_array_len = None;
                                    cur_ty = fields[s as usize];
                                }
                                _ => return (root, PtrPath::Dynamic),
                            }
                        }
                        if !matches!(
                            self.types[res_ty.0 as usize],
                            TypeDef::Ptr(pt, sp) if pt == cur_ty && sp == g_space
                        ) {
                            return (root, PtrPath::Dynamic);
                        }
                    }
                    if !self.is_scalar_ty(cur_ty) {
                        return (root, PtrPath::Dynamic);
                    }
                    return (root, PtrPath::Const(cur_ty, path));
                }
                V::Inst(id) => {
                    let inst = &self.insts[id as usize];
                    let Op::Gep(gep_ty, base, idx) = &inst.op else {
                        return (PtrRoot::Unknown, PtrPath::Dynamic);
                    };
                    hops.push((*gep_ty, inst.ty, idx.clone()));
                    v = *base;
                }
                _ => return (PtrRoot::Unknown, PtrPath::Dynamic),
            }
        }
        (PtrRoot::Unknown, PtrPath::Dynamic)
    }

    fn escaped_globals(&self, order: &[usize]) -> Vec<bool> {
        let mut escaped = vec![false; self.globals.len()];
        if escaped.is_empty() {
            return escaped;
        }
        let mut gep_root: Vec<Option<u32>> = vec![None; self.insts.len()];
        let root_of = |gep_root: &[Option<u32>], v: V| match v {
            V::Global(g) => Some(g),
            V::Inst(i) => gep_root[i as usize],
            _ => None,
        };
        for &b in order {
            for &i in &self.blocks[b].body {
                if let Op::Gep(_, base, _) = self.insts[i as usize].op {
                    gep_root[i as usize] = root_of(&gep_root, base);
                }
            }
        }
        let mark = |escaped: &mut [bool], gep_root: &[Option<u32>], v: V| {
            if let Some(g) = root_of(gep_root, v) {
                escaped[g as usize] = true;
            }
        };
        for &b in order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                match &self.insts[i as usize].op {
                    Op::Gep(_, _, idx) => {
                        for &ix in idx {
                            mark(&mut escaped, &gep_root, ix);
                        }
                    }
                    Op::Load(_) => {}
                    Op::Store(_, val) | Op::AtomicRmw(_, _, val) => {
                        mark(&mut escaped, &gep_root, *val);
                    }
                    Op::CmpXchg(_, exp, new) => {
                        mark(&mut escaped, &gep_root, *exp);
                        mark(&mut escaped, &gep_root, *new);
                    }
                    other => {
                        for_each_operand(other, |v| mark(&mut escaped, &gep_root, v));
                    }
                }
            }
        }
        escaped
    }

    fn is_in_bounds_const_global_ptr(&self, p: V, val_ty: Ty) -> bool {
        matches!(
            self.trace_ptr(p, &[]),
            (PtrRoot::ConstGlobal(_), PtrPath::Const(leaf_ty, _)) if leaf_ty == val_ty
        )
    }

    /// Whether `handle` is an annotated `createHandleFromBinding` for one of
    /// the host's immutable metadata root SRVs (`SLOT_STRIDES`,
    /// `SLOT_TABLE_STRIDES`, `SLOT_MEMORY`, or `SLOT_MEMORY_VAS` in `ROOT_CBV_SPACE`).
    fn is_pure_metadata_srv_handle(&self, mut handle: V) -> bool {
        use super::super::shader::{
            ROOT_CBV_SPACE, SLOT_MEMORY, SLOT_MEMORY_VAS, SLOT_STRIDES, SLOT_TABLE_STRIDES,
        };
        for _ in 0..4 {
            let V::Inst(id) = handle else {
                return false;
            };
            let Op::Call(f, args) = &self.insts[id as usize].op else {
                return false;
            };
            match self.funcs[*f as usize].name.as_str() {
                "dx.op.annotateHandle" if args.len() >= 2 => {
                    handle = args[1];
                }
                "dx.op.createHandleFromBinding" if args.len() >= 2 => {
                    let V::Const(ci) = args[1] else {
                        return false;
                    };
                    let Const::Aggregate(fields) = &self.consts[ci as usize].1 else {
                        return false;
                    };
                    if fields.len() != 4 {
                        return false;
                    }
                    let c_u32 = |id: u32| match self.consts[id as usize].1 {
                        Const::Int(v) => Some(v as u32),
                        _ => None,
                    };
                    let (Some(lo), Some(hi), Some(space), Some(kind)) = (
                        c_u32(fields[0]),
                        c_u32(fields[1]),
                        c_u32(fields[2]),
                        c_u32(fields[3]),
                    ) else {
                        return false;
                    };
                    return kind == 0
                        && space == ROOT_CBV_SPACE
                        && lo == hi
                        && matches!(
                            lo as u8,
                            SLOT_STRIDES | SLOT_TABLE_STRIDES | SLOT_MEMORY | SLOT_MEMORY_VAS
                        );
                }
                _ => return false,
            }
        }
        false
    }

    /// What kind of instruction `i` is for merging.
    fn class(&self, effects: &[Effect], i: u32, deep_gep: bool) -> Effect {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => Effect::Pure,
            Op::Load(p) => {
                // A constant table reads the same whatever is stored.
                if deep_gep {
                    let mut cur = *p;
                    for _ in 0..=self.insts.len() {
                        match cur {
                            V::Global(g) if self.globals[g as usize].constant => {
                                return Effect::Pure;
                            }
                            V::Inst(g) => match &self.insts[g as usize].op {
                                Op::Gep(_, base, _) => cur = *base,
                                _ => break,
                            },
                            _ => break,
                        }
                    }
                    Effect::Reads
                } else {
                    let base = match *p {
                        V::Inst(g) => match &self.insts[g as usize].op {
                            Op::Gep(_, base, _) => *base,
                            _ => *p,
                        },
                        _ => *p,
                    };
                    match base {
                        V::Global(g) if self.globals[g as usize].constant => Effect::Pure,
                        _ => Effect::Reads,
                    }
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            Op::Phi(_) => Effect::Lanes,
            Op::Call(f, args) => {
                if effects[*f as usize] == Effect::Reads
                    && self.funcs[*f as usize].name.starts_with("dx.op.rawBufferLoad")
                    && args.len() >= 2
                    && self.is_pure_metadata_srv_handle(args[1])
                {
                    Effect::Pure
                } else {
                    effects[*f as usize]
                }
            }
        }
    }

    fn key(&self, i: u32, ext_fold: bool) -> Option<Key> {
        let inst = &self.insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                // Integer sums, products and bit operations whichever way
                // round; float ones as written (which NaN an operation of
                // two NaNs gives is the hardware's choice by operand).
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && self.int_bits(inst.ty).is_some();
                let (a, b) = if commutes && b < a {
                    (*b, *a)
                } else {
                    (*a, *b)
                };
                Key::Bin(*op as u8, inst.flags, a, b)
            }
            Op::Cast(op, v) => Key::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => {
                if ext_fold {
                    let (cp, ca, cb) = canonical_cmp(*p, *a, *b);
                    Key::Cmp(cp, ca, cb)
                } else {
                    Key::Cmp(*p, *a, *b)
                }
            }
            Op::Select(c, t, f) => Key::Select(*c, *t, *f),
            Op::Extract(a, n) => Key::Extract(*a, *n),
            // Keep size queries in place to prevent amdxc64 RDNA 4 crash.
            Op::Call(f, _) if self.funcs[*f as usize].name == "dx.op.getDimensions" => return None,
            Op::Call(f, args) => Key::Call(*f, args.clone()),
            Op::Gep(ty, p, idx) => Key::Gep(*ty, *p, idx.clone()),
            Op::Load(p) => Key::Load(*p),
            _ => return None,
        })
    }

    /// [`FOLD`], [`EXT_FOLD`], [`REUSE`], [`FACTS`], [`LOADS`], [`MEM_FWD`]
    /// and [`BARRIERS`]: one walk over the dominator tree. Returns whether
    /// anything changed.
    fn merge(&mut self, passes: u32) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let ext_fold = passes & EXT_FOLD != 0;
        let mem_fwd = passes & MEM_FWD != 0;
        let barriers_on = passes & BARRIERS != 0;
        let effects = self.effects();
        let tree = self.dominator_tree();
        let escaped = if mem_fwd || barriers_on {
            self.escaped_globals(&tree.order)
        } else {
            Vec::new()
        };
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        if passes & (FOLD | EXT_FOLD) != 0 {
            let mut again = true;
            while again {
                again = false;
                for &b in &tree.order {
                    for &p in &self.blocks[b].phis {
                        if repl[p as usize].is_some() {
                            continue;
                        }
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            continue;
                        };
                        let mut one = None;
                        let mut same = true;
                        for &(v, _) in incoming {
                            let v = resolve(&repl, v);
                            if v == V::Inst(p) {
                                continue;
                            }
                            match one {
                                None => one = Some(v),
                                Some(o) if o == v => {}
                                Some(_) => same = false,
                            }
                        }
                        if let (true, Some(v)) = (same, one) {
                            repl[p as usize] = Some(v);
                            again = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        // The values every path to the block being walked has computed
        // (those of the blocks above it in the tree, and its own so far).
        let mut known: HashMap<Key, V> = HashMap::new();
        // Base `LOADS` path (when `MEM_FWD` is off): block reads since last store.
        let mut read: HashMap<Key, V> = HashMap::new();
        let mut read_mem: HashMap<Key, V> = HashMap::new();
        let mut read_lanes: HashMap<Key, V> = HashMap::new();
        let mut shared_const: HashMap<(u32, Vec<u64>), V> = HashMap::new();
        let mut shared_dyn: HashMap<(u32, V, Ty), V> = HashMap::new();
        let mut unknown_loads: HashMap<V, V> = HashMap::new();
        let mut pending_const_stores: HashMap<(u32, Vec<u64>), usize> = HashMap::new();
        let mut pending_dyn_stores: HashMap<(u32, V, Ty), usize> = HashMap::new();
        let mut exit_private: Vec<Option<PrivateVals>> = if mem_fwd {
            vec![None; self.blocks.len()]
        } else {
            Vec::new()
        };
        let mut facts = Facts::default();
        let (yes, no) = (self.bool(true), self.bool(false));
        enum Step {
            Enter(usize),
            Leave(usize, Vec<Key>, Learned),
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(b, keys, learned) => {
                    for k in keys {
                        known.remove(&k);
                    }
                    for v in learned.bits {
                        facts.bits.remove(&v);
                    }
                    for k in learned.compares {
                        facts.compares.remove(&k);
                    }
                    if mem_fwd {
                        exit_private[b] = None;
                    }
                    continue;
                }
            };
            let mut added = Vec::new();
            // Reached from one block alone, by one side of its branch: the
            // condition is that side's, here and in every block below.
            let mut learned = Learned::default();
            if passes & FACTS != 0
                && let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.learn(
                    &repl,
                    resolve(&repl, c),
                    b == t,
                    &mut facts,
                    &mut learned,
                    8,
                    ext_fold,
                );
            }
            let known_bit = |facts: &Facts, v: V| match facts.bits.get(&v) {
                Some(true) => yes,
                Some(false) => no,
                None => v,
            };
            read.clear();
            let mut priv_vals = if mem_fwd {
                read_mem.clear();
                read_lanes.clear();
                shared_const.clear();
                shared_dyn.clear();
                unknown_loads.clear();
                pending_const_stores.clear();
                pending_dyn_stores.clear();
                if let [p] = tree.preds[b][..] {
                    exit_private[p].clone().unwrap_or_default()
                } else {
                    PrivateVals::default()
                }
            } else {
                PrivateVals::default()
            };
            let mut barriers = BarrierState::default();
            let mut dropped_kept = false;
            // Two joins of the same values from the same blocks are one.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                let mut joins: HashMap<Vec<(usize, V)>, V> = HashMap::new();
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    let mut key: Vec<(usize, V)> = incoming
                        .iter()
                        .map(|&(v, from)| (from, resolve(&repl, v)))
                        .collect();
                    key.sort();
                    // The type too: an undefined value of one type is not
                    // that of another.
                    key.push((ty.0 as usize, V::Global(u32::MAX)));
                    match joins.get(&key) {
                        Some(&first) => {
                            repl[p as usize] = Some(first);
                            changed = true;
                        }
                        None => {
                            joins.insert(key, V::Inst(p));
                        }
                    }
                }
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            for i in body {
                map_operands(&mut self.insts[i as usize].op, |v| {
                    let v = resolve(&repl, v);
                    let bit = known_bit(&facts, v);
                    changed |= bit != v;
                    bit
                });
                if let Op::Cmp(p, x, y) = self.insts[i as usize].op {
                    let lookup = if ext_fold {
                        canonical_cmp(p, x, y)
                    } else {
                        (p, x, y)
                    };
                    if let Some(&holds) = facts.compares.get(&lookup) {
                        repl[i as usize] = Some(if holds { yes } else { no });
                        changed = true;
                        continue;
                    }
                }
                if passes & (FOLD | EXT_FOLD) != 0
                    && let Some(v) = self.simplify(i, ext_fold, &mut changed)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                if ext_fold
                    && passes & FACTS != 0
                    && let Op::Cmp(p, x, y) = self.insts[i as usize].op
                    && let Some(&holds) = facts.compares.get(&canonical_cmp(p, x, y))
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    continue;
                }
                let class = self.class(&effects, i, passes & (MEM_FWD | LICM | SPEC_LICM) != 0);
                if passes & REUSE != 0
                    && class == Effect::Pure
                    && let Some(key) = self.key(i, ext_fold)
                {
                    if let Some(&first) = known.get(&key) {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    known.insert(key.clone(), V::Inst(i));
                    added.push(key);
                }
                if !mem_fwd {
                    if passes & LOADS != 0
                        && matches!(class, Effect::Reads | Effect::Lanes)
                        && let Some(key) = self.key(i, ext_fold)
                    {
                        if let Some(&first) = read.get(&key) {
                            repl[i as usize] = Some(first);
                            changed = true;
                            continue;
                        }
                        read.insert(key, V::Inst(i));
                    }
                    if class == Effect::Writes {
                        read.clear();
                    }
                    if barriers_on {
                        match self.insts[i as usize].op.clone() {
                            Op::Load(_) if class == Effect::Pure => {
                                barriers.on_load(PtrRoot::ConstGlobal(0));
                            }
                            Op::Load(ptr) => {
                                let (root, _) = self.trace_ptr(ptr, &escaped);
                                barriers.on_load(root);
                            }
                            Op::Store(..)
                            | Op::AtomicRmw(..)
                            | Op::CmpXchg(..)
                            | Op::Phi(_) => barriers.reset(),
                            Op::Call(f, args) => match class {
                                Effect::Reads | Effect::Lanes => barriers.reset(),
                                Effect::Pure => {
                                    if self.funcs[f as usize].attr != Some(Attr::ReadNone) {
                                        barriers.reset();
                                    }
                                }
                                Effect::Writes => match write_kind(&self.funcs[f as usize]) {
                                    WriteKind::Barrier => {
                                        let mode = if args.len() == 2
                                            && self.int_k(args[0]).is_some_and(|(_, op)| op == 80)
                                        {
                                            self.int_k(args[1]).map(|(_, m)| m)
                                        } else {
                                            None
                                        };
                                        if self.is_void(self.insts[i as usize].ty) {
                                            if barriers.on_barrier(
                                                mode,
                                                &mut kept,
                                                &mut dropped_kept,
                                                &mut changed,
                                            ) {
                                                continue;
                                            }
                                        } else {
                                            barriers.reset();
                                        }
                                    }
                                    WriteKind::OutputOnly => barriers.on_non_lds_sink_store(),
                                    WriteKind::ResourceMemory => {
                                        let name = self.funcs[f as usize]
                                            .name
                                            .strip_prefix("dx.op.")
                                            .unwrap_or(&self.funcs[f as usize].name);
                                        if name.starts_with("atomic") {
                                            barriers.reset();
                                        } else {
                                            barriers.on_non_lds_sink_store();
                                        }
                                    }
                                    WriteKind::All => barriers.reset(),
                                },
                            },
                            _ => {}
                        }
                    }
                } else {
                    match self.insts[i as usize].op.clone() {
                        Op::Load(_) if class == Effect::Pure => {
                            barriers.on_load(PtrRoot::ConstGlobal(0));
                        }
                        Op::Load(ptr) => {
                            let val_ty = self.insts[i as usize].ty;
                            let (root, raw_path) = self.trace_ptr(ptr, &escaped);
                            let path = match raw_path {
                                PtrPath::Const(leaf_ty, cp) if leaf_ty == val_ty => {
                                    PtrPath::Const(leaf_ty, cp)
                                }
                                _ => PtrPath::Dynamic,
                            };
                            match root {
                                PtrRoot::PrivateGlobal(g) => {
                                    let hit = match &path {
                                        PtrPath::Const(_, cp) => {
                                            priv_vals.const_vals.get(&(g, cp.clone())).copied()
                                        }
                                        PtrPath::Dynamic => {
                                            priv_vals.dyn_vals.get(&(g, ptr, val_ty)).copied()
                                        }
                                    };
                                    if let Some(v) = hit {
                                        repl[i as usize] = Some(v);
                                        changed = true;
                                        continue;
                                    }
                                    match path {
                                        PtrPath::Const(_, cp) => {
                                            pending_const_stores
                                                .retain(|(pg, pp), _| !(*pg == g && *pp == cp));
                                            pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                            priv_vals.const_vals.insert((g, cp), V::Inst(i));
                                        }
                                        PtrPath::Dynamic => {
                                            pending_const_stores.retain(|(pg, _), _| *pg != g);
                                            pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                            priv_vals
                                                .dyn_vals
                                                .insert((g, ptr, val_ty), V::Inst(i));
                                        }
                                    }
                                }
                                PtrRoot::SharedGlobal(g) => {
                                    let hit = match &path {
                                        PtrPath::Const(_, cp) => {
                                            shared_const.get(&(g, cp.clone())).copied()
                                        }
                                        PtrPath::Dynamic => {
                                            shared_dyn.get(&(g, ptr, val_ty)).copied()
                                        }
                                    };
                                    if let Some(v) = hit {
                                        repl[i as usize] = Some(v);
                                        changed = true;
                                        continue;
                                    }
                                    match path {
                                        PtrPath::Const(_, cp) => {
                                            pending_const_stores
                                                .retain(|(pg, pp), _| !(*pg == g && *pp == cp));
                                            pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                            shared_const.insert((g, cp), V::Inst(i));
                                        }
                                        PtrPath::Dynamic => {
                                            pending_const_stores.retain(|(pg, _), _| *pg != g);
                                            pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                            shared_dyn.insert((g, ptr, val_ty), V::Inst(i));
                                        }
                                    }
                                }
                                PtrRoot::Unknown => {
                                    if let Some(&first) = unknown_loads.get(&ptr)
                                        && self.type_of(first) == val_ty
                                    {
                                        repl[i as usize] = Some(first);
                                        changed = true;
                                        continue;
                                    }
                                    unknown_loads.insert(ptr, V::Inst(i));
                                }
                                PtrRoot::ConstGlobal(_) => {}
                            }
                            barriers.on_load(root);
                        }
                        Op::Store(ptr, val) => {
                            let val_ty = self.type_of(val);
                            let (root, raw_path) = self.trace_ptr(ptr, &escaped);
                            let path = match raw_path {
                                PtrPath::Const(leaf_ty, cp) if leaf_ty == val_ty => {
                                    PtrPath::Const(leaf_ty, cp)
                                }
                                _ => PtrPath::Dynamic,
                            };
                            match root {
                                PtrRoot::PrivateGlobal(g) => match path {
                                    PtrPath::Const(_, cp) => {
                                        let slot = (g, cp);
                                        if priv_vals.const_vals.get(&slot) == Some(&val) {
                                            changed = true;
                                            continue;
                                        }
                                        if let Some(prev) = pending_const_stores.remove(&slot) {
                                            kept[prev] = u32::MAX;
                                            dropped_kept = true;
                                            changed = true;
                                        }
                                        priv_vals.dyn_vals.retain(|(pg, _, _), _| *pg != g);
                                        pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                        priv_vals.const_vals.insert(slot.clone(), val);
                                        let pos = kept.len();
                                        kept.push(i);
                                        pending_const_stores.insert(slot, pos);
                                        barriers.reset();
                                        continue;
                                    }
                                    PtrPath::Dynamic => {
                                        let slot = (g, ptr, val_ty);
                                        if priv_vals.dyn_vals.get(&slot) == Some(&val) {
                                            changed = true;
                                            continue;
                                        }
                                        if let Some(prev) = pending_dyn_stores.remove(&slot) {
                                            kept[prev] = u32::MAX;
                                            dropped_kept = true;
                                            changed = true;
                                        }
                                        pending_const_stores.retain(|(pg, _), _| *pg != g);
                                        pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                        priv_vals.const_vals.retain(|(pg, _), _| *pg != g);
                                        priv_vals.dyn_vals.retain(|(pg, _, _), _| *pg != g);
                                        priv_vals.dyn_vals.insert(slot, val);
                                        let pos = kept.len();
                                        kept.push(i);
                                        pending_dyn_stores.insert(slot, pos);
                                        barriers.reset();
                                        continue;
                                    }
                                },
                                PtrRoot::SharedGlobal(g) => match path {
                                    PtrPath::Const(_, cp) => {
                                        let slot = (g, cp);
                                        if let Some(prev) = pending_const_stores.remove(&slot) {
                                            kept[prev] = u32::MAX;
                                            dropped_kept = true;
                                            changed = true;
                                        }
                                        shared_const.remove(&slot);
                                        shared_dyn.retain(|(pg, _, _), _| *pg != g);
                                        pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                        let pos = kept.len();
                                        kept.push(i);
                                        pending_const_stores.insert(slot, pos);
                                        barriers.reset();
                                        continue;
                                    }
                                    PtrPath::Dynamic => {
                                        let slot = (g, ptr, val_ty);
                                        if let Some(prev) = pending_dyn_stores.remove(&slot) {
                                            kept[prev] = u32::MAX;
                                            dropped_kept = true;
                                            changed = true;
                                        }
                                        pending_const_stores.retain(|(pg, _), _| *pg != g);
                                        pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                        shared_const.retain(|(pg, _), _| *pg != g);
                                        shared_dyn.retain(|(pg, _, _), _| *pg != g);
                                        let pos = kept.len();
                                        kept.push(i);
                                        pending_dyn_stores.insert(slot, pos);
                                        barriers.reset();
                                        continue;
                                    }
                                },
                                PtrRoot::Unknown | PtrRoot::ConstGlobal(_) => {
                                    unknown_loads.clear();
                                }
                            }
                            barriers.reset();
                        }
                        Op::AtomicRmw(_, ptr, _) | Op::CmpXchg(ptr, _, _) => {
                            let (root, _) = self.trace_ptr(ptr, &escaped);
                            match root {
                                PtrRoot::PrivateGlobal(g) => {
                                    priv_vals.const_vals.retain(|(pg, _), _| *pg != g);
                                    priv_vals.dyn_vals.retain(|(pg, _, _), _| *pg != g);
                                    pending_const_stores.retain(|(pg, _), _| *pg != g);
                                    pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                }
                                PtrRoot::SharedGlobal(g) => {
                                    shared_const.retain(|(pg, _), _| *pg != g);
                                    shared_dyn.retain(|(pg, _, _), _| *pg != g);
                                    pending_const_stores.retain(|(pg, _), _| *pg != g);
                                    pending_dyn_stores.retain(|(pg, _, _), _| *pg != g);
                                }
                                PtrRoot::Unknown | PtrRoot::ConstGlobal(_) => {
                                    unknown_loads.clear();
                                }
                            }
                            barriers.reset();
                        }
                        Op::Call(f, args) => match class {
                            Effect::Reads => {
                                if let Some(key) = self.key(i, ext_fold) {
                                    if let Some(&first) = read_mem.get(&key) {
                                        repl[i as usize] = Some(first);
                                        changed = true;
                                        continue;
                                    }
                                    read_mem.insert(key, V::Inst(i));
                                }
                                barriers.reset();
                            }
                            Effect::Lanes => {
                                if let Some(key) = self.key(i, ext_fold) {
                                    if let Some(&first) = read_lanes.get(&key) {
                                        repl[i as usize] = Some(first);
                                        changed = true;
                                        continue;
                                    }
                                    read_lanes.insert(key, V::Inst(i));
                                }
                                barriers.reset();
                            }
                            Effect::Writes => match write_kind(&self.funcs[f as usize]) {
                                WriteKind::Barrier => {
                                    let mode = if args.len() == 2
                                        && self.int_k(args[0]).is_some_and(|(_, op)| op == 80)
                                    {
                                        self.int_k(args[1]).map(|(_, m)| m)
                                    } else {
                                        None
                                    };
                                    if barriers_on && self.is_void(self.insts[i as usize].ty) {
                                        if barriers.on_barrier(
                                            mode,
                                            &mut kept,
                                            &mut dropped_kept,
                                            &mut changed,
                                        ) {
                                            continue;
                                        }
                                    } else {
                                        barriers.reset();
                                    }
                                    let touches_lds = mode.is_none_or(|m| m & (1 | 8) != 0);
                                    let touches_uav = mode.is_none_or(|m| m & (1 | 2 | 4) != 0);
                                    if touches_lds {
                                        shared_const.clear();
                                        shared_dyn.clear();
                                        unknown_loads.clear();
                                        pending_const_stores.retain(|(pg, _), _| {
                                            self.globals[*pg as usize].space == 0
                                        });
                                        pending_dyn_stores.retain(|(pg, _, _), _| {
                                            self.globals[*pg as usize].space == 0
                                        });
                                    }
                                    if touches_uav {
                                        read_mem.clear();
                                    }
                                }
                                WriteKind::OutputOnly => barriers.on_non_lds_sink_store(),
                                WriteKind::ResourceMemory => {
                                    read_mem.clear();
                                    let name = self.funcs[f as usize]
                                        .name
                                        .strip_prefix("dx.op.")
                                        .unwrap_or(&self.funcs[f as usize].name);
                                    if name.starts_with("atomic") {
                                        barriers.reset();
                                    } else {
                                        barriers.on_non_lds_sink_store();
                                    }
                                }
                                WriteKind::All => {
                                    let is_discard = self.funcs[f as usize]
                                        .name
                                        .strip_prefix("dx.op.")
                                        .unwrap_or(&self.funcs[f as usize].name)
                                        == "discard";
                                    read_mem.clear();
                                    read_lanes.clear();
                                    shared_const.clear();
                                    shared_dyn.clear();
                                    unknown_loads.clear();
                                    pending_const_stores.clear();
                                    pending_dyn_stores.clear();
                                    if !is_discard {
                                        priv_vals = PrivateVals::default();
                                    }
                                    barriers.reset();
                                }
                            },
                            Effect::Pure => {
                                if self.funcs[f as usize].attr != Some(Attr::ReadNone) {
                                    barriers.reset();
                                }
                            }
                        },
                        Op::Phi(_) => barriers.reset(),
                        _ => {}
                    }
                }
                kept.push(i);
            }
            if barriers_on && matches!(self.blocks[b].term, Some(Term::Ret)) {
                barriers.on_ret(&mut kept, &mut dropped_kept, &mut changed);
            }
            if dropped_kept {
                kept.retain(|&id| id != u32::MAX);
            }
            self.blocks[b].body = kept;
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                let c = known_bit(&facts, resolve(&repl, c));
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
            }
            if mem_fwd
                && (!priv_vals.const_vals.is_empty() || !priv_vals.dyn_vals.is_empty())
                && tree.children[b].iter().any(|&c| tree.preds[c].len() == 1)
            {
                exit_private[b] = Some(priv_vals);
            }
            steps.push(Step::Leave(b, added, learned));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }
        if !changed {
            return false;
        }
        // Everything that read a replaced value reads its replacement
        // (joins read values from blocks walked after them).
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    fn is_speculatable_pure_call(name: &str) -> bool {
        let base = name.split('.').next().unwrap_or(name);
        matches!(
            base,
            "unary"
                | "unaryBits"
                | "binary"
                | "tertiary"
                | "quaternary"
                | "isSpecialFloat"
                | "legacyF16ToF32"
                | "legacyF32ToF16"
                | "makeDouble"
                | "splitDouble"
                | "dot2"
                | "dot3"
                | "dot4"
        )
    }

    fn can_hoist(
        &self,
        effects: &[Effect],
        i: u32,
        guaranteed: bool,
        hoist_guaranteed: bool,
        hoist_spec: bool,
    ) -> bool {
        let allow_alu = (guaranteed && hoist_guaranteed) || (!guaranteed && hoist_spec);
        match &self.insts[i as usize].op {
            Op::Bin(Bin::UDiv | Bin::URem, _, rhs) => {
                allow_alu && self.int_k(*rhs).is_some_and(|(_, k)| k != 0)
            }
            Op::Bin(Bin::SDiv, _, rhs) => {
                allow_alu
                    && self
                        .int_k(*rhs)
                        .is_some_and(|(bits, k)| k != 0 && signed(bits, k) != -1)
            }
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => allow_alu,
            Op::Load(p) => {
                self.class(effects, i, true) == Effect::Pure
                    && ((guaranteed && hoist_guaranteed)
                        || ((hoist_guaranteed || hoist_spec)
                            && self.is_in_bounds_const_global_ptr(*p, self.insts[i as usize].ty)))
            }
            Op::Call(f, _) => {
                // Keep size queries in place to prevent amdxc64 RDNA 4 crash.
                if self.funcs[*f as usize].name == "dx.op.getDimensions" {
                    return false;
                }
                if self.class(effects, i, true) != Effect::Pure {
                    return false;
                }
                if guaranteed {
                    return hoist_guaranteed;
                }
                if !hoist_spec {
                    return false;
                }
                let name = self.funcs[*f as usize].name.as_str();
                let name = name.strip_prefix("dx.op.").unwrap_or(name);
                Self::is_speculatable_pure_call(name)
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) | Op::Phi(_) => false,
        }
    }

    fn operands_invariant(
        &self,
        i: u32,
        in_loop: &[bool],
        def_block: &[usize],
        idom: &[usize],
        dom_target: usize,
    ) -> bool {
        let mut ok = true;
        for_each_operand(&self.insts[i as usize].op, |v| {
            if let V::Inst(op) = v {
                let b = def_block[op as usize];
                if b == usize::MAX || in_loop[b] || !dominates(idom, b, dom_target) {
                    ok = false;
                }
            }
        });
        ok
    }

    fn split_preheader(
        &mut self,
        entry_pred: usize,
        header: usize,
        tree: &mut Tree,
        loops: &mut [NaturalLoop],
        cur_idx: usize,
    ) -> usize {
        let ph = self.new_block();
        self.blocks[ph].term = Some(Term::Br(header));
        match self.blocks[entry_pred].term {
            Some(Term::CondBr(c, t, f)) => {
                let t = if t == header { ph } else { t };
                let f = if f == header { ph } else { f };
                self.blocks[entry_pred].term = Some(Term::CondBr(c, t, f));
            }
            _ => unreachable!("split_preheader called on non-CondBr predecessor"),
        }
        for n in 0..self.blocks[header].phis.len() {
            let p = self.blocks[header].phis[n];
            if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                for (_, from) in incoming {
                    if *from == entry_pred {
                        *from = ph;
                    }
                }
            }
        }
        tree.idom.push(entry_pred);
        tree.idom[header] = ph;
        tree.preds.push(vec![entry_pred]);
        for p in &mut tree.preds[header] {
            if *p == entry_pred {
                *p = ph;
            }
        }
        tree.children.push(vec![header]);
        for c in &mut tree.children[entry_pred] {
            if *c == header {
                *c = ph;
            }
        }
        if let Some(pos) = tree.order.iter().position(|&b| b == header) {
            tree.order.insert(pos, ph);
        }
        for (k, lp) in loops.iter_mut().enumerate() {
            let in_outer = k != cur_idx && lp.in_loop[entry_pred] && lp.in_loop[header];
            lp.in_loop.push(in_outer);
            if in_outer {
                lp.size += 1;
            }
        }
        ph
    }

    fn licm(&mut self, hoist_guaranteed: bool, hoist_spec: bool) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let mut tree = self.dominator_tree();
        let mut latches_by_header: HashMap<usize, Vec<usize>> = HashMap::new();
        for &b in &tree.order {
            for &s in successors(self.blocks[b].term).iter() {
                if dominates(&tree.idom, s, b) {
                    latches_by_header.entry(s).or_default().push(b);
                }
            }
        }
        if latches_by_header.is_empty() {
            return false;
        }
        let n_blocks = self.blocks.len();
        let mut loops: Vec<NaturalLoop> = Vec::with_capacity(latches_by_header.len());
        for (header, latches) in latches_by_header {
            if header == 0 {
                continue;
            }
            let mut in_loop = vec![false; n_blocks];
            in_loop[header] = true;
            let mut work = Vec::new();
            for latch in latches {
                if !in_loop[latch] {
                    in_loop[latch] = true;
                    work.push(latch);
                }
            }
            while let Some(b) = work.pop() {
                for &p in &tree.preds[b] {
                    if !in_loop[p] {
                        in_loop[p] = true;
                        work.push(p);
                    }
                }
            }
            let size = in_loop.iter().filter(|&&x| x).count();
            loops.push(NaturalLoop {
                header,
                in_loop,
                size,
            });
        }
        loops.sort_by_key(|l| (l.size, l.header));

        let mut def_block = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                def_block[i as usize] = b;
            }
        }

        let mut any_changed = false;
        for idx in 0..loops.len() {
            let header = loops[idx].header;
            let outside_preds: Vec<usize> = tree.preds[header]
                .iter()
                .copied()
                .filter(|&p| !loops[idx].in_loop[p])
                .collect();
            if outside_preds.len() != 1 {
                continue;
            }
            let entry_pred = outside_preds[0];
            let mut preheader = match self.blocks[entry_pred].term {
                Some(Term::Br(t)) if t == header => Some(entry_pred),
                Some(Term::CondBr(_, t, f)) if (t == header) != (f == header) => None,
                _ => continue,
            };

            let mut guaranteed_blocks = vec![false; self.blocks.len()];
            let mut cur = header;
            loop {
                if guaranteed_blocks[cur] {
                    break;
                }
                guaranteed_blocks[cur] = true;
                let has_barrier_exit = self.blocks[cur].body.iter().any(|&inst_id| {
                    matches!(self.insts[inst_id as usize].op, Op::Call(f, _)
                        if effects[f as usize] == Effect::Writes
                            && write_kind(&self.funcs[f as usize]) == WriteKind::All)
                });
                if has_barrier_exit {
                    break;
                }
                match self.blocks[cur].term {
                    Some(Term::Br(next))
                        if loops[idx].in_loop[next]
                            && next != header
                            && tree.preds[next].len() == 1
                            && tree.preds[next][0] == cur =>
                    {
                        cur = next;
                    }
                    _ => break,
                }
            }
            let loop_blocks: Vec<usize> = tree
                .order
                .iter()
                .copied()
                .filter(|&b| loops[idx].in_loop[b])
                .collect();

            loop {
                let mut round_changed = false;
                for &b in &loop_blocks {
                    let mut guaranteed = guaranteed_blocks[b];
                    let body = std::mem::take(&mut self.blocks[b].body);
                    let mut kept = Vec::with_capacity(body.len());
                    for i in body {
                        if let Op::Call(f, _) = self.insts[i as usize].op
                            && effects[f as usize] == Effect::Writes
                            && write_kind(&self.funcs[f as usize]) == WriteKind::All
                        {
                            guaranteed = false;
                        }
                        let dom_target = preheader.unwrap_or(entry_pred);
                        if self.can_hoist(&effects, i, guaranteed, hoist_guaranteed, hoist_spec)
                            && self.operands_invariant(
                                i,
                                &loops[idx].in_loop,
                                &def_block,
                                &tree.idom,
                                dom_target,
                            )
                        {
                            let ph = match preheader {
                                Some(ph) => ph,
                                None => {
                                    let ph = self.split_preheader(
                                        entry_pred,
                                        header,
                                        &mut tree,
                                        &mut loops,
                                        idx,
                                    );
                                    preheader = Some(ph);
                                    ph
                                }
                            };
                            self.blocks[ph].body.push(i);
                            def_block[i as usize] = ph;
                            round_changed = true;
                            any_changed = true;
                        } else {
                            kept.push(i);
                        }
                    }
                    self.blocks[b].body = kept;
                }
                if !round_changed {
                    break;
                }
            }
        }
        any_changed
    }

    /// [`FOLD`]: a branch on a constant goes one way. The side not taken
    /// loses the branching block's values at its joins, and so do the joins
    /// of blocks that nothing reaches any more. Returns whether a branch
    /// changed.
    fn prune(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                continue;
            };
            // Both sides one block: two edges into it, left as they are.
            if t == f {
                continue;
            }
            let Some((_, k)) = self.int_k(c) else {
                continue;
            };
            let (taken, not) = if k != 0 { (t, f) } else { (f, t) };
            self.blocks[b].term = Some(Term::Br(taken));
            changed = true;
            for n in 0..self.blocks[not].phis.len() {
                let p = self.blocks[not].phis[n];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|&(_, from)| from != b);
                }
            }
        }
        if !changed {
            return false;
        }
        let reached = self.reached();
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for (_, blk) in blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &mut insts[p as usize].op {
                    incoming.retain(|&(_, from)| reached[from]);
                }
            }
        }
        true
    }

    /// [`EXT_FOLD`]: contracts empty unconditional forward trampoline blocks,
    /// folds degenerate `CondBr(c, s, s)`, and merges linear single-predecessor
    /// chains (`P -> B`) while preserving loop headers and critical-edge phi
    /// trampolines.
    fn simplify_cfg(&mut self) -> bool {
        if self.blocks.len() <= 1 {
            return false;
        }
        let mut any_changed = false;
        for _ in 0..8 {
            let n = self.blocks.len();
            let tree = self.dominator_tree();
            let mut rpo = vec![usize::MAX; n];
            for (idx, &b) in tree.order.iter().enumerate() {
                rpo[b] = idx;
            }
            let mut is_loop_header = vec![false; n];
            for &b in &tree.order {
                for &p in &tree.preds[b] {
                    if rpo[p] != usize::MAX && rpo[p] >= rpo[b] {
                        is_loop_header[b] = true;
                        break;
                    }
                }
            }

            let mut round_changed = false;

            // Pass A: fold identical CondBr(c, s, s) -> Br(s) when phi values match.
            for &b in &tree.order {
                let Some(Term::CondBr(_, t, f)) = self.blocks[b].term else {
                    continue;
                };
                if t != f {
                    continue;
                }
                let s = t;
                let phis_ok = self.blocks[s].phis.iter().all(|&p| {
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        return true;
                    };
                    let mut first: Option<V> = None;
                    for &(v, from) in incoming {
                        if from == b {
                            match first {
                                None => first = Some(v),
                                Some(prev) if prev != v => return false,
                                _ => {}
                            }
                        }
                    }
                    true
                });
                if !phis_ok {
                    continue;
                }
                self.blocks[b].term = Some(Term::Br(s));
                for &p in &self.blocks[s].phis {
                    if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                        let mut kept_one = false;
                        incoming.retain(|&(_, from)| {
                            if from != b {
                                true
                            } else if !kept_one {
                                kept_one = true;
                                true
                            } else {
                                false
                            }
                        });
                    }
                }
                round_changed = true;
            }

            // Pass B: bypass empty unconditional non-header trampolines `P -> B -> S`.
            for &b in &tree.order {
                if b == 0 || is_loop_header[b] {
                    continue;
                }
                let Some(Term::Br(s)) = self.blocks[b].term else {
                    continue;
                };
                if s == b || !self.blocks[b].phis.is_empty() || !self.blocks[b].body.is_empty() {
                    continue;
                }
                let preds = tree.preds[b].clone();
                let s_has_phis = !self.blocks[s].phis.is_empty();
                for p in preds {
                    if p == b || rpo[p] == usize::MAX {
                        continue;
                    }
                    let Some(p_term) = self.blocks[p].term else {
                        continue;
                    };
                    if matches!(p_term, Term::CondBr(_, t, f) if t == b && f == b) {
                        continue;
                    }
                    let already_pred = successors(Some(p_term)).contains(&s);
                    // Do not undo critical-edge splitting into multi-predecessor joins or
                    // loop headers when `p` stays a `CondBr` (collapsing `CondBr -> Br(s)`
                    // when `already_pred` is true is still safe).
                    if matches!(p_term, Term::CondBr(_, t, f) if t != s && f != s)
                        && (tree.preds[s].len() >= 2 || is_loop_header[s])
                    {
                        continue;
                    }
                    if s_has_phis && already_pred {
                        let compatible = self.blocks[s].phis.iter().all(|&phi| {
                            let Op::Phi(incoming) = &self.insts[phi as usize].op else {
                                return true;
                            };
                            let vb = incoming.iter().find(|&&(_, from)| from == b).map(|&(v, _)| v);
                            let vp = incoming.iter().find(|&&(_, from)| from == p).map(|&(v, _)| v);
                            vb.is_some() && vb == vp
                        });
                        if !compatible {
                            continue;
                        }
                    }
                    let new_term = match p_term {
                        Term::Br(x) if x == b => Term::Br(s),
                        Term::CondBr(c, t, f) if t == b => {
                            if f == s {
                                Term::Br(s)
                            } else {
                                Term::CondBr(c, s, f)
                            }
                        }
                        Term::CondBr(c, t, f) if f == b => {
                            if t == s {
                                Term::Br(s)
                            } else {
                                Term::CondBr(c, t, s)
                            }
                        }
                        _ => continue,
                    };
                    self.blocks[p].term = Some(new_term);
                    if s_has_phis && !already_pred {
                        for &phi in &self.blocks[s].phis {
                            if let Op::Phi(incoming) = &mut self.insts[phi as usize].op
                                && let Some(&(v, _)) = incoming.iter().find(|&&(_, from)| from == b)
                            {
                                incoming.push((v, p));
                            }
                        }
                    }
                    round_changed = true;
                }
            }

            if round_changed {
                let reached = self.reached();
                let (blocks, insts) = (&mut self.blocks, &mut self.insts);
                for (b, blk) in blocks.iter_mut().enumerate() {
                    if reached[b] {
                        for &p in &blk.phis {
                            if let Op::Phi(incoming) = &mut insts[p as usize].op {
                                incoming.retain(|&(_, from)| reached[from]);
                            }
                        }
                    } else {
                        blk.body.clear();
                        blk.phis.clear();
                        blk.term = None;
                    }
                }
                any_changed = true;
                continue;
            }

            // Pass C: merge linear single-predecessor chain `P -> B` (`P.term == Br(B)`).
            let mut touched = vec![false; n];
            for &b in &tree.order {
                if b == 0 || is_loop_header[b] || touched[b] || !self.blocks[b].phis.is_empty() {
                    continue;
                }
                if tree.preds[b].len() != 1 {
                    continue;
                }
                let p = tree.preds[b][0];
                if p == b
                    || touched[p]
                    || !matches!(self.blocks[p].term, Some(Term::Br(t)) if t == b)
                {
                    continue;
                }
                let Some(b_term) = self.blocks[b].term else {
                    continue;
                };
                let mut b_body = std::mem::take(&mut self.blocks[b].body);
                self.blocks[p].body.append(&mut b_body);
                self.blocks[p].term = Some(b_term);
                self.blocks[b].term = None;
                let succs = successors(Some(b_term));
                for (idx, &s) in succs.iter().enumerate() {
                    if succs[..idx].contains(&s) {
                        continue;
                    }
                    for &phi in &self.blocks[s].phis {
                        if let Op::Phi(incoming) = &mut self.insts[phi as usize].op {
                            for (_, from) in incoming.iter_mut() {
                                if *from == b {
                                    *from = p;
                                }
                            }
                        }
                    }
                }
                touched[p] = true;
                touched[b] = true;
                round_changed = true;
            }
            if !round_changed {
                break;
            }
            any_changed = true;
        }
        any_changed
    }

    /// Whether instruction `i` must stay whatever reads it.
    fn has_effect(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            _ => false,
        }
    }

    /// [`DEAD`]: keeps the instructions with an effect, the branch
    /// conditions, and what they read, transitively; the rest leave their
    /// blocks. Blocks no branch reaches are emptied (they are not written).
    fn drop_dead(&mut self) {
        let effects = self.effects();
        let reached = self.reached();
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(&effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
            } else {
                blk.body.clear();
                blk.phis.clear();
            }
        }
        self.drop_unused_functions();
        self.drop_unused_tables();
    }

    /// See [`Usage`]: over the blocks reached from the entry.
    pub(crate) fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        let narrow = |ty: Ty| matches!(self.types[ty.0 as usize], TypeDef::Half | TypeDef::Int(16));
        // The first field of a handle's annotation: its kind, with the UAV
        // bit; the second: the component type and count.
        let annotation = |h: V| -> Option<(i64, i64)> {
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if self.funcs[*f as usize].name != "dx.op.annotateHandle" {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            match (
                &self.consts[fields[0] as usize].1,
                &self.consts[fields[1] as usize].1,
            ) {
                (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
                _ => None,
            }
        };
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                u.native16 |= narrow(inst.ty);
                for_each_operand(&inst.op, |v| {
                    u.int64 |= wide(self.type_of(v));
                    u.native16 |= narrow(self.type_of(v));
                });
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                let name = self.funcs[*f as usize].name.as_str();
                let name = name.strip_prefix("dx.op.").unwrap_or(name);
                if name.starts_with("wave") || name.starts_with("quad") {
                    u.wave_ops = true;
                } else if name == "createHandleFromHeap" {
                    match args.get(2).and_then(|&s| self.int_k(s)) {
                        Some((_, 0)) => u.heap_views = true,
                        _ => u.heap_samplers = true,
                    }
                } else if name == "annotateHandle" {
                    u.rovs |= annotation(V::Inst(i)).is_some_and(|(kind, _)| kind & 0x2000 != 0);
                } else if name.starts_with("atomic") && name.ends_with(".i64") {
                    u.atomic64 = true;
                } else if name.starts_with("textureLoad") || name.starts_with("bufferLoad") {
                    u.typed_uav_loads |= args.get(1).and_then(|&h| annotation(h)).is_none_or(
                        |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                    );
                }
            }
        }
        u
    }

    /// A constant table no remaining load reads leaves the module (the
    /// validator refuses an internal declaration nothing uses). Shared
    /// memory stays declared whether it is read or not.
    fn drop_unused_tables(&mut self) {
        let mut used: Vec<bool> = self.globals.iter().map(|g| g.space == 3).collect();
        if used.iter().all(|&u| u) {
            return;
        }
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = md {
                used[*g as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.globals.retain(|_| {
            old += 1;
            used[old - 1]
        });
        let renumber = |v: V| match v {
            V::Global(g) if used[g as usize] => V::Global(new[g as usize]),
            v => v,
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, renumber);
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = renumber(*v);
            }
        }
    }

    /// Declarations no remaining call names leave the module (the validator
    /// refuses an external function nothing uses); the others keep their
    /// order, so `main` stays function 0.
    fn drop_unused_functions(&mut self) {
        let mut used: Vec<bool> = self.funcs.iter().map(|f| f.body).collect();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = self.insts[i as usize].op {
                    used[f as usize] = true;
                }
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                used[*f as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.funcs.retain(|_| {
            old += 1;
            used[old - 1]
        });
        self.func_ids = self
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i as u32))
            .collect();
        // Instructions that left their block keep a stale number: nothing
        // reads them again.
        for inst in &mut self.insts {
            if let Op::Call(f, _) = &mut inst.op
                && used[*f as usize]
            {
                *f = new[*f as usize];
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                *f = new[*f as usize];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `main` with one block and a function of each kind of effect.
    struct Kit {
        m: Module,
        b: usize,
        pure: V,
        reads: V,
        writes: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let pure = m.function("dx.op.binary.i32", fty, Some(Attr::ReadNone), false);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit {
            m,
            b,
            pure,
            reads,
            writes,
        }
    }

    fn body(m: &Module, b: usize) -> usize {
        m.blocks[b].body.len()
    }

    #[test]
    fn unread_results_without_effect_are_dropped() {
        let Kit {
            mut m,
            b,
            pure,
            reads,
            writes,
        } = kit();
        let (one, two) = (m.i32(1), m.i32(2));
        let used = m.call(b, reads, vec![one, two]);
        let dead = m.call(b, reads, vec![two, one]);
        let chain = m.bin(b, Bin::Add, dead, one);
        let _unread = m.call(b, pure, vec![chain, two]);
        // A store's result is unread and stays, with what it reads.
        let kept = m.bin(b, Bin::Add, used, two);
        m.call(b, writes, vec![kept, one]);
        m.terminate(b, Term::Ret);
        m.optimise(DEAD);
        assert_eq!(body(&m, b), 3, "the load, the add and the store");
        m.write();
    }

    #[test]
    fn branch_conditions_and_phi_cycles() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let (zero, one) = (m.i32(0), m.i32(1));
        let (head, exit) = (m.new_block(), m.new_block());
        m.terminate(b, Term::Br(head));
        // A counter that decides the branch, and a register that only
        // feeds itself round the loop.
        let count = m.phi(head, i32t);
        let idle = m.phi(head, i32t);
        let next = m.bin(head, Bin::Add, count, one);
        let idle_next = m.call(head, reads, vec![idle, one]);
        let more = m.cmp(head, pred::IULT, next, one);
        m.terminate(head, Term::CondBr(more, head, exit));
        m.set_phi(count, vec![(zero, b), (next, head)]);
        m.set_phi(idle, vec![(zero, b), (idle_next, head)]);
        m.call(exit, writes, vec![zero, one]);
        m.terminate(exit, Term::Ret);
        m.optimise(DEAD);
        assert_eq!(m.blocks[head].phis.len(), 1, "the counter");
        assert_eq!(body(&m, head), 2, "the step and the test");
        assert_eq!(body(&m, exit), 1);
        m.write();
    }

    #[test]
    fn wave_operations_have_no_effect_of_their_own() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let first = k.m.function(
            "dx.op.waveReadLaneFirst.i32",
            fty,
            Some(Attr::NoUnwind),
            false,
        );
        let barrier =
            k.m.function("dx.op.barrier", fty, Some(Attr::NoDuplicate), false);
        let one = k.m.i32(1);
        k.m.call(k.b, first, vec![one, one]);
        k.m.call(k.b, barrier, vec![one, one]);
        k.m.terminate(k.b, Term::Ret);
        k.m.optimise(DEAD);
        assert_eq!(body(&k.m, k.b), 1, "the barrier");
        // The declarations nothing calls any more are gone, and the call
        // that stayed names its function by the new number.
        let names: Vec<&str> = k.m.funcs.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, ["main", "dx.op.barrier"]);
        let Op::Call(f, _) = k.m.insts[k.m.blocks[k.b].body[0] as usize].op else {
            panic!("a call");
        };
        assert_eq!(k.m.funcs[f as usize].name, "dx.op.barrier");
        k.m.write();
    }

    /// The operands of each store left in block `b`.
    fn stores(m: &Module, b: usize) -> Vec<Vec<V>> {
        m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(g, args) if m.funcs[*g as usize].name.contains("Store") => {
                    Some(args.clone())
                }
                _ => None,
            })
            .collect()
    }

    #[test]
    fn constants_and_identities_fold() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let (i32t, f32t) = (m.int(32), m.float());
        let (zero, one, all) = (m.i32(0), m.i32(1), m.i32(u32::MAX));
        let x = m.call(b, reads, vec![one, one]);
        // x + 0, -1 & x, x >> 0, x * 1, x | x: all x.
        let a = m.bin(b, Bin::Add, x, zero);
        let a = m.bin(b, Bin::And, all, a);
        let a = m.bin(b, Bin::LShr, a, zero);
        let a = m.bin(b, Bin::Mul, a, one);
        let a = m.bin(b, Bin::Or, a, a);
        // There and back.
        let f = m.cast(b, Cast::Bitcast, a, f32t);
        let a = m.cast(b, Cast::Bitcast, f, i32t);
        // Constants: (262168 >> 16) & 127 = 4, 7 & 31 = 7, -8 >>s 1 = -4.
        let k = m.i32(262168);
        let sixteen = m.i32(16);
        let k = m.bin(b, Bin::LShr, k, sixteen);
        let k127 = m.i32(127);
        let k = m.bin(b, Bin::And, k, k127);
        let minus8 = m.i32(-8i32 as u32);
        let s = m.bin(b, Bin::AShr, minus8, one);
        // A shift by the width is left alone.
        let k32 = m.i32(32);
        let wide = m.bin(b, Bin::Shl, one, k32);
        // A select between a value and itself, and on a constant.
        let c = m.cmp(b, pred::IULT, zero, one);
        let sel = m.select(b, c, a, wide);
        let same = m.select(b, c, sel, sel);
        m.call(b, writes, vec![same, k]);
        m.call(b, writes, vec![s, wide]);
        m.terminate(b, Term::Ret);
        m.optimise(FOLD | DEAD);
        assert_eq!(body(&m, b), 4, "the read, the wide shift and two stores");
        let four = m.i32(4);
        let minus4 = m.i32(-4i32 as u32);
        let stores = stores(&m, b);
        assert_eq!(stores, [vec![x, four], vec![minus4, wide]]);
        m.write();
    }

    #[test]
    fn float_arithmetic_is_not_folded() {
        let Kit {
            mut m, b, writes, ..
        } = kit();
        let f32t = m.float();
        let fty = m.func_ty(f32t, vec![f32t, f32t]);
        let input = m.function("dx.op.loadInput.f32", fty, Some(Attr::ReadNone), false);
        let (zero, one, two) = (m.f32(0), m.f32(1.0f32.to_bits()), m.f32(2.0f32.to_bits()));
        let x = m.call(b, input, vec![zero, zero]);
        let y = m.call(b, input, vec![one, one]);
        let a = m.bin(b, Bin::Add, x, zero);
        let p = m.bin(b, Bin::Mul, a, one);
        // The same sum the other way round is another instruction.
        let xy = m.bin(b, Bin::Add, x, y);
        let yx = m.bin(b, Bin::Add, y, x);
        // Constants compare here: 1 < 2, and nothing equals a NaN.
        let nan = m.f32(f32::NAN.to_bits());
        let lt = m.cmp(b, pred::OLT, one, two);
        let eq = m.cmp(b, pred::OEQ, nan, nan);
        let une = m.cmp(b, pred::UNE, nan, one);
        let sel = m.select(b, lt, xy, yx);
        let sel = m.select(b, eq, p, sel);
        let sel = m.select(b, une, sel, p);
        m.call(b, writes, vec![sel, p]);
        m.terminate(b, Term::Ret);
        m.optimise(ALL);
        // Two inputs, x + 0.0, * 1.0, x + y and the store: y + x and the
        // selects are gone.
        assert_eq!(body(&m, b), 6);
        assert_eq!(stores(&m, b), [[xy, p]]);
        m.write();
    }

    /// entry: `c = x < y`, branch to `then` or `other`, which join.
    struct Diamond {
        k: Kit,
        x: V,
        y: V,
        c: V,
        then: usize,
        other: usize,
        join: usize,
    }

    fn diamond() -> Diamond {
        let mut k = kit();
        let (one, two) = (k.m.i32(1), k.m.i32(2));
        let x = k.m.call(k.b, k.reads, vec![one, one]);
        let y = k.m.call(k.b, k.reads, vec![two, two]);
        let c = k.m.cmp(k.b, pred::IULT, x, y);
        let (then, other, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(c, then, other));
        k.m.terminate(then, Term::Br(join));
        k.m.terminate(other, Term::Br(join));
        k.m.terminate(join, Term::Ret);
        Diamond {
            k,
            x,
            y,
            c,
            then,
            other,
            join,
        }
    }

    #[test]
    fn a_value_is_reused_below_its_block_and_not_beside_it() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    pure,
                    writes,
                    ..
                },
            x,
            y,
            then,
            other,
            join,
            ..
        } = diamond();
        // The entry's value again in a branch; a branch's value again in
        // the other branch and in the join (neither is on every path).
        let top = m.call(b, pure, vec![x, y]);
        m.call(b, writes, vec![top, top]);
        let again = m.call(then, pure, vec![x, y]);
        let side = m.bin(then, Bin::Add, y, x);
        m.call(then, writes, vec![again, side]);
        let beside = m.bin(other, Bin::Add, x, y);
        m.call(other, writes, vec![beside, beside]);
        let after = m.bin(join, Bin::Add, x, y);
        m.call(join, writes, vec![after, after]);
        m.optimise(REUSE);
        assert_eq!(stores(&m, then), [[top, side]]);
        assert_eq!(body(&m, then), 2);
        assert_eq!(body(&m, other), 2);
        assert_eq!(body(&m, join), 2);
        m.write();
    }

    #[test]
    fn a_size_query_is_not_reused() {
        let Diamond {
            k: Kit { mut m, b, writes, .. },
            x,
            y,
            then,
            ..
        } = diamond();
        let i32t = m.int(32);
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let dims = m.function("dx.op.getDimensions", fty, Some(Attr::ReadOnly), false);
        let top = m.call(b, dims, vec![x, y]);
        m.call(b, writes, vec![top, top]);
        let again = m.call(then, dims, vec![x, y]);
        m.call(then, writes, vec![again, again]);
        m.optimise(REUSE);
        assert_eq!(stores(&m, then), [[again, again]]);
        assert_eq!(body(&m, then), 2);
        m.write();
    }

    #[test]
    fn a_branch_taken_says_what_its_condition_is() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            c,
            then,
            other,
            join,
        } = diamond();
        let three = m.i32(3);
        let d = m.call(b, reads, vec![three, three]);
        let d = m.cmp(b, pred::NE, d, three);
        let both = m.bin(b, Bin::And, c, d);
        // Behind the branch: the condition again (a guard), its opposite
        // comparison, and a guarded write.
        let guard = m.bin(then, Bin::And, c, d);
        let old = m.select(then, guard, x, y);
        let not = m.cmp(then, pred::IUGE, x, y);
        let new = m.select(then, not, y, old);
        m.call(then, writes, vec![new, new]);
        let kept = m.select(other, c, x, y);
        m.call(other, writes, vec![kept, kept]);
        // After the join nothing is known.
        let open = m.select(join, c, x, y);
        m.call(join, writes, vec![open, open]);
        m.optimise(FOLD | FACTS);
        // then: select(d, x, y) and the store; other: y is stored.
        assert_eq!(body(&m, then), 2);
        let V::Inst(sel) = stores(&m, then)[0][0] else {
            panic!()
        };
        assert!(matches!(m.insts[sel as usize].op, Op::Select(g, a, z) if (g, a, z) == (d, x, y)));
        assert_eq!(stores(&m, other), [[y, y]]);
        assert_eq!(body(&m, join), 2);
        let _ = both;
        m.write();

        // Both terms of an `and` that held hold behind it.
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            c,
            ..
        } = diamond();
        let three = m.i32(3);
        let d = m.call(b, reads, vec![three, three]);
        let d = m.cmp(b, pred::NE, d, three);
        let both = m.bin(b, Bin::And, c, d);
        let (inner, out) = (m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(both, inner, out));
        let a = m.select(inner, c, x, y);
        let z = m.select(inner, d, a, y);
        m.call(inner, writes, vec![z, z]);
        m.terminate(inner, Term::Br(out));
        // Where the `and` did not hold either term may.
        let w = m.select(out, d, x, y);
        m.call(out, writes, vec![w, w]);
        m.terminate(out, Term::Ret);
        m.optimise(FOLD | FACTS);
        assert_eq!(stores(&m, inner), [[x, x]]);
        assert_eq!(body(&m, out), 2);
        m.write();
    }

    #[test]
    fn a_branch_on_a_constant_goes_one_way() {
        let Diamond {
            k: Kit {
                mut m, b, writes, ..
            },
            x,
            y,
            c,
            then,
            other,
            join,
        } = diamond();
        let i32t = m.int(32);
        // Behind the branch the same test again: its other side is never
        // run, and the join behind it has one value.
        let (deep, never, meet) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(then, Term::CondBr(c, deep, never));
        m.terminate(deep, Term::Br(meet));
        m.call(never, writes, vec![y, y]);
        m.terminate(never, Term::Br(meet));
        let p = m.phi(meet, i32t);
        m.set_phi(p, vec![(x, deep), (y, never)]);
        m.call(meet, writes, vec![p, p]);
        m.terminate(meet, Term::Br(join));
        let q = m.phi(join, i32t);
        m.set_phi(q, vec![(p, meet), (y, other)]);
        m.call(join, writes, vec![q, q]);
        m.optimise(DEAD | FOLD | REUSE | FACTS | LOADS);
        assert!(matches!(m.blocks[then].term, Some(Term::Br(t)) if t == deep));
        assert_eq!(stores(&m, meet), [[x, x]]);
        assert!(m.blocks[meet].phis.is_empty());
        assert_eq!(body(&m, never), 0, "emptied: nothing reaches it");
        let Op::Phi(incoming) = &m.insts[m.blocks[join].phis[0] as usize].op else {
            panic!()
        };
        assert_eq!(incoming, &vec![(x, meet), (y, other)]);
        // With `EXT_FOLD` (`simplify_cfg`), empty `then` and `deep` trampolines into
        // single-predecessor `meet` are bypassed so `entry` branches straight to `meet`,
        // while `other` (critical edge into 2-pred `join`) is preserved.
        m.optimise(ALL);
        assert!(matches!(m.blocks[b].term, Some(Term::CondBr(_, t, f)) if t == meet && f == other));
        assert_eq!(stores(&m, meet), [[x, x]]);
        let Op::Phi(incoming) = &m.insts[m.blocks[join].phis[0] as usize].op else {
            panic!()
        };
        assert_eq!(incoming, &vec![(x, meet), (y, other)]);
        m.write();
    }

    #[test]
    fn a_read_is_reused_within_its_block_until_a_store() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            then,
            ..
        } = diamond();
        let i32t = m.int(32);
        // The entry reads (1, 1) for x: again in the entry it is x; in the
        // next block it is read again.
        let one = m.i32(1);
        let again = m.call(b, reads, vec![one, one]);
        m.call(b, writes, vec![again, y]);
        let after = m.call(b, reads, vec![one, one]);
        let twice = m.call(b, reads, vec![one, one]);
        let sum = m.bin(b, Bin::Add, after, twice);
        m.call(b, writes, vec![sum, sum]);
        let below = m.call(then, reads, vec![one, one]);
        m.call(then, writes, vec![below, below]);
        // A constant buffer cannot change: one load for the function.
        let cfty = m.func_ty(i32t, vec![i32t, i32t]);
        let cb = m.function(
            "dx.op.cbufferLoadLegacy.i32",
            cfty,
            Some(Attr::ReadOnly),
            false,
        );
        let top = m.call(b, cb, vec![one, one]);
        m.call(b, writes, vec![top, top]);
        let under = m.call(then, cb, vec![one, one]);
        m.call(then, writes, vec![under, under]);
        m.optimise(REUSE | LOADS);
        let stores = stores(&m, b);
        assert_eq!(stores[0], [x, y], "the second read is the first");
        let V::Inst(sum) = stores[1][0] else { panic!() };
        assert!(
            matches!(m.insts[sum as usize].op, Op::Bin(Bin::Add, a, z) if a == after && z == after),
            "read again after the store, once"
        );
        assert_eq!(stores[2], [top, top]);
        assert_eq!(
            super::tests::stores(&m, then),
            [vec![below, below], vec![top, top]]
        );
        m.write();
    }

    #[test]
    fn a_join_of_one_value_and_two_equal_joins() {
        let Diamond {
            k: Kit { mut m, writes, .. },
            x,
            y,
            then,
            other,
            join,
            ..
        } = diamond();
        let i32t = m.int(32);
        let one = m.phi(join, i32t);
        m.set_phi(one, vec![(x, then), (x, other)]);
        let p = m.phi(join, i32t);
        m.set_phi(p, vec![(x, then), (y, other)]);
        let q = m.phi(join, i32t);
        m.set_phi(q, vec![(y, other), (x, then)]);
        m.call(join, writes, vec![one, p]);
        let sum = m.bin(join, Bin::Add, p, q);
        m.call(join, writes, vec![sum, q]);
        m.optimise(FOLD | REUSE);
        assert_eq!(
            m.blocks[join].phis,
            [match p {
                V::Inst(i) => i,
                _ => unreachable!(),
            }]
        );
        let stores = stores(&m, join);
        assert_eq!(stores[0], [x, p]);
        assert_eq!(stores[1][1], p);
        m.write();
    }

    // ---- the passes against an interpreter, on random programs ----

    /// Runs `m` on `inputs`: the stores it makes, in order (and how it
    /// ended). Reads a value before its definition ran: a panic.
    fn run(m: &Module, inputs: &[u32]) -> Vec<(String, Vec<u64>)> {
        let mut vals: Vec<Option<u64>> = vec![None; m.insts.len()];
        let mut memory = [0u64; 16];
        let mut trace = Vec::new();
        let eval = |vals: &[Option<u64>], v: V| -> u64 {
            match v {
                V::Inst(i) => vals[i as usize].expect("a value defined before its use"),
                V::Const(c) => {
                    match (&m.consts[c as usize].1, m.int_bits(m.consts[c as usize].0)) {
                        (Const::Int(x), Some(bits)) => *x as u64 & mask(bits),
                        (Const::Float(bits), _) => u64::from(*bits),
                        _ => 0,
                    }
                }
                _ => panic!("a global or function as a value"),
            }
        };
        let (mut b, mut from) = (0usize, usize::MAX);
        for _ in 0..4000 {
            let blk = &m.blocks[b];
            // Joins take their values together, before any is assigned.
            let joined: Vec<(u32, u64)> = blk
                .phis
                .iter()
                .map(|&p| {
                    let Op::Phi(incoming) = &m.insts[p as usize].op else {
                        panic!("a join")
                    };
                    let v = incoming
                        .iter()
                        .find(|x| x.1 == from)
                        .expect("a value for the edge taken");
                    (p, eval(&vals, v.0))
                })
                .collect();
            for (p, x) in joined {
                vals[p as usize] = Some(x);
            }
            for &i in &blk.body {
                let inst = &m.insts[i as usize];
                let bits = m.int_bits(inst.ty);
                let float = |x: u64| f32::from_bits(x as u32);
                let r = match &inst.op {
                    Op::Bin(op, x, y) => {
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        match bits {
                            Some(bits) => {
                                let r = match op {
                                    Bin::Add => x.wrapping_add(y),
                                    Bin::Sub => x.wrapping_sub(y),
                                    Bin::Mul => x.wrapping_mul(y),
                                    Bin::And => x & y,
                                    Bin::Or => x | y,
                                    Bin::Xor => x ^ y,
                                    Bin::Shl => x << y,
                                    Bin::LShr => x >> y,
                                    Bin::AShr => (signed(bits, x) >> y) as u64,
                                    _ => panic!("no divisions here"),
                                };
                                r & mask(bits)
                            }
                            None => {
                                let (x, y) = (float(x), float(y));
                                let r = match op {
                                    Bin::Add => x + y,
                                    Bin::Sub => x - y,
                                    _ => x * y,
                                };
                                u64::from(r.to_bits())
                            }
                        }
                    }
                    Op::Cmp(p, x, y) => {
                        let wide = m.int_bits(m.type_of(*x));
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        let holds = match wide {
                            Some(bits) => {
                                let (sx, sy) = (signed(bits, x), signed(bits, y));
                                match *p {
                                    pred::EQ => x == y,
                                    pred::NE => x != y,
                                    pred::IUGT => x > y,
                                    pred::IUGE => x >= y,
                                    pred::IULT => x < y,
                                    pred::IULE => x <= y,
                                    pred::SGT => sx > sy,
                                    pred::SGE => sx >= sy,
                                    pred::SLT => sx < sy,
                                    _ => sx <= sy,
                                }
                            }
                            None => {
                                let (x, y) = (float(x), float(y));
                                if x.is_nan() || y.is_nan() {
                                    p & 8 != 0
                                } else {
                                    (p & 1 != 0 && x == y)
                                        || (p & 2 != 0 && x > y)
                                        || (p & 4 != 0 && x < y)
                                }
                            }
                        };
                        u64::from(holds)
                    }
                    Op::Select(c, t, f) => {
                        if eval(&vals, *c) != 0 {
                            eval(&vals, *t)
                        } else {
                            eval(&vals, *f)
                        }
                    }
                    Op::Cast(op, x) => {
                        let from_bits = m.int_bits(m.type_of(*x));
                        let x = eval(&vals, *x);
                        match (op, from_bits, bits) {
                            (Cast::Bitcast, _, _) => x,
                            (Cast::ZExt, _, _) => x,
                            (Cast::SExt, Some(f), Some(t)) => signed(f, x) as u64 & mask(t),
                            (Cast::Trunc, _, Some(t)) => x & mask(t),
                            _ => panic!("a cast the generator does not make"),
                        }
                    }
                    Op::Call(f, args) => {
                        let a: Vec<u64> = args.iter().map(|&v| eval(&vals, v)).collect();
                        let name = m.funcs[*f as usize].name.as_str();
                        match name {
                            "dx.op.loadInput.i32" => {
                                u64::from(inputs[(a[0] ^ a[1]) as usize % inputs.len()])
                            }
                            "dx.op.binary.i32" => a[0].min(a[1]),
                            "dx.op.cbufferLoadLegacy.i32" => u64::from(
                                inputs[a[0] as usize % inputs.len()].rotate_left(a[1] as u32 & 31),
                            ),
                            "dx.op.bufferLoad.i32" => memory[(a[0] ^ a[1]) as usize % 16],
                            "dx.op.waveReadLaneFirst.i32" => a[0] ^ a[1],
                            _ => {
                                memory[a[0] as usize % 16] = a[1];
                                trace.push((name.to_owned(), a));
                                0
                            }
                        }
                    }
                    _ => panic!("an instruction the generator does not make"),
                };
                vals[i as usize] = Some(r);
            }
            from = b;
            b = match blk.term.expect("a terminator") {
                Term::Ret => {
                    trace.push(("ret".into(), Vec::new()));
                    return trace;
                }
                Term::Br(t) => t,
                Term::CondBr(c, t, f) => {
                    if eval(&vals, c) != 0 {
                        t
                    } else {
                        f
                    }
                }
            };
        }
        trace.push(("still running".into(), Vec::new()));
        trace
    }

    /// A random structured program over a few registers, as the lowering
    /// makes them: every register joined at every join, conditions tested
    /// again behind their branch, values computed again.
    struct Gen {
        k: Kit,
        rng: u64,
        regs: Vec<V>,
        conds: Vec<V>,
        cur: usize,
        input: V,
        table: V,
        wave: V,
        /// The operands of the block's last read (to read the place again,
        /// and to store to it).
        last: Option<(V, V)>,
    }

    impl Gen {
        fn next(&mut self, n: u64) -> u64 {
            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 7;
            self.rng ^= self.rng << 17;
            (self.rng >> 11) % n
        }

        fn reg(&mut self) -> V {
            let n = self.next(self.regs.len() as u64) as usize;
            self.regs[n]
        }

        /// A register or a small constant.
        fn value(&mut self) -> V {
            match self.next(4) {
                0 => {
                    let k = [0u32, 1, 2, 31, u32::MAX, 0x8000_0000, 7][self.next(7) as usize];
                    self.k.m.i32(k)
                }
                _ => self.reg(),
            }
        }

        fn cond(&mut self) -> V {
            let c = self.cur;
            let made = match self.next(6) {
                0 if !self.conds.is_empty() => {
                    let n = self.next(self.conds.len() as u64) as usize;
                    return self.conds[n];
                }
                1 if self.conds.len() > 1 => {
                    let (a, b) = (
                        self.next(self.conds.len() as u64),
                        self.next(self.conds.len() as u64),
                    );
                    let op = [Bin::And, Bin::Or, Bin::Xor][self.next(3) as usize];
                    self.k
                        .m
                        .bin(c, op, self.conds[a as usize], self.conds[b as usize])
                }
                2 if !self.conds.is_empty() => {
                    let n = self.next(self.conds.len() as u64) as usize;
                    let t = self.k.m.bool(true);
                    self.k.m.bin(c, Bin::Xor, self.conds[n], t)
                }
                _ => {
                    let p = pred::EQ + self.next(10) as u8;
                    let (x, y) = (self.reg(), self.value());
                    self.k.m.cmp(c, p, x, y)
                }
            };
            self.conds.push(made);
            made
        }

        fn statement(&mut self) {
            let c = self.cur;
            let d = self.next(self.regs.len() as u64) as usize;
            let i32t = self.k.m.int(32);
            let f32t = self.k.m.float();
            let r = match self.next(14) {
                0..=3 => {
                    let op = [Bin::Add, Bin::Sub, Bin::Mul, Bin::And, Bin::Or, Bin::Xor]
                        [self.next(6) as usize];
                    let (x, y) = (self.value(), self.value());
                    self.k.m.bin(c, op, x, y)
                }
                4 => {
                    let op = [Bin::Shl, Bin::LShr, Bin::AShr][self.next(3) as usize];
                    let x = self.value();
                    let by = self.next(32) as u32;
                    let by = self.k.m.i32(by);
                    self.k.m.bin(c, op, x, by)
                }
                5 | 6 => {
                    // A guarded write: the old value where the guard fails.
                    let g = self.cond();
                    let x = self.value();
                    self.k.m.select(self.cur, g, x, self.regs[d])
                }
                7 => {
                    let (x, y) = (self.value(), self.value());
                    let f = [self.k.pure, self.input, self.table, self.wave][self.next(4) as usize];
                    self.k.m.call(c, f, vec![x, y])
                }
                8 | 9 => {
                    let again = self.next(2) == 0;
                    let (x, y) = match self.last {
                        Some(last) if again => last,
                        _ => (self.value(), self.value()),
                    };
                    self.last = Some((x, y));
                    self.k.m.call(c, self.k.reads, vec![x, y])
                }
                10 => {
                    // A store, half the time to the place read last.
                    let (mut x, y) = (self.value(), self.value());
                    let there = self.next(2) == 0;
                    if let Some((a, b)) = self.last
                        && there
                    {
                        x = self.k.m.bin(c, Bin::Xor, a, b);
                    }
                    self.k.m.call(c, self.k.writes, vec![x, y]);
                    return;
                }
                11 => {
                    // Float arithmetic, read back as bits.
                    let (x, y) = (self.value(), self.value());
                    let (x, y) = (
                        self.k.m.cast(c, Cast::Bitcast, x, f32t),
                        self.k.m.cast(c, Cast::Bitcast, y, f32t),
                    );
                    let op = [Bin::Add, Bin::Sub, Bin::Mul][self.next(3) as usize];
                    let f = self.k.m.bin(c, op, x, y);
                    if self.next(2) == 0 {
                        let p = self.next(16) as u8;
                        let t = self.k.m.cmp(c, p, f, y);
                        self.conds.push(t);
                    }
                    self.k.m.cast(c, Cast::Bitcast, f, i32t)
                }
                12 => {
                    let g = self.cond();
                    self.k.m.cast(self.cur, Cast::ZExt, g, i32t)
                }
                _ => {
                    let x = self.value();
                    let f = self.k.m.cast(c, Cast::Bitcast, x, f32t);
                    self.k.m.cast(c, Cast::Bitcast, f, i32t)
                }
            };
            self.regs[d] = r;
        }

        fn code(&mut self, depth: u32) {
            for _ in 0..1 + self.next(6) {
                match self.next(8) {
                    0 | 1 if depth > 0 => self.branch(depth - 1),
                    2 if depth > 0 => self.repeat(depth - 1),
                    _ => self.statement(),
                }
            }
        }

        /// if / else, every register joined.
        fn branch(&mut self, depth: u32) {
            let c = self.cond();
            let i32t = self.k.m.int(32);
            let (then, other, join) = (
                self.k.m.new_block(),
                self.k.m.new_block(),
                self.k.m.new_block(),
            );
            self.k.m.terminate(self.cur, Term::CondBr(c, then, other));
            let (before, known) = (self.regs.clone(), self.conds.len());
            self.cur = then;
            self.last = None;
            self.code(depth);
            let (then_regs, then_end) = (std::mem::replace(&mut self.regs, before), self.cur);
            self.k.m.terminate(then_end, Term::Br(join));
            self.conds.truncate(known);
            self.cur = other;
            self.last = None;
            if self.next(3) != 0 {
                self.code(depth);
            }
            let other_end = self.cur;
            self.k.m.terminate(other_end, Term::Br(join));
            self.conds.truncate(known);
            for (r, &t) in then_regs.iter().enumerate() {
                let p = self.k.m.phi(join, i32t);
                self.k
                    .m
                    .set_phi(p, vec![(t, then_end), (self.regs[r], other_end)]);
                self.regs[r] = p;
            }
            self.cur = join;
            self.last = None;
        }

        /// A loop that runs at most a few times, every register joined at
        /// its head.
        fn repeat(&mut self, depth: u32) {
            let i32t = self.k.m.int(32);
            let (head, exit) = (self.k.m.new_block(), self.k.m.new_block());
            let before = self.cur;
            self.k.m.terminate(before, Term::Br(head));
            let entering = self.regs.clone();
            let joins: Vec<V> = (0..self.regs.len())
                .map(|_| self.k.m.phi(head, i32t))
                .collect();
            let count = self.k.m.phi(head, i32t);
            self.regs = joins.clone();
            let known = self.conds.len();
            self.cur = head;
            self.last = None;
            self.code(depth);
            let one = self.k.m.i32(1);
            let next = self.k.m.bin(self.cur, Bin::Add, count, one);
            let limit = 1 + self.next(3) as u32;
            let limit = self.k.m.i32(limit);
            let mut more = self.k.m.cmp(self.cur, pred::IULT, next, limit);
            if self.next(2) == 0 {
                let c = self.cond();
                more = self.k.m.bin(self.cur, Bin::And, more, c);
            }
            let latch = self.cur;
            self.k.m.terminate(latch, Term::CondBr(more, head, exit));
            for (r, &p) in joins.iter().enumerate() {
                self.k
                    .m
                    .set_phi(p, vec![(entering[r], before), (self.regs[r], latch)]);
            }
            let zero = self.k.m.i32(0);
            self.k.m.set_phi(count, vec![(zero, before), (next, latch)]);
            self.conds.truncate(known);
            self.cur = exit;
            self.last = None;
        }
    }

    fn random_program(seed: u64) -> Module {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let input =
            k.m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let table = k.m.function(
            "dx.op.cbufferLoadLegacy.i32",
            fty,
            Some(Attr::ReadOnly),
            false,
        );
        let wave = k.m.function(
            "dx.op.waveReadLaneFirst.i32",
            fty,
            Some(Attr::NoUnwind),
            false,
        );
        let b = k.b;
        let mut g = Gen {
            k,
            rng: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
            regs: Vec::new(),
            conds: Vec::new(),
            cur: b,
            input,
            table,
            wave,
            last: None,
        };
        for r in 0..5 {
            let (x, y) = (g.k.m.i32(r), g.k.m.i32(r * 3));
            let v = g.k.m.call(b, input, vec![x, y]);
            g.regs.push(v);
        }
        g.code(3);
        g.code(2);
        // Every register is read at the end.
        for r in 0..g.regs.len() {
            let at = g.k.m.i32(r as u32);
            g.k.m.call(g.cur, g.k.writes, vec![at, g.regs[r]]);
        }
        g.k.m.terminate(g.cur, Term::Ret);
        g.k.m
    }

    #[test]
    fn every_pass_leaves_what_random_programs_store() {
        let mut removed = 0;
        for seed in 1..=400u64 {
            let plain = random_program(seed);
            let inputs: Vec<Vec<u32>> = (0..6u32)
                .map(|n| {
                    (0..7u32)
                        .map(|i| match n {
                            0 => 0,
                            1 => i,
                            2 => u32::MAX - i,
                            _ => {
                                (seed as u32 ^ n)
                                    .wrapping_mul(0x9E37_79B9)
                                    .rotate_left(i * 5)
                                    ^ (i << 28)
                            }
                        })
                        .collect()
                })
                .collect();
            let expected: Vec<_> = inputs.iter().map(|i| run(&plain, i)).collect();
            let written: usize = plain
                .blocks
                .iter()
                .map(|b| b.body.len() + b.phis.len())
                .sum();
            for passes in [
                DEAD,
                FOLD,
                EXT_FOLD,
                REUSE,
                FACTS,
                LOADS,
                MEM_FWD,
                LICM,
                SPEC_LICM,
                LICM | SPEC_LICM,
                BARRIERS,
                FOLD | FACTS,
                FOLD | EXT_FOLD | FACTS,
                LOADS | MEM_FWD | LICM | BARRIERS | SPEC_LICM,
                FOLD | EXT_FOLD | REUSE | DEAD,
                ALL,
            ] {
                let mut m = random_program(seed);
                m.optimise(passes);
                for (i, want) in inputs.iter().zip(&expected) {
                    assert_eq!(&run(&m, i), want, "seed {seed}, passes {passes}");
                }
                if passes == ALL {
                    let left: usize = m.blocks.iter().map(|b| b.body.len() + b.phis.len()).sum();
                    removed += written - left;
                }
                m.write();
            }
        }
        // The programs are of the wasteful kind: the passes find work.
        assert!(removed > 4000, "{removed} instructions removed");
    }

    #[test]
    fn canonical_cmp_skips_float_one_and_ueq_swaps() {
        let k = kit();
        let x = V::Inst(1);
        let y = V::Inst(2);
        assert_eq!(canonical_cmp(pred::ONE, y, x), (pred::ONE, y, x));
        assert_eq!(canonical_cmp(pred::UEQ, y, x), (pred::UEQ, y, x));
        assert_eq!(canonical_cmp(pred::OEQ, y, x), (pred::OEQ, x, y));
        assert_eq!(canonical_cmp(pred::UNE, y, x), (pred::UNE, x, y));
        assert_eq!(canonical_cmp(pred::IUGT, y, x), (pred::IULT, x, y));
        let _ = k;
    }

    #[test]
    fn extended_fold_algebraic_bitwise_shifts_and_strength_reduction() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let (k0, k1, k2, k3, k4, k5, k6, k8, k16, k20, k32) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(3),
            m.i32(4),
            m.i32(5),
            m.i32(6),
            m.i32(8),
            m.i32(16),
            m.i32(20),
            m.i32(32),
        );
        let x = m.call(b, reads, vec![k1, k1]);
        let y = m.call(b, reads, vec![k2, k2]);

        let sub_self = m.bin(b, Bin::Sub, x, x);
        let xor_self = m.bin(b, Bin::Xor, x, x);
        let xc = m.bin(b, Bin::Xor, x, k5);
        let xcc = m.bin(b, Bin::Xor, xc, k5);
        let add1 = m.bin(b, Bin::Add, x, k3);
        let add2 = m.bin(b, Bin::Add, add1, k4);
        let add_cancel = m.bin(b, Bin::Sub, add1, k3);
        let sub1 = m.bin(b, Bin::Sub, x, k3);
        let sub2 = m.bin(b, Bin::Sub, sub1, k4);
        let wrap_hi = m.i32(u32::MAX);
        let wrap1 = m.bin(b, Bin::Add, x, wrap_hi);
        let wrap_zero = m.bin(b, Bin::Add, wrap1, k1);
        let m0f = m.i32(0x0F);
        let m3c = m.i32(0x3C);
        let and1 = m.bin(b, Bin::And, x, m0f);
        let and2 = m.bin(b, Bin::And, and1, m3c);
        let or1 = m.bin(b, Bin::Or, x, m0f);
        let or2 = m.bin(b, Bin::Or, or1, m3c);
        let shl1 = m.bin(b, Bin::Shl, x, k3);
        let shl2 = m.bin(b, Bin::Shl, shl1, k4);
        let lshr1 = m.bin(b, Bin::LShr, x, k5);
        let lshr2 = m.bin(b, Bin::LShr, lshr1, k6);
        let shl_ov1 = m.bin(b, Bin::Shl, x, k20);
        let shl_ov2 = m.bin(b, Bin::Shl, shl_ov1, k20);
        let bad_sh = m.bin(b, Bin::Shl, x, k32);
        let bad_sh2 = m.bin(b, Bin::Shl, bad_sh, k1);
        let mul_p2 = m.bin(b, Bin::Mul, x, k8);
        let udiv_p2 = m.bin(b, Bin::UDiv, x, k8);
        let urem_p2 = m.bin(b, Bin::URem, x, k16);
        let urem_1 = m.bin(b, Bin::URem, x, k1);
        let mul_6 = m.bin(b, Bin::Mul, y, k6);
        let sdiv_8 = m.bin(b, Bin::SDiv, y, k8);
        let udiv_0 = m.bin(b, Bin::UDiv, y, k0);
        let urem_0 = m.bin(b, Bin::URem, y, k0);

        for (p, q) in [
            (sub_self, xor_self),
            (xcc, add_cancel),
            (add2, sub2),
            (wrap_zero, and2),
            (or2, shl2),
            (lshr2, shl_ov2),
            (bad_sh2, mul_p2),
            (udiv_p2, urem_p2),
            (urem_1, mul_6),
            (sdiv_8, udiv_0),
            (urem_0, k0),
        ] {
            m.call(b, writes, vec![p, q]);
        }
        m.terminate(b, Term::Ret);
        m.optimise(FOLD | EXT_FOLD | DEAD);

        let st = stores(&m, b);
        assert_eq!(st[0], [k0, k0], "x - x and x ^ x fold to 0");
        assert_eq!(st[1], [x, x], "(x ^ c) ^ c and (x + c) - c fold to x");
        assert_eq!(st[3][0], x, "(x + 0xFFFF_FFFF) + 1 wraps to x");
        assert_eq!(st[5][1], k0, "(x << 20) << 20 folds to 0");
        assert_eq!(st[8][0], k0, "x %u 1 folds to 0");

        let k7 = m.i32(7);
        let k11 = m.i32(11);
        let k15 = m.i32(15);
        let k0c = m.i32(0x0C);
        let k3f = m.i32(0x3F);
        let inst_op = |v: V| match v {
            V::Inst(id) => m.insts[id as usize].op.clone(),
            other => panic!("expected inst, got {other:?}"),
        };
        assert!(matches!(inst_op(st[2][0]), Op::Bin(Bin::Add, a, c) if a == x && c == k7));
        assert!(matches!(inst_op(st[2][1]), Op::Bin(Bin::Sub, a, c) if a == x && c == k7));
        assert!(matches!(inst_op(st[3][1]), Op::Bin(Bin::And, a, c) if a == x && c == k0c));
        assert!(matches!(inst_op(st[4][0]), Op::Bin(Bin::Or, a, c) if a == x && c == k3f));
        assert!(matches!(inst_op(st[4][1]), Op::Bin(Bin::Shl, a, c) if a == x && c == k7));
        assert!(matches!(inst_op(st[5][0]), Op::Bin(Bin::LShr, a, c) if a == x && c == k11));
        assert!(matches!(inst_op(st[6][0]), Op::Bin(Bin::Shl, a, c) if a == bad_sh && c == k1));
        assert!(matches!(inst_op(st[6][1]), Op::Bin(Bin::Shl, a, c) if a == x && c == k3));
        assert!(matches!(inst_op(st[7][0]), Op::Bin(Bin::LShr, a, c) if a == x && c == k3));
        assert!(matches!(inst_op(st[7][1]), Op::Bin(Bin::And, a, c) if a == x && c == k15));
        assert!(matches!(inst_op(st[8][1]), Op::Bin(Bin::Mul, a, c) if a == y && c == k6));
        assert!(matches!(inst_op(st[9][0]), Op::Bin(Bin::SDiv, a, c) if a == y && c == k8));
        assert!(matches!(inst_op(st[9][1]), Op::Bin(Bin::UDiv, a, c) if a == y && c == k0));
        assert!(matches!(inst_op(st[10][0]), Op::Bin(Bin::URem, a, c) if a == y && c == k0));
        m.write();
    }

    #[test]
    fn compare_select_zext_fold_and_nan_safety() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let (i32t, f32t) = (m.int(32), m.float());
        let (k0, k1, k2, k10, k20, k30) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(10),
            m.i32(20),
            m.i32(30),
        );
        let (t, f) = (m.bool(true), m.bool(false));
        let x = m.call(b, reads, vec![k1, k1]);
        let y = m.call(b, reads, vec![k2, k2]);
        let xf = m.cast(b, Cast::Bitcast, x, f32t);
        let yf = m.cast(b, Cast::Bitcast, y, f32t);

        let ic = m.cmp(b, pred::IULT, x, y);
        let nic = m.bin(b, Bin::Xor, ic, t);
        let mir_ic = m.cmp(b, pred::IULE, y, x);
        let fc = m.cmp(b, pred::OLT, xf, yf);
        let nfc = m.bin(b, Bin::Xor, fc, t);
        let mir_fc = m.cmp(b, pred::ULE, yf, xf);
        let ueq = m.cmp(b, pred::UEQ, xf, yf);
        let nueq = m.bin(b, Bin::Xor, ueq, t);
        let nan_eq = m.cmp(b, pred::OEQ, xf, xf);
        let nan_une = m.cmp(b, pred::UNE, xf, xf);

        let i1t = m.int(1);
        let opaque_b = m.cast(b, Cast::Trunc, x, i1t);
        let not_opaque = m.bin(b, Bin::Xor, opaque_b, t);
        let sel_flip = m.select(b, not_opaque, x, y);
        let c2 = m.cmp(b, pred::EQ, x, k10);
        let b2 = m.cmp(b, pred::EQ, y, k20);
        let sel_or = m.select(b, c2, t, b2);
        let sel_and = m.select(b, c2, b2, f);
        let sel_not = m.select(b, c2, f, t);
        let sel_k = m.select(b, c2, k10, k20);
        let eq_10 = m.cmp(b, pred::EQ, sel_k, k10);
        let eq_20 = m.cmp(b, pred::EQ, sel_k, k20);
        let eq_30 = m.cmp(b, pred::EQ, sel_k, k30);
        let z = m.cast(b, Cast::ZExt, c2, i32t);
        let z_eq0 = m.cmp(b, pred::EQ, z, k0);
        let z_eq1 = m.cmp(b, pred::EQ, z, k1);
        let z_ne1 = m.cmp(b, pred::NE, k1, z);
        let z_and1 = m.bin(b, Bin::And, z, k1);
        let z_and2 = m.bin(b, Bin::And, z, k2);

        let w = |m: &mut Module, v: V| m.cast(b, Cast::ZExt, v, i32t);
        let vals = [
            (w(&mut m, nic), w(&mut m, mir_ic)),
            (w(&mut m, nfc), w(&mut m, mir_fc)),
            (w(&mut m, nueq), w(&mut m, nan_eq)),
            (w(&mut m, nan_une), sel_flip),
            (w(&mut m, sel_or), w(&mut m, sel_and)),
            (w(&mut m, sel_not), w(&mut m, eq_10)),
            (w(&mut m, eq_20), w(&mut m, eq_30)),
            (w(&mut m, z_eq0), w(&mut m, z_eq1)),
            (w(&mut m, z_ne1), z_and1),
            (z_and2, k0),
        ];
        for (p, q) in vals {
            m.call(b, writes, vec![p, q]);
        }
        m.terminate(b, Term::Ret);
        m.optimise(FOLD | EXT_FOLD | REUSE | DEAD);

        let st = stores(&m, b);
        assert_eq!(st[0][0], st[0][1], "icmp IUGE(x,y) merges with IULE(y,x)");
        assert_eq!(st[1][0], st[1][1], "fcmp UGE(xf,yf) merges with ULE(yf,xf)");
        for &id in &m.blocks[b].body {
            if let Op::Cmp(p, _, _) = m.insts[id as usize].op {
                assert_ne!(p, pred::ONE, "must never emit fcmp ONE (AMD driver bug)");
            }
        }
        assert!(matches!(st[2][1], V::Inst(_)), "fcmp OEQ(xf, xf) must stay");
        assert!(matches!(st[3][0], V::Inst(_)), "fcmp UNE(xf, xf) must stay");
        let V::Inst(sf) = st[3][1] else { panic!() };
        assert!(
            matches!(m.insts[sf as usize].op, Op::Select(c, a, z) if (c, a, z) == (opaque_b, y, x))
        );
        let unwrap_zext = |v: V| match v {
            V::Inst(id) => match m.insts[id as usize].op {
                Op::Cast(Cast::ZExt, inner) => inner,
                _ => panic!("expected zext, got {:?}", m.insts[id as usize].op),
            },
            _ => panic!("expected inst, got {v:?}"),
        };
        let V::Inst(or_id) = unwrap_zext(st[4][0]) else { panic!() };
        assert!(matches!(m.insts[or_id as usize].op, Op::Bin(Bin::Or, a, b) if (a, b) == (c2, b2)));
        let V::Inst(and_id) = unwrap_zext(st[4][1]) else { panic!() };
        assert!(matches!(m.insts[and_id as usize].op, Op::Bin(Bin::And, a, b) if (a, b) == (c2, b2)));
        let V::Inst(not_id) = unwrap_zext(st[5][0]) else { panic!() };
        assert!(matches!(m.insts[not_id as usize].op, Op::Cmp(pred::NE, a, k) if (a, k) == (x, k10)));
        assert_eq!(unwrap_zext(st[5][1]), c2, "eq(select(c2,10,20),10) => c2");
        assert_eq!(unwrap_zext(st[6][0]), V::Inst(not_id), "eq(select(c2,10,20),20) => !c2");
        assert_eq!(st[6][1], k0, "eq(select(c2,10,20),30) => false");
        assert_eq!(unwrap_zext(st[7][0]), V::Inst(not_id), "eq(zext c2, 0) => !c2");
        assert_eq!(unwrap_zext(st[7][1]), c2, "eq(zext c2, 1) => c2");
        assert_eq!(unwrap_zext(st[8][0]), V::Inst(not_id), "ne(1, zext c2) => !c2");
        assert_eq!(st[8][1], z, "and(zext c2, 1) => zext c2");
        assert_eq!(st[9][0], k0, "and(zext c2, 2) => 0");
        m.write();
    }

    #[test]
    fn default_3071_enables_safe_passes_and_leaves_licm_off() {
        assert_eq!(DEFAULT, 3071);
        assert_eq!(DEFAULT, 63 | WIDE | FAST | EXT_FOLD | MEM_FWD | BARRIERS);
        let opt_all = ALL & !WIDE;

        let build = || {
            let mut k = kit();
            let (i32t, void) = (k.m.int(32), k.m.void());
            let bty = k.m.func_ty(void, vec![i32t, i32t]);
            k.m.ptr(bty);
            let barrier = k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
            let arr = k.m.array(4, i32t);
            let priv_g = k.m.global("p_g", arr, 0);
            let lds = k.m.global("s_g", arr, 3);
            let (k0, k1, k4, k8, k9, k80) = (
                k.m.i32(0),
                k.m.i32(1),
                k.m.i32(4),
                k.m.i32(8),
                k.m.i32(9),
                k.m.i32(80),
            );
            let x = k.m.call(k.b, k.reads, vec![k0, k1]);
            let mul8 = k.m.bin(k.b, Bin::Mul, x, k8);
            let p0 = k.m.element(k.b, priv_g, k0);
            k.m.store(k.b, p0, mul8);
            k.m.call(k.b, barrier, vec![k80, k9]);
            k.m.call(k.b, barrier, vec![k80, k9]);
            let p0_after_bar = k.m.load(k.b, p0);
            let lds0 = k.m.element(k.b, lds, k0);
            k.m.store(k.b, lds0, p0_after_bar);
            let (head, guarded, latch, exit) = (
                k.m.new_block(),
                k.m.new_block(),
                k.m.new_block(),
                k.m.new_block(),
            );
            k.m.terminate(k.b, Term::Br(head));
            let idx = k.m.phi(head, i32t);
            let inv = k.m.bin(head, Bin::Add, x, k4);
            let cond = k.m.cmp(head, pred::NE, x, k0);
            k.m.terminate(head, Term::CondBr(cond, guarded, latch));
            let spec_inv = k.m.bin(guarded, Bin::Xor, x, k4);
            let sum = k.m.bin(guarded, Bin::Add, inv, spec_inv);
            let sum = k.m.bin(guarded, Bin::Add, sum, idx);
            k.m.call(guarded, k.writes, vec![p0_after_bar, sum]);
            k.m.terminate(guarded, Term::Br(latch));
            let next = k.m.bin(latch, Bin::Add, idx, k1);
            let more = k.m.cmp(latch, pred::IULT, next, k4);
            k.m.terminate(latch, Term::CondBr(more, head, exit));
            k.m.set_phi(idx, vec![(k0, k.b), (next, latch)]);
            k.m.terminate(exit, Term::Ret);
            (k.m, k.b, head, guarded, mul8, p0_after_bar, inv, spec_inv)
        };

        let inst_id = |v: V| match v {
            V::Inst(id) => id,
            other => panic!("expected V::Inst, got {other:?}"),
        };
        let count_barriers = |m: &Module, b: usize| {
            m.blocks[b]
                .body
                .iter()
                .filter(|&&id| {
                    matches!(
                        &m.insts[id as usize].op,
                        Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.barrier"
                    )
                })
                .count()
        };

        let (mut m_def, entry, head, guarded, mul8, p0_ld, inv, spec_inv) = build();
        m_def.optimise(DEFAULT);
        assert!(
            matches!(m_def.insts[inst_id(mul8) as usize].op, Op::Bin(Bin::Shl, ..)),
            "DEFAULT=3007 must enable EXT_FOLD"
        );
        assert!(
            !m_def.blocks[entry].body.contains(&inst_id(p0_ld)),
            "DEFAULT=3007 must enable MEM_FWD"
        );
        assert_eq!(count_barriers(&m_def, entry), 1, "DEFAULT=3007 must enable BARRIERS");
        assert!(
            m_def.blocks[head].body.contains(&inst_id(inv)),
            "DEFAULT=3007 must leave LICM off"
        );
        assert!(
            m_def.blocks[guarded].body.contains(&inst_id(spec_inv)),
            "DEFAULT=3007 must leave SPEC_LICM off"
        );

        let (mut m_all, entry, head, guarded, _, _, inv, spec_inv) = build();
        m_all.optimise(opt_all);
        assert!(
            m_all.blocks[entry].body.contains(&inst_id(inv))
                && !m_all.blocks[head].body.contains(&inst_id(inv)),
            "ALL&!WIDE must enable LICM"
        );
        assert!(
            m_all.blocks[entry].body.contains(&inst_id(spec_inv))
                && !m_all.blocks[guarded].body.contains(&inst_id(spec_inv)),
            "ALL&!WIDE must enable SPEC_LICM"
        );
    }

    #[test]
    fn canonical_facts_propagate_flipped_comparisons() {
        let Diamond {
            k: Kit { mut m, writes, .. },
            x,
            y,
            then,
            other,
            ..
        } = diamond();
        let flipped_true = m.cmp(then, pred::IUGT, y, x);
        let flipped_false = m.cmp(then, pred::IULE, y, x);
        let s1 = m.select(then, flipped_true, x, y);
        let s2 = m.select(then, flipped_false, x, y);
        m.call(then, writes, vec![s1, s2]);
        let o1 = m.cmp(other, pred::IULE, y, x);
        let o2 = m.cmp(other, pred::IUGT, y, x);
        let s3 = m.select(other, o1, x, y);
        let s4 = m.select(other, o2, x, y);
        m.call(other, writes, vec![s3, s4]);
        m.optimise(FOLD | EXT_FOLD | FACTS | DEAD);
        assert_eq!(stores(&m, then), [[x, y]]);
        assert_eq!(stores(&m, other), [[x, y]]);
        m.write();
    }

    #[test]
    fn local_and_shared_memory_forwarding_non_aliasing_and_dse() {
        let mut k = kit();
        let (i32t, void) = (k.m.int(32), k.m.void());
        let arr = k.m.array(4, i32t);
        let priv_a = k.m.global("priv_a", arr, 0);
        let priv_b = k.m.global("priv_b", arr, 0);
        let lds = k.m.global("lds", arr, 3);
        let bty = k.m.func_ty(void, vec![i32t, i32t]);
        k.m.ptr(bty);
        let barrier = k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
        let (k0, k1, k2, k9, k80) = (k.m.i32(0), k.m.i32(1), k.m.i32(2), k.m.i32(9), k.m.i32(80));
        let v1 = k.m.call(k.b, k.reads, vec![k0, k0]);
        let v2 = k.m.call(k.b, k.reads, vec![k1, k1]);
        let dyn_idx = k.m.call(k.b, k.reads, vec![k2, k2]);

        let pa0 = k.m.element(k.b, priv_a, k0);
        let pa1 = k.m.element(k.b, priv_a, k1);
        let pb0 = k.m.element(k.b, priv_b, k0);
        let lds0 = k.m.element(k.b, lds, k0);
        let lds1 = k.m.element(k.b, lds, k1);
        k.m.store(k.b, pa0, v1);
        k.m.store(k.b, pa1, v2);
        k.m.store(k.b, pa0, v2);
        k.m.store(k.b, pb0, v1);
        k.m.store(k.b, lds0, v1);
        k.m.call(k.b, k.writes, vec![v1, v2]);
        let lds_read1 = k.m.load(k.b, lds0);
        k.m.call(k.b, k.writes, vec![v2, v1]);
        let lds_read2 = k.m.load(k.b, lds0);
        k.m.call(k.b, barrier, vec![k80, k9]);
        let pa0_after_bar = k.m.load(k.b, pa0);
        let lds0_after_bar = k.m.load(k.b, lds0);
        let pa_dyn = k.m.element(k.b, priv_a, dyn_idx);
        k.m.store(k.b, pa_dyn, v1);
        let pa0_after_dyn = k.m.load(k.b, pa0);
        let pb0_after_dyn = k.m.load(k.b, pb0);
        k.m.store(k.b, lds0, v1);
        let lds1_read = k.m.load(k.b, lds1);
        k.m.store(k.b, lds0, v2);
        let lds_dyn = k.m.element(k.b, lds, dyn_idx);
        k.m.store(k.b, lds1, v1);
        let lds_dyn_read = k.m.load(k.b, lds_dyn);
        k.m.store(k.b, lds1, v2);

        k.m.call(k.b, k.writes, vec![lds_read1, lds_read2]);
        k.m.call(k.b, k.writes, vec![pa0_after_bar, lds0_after_bar]);
        k.m.call(k.b, k.writes, vec![pa0_after_dyn, pb0_after_dyn]);
        k.m.call(k.b, k.writes, vec![lds1_read, lds_dyn_read]);
        k.m.terminate(k.b, Term::Ret);
        k.m.optimise(MEM_FWD | DEAD);

        let st = stores(&k.m, k.b);
        assert_eq!(st[2], [lds_read1, lds_read1]);
        assert_eq!(st[3][0], v2);
        assert_eq!(st[3][1], lds0_after_bar);
        assert_eq!(st[4][0], pa0_after_dyn);
        assert_eq!(st[4][1], v1);
        let count_stores_to = |ptr: V| -> usize {
            k.m.blocks[k.b]
                .body
                .iter()
                .filter(|&&id| matches!(k.m.insts[id as usize].op, Op::Store(p, _) if p == ptr))
                .count()
        };
        assert_eq!(count_stores_to(pa0), 1);
        assert_eq!(count_stores_to(lds0), 2);
        assert_eq!(count_stores_to(lds1), 2);
        k.m.write();
    }

    #[test]
    fn adjacent_redundant_barrier_elimination_and_read_after_read_coalescing() {
        let mut k = kit();
        let (i32t, void) = (k.m.int(32), k.m.void());
        let bty = k.m.func_ty(void, vec![i32t, i32t]);
        k.m.ptr(bty);
        let barrier = k.m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
        let arr = k.m.array(4, i32t);
        let lds = k.m.global("lds", arr, 3);
        let (k0, k1, k8, k9, k11, k80) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(8),
            k.m.i32(9),
            k.m.i32(11),
            k.m.i32(80),
        );
        let x = k.m.call(k.b, k.reads, vec![k0, k1]);
        k.m.call(k.b, barrier, vec![k80, k11]);
        let pure_sum = k.m.bin(k.b, Bin::Add, x, k1);
        k.m.call(k.b, barrier, vec![k80, k9]);
        let p0 = k.m.element(k.b, lds, k0);
        let lv = k.m.load(k.b, p0);
        k.m.call(k.b, barrier, vec![k80, k9]);
        k.m.call(k.b, barrier, vec![k80, k11]);
        k.m.call(k.b, barrier, vec![k80, k11]);
        k.m.store(k.b, p0, pure_sum);
        k.m.call(k.b, barrier, vec![k80, k8]);
        k.m.call(k.b, barrier, vec![k80, k1]);
        k.m.call(k.b, barrier, vec![k80, k9]);
        k.m.call(k.b, k.writes, vec![lv, pure_sum]);
        k.m.terminate(k.b, Term::Ret);
        k.m.optimise(BARRIERS);
        let modes: Vec<u64> = k.m.blocks[k.b]
            .body
            .iter()
            .filter_map(|&id| match &k.m.insts[id as usize].op {
                Op::Call(f, args) if k.m.funcs[*f as usize].name == "dx.op.barrier" => {
                    k.m.int_k(args[1]).map(|(_, m)| m)
                }
                _ => None,
            })
            .collect();
        assert_eq!(modes, vec![11, 9, 11, 8, 1, 9]);
        k.m.write();
    }

    #[test]
    fn licm_and_spec_licm_hoist_only_when_enabled() {
        let make = || {
            let mut k = kit();
            let (i32t, f32t) = (k.m.int(32), k.m.float());
            let uty = k.m.func_ty(f32t, vec![i32t, f32t]);
            let unary = k.m.function("dx.op.unary.f32", uty, Some(Attr::ReadNone), false);
            let (k0, k1, k4, k13) = (k.m.i32(0), k.m.i32(1), k.m.i32(4), k.m.i32(13));
            let slot = k.m.call(k.b, k.reads, vec![k0, k0]);
            let cond_v = k.m.call(k.b, k.reads, vec![k1, k0]);
            let xf = k.m.cast(k.b, Cast::Bitcast, slot, f32t);
            let (head, guarded, latch, exit) = (
                k.m.new_block(),
                k.m.new_block(),
                k.m.new_block(),
                k.m.new_block(),
            );
            k.m.terminate(k.b, Term::Br(head));
            let idx = k.m.phi(head, i32t);
            let guar_alu = k.m.bin(head, Bin::Add, slot, k1);
            let has_valid = k.m.cmp(head, pred::NE, cond_v, k0);
            k.m.terminate(head, Term::CondBr(has_valid, guarded, latch));
            let pure_sin = k.m.call(guarded, unary, vec![k13, xf]);
            let sin_i = k.m.cast(guarded, Cast::Bitcast, pure_sin, i32t);
            let sum = k.m.bin(guarded, Bin::Add, guar_alu, sin_i);
            k.m.call(guarded, k.writes, vec![idx, sum]);
            k.m.terminate(guarded, Term::Br(latch));
            let next = k.m.bin(latch, Bin::Add, idx, k1);
            let more = k.m.cmp(latch, pred::IULT, next, k4);
            k.m.terminate(latch, Term::CondBr(more, head, exit));
            k.m.set_phi(idx, vec![(k0, k.b), (next, latch)]);
            k.m.terminate(exit, Term::Ret);
            (k, guarded, guar_alu, pure_sin)
        };
        let inst_id = |v: V| match v {
            V::Inst(id) => id,
            _ => unreachable!(),
        };
        let (mut k1, g1, ga1, ps1) = make();
        k1.m.optimise(LICM);
        assert!(k1.m.blocks[k1.b].body.contains(&inst_id(ga1)));
        assert!(k1.m.blocks[g1].body.contains(&inst_id(ps1)));
        let (mut k2, _, ga2, ps2) = make();
        k2.m.optimise(LICM | SPEC_LICM);
        assert!(k2.m.blocks[k2.b].body.contains(&inst_id(ga2)));
        assert!(k2.m.blocks[k2.b].body.contains(&inst_id(ps2)));
        k2.m.write();
    }

    #[test]
    fn get_dimensions_is_never_hoisted_by_licm() {
        let mut k = kit();
        let (i32t, i8t) = (k.m.int(32), k.m.int(8));
        let i8p = k.m.ptr(i8t);
        let handle_ty = k.m.named_struct("dx.types.Handle", vec![i8p]);
        let dim_ty = k.m.named_struct("dx.types.Dimensions", vec![i32t, i32t, i32t, i32t]);
        let bind_ty = k.m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let i1t = k.m.int(1);
        let ch_ty = k.m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        let ch = k.m.function("dx.op.createHandleFromBinding", ch_ty, Some(Attr::ReadNone), false);
        let dims_ty = k.m.func_ty(dim_ty, vec![i32t, handle_ty, i32t]);
        let dims_fn = k.m.function("dx.op.getDimensions", dims_ty, Some(Attr::ReadOnly), false);
        let (k0, k1, k4, k72, k217) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(4),
            k.m.i32(72),
            k.m.i32(217),
        );
        let bind = [k0, k0, k0, k.m.i8(0)];
        let bind = k.m.aggregate(bind_ty, &bind);
        let bfalse = k.m.bool(false);
        let h = k.m.call(k.b, ch, vec![k217, bind, k0, bfalse]);
        let (head, exit) = (k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::Br(head));
        let idx = k.m.phi(head, i32t);
        let dims = k.m.call(head, dims_fn, vec![k72, h, k0]);
        let w = k.m.extract(head, dims, 0);
        let sum = k.m.bin(head, Bin::Add, w, idx);
        k.m.call(head, k.writes, vec![idx, sum]);
        let next = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next, k4);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        k.m.set_phi(idx, vec![(k0, k.b), (next, head)]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(ALL);
        let V::Inst(dims_id) = dims else { unreachable!() };
        assert!(
            k.m.blocks[head].body.contains(&dims_id),
            "dx.op.getDimensions must stay inside the loop even under LICM | SPEC_LICM"
        );
        assert!(!k.m.blocks[k.b].body.contains(&dims_id));
        k.m.write();
    }

    #[test]
    fn pure_metadata_srv_raw_buffer_loads_are_reused_and_hoisted() {
        use super::super::super::shader::{
            ROOT_CBV_SPACE, SLOT_MEMORY, SLOT_MEMORY_VAS, SLOT_STRIDES, SLOT_TABLE_STRIDES,
        };
        let mut k = kit();
        let (i32t, i8t, f32t) = (k.m.int(32), k.m.int(8), k.m.float());
        let i8p = k.m.ptr(i8t);
        let handle_ty = k.m.named_struct("dx.types.Handle", vec![i8p]);
        let props_ty = k.m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let bind_ty = k.m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let res_ret = k.m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let i1t = k.m.int(1);
        let ch_ty = k.m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        let ch = k.m.function("dx.op.createHandleFromBinding", ch_ty, Some(Attr::ReadNone), false);
        let ah_ty = k.m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        let ah = k.m.function("dx.op.annotateHandle", ah_ty, Some(Attr::ReadNone), false);
        let rbl_ty = k.m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        let rbl = k.m.function("dx.op.rawBufferLoad.f32", rbl_ty, Some(Attr::ReadOnly), false);

        let (k0, k1, k4, k139, k216, k217) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(4),
            k.m.i32(139),
            k.m.i32(216),
            k.m.i32(217),
        );
        let (iu, m1, bfalse) = (k.m.undef(i32t), k.m.i8(1), k.m.bool(false));
        let props_vals = [k.m.i32(11), k0];
        let props = k.m.aggregate(props_ty, &props_vals);
        let make_srv = |m: &mut Module, blk: usize, slot: u8, space: u32| -> V {
            let r = m.i32(u32::from(slot));
            let bind_vals = [r, r, m.i32(space), m.i8(0)];
            let bind = m.aggregate(bind_ty, &bind_vals);
            let h = m.call(blk, ch, vec![k217, bind, r, bfalse]);
            m.call(blk, ah, vec![k216, h, props])
        };
        let h_strides = make_srv(&mut k.m, k.b, SLOT_STRIDES, ROOT_CBV_SPACE);
        let h_tstrides = make_srv(&mut k.m, k.b, SLOT_TABLE_STRIDES, ROOT_CBV_SPACE);
        let h_mem = make_srv(&mut k.m, k.b, SLOT_MEMORY, ROOT_CBV_SPACE);
        let h_vas = make_srv(&mut k.m, k.b, SLOT_MEMORY_VAS, ROOT_CBV_SPACE);
        let h_plain = make_srv(&mut k.m, k.b, 0, ROOT_CBV_SPACE);

        let (head, exit) = (k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::Br(head));
        let idx = k.m.phi(head, i32t);
        let l_s1 = k.m.call(head, rbl, vec![k139, h_strides, k4, iu, m1, k4]);
        let l_ts = k.m.call(head, rbl, vec![k139, h_tstrides, k4, iu, m1, k4]);
        let l_mem1 = k.m.call(head, rbl, vec![k139, h_mem, k4, iu, m1, k4]);
        let l_va = k.m.call(head, rbl, vec![k139, h_vas, k4, iu, m1, k4]);
        let l_p1 = k.m.call(head, rbl, vec![k139, h_plain, k4, iu, m1, k4]);
        // Intervening write barrier/store blocks reuse of ordinary SRVs, not pure metadata SRVs.
        let e0 = k.m.extract(head, l_p1, 0);
        let e0i = k.m.cast(head, Cast::Bitcast, e0, i32t);
        k.m.call(head, k.writes, vec![idx, e0i]);
        let l_s2 = k.m.call(head, rbl, vec![k139, h_strides, k4, iu, m1, k4]);
        let l_mem2 = k.m.call(head, rbl, vec![k139, h_mem, k4, iu, m1, k4]);
        let l_p2 = k.m.call(head, rbl, vec![k139, h_plain, k4, iu, m1, k4]);
        let mut acc = idx;
        for l in [l_s1, l_ts, l_mem1, l_va, l_s2, l_mem2, l_p2] {
            let f = k.m.extract(head, l, 0);
            let fi = k.m.cast(head, Cast::Bitcast, f, i32t);
            acc = k.m.bin(head, Bin::Add, acc, fi);
        }
        k.m.call(head, k.writes, vec![idx, acc]);
        let next = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next, k4);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        k.m.set_phi(idx, vec![(k0, k.b), (next, head)]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(DEFAULT | LICM);
        let id_of = |v: V| match v {
            V::Inst(id) => id,
            _ => unreachable!(),
        };
        assert!(k.m.blocks[k.b].body.contains(&id_of(l_s1)), "SLOT_STRIDES load should hoist");
        assert!(k.m.blocks[k.b].body.contains(&id_of(l_ts)), "SLOT_TABLE_STRIDES load should hoist");
        assert!(k.m.blocks[k.b].body.contains(&id_of(l_mem1)), "SLOT_MEMORY load should hoist");
        assert!(k.m.blocks[k.b].body.contains(&id_of(l_va)), "SLOT_MEMORY_VAS load should hoist");
        assert!(!k.m.blocks[head].body.contains(&id_of(l_s2)), "duplicate SLOT_STRIDES load should CSE across store");
        assert!(!k.m.blocks[head].body.contains(&id_of(l_mem2)), "duplicate SLOT_MEMORY load should CSE across store");
        assert!(k.m.blocks[head].body.contains(&id_of(l_p1)), "ordinary SRV load must not hoist");
        assert!(k.m.blocks[head].body.contains(&id_of(l_p2)), "ordinary SRV load must not CSE across store");
        k.m.write();
    }

    #[test]
    fn known_low_zeros_and_page_base_are_exact() {
        let mut k = kit();
        let k0 = k.m.i32(0);
        let x = k.m.call(k.b, k.reads, vec![k0]);
        let k6 = k.m.i32(6);
        let aligned64 = k.m.bin(k.b, Bin::Shl, x, k6);
        assert_eq!(k.m.known_low_zeros(aligned64, 8), 6);
        let k16 = k.m.i32(16);
        let k32 = k.m.i32(32);
        let k64 = k.m.i32(64);
        let p16 = k.m.bin(k.b, Bin::Add, aligned64, k16);
        let p48 = k.m.bin(k.b, Bin::Add, p16, k32);
        let p64 = k.m.bin(k.b, Bin::Add, aligned64, k64);
        let k4 = k.m.i32(4);
        let k64k = k.m.i32(0x1_0000);
        let or4 = k.m.bin(k.b, Bin::Or, x, k4);
        let or_hi = k.m.bin(k.b, Bin::Or, x, k64k);
        assert_eq!(k.m.page_base(p16, 8), aligned64);
        assert_eq!(k.m.page_base(p48, 8), aligned64);
        assert_eq!(k.m.page_base(p64, 8), p64, "+64 on 64-byte aligned ptr may cross 64 KiB page");
        assert_eq!(k.m.page_base(or4, 8), x);
        assert_eq!(k.m.page_base(or_hi, 8), or_hi, "Or >= 0x10000 changes page");

        // 64-bit `zext -> shl i64 -> trunc i32 -> add` pattern from translated RT shaders.
        let i32t = k.m.int(32);
        let i64t = k.m.int(64);
        let y = k.m.call(k.b, k.reads, vec![k4]);
        let zx = k.m.cast(k.b, Cast::ZExt, x, i64t);
        let k63 = k.m.i32(63);
        let sh6_32 = k.m.bin(k.b, Bin::And, k6, k63);
        let sh6_64 = k.m.cast(k.b, Cast::ZExt, sh6_32, i64t);
        let shl64 = k.m.bin(k.b, Bin::Shl, zx, sh6_64);
        assert_eq!(k.m.known_low_zeros(shl64, 8), 6);
        let trunc64 = k.m.cast(k.b, Cast::Trunc, shl64, i32t);
        assert_eq!(k.m.known_low_zeros(trunc64, 8), 6);

        let zy = k.m.cast(k.b, Cast::ZExt, y, i64t);
        let k8_64 = k.m.int_const(i64t, 8);
        let shl256 = k.m.bin(k.b, Bin::Shl, zy, k8_64);
        let trunc256 = k.m.cast(k.b, Cast::Trunc, shl256, i32t);
        assert_eq!(k.m.known_low_zeros(trunc256, 8), 8);

        let sum64 = k.m.bin(k.b, Bin::Add, trunc64, trunc256);
        assert_eq!(k.m.known_low_zeros(sum64, 8), 6);

        // `SExt` preserves trailing zeros (and maps zero `i32` to 64 trailing zeros).
        let sx = k.m.cast(k.b, Cast::SExt, aligned64, i64t);
        assert_eq!(k.m.known_low_zeros(sx, 8), 6);
        let zero_zext = k.m.cast(k.b, Cast::ZExt, k0, i64t);
        assert_eq!(k.m.known_low_zeros(zero_zext, 8), 64);

        // `page_base` on `(sum64 + 64) + 12` stops at `chunk_lo = sum64 + 64`.
        let chunk_lo = k.m.bin(k.b, Bin::Add, sum64, k64);
        assert_eq!(k.m.known_low_zeros(chunk_lo, 8), 6);
        let k12 = k.m.i32(12);
        let plus76 = k.m.bin(k.b, Bin::Add, chunk_lo, k12);
        assert_eq!(k.m.page_base(plus76, 8), chunk_lo);
        let plus92 = k.m.bin(k.b, Bin::Add, plus76, k16);
        assert_eq!(k.m.page_base(plus92, 8), chunk_lo);
    }

    #[test]
    fn fold_bfrev_const_and_unsigned_zero_compares() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let uty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let unary_i32 = k.m.function("dx.op.unary.i32", uty, Some(Attr::ReadNone), false);
        let (k0, k1, k30, k255, k8) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(30),
            k.m.i32(255),
            k.m.i32(8),
        );
        let x = k.m.call(k.b, k.reads, vec![k0]);
        let rev1 = k.m.call(k.b, unary_i32, vec![k30, k1]);
        let masked = k.m.bin(k.b, Bin::And, rev1, k255);
        let shifted = k.m.bin(k.b, Bin::Shl, masked, k8);
        let pat = k.m.i32(0x1234_5678);
        let rev_pat = k.m.call(k.b, unary_i32, vec![k30, pat]);

        let ult0 = k.m.cmp(k.b, pred::IULT, x, k0);
        let uge0 = k.m.cmp(k.b, pred::IUGE, x, k0);
        let ugt0 = k.m.cmp(k.b, pred::IUGT, k0, x);
        let ule0 = k.m.cmp(k.b, pred::IULE, k0, x);
        let z_ult0 = k.m.cast(k.b, Cast::ZExt, ult0, i32t);
        let z_uge0 = k.m.cast(k.b, Cast::ZExt, uge0, i32t);
        let z_ugt0 = k.m.cast(k.b, Cast::ZExt, ugt0, i32t);
        let z_ule0 = k.m.cast(k.b, Cast::ZExt, ule0, i32t);

        k.m.call(k.b, k.writes, vec![rev1, shifted]);
        k.m.call(k.b, k.writes, vec![rev_pat, z_ult0]);
        k.m.call(k.b, k.writes, vec![z_uge0, z_ugt0]);
        k.m.call(k.b, k.writes, vec![z_ule0, x]);
        k.m.terminate(k.b, Term::Ret);

        k.m.optimise(FOLD | DEAD);
        let st = stores(&k.m, k.b);
        assert_eq!(k.m.int_k(st[0][0]), Some((32, 0x8000_0000)));
        assert_eq!(k.m.int_k(st[0][1]), Some((32, 0)));
        assert_eq!(
            k.m.int_k(st[1][0]),
            Some((32, u64::from(0x1234_5678u32.reverse_bits())))
        );
        assert_eq!(k.m.int_k(st[1][1]), Some((32, 0)), "IULT(x, 0) -> false");
        assert_eq!(k.m.int_k(st[2][0]), Some((32, 1)), "IUGE(x, 0) -> true");
        assert_eq!(k.m.int_k(st[2][1]), Some((32, 0)), "IUGT(0, x) -> false");
        assert_eq!(k.m.int_k(st[3][0]), Some((32, 1)), "IULE(0, x) -> true");
        assert!(
            !k.m.blocks[k.b]
                .body
                .iter()
                .any(|&id| matches!(k.m.insts[id as usize].op, Op::Call(f, _) if k.m.funcs[f as usize].name == "dx.op.unary.i32")),
            "constant Bfrev call must be eliminated"
        );
        k.m.write();
    }

    #[test]
    fn cse_distinguishes_fast_math_flags_on_float_binops() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let a_i = k.m.call(k.b, k.reads, vec![k0]);
        let b_i = k.m.call(k.b, k.reads, vec![k1]);
        let a = k.m.cast(k.b, Cast::Bitcast, a_i, f32t);
        let b = k.m.cast(k.b, Cast::Bitcast, b_i, f32t);

        let strict_div = k.m.bin(k.b, Bin::SDiv, a, b);
        let arcp_div_1 = k.m.bin_flags(k.b, Bin::SDiv, a, b, super::super::FMF_ARCP);
        let arcp_div_2 = k.m.bin_flags(k.b, Bin::SDiv, a, b, super::super::FMF_ARCP);

        let r0 = k.m.cast(k.b, Cast::Bitcast, strict_div, i32t);
        let r1 = k.m.cast(k.b, Cast::Bitcast, arcp_div_1, i32t);
        let r2 = k.m.cast(k.b, Cast::Bitcast, arcp_div_2, i32t);
        k.m.call(k.b, k.writes, vec![r0, r1]);
        k.m.call(k.b, k.writes, vec![r2, r1]);
        k.m.terminate(k.b, Term::Ret);

        k.m.optimise(REUSE | DEAD);
        let fdivs: Vec<u8> = k.m.blocks[k.b]
            .body
            .iter()
            .filter_map(|&id| {
                let inst = &k.m.insts[id as usize];
                matches!(inst.op, Op::Bin(Bin::SDiv, _, _)).then_some(inst.flags)
            })
            .collect();
        assert_eq!(
            fdivs,
            vec![0, super::super::FMF_ARCP],
            "strict fdiv and arcp fdiv must not merge, while duplicate arcp fdivs must CSE"
        );
        k.m.write();
    }

    #[test]
    fn bounded_tracks_i32_bitcast_phi_select_sign_bits_and_rejects_cycles() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let raw = k.m.call(k.b, k.reads, vec![k0, k1]);
        let cond = k.m.cmp(k.b, pred::NE, raw, k0);
        let then_b = k.m.new_block();
        let else_b = k.m.new_block();
        let join_b = k.m.new_block();
        let loop_b = k.m.new_block();
        let exit_b = k.m.new_block();

        k.m.terminate(k.b, Term::CondBr(cond, then_b, else_b));
        // then: sitofp -> bitcast i32 -> clear sign bit (& 0x7fffffff)
        let f_then = k.m.cast(then_b, Cast::SiToFp, raw, f32t);
        let b_then = k.m.cast(then_b, Cast::Bitcast, f_then, i32t);
        let mask_abs = k.m.i32(0x7FFF_FFFF);
        let abs_then = k.m.bin(then_b, Bin::And, b_then, mask_abs);
        k.m.terminate(then_b, Term::Br(join_b));

        // else: select between finite f32 bits and negated finite bits (^ 0x80000000)
        let f_one_bits = k.m.i32(1.0f32.to_bits());
        let mask_neg = k.m.i32(0x8000_0000);
        let neg_one = k.m.bin(else_b, Bin::Xor, f_one_bits, mask_neg);
        let sel_else = k.m.select(else_b, cond, f_one_bits, neg_one);
        k.m.terminate(else_b, Term::Br(join_b));

        // join: acyclic i32 phi -> bitcast float (MUST be bounded!)
        let phi_i = k.m.phi(join_b, i32t);
        k.m.set_phi(phi_i, vec![(abs_then, then_b), (sel_else, else_b)]);
        let f_join = k.m.cast(join_b, Cast::Bitcast, phi_i, f32t);
        // NaN bits in i32 select (MUST NOT be bounded!)
        let nan_bits = k.m.i32(f32::NAN.to_bits());
        let sel_nan = k.m.select(join_b, cond, f_one_bits, nan_bits);
        let f_nan = k.m.cast(join_b, Cast::Bitcast, sel_nan, f32t);
        k.m.terminate(join_b, Term::Br(loop_b));

        // loop: cyclic i32 phi -> bitcast float -> add 1.0 -> bitcast i32 (MUST NOT be bounded!)
        let loop_phi = k.m.phi(loop_b, i32t);
        let loop_f = k.m.cast(loop_b, Cast::Bitcast, loop_phi, f32t);
        let one_f = k.m.f32(1.0f32.to_bits());
        let next_f = k.m.bin(loop_b, Bin::Add, loop_f, one_f);
        let next_i = k.m.cast(loop_b, Cast::Bitcast, next_f, i32t);
        k.m.set_phi(loop_phi, vec![(phi_i, join_b), (next_i, loop_b)]);
        k.m.terminate(loop_b, Term::CondBr(cond, loop_b, exit_b));
        k.m.terminate(exit_b, Term::Ret);

        assert!(k.m.bounded(f_join, 12).is_some(), "acyclic i32 phi + select + sign-bit ops must be bounded");
        assert!(k.m.bounded(f_nan, 12).is_none(), "NaN bit pattern must NOT be bounded");
        assert!(k.m.bounded(loop_f, 12).is_none(), "cyclic loop-carried phi must NOT be bounded");
    }

    #[test]
    fn post_fold_strips_legacy_mul_and_fmad_guards_when_bounded() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let unary_ty = k.m.func_ty(f32t, vec![i32t, f32t]);
        k.m.ptr(unary_ty);
        let unary_f = k.m.function("dx.op.unary.f32", unary_ty, Some(Attr::ReadNone), false);
        let binary_ty = k.m.func_ty(f32t, vec![i32t, f32t, f32t]);
        k.m.ptr(binary_ty);
        let binary_f = k.m.function("dx.op.binary.f32", binary_ty, Some(Attr::ReadNone), false);
        let tert_ty = k.m.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
        k.m.ptr(tert_ty);
        let tert_f = k.m.function("dx.op.tertiary.f32", tert_ty, Some(Attr::ReadNone), false);

        let (k0, k1, op_abs, op_min, op_fmad) = (k.m.i32(0), k.m.i32(1), k.m.i32(6), k.m.i32(36), k.m.i32(46));
        let zero_f = k.m.f32(0);
        let raw_a = k.m.call(k.b, k.reads, vec![k0, k1]);
        let raw_b = k.m.call(k.b, k.reads, vec![k1, k0]);
        let a = k.m.cast(k.b, Cast::SiToFp, raw_a, f32t);
        let b = k.m.cast(k.b, Cast::SiToFp, raw_b, f32t);
        let c = k.m.cast(k.b, Cast::Bitcast, raw_a, f32t);

        // Guarded legacy_mul(a, b) with both finite -> collapses to plain Mul(a, b)
        let prod = k.m.bin(k.b, Bin::Mul, a, b);
        let abs_a = k.m.call(k.b, unary_f, vec![op_abs, a]);
        let abs_b = k.m.call(k.b, unary_f, vec![op_abs, b]);
        let mn = k.m.call(k.b, binary_f, vec![op_min, abs_a, abs_b]);
        let z_mul = k.m.cmp(k.b, pred::OEQ, mn, zero_f);
        let guarded_mul = k.m.select(k.b, z_mul, zero_f, prod);

        // Guarded legacy_fmad(a, b, c) with both finite -> collapses to plain FMad(a, b, c)
        let fused = k.m.call(k.b, tert_f, vec![op_fmad, a, b, c]);
        let add_c = k.m.bin(k.b, Bin::Add, zero_f, c);
        let guarded_fmad = k.m.select(k.b, z_mul, add_c, fused);

        let out_m = k.m.cast(k.b, Cast::Bitcast, guarded_mul, i32t);
        let out_f = k.m.cast(k.b, Cast::Bitcast, guarded_fmad, i32t);
        k.m.call(k.b, k.writes, vec![out_m, out_f]);
        k.m.terminate(k.b, Term::Ret);

        k.m.optimise(FOLD | EXT_FOLD | DEAD);
        assert!(
            !k.m.blocks[k.b].body.iter().any(|&id| matches!(k.m.insts[id as usize].op, Op::Select(..))),
            "both bounded legacy_mul and legacy_fmad guards must be eliminated"
        );
        k.m.write();
    }

    #[test]
    fn simplify_cfg_contracts_empty_trampolines_and_merges_linear_chains() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k2) = (k.m.i32(0), k.m.i32(1), k.m.i32(2));
        let raw = k.m.call(k.b, k.reads, vec![k0, k1]);
        let cond = k.m.cmp(k.b, pred::NE, raw, k0);

        let t1 = k.m.new_block();
        let t2 = k.m.new_block();
        let f1 = k.m.new_block();
        let join = k.m.new_block();
        let tail = k.m.new_block();

        // entry -> CondBr(t1, f1); t1 -> t2 -> join (empty chain); f1 -> join (empty); join -> tail
        k.m.terminate(k.b, Term::CondBr(cond, t1, f1));
        k.m.terminate(t1, Term::Br(t2));
        k.m.terminate(t2, Term::Br(join));
        k.m.terminate(f1, Term::Br(join));

        // Phi at join distinguishes t2 vs f1: one critical-edge trampoline must stay if needed,
        // while t1->t2 collapses to a single hop and join->tail merges cleanly!
        let p = k.m.phi(join, i32t);
        k.m.set_phi(p, vec![(k1, t2), (k2, f1)]);
        k.m.terminate(join, Term::Br(tail));
        k.m.call(tail, k.writes, vec![p, raw]);
        k.m.terminate(tail, Term::Ret);

        k.m.optimise(FOLD | EXT_FOLD | DEAD);
        let reached = k.m.reached();
        let live_blocks = reached.iter().filter(|&&r| r).count();
        // t1->t2 collapsed to a single critical-edge hop, critical edges into 2-pred `join`
        // are preserved, and `tail` merged cleanly into `join` (6 -> 4 live blocks).
        assert_eq!(
            live_blocks, 4,
            "expected 4 live blocks after trampoline contraction & linear merge, got {live_blocks}"
        );
        k.m.write();
    }
}
