//! RDNA 4 and DXIL lowering optimisations split out of `lower.rs` to keep
//! `lower.rs` well under the `xtask policy` file size limit.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::*;

/// Wait-counter flags decoded directly from console machine code.
mod wait {
    pub const VM: u8 = 1;
    pub const VS: u8 = 2;
    pub const LGKM: u8 = 4;
    pub const EXP: u8 = 8;
}

/// Scans machine instructions to recover preceding `s_waitcnt*` flags by byte offset.
fn wait_flags_by_offset(code: &[u8], wave64: bool) -> (bool, HashMap<usize, u8>) {
    let mut has_any = false;
    let mut out = HashMap::new();
    let Ok(list) = crate::gfx10::decode(code) else {
        return (false, out);
    };
    let mut pending = 0u8;
    for machine in list {
        let Some(name) = machine.name() else {
            pending = 0;
            continue;
        };
        let fields = machine.fields(wave64);
        let bits = match name {
            "s_waitcnt" => match fields {
                Fields::Sopp { imm } => {
                    let vm = (imm & 0xF) | ((imm >> 14) << 4);
                    let exp = (imm >> 4) & 7;
                    let lgkm = (imm >> 8) & 0x3F;
                    let mut w = 0u8;
                    if vm != 0x3F {
                        w |= wait::VM;
                    }
                    if exp != 7 {
                        w |= wait::EXP;
                    }
                    if lgkm != 0x3F {
                        w |= wait::LGKM;
                    }
                    w
                }
                _ => 0,
            },
            "s_waitcnt_vscnt" => match fields {
                Fields::Sop { imm: Some(imm), .. } if (imm & 0x3F) != 0x3F => wait::VS,
                _ => 0,
            },
            "s_waitcnt_vmcnt" => match fields {
                Fields::Sop { imm: Some(imm), .. } if (imm & 0x3F) != 0x3F => wait::VM,
                _ => 0,
            },
            "s_waitcnt_lgkmcnt" => match fields {
                Fields::Sop { imm: Some(imm), .. } if (imm & 0x3F) != 0x3F => wait::LGKM,
                _ => 0,
            },
            "s_waitcnt_expcnt" => match fields {
                Fields::Sop { imm: Some(imm), .. } if (imm & 7) != 7 => wait::EXP,
                _ => 0,
            },
            "s_wait_idle" => wait::VM | wait::VS | wait::LGKM | wait::EXP,
            _ => 0,
        };
        if bits != 0 {
            has_any = true;
            pending |= bits;
        } else if pending != 0 {
            out.insert(machine.offset, pending);
            pending = 0;
        }
    }
    (has_any, out)
}

#[cfg(test)]
thread_local! {
    /// Test hook for [`super::super::rdna_wave32`], for its thread only.
    pub(super) static TEST_RDNA_WAVE32: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
    /// Test hook for [`super::super::loop_limit_enabled`], for its thread only.
    pub(super) static TEST_LOOP_LIMIT_ENABLED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Test hook for [`super::super::narrow_barrier_on`], for its thread only.
    pub(super) static TEST_NARROW_BARRIER: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Test hook for [`super::super::mesh_alloc_counts_on`], for its thread only.
    pub(super) static TEST_MESH_ALLOC_COUNTS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Test hook for [`super::super::fast_rcp_on`], for its thread only.
    pub(super) static TEST_FAST_RCP: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Test hook for [`super::super::rdna_opt_on`], for its thread only.
    pub(super) static TEST_RDNA_OPT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Test hook for [`super::super::legacy_mul_plain_on`], for its thread only.
    pub(super) static TEST_LEGACY_MUL_PLAIN: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Test hook for [`super::super::memory_srv_on`], for its thread only.
    pub(in crate::emit) static TEST_MEMORY_SRV: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

thread_local! {
    /// Per-thread override to keep native Wave64 on shader containers that break under Wave32
    /// (such as `CS_TransmissionVolumetrics_Tiled`).
    static FORCE_WAVE64_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with RDNA Wave32 disabled on the current thread (used for `CS_TransmissionVolumetrics_Tiled`).
pub(in crate::emit) fn with_force_wave64<R>(f: impl FnOnce() -> R) -> R {
    let prev = FORCE_WAVE64_HERE.replace(true);
    let out = f();
    FORCE_WAVE64_HERE.set(prev);
    out
}

pub(super) fn force_wave64_here() -> bool {
    FORCE_WAVE64_HERE.get()
}

#[cfg(test)]
pub(in crate::emit) fn test_rdna_wave32() -> Option<u8> {
    TEST_RDNA_WAVE32.get()
}

#[cfg(test)]
pub(in crate::emit) fn test_loop_limit_enabled() -> Option<bool> {
    TEST_LOOP_LIMIT_ENABLED.get()
}

#[cfg(test)]
pub(in crate::emit) fn test_narrow_barrier() -> Option<bool> {
    TEST_NARROW_BARRIER.get()
}

#[cfg(test)]
pub(in crate::emit) fn test_mesh_alloc_counts() -> Option<bool> {
    TEST_MESH_ALLOC_COUNTS.get()
}

#[cfg(test)]
pub(in crate::emit) fn test_fast_rcp() -> Option<bool> {
    TEST_FAST_RCP.get()
}

#[cfg(test)]
pub(in crate::emit) fn test_rdna_opt() -> Option<bool> {
    TEST_RDNA_OPT.get()
}

#[cfg(test)]
pub(in crate::emit) fn test_legacy_mul_plain() -> Option<bool> {
    TEST_LEGACY_MUL_PLAIN.get()
}

#[cfg(test)]
pub(in crate::emit) fn test_memory_srv() -> Option<bool> {
    TEST_MEMORY_SRV.get()
}

/// Whether constant identity LDS accumulator inits are hoisted to entry
/// (`VESPER_LDS_INIT_HOIST=0` turns it off).
pub fn lds_init_hoist_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VESPER_LDS_INIT_HOIST").is_none_or(|v| v != "0"))
}

fn accumulator_identity(name: &str) -> Option<u32> {
    Some(match name.replace("_rtn", "").as_str() {
        "ds_min_u32" | "ds_and_b32" => u32::MAX,
        "ds_max_u32" | "ds_add_u32" | "ds_or_b32" | "ds_xor_b32" => 0,
        "ds_min_i32" => 0x7FFF_FFFF,
        "ds_max_i32" => 0x8000_0000,
        _ => return None,
    })
}

/// LDS dwords every write to which stores one constant at a constant address
/// and every atomic on which accumulates with that constant as identity.
pub(super) fn lds_init_hoists(p: &Program, dwords: u32) -> Vec<(u32, u32)> {
    let constant = |insts: &[Inst], i: usize, x: Value| -> Option<u32> {
        let d = insts[..i]
            .iter()
            .rposition(|j| j.writes.iter().any(|w| w.1 == x))?;
        let Fields::Valu(f) = &insts[d].fields else {
            return None;
        };
        let plain = insts[d].name() == "v_mov_b32"
            && f.abs == 0
            && f.neg == 0
            && !f.clamp
            && f.omod == 0
            && f.opsel == 0
            && f.sdwa.is_none()
            && f.dpp.is_none()
            && insts[d + 1..i]
                .iter()
                .all(|j| j.write(Reg::S(EXEC)).is_none() && j.write(Reg::S(EXEC + 1)).is_none());
        if !plain {
            return None;
        }
        match f.src.first()? {
            Operand::Const(c) => crate::resource::inline(*c),
            Operand::Literal(k) => Some(*k),
            _ => None,
        }
    };
    let operand = |insts: &[Inst], i: usize, o: Option<&Operand>| -> Option<u32> {
        let &Operand::Vector { reg, .. } = o? else {
            return None;
        };
        constant(insts, i, insts[i].read(Reg::V(reg))?)
    };
    let mut stores: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    let mut atomics: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for block in &p.blocks {
        let insts = &block.insts;
        for (i, inst) in insts.iter().enumerate() {
            let Fields::Ds {
                addr,
                data,
                offset0,
                offset1,
                gds,
                ..
            } = &inst.fields
            else {
                continue;
            };
            let name = inst.name();
            let is_lds = !(name.starts_with("ds_swizzle") || name.contains("permute"));
            if *gds || !is_lds || name.starts_with("ds_read") {
                continue;
            }
            let Some(base) = operand(insts, i, addr.as_ref()) else {
                return Vec::new();
            };
            let single = u32::from(*offset0) | (u32::from(*offset1) << 8);
            let dword = |bytes: u32| base.wrapping_add(bytes) / 4;
            match name {
                "ds_write_b32" | "ds_write2_b32" => {
                    let at: &[u32] = if name == "ds_write_b32" {
                        &[single]
                    } else {
                        &[u32::from(*offset0) * 4, u32::from(*offset1) * 4]
                    };
                    for (n, &bytes) in at.iter().enumerate() {
                        let Some(k) = operand(insts, i, data.get(n)) else {
                            return Vec::new();
                        };
                        stores.entry(dword(bytes)).or_default().push(k);
                    }
                }
                _ => {
                    let Some(identity) = accumulator_identity(name) else {
                        return Vec::new();
                    };
                    atomics.entry(dword(single)).or_default().push(identity);
                }
            }
        }
    }
    stores
        .into_iter()
        .filter_map(|(dword, values)| {
            let k = values[0];
            let ids = atomics.get(&dword)?;
            (dword < dwords && values.iter().all(|&v| v == k) && ids.iter().all(|&v| v == k))
                .then_some((dword, k))
        })
        .collect()
}

/// Whether a (`group >= 64`) console wave64 compute shader with LDS separates
/// every LDS write or non-`_rtn` commutative LDS atomic from every LDS read
/// (both RAW and WAR) with a full-group `s_barrier`, so AMD RDNA can run it in
/// Wave32 without `split_lds` barriers or implicit 64-lane lockstep assumptions.
pub(in crate::emit) fn lds_barrier_safe(p: &Program, st: &Structured, group: u32) -> bool {
    if group < 64 || super::super::group_sync() == 0 {
        return false;
    }
    let Some(all) = all_lane_blocks(st) else {
        return false;
    };
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut place = vec![usize::MAX; p.blocks.len()];
    for (n, &b) in order.iter().enumerate() {
        place[b] = n;
    }
    let back = |from: usize, to: usize| {
        let at = |b: usize| place.get(b).copied().unwrap_or(usize::MAX);
        at(from) != usize::MAX && at(to) <= at(from)
    };
    if st
        .exits
        .iter()
        .enumerate()
        .any(|(b, e)| matches!(*e, LaneExit::Jump(t) if back(b, t)))
    {
        return false;
    }
    let has_full_barrier = p.blocks.iter().enumerate().any(|(b, blk)| {
        all.get(b).copied().unwrap_or(false)
            && blk.insts.iter().any(|i| i.name() == "s_barrier")
    });
    if !has_full_barrier {
        return false;
    }
    let is_lds = |i: &Inst| {
        matches!(i.fields, Fields::Ds { .. })
            && !(i.name().starts_with("ds_swizzle") || i.name().contains("permute"))
    };
    let n = p.blocks.len();
    const SEEN_WRITE: u8 = 1;
    const SEEN_READ: u8 = 2;
    const SEEN_ATOMIC: u8 = 4;
    let mut state_in = vec![0u8; n];
    let mut state_out = vec![0u8; n];
    let mut changed = true;
    while changed {
        changed = false;
        for b in 0..n {
            if place[b] == usize::MAX {
                continue;
            }
            let mut st_b = 0u8;
            for &pred in &p.blocks[b].preds {
                st_b |= state_out[pred];
            }
            let inn = st_b;
            let full_bar_blk = all.get(b).copied().unwrap_or(false);
            for inst in &p.blocks[b].insts {
                let name = inst.name();
                if name == "s_barrier" && full_bar_blk {
                    st_b = 0;
                    continue;
                }
                if !is_lds(inst) {
                    continue;
                }
                // Pure `ds_read*`, `ds_write*`, and non-`_rtn` commutative LDS
                // atomics separated from reads and writes by full-group `s_barrier`
                // are safe across Wave64 -> Wave32 split.
                if name.starts_with("ds_read") {
                    if (st_b & (SEEN_WRITE | SEEN_ATOMIC)) != 0 {
                        return false;
                    }
                    st_b |= SEEN_READ;
                } else if name.starts_with("ds_write") {
                    if (st_b & (SEEN_READ | SEEN_WRITE | SEEN_ATOMIC)) != 0 {
                        return false;
                    }
                    st_b |= SEEN_WRITE;
                } else if matches!(
                    name,
                    "ds_add_u32"
                        | "ds_min_u32"
                        | "ds_max_u32"
                        | "ds_min_i32"
                        | "ds_max_i32"
                        | "ds_or_b32"
                        | "ds_and_b32"
                        | "ds_xor_b32"
                ) {
                    if (st_b & (SEEN_READ | SEEN_WRITE)) != 0 {
                        return false;
                    }
                    st_b |= SEEN_ATOMIC;
                } else {
                    return false;
                }
            }
            if inn != state_in[b] || st_b != state_out[b] {
                state_in[b] = inn;
                state_out[b] = st_b;
                changed = true;
            }
        }
    }
    true
}

/// [`super::wave_local`] without strict `v_readfirstlane_b32` checking.
pub(in crate::emit) fn wave_local(p: &Program, st: &Structured) -> Result<(), (usize, &'static str)> {
    wave_local_checked(p, st, None)
}

/// [`wave_local`] with an added soundness guard for opt-in RDNA Wave32 Mode 2:
/// rejects any `v_readfirstlane_b32` outside `waterfall.reads`, `own_bits`,
/// `Wave::Base`, and `lane_uniform`.
pub(in crate::emit) fn wave_local_strict(
    p: &Program,
    st: &Structured,
    res: &Resources,
) -> Result<(), (usize, &'static str)> {
    wave_local_checked(p, st, Some(res))
}

fn wave_local_checked(
    p: &Program,
    st: &Structured,
    strict_res: Option<&Resources>,
) -> Result<(), (usize, &'static str)> {
    use super::super::wave::{Op, Shape};
    const FIRST: Why = "a wave's first-lane number used as data";
    const TOTAL: Why = "a count or sum over the wave used as data";
    const PREFIX: Why = "a count or sum over the lanes below used without a reserved base";
    const MIXED: Why = "a value that depends on the wave on some paths only";
    const EFFECT: Why = "a write by the wave's first lane other than its reservation";
    const FIRSTLANE_VARYING: Why = "a first-lane read of a lane-varying value";
    let (uniform, own_bits) = if strict_res.is_some() {
        let uniform = all_lane_blocks(st)
            .map(|all| lane_uniform(p, st, &all, None))
            .unwrap_or_default();
        let own_bits = if own_bits_on() {
            super::super::own_bits::find(p, st, false)
        } else {
            Default::default()
        };
        (uniform, own_bits)
    } else {
        (HashSet::new(), Default::default())
    };
    fn of(kind: &HashMap<Value, Wave>, v: Option<Value>) -> Wave {
        v.and_then(|v| kind.get(&v).copied()).unwrap_or(Wave::Plain)
    }
    fn put(kind: &mut HashMap<Value, Wave>, v: Value, k: Wave) {
        if k == Wave::Plain {
            kind.remove(&v);
        } else {
            kind.insert(v, k);
        }
    }
    let wild = |k: Wave| !matches!(k, Wave::Plain | Wave::Base);
    let why = |k: Wave| match k {
        Wave::First => FIRST,
        Wave::Total(_) => TOTAL,
        Wave::Prefix => PREFIX,
        _ => MIXED,
    };
    let first_mask = |firsts: &HashSet<Value>, m: Option<Value>| {
        m.and_then(|m| st.masks.get(&m)).is_some_and(|&b| {
            st.bools
                .support(b)
                .iter()
                .any(|a| matches!(a, Atom::Lane(v) if firsts.contains(v)))
        })
    };
    let step = |inst: &Inst, kind: &HashMap<Value, Wave>, firsts: &mut HashSet<Value>| -> Result<(Wave, bool), Why> {
        let name = inst.name();
        let val = |op: &Operand| match *op {
            Operand::Vector { reg, .. } => inst.read(Reg::V(reg)),
            Operand::Scalar { code, .. } if code != NULL => inst.read(Reg::S(code)),
            _ => None,
        };
        let ops: Vec<Operand> = match &inst.fields {
            Fields::Valu(v) => v.src.clone(),
            Fields::Sop { dst, src, .. } => {
                let mut o = src.clone();
                if matches!(name, "s_addk_i32" | "s_mulk_i32") {
                    o.extend(dst.iter().copied());
                }
                o
            }
            Fields::Buffer { data, .. } if name.contains("_atomic_") || name.contains("_store_") => {
                data.iter().copied().collect()
            }
            _ => Vec::new(),
        };
        let kinds: Vec<Wave> = ops.iter().map(|o| of(kind, val(o))).collect();
        let named: Vec<Value> = ops.iter().filter_map(&val).collect();
        for &(r, v) in &inst.reads {
            let kept = matches!(r, Reg::V(_)) && inst.writes.iter().any(|w| w.0 == r);
            if matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1) || kept || named.contains(&v) {
                continue;
            }
            let k = of(kind, Some(v));
            if wild(k) {
                return Err(why(k));
            }
        }
        let w = kinds.iter().copied().find(|&k| wild(k)).unwrap_or(Wave::Mixed);
        let sum = |k: Wave| k == Wave::Total(Op::AddU);
        let is_mask = |o: &Operand| {
            val(o).is_some_and(|v| st.masks.contains_key(&v) || st.highs.contains_key(&v))
        };
        let mut reserved = false;
        let out = match (name, &kinds[..]) {
            ("s_ff1_i32_b64" | "s_ff1_i32_b32", _) if ops.first().is_some_and(is_mask) => Wave::First,
            ("s_bcnt1_i32_b64" | "s_bcnt1_i32_b32", _) if ops.first().is_some_and(is_mask) => {
                Wave::Total(Op::AddU)
            }
            ("v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32", [_, b]) => {
                match (matches!(ops[0], Operand::Scalar { .. }), *b) {
                    (_, Wave::Prefix) | (true, Wave::Plain | Wave::Base) => Wave::Prefix,
                    (false, Wave::Plain | Wave::Base) => Wave::Plain,
                    (_, k) => return Err(why(k)),
                }
            }
            _ if !kinds.iter().any(|&k| wild(k)) => {
                let derives = matches!(inst.fields, Fields::Valu(_) | Fields::Sop { .. });
                if derives && kinds.contains(&Wave::Base) { Wave::Base } else { Wave::Plain }
            }
            ("v_mov_b32" | "s_mov_b32", [k]) => *k,
            ("v_cmp_eq_i32" | "v_cmp_eq_u32" | "v_cmpx_eq_i32" | "v_cmpx_eq_u32", [a, b]) => {
                let lane = match (*a, *b) {
                    (Wave::First, k) if !wild(k) => &ops[1],
                    (k, Wave::First) if !wild(k) => &ops[0],
                    _ => return Err(why(w)),
                };
                if !matches!(lane, Operand::Vector { .. }) {
                    return Err(FIRST);
                }
                let mask = match &inst.fields {
                    _ if name.starts_with("v_cmpx") => inst.write(Reg::S(EXEC)),
                    Fields::Valu(v) => match v.dst {
                        Some(Operand::Scalar { code, .. }) => inst.write(Reg::S(code)),
                        _ => None,
                    },
                    _ => None,
                };
                firsts.extend(mask);
                Wave::Plain
            }
            ("v_add_nc_u32" | "s_add_i32", [a, b]) => match (*a, *b) {
                (Wave::Prefix, Wave::Base) | (Wave::Base, Wave::Prefix) => Wave::Base,
                (Wave::Prefix, Wave::Plain | Wave::Prefix) | (Wave::Plain, Wave::Prefix) => Wave::Prefix,
                (x, y) if sum(x) && sum(y) => x,
                _ => return Err(why(w)),
            },
            ("v_sub_nc_u32" | "s_sub_i32", [a, b]) => match (*a, *b) {
                (Wave::Base, Wave::Prefix) => Wave::Base,
                (Wave::Prefix, Wave::Plain) => Wave::Prefix,
                (Wave::Plain, y) if sum(y) && matches!(ops[0], Operand::Const(128)) => y,
                _ => return Err(why(w)),
            },
            ("s_mul_i32" | "v_mul_lo_u32" | "v_mul_u32_u24", [a, b]) => match (*a, *b) {
                (x, Wave::Plain) | (Wave::Plain, x) if sum(x) || x == Wave::Prefix => x,
                _ => return Err(why(w)),
            },
            ("s_lshl_b32", [x, Wave::Plain]) | ("v_lshlrev_b32", [Wave::Plain, x])
                if sum(*x) || *x == Wave::Prefix =>
            {
                *x
            }
            ("v_lshl_add_u32", [Wave::Prefix, Wave::Plain, c]) if !wild(*c) => {
                if *c == Wave::Base { Wave::Base } else { Wave::Prefix }
            }
            (_, [Wave::Total(op)]) if name.contains("_atomic_") => {
                let want = match op {
                    Op::AddU => "buffer_atomic_add",
                    Op::MinU => "buffer_atomic_umin",
                    Op::MaxU => "buffer_atomic_umax",
                    Op::MinI => "buffer_atomic_smin",
                    Op::MaxI => "buffer_atomic_smax",
                    Op::Or => "buffer_atomic_or",
                    Op::And => "buffer_atomic_and",
                    Op::Xor => "buffer_atomic_xor",
                    _ => "",
                };
                if name != want || !first_mask(firsts, inst.read(Reg::S(EXEC))) {
                    return Err(TOTAL);
                }
                reserved = true;
                Wave::Base
            }
            _ => return Err(why(w)),
        };
        Ok((out, reserved))
    };
    let sections: Vec<_> = (0..p.blocks.len()).map(|b| super::super::wave::sections(p, b)).collect();
    let order = crate::ir::reverse_postorder(&p.blocks);
    let pass = |kind: &mut HashMap<Value, Wave>, firsts: &mut HashSet<Value>, check: bool| -> Result<(), (usize, Why)> {
        for &b in &order {
            let block = &p.blocks[b];
            for phi in &block.phis {
                let mut k = Wave::Plain;
                for (n, &a) in phi.args.iter().enumerate() {
                    let x = of(kind, Some(a));
                    k = match (k, x) {
                        _ if n == 0 => x,
                        (k, x) if k == x => k,
                        (Wave::Plain, m @ (Wave::Base | Wave::Prefix))
                        | (m @ (Wave::Base | Wave::Prefix), Wave::Plain) => m,
                        _ => Wave::Mixed,
                    };
                }
                put(kind, phi.value, k);
            }
            for (i, inst) in block.insts.iter().enumerate() {
                if let Some((_, sec)) = sections[b].iter().find(|(s, sec)| i > **s && i < sec.end) {
                    for &(_, w) in &inst.writes {
                        let k = match sec.shapes.get(&w) {
                            None => Wave::Mixed,
                            Some(&Shape::K(_)) => Wave::Plain,
                            Some(&Shape::Value(v)) => of(kind, Some(v)),
                            Some(&Shape::Masked(src, _, _)) => of(kind, Some(src)),
                            Some(&Shape::Active(op, src, mask, _)) => match of(kind, Some(src)) {
                                Wave::Plain | Wave::Base => Wave::Total(op),
                                Wave::Total(o) if o == op && first_mask(firsts, Some(mask)) => Wave::Total(op),
                                _ => Wave::Mixed,
                            },
                            Some(&Shape::Prefix(Op::AddU, src, mask, _, _)) => match of(kind, Some(src)) {
                                Wave::Plain | Wave::Base => Wave::Prefix,
                                Wave::Total(Op::AddU) if first_mask(firsts, Some(mask)) => Wave::Prefix,
                                _ => Wave::Mixed,
                            },
                            Some(_) => Wave::Mixed,
                        };
                        put(kind, w, k);
                    }
                    continue;
                }
                let name = inst.name();
                if name.starts_with("s_cbranch") {
                    continue;
                }
                let (k, reserved) = match step(inst, kind, firsts) {
                    Ok(r) => r,
                    Err(why) if check => return Err((inst.machine.offset, why)),
                    Err(_) => (Wave::Mixed, false),
                };
                if check
                    && name == "v_readfirstlane_b32"
                    && let Some(res) = strict_res
                {
                    let in_waterfall = inst
                        .writes
                        .first()
                        .is_some_and(|w| res.waterfall.reads.contains(&w.1));
                    let src_ok = match &inst.fields {
                        Fields::Valu(v) => match v.src.first() {
                            Some(&Operand::Vector { reg, .. }) => inst
                                .read(Reg::V(reg))
                                .is_some_and(|x| {
                                    own_bits.alike.contains(&x)
                                        || of(kind, Some(x)) == Wave::Base
                                        || uniform.contains(&x)
                                }),
                            Some(_) => true,
                            None => false,
                        },
                        _ => false,
                    };
                    if !in_waterfall && !src_ok {
                        return Err((inst.machine.offset, FIRSTLANE_VARYING));
                    }
                }
                let effect = matches!(inst.fields, Fields::Exp { .. })
                    || matches!(inst.fields, Fields::Flat { .. }) && !name.starts_with("global_load_")
                    || name.contains("store")
                    || name.contains("atomic")
                    || matches!(inst.fields, Fields::Ds { .. })
                        && !(name.starts_with("ds_read")
                            || name.starts_with("ds_swizzle")
                            || name.contains("permute"));
                if check && effect && !reserved && first_mask(firsts, inst.read(Reg::S(EXEC))) {
                    return Err((inst.machine.offset, EFFECT));
                }
                let guarded = st.guards[b][i].is_some();
                for &(r, w) in &inst.writes {
                    let mut kw = match r {
                        Reg::Scc if !name.starts_with("s_bcnt1") => {
                            if wild(k) { Wave::Mixed } else { Wave::Plain }
                        }
                        _ => k,
                    };
                    if guarded
                        && matches!(r, Reg::V(_))
                        && kw == Wave::Plain
                        && matches!(of(kind, inst.read(r)), Wave::First | Wave::Total(_) | Wave::Prefix)
                    {
                        kw = Wave::Mixed;
                    }
                    put(kind, w, kw);
                }
            }
            if check
                && let Some(last) = block.insts.last()
                && last.name().starts_with("s_cbranch_scc")
                && let Some(scc) = last.read(Reg::Scc)
                && wild(of(kind, Some(scc)))
            {
                let own = matches!(st.exits[b], LaneExit::Branch { when, .. }
                    if !st.bools.support(when).iter().any(|a| matches!(a, Atom::Uniform(v) if *v == scc)));
                if !own {
                    return Err((last.machine.offset, TOTAL));
                }
            }
        }
        Ok(())
    };
    let mut kind: HashMap<Value, Wave> = HashMap::new();
    let mut firsts: HashSet<Value> = HashSet::new();
    let mut settled = false;
    for _ in 0..16 {
        let before = (kind.clone(), firsts.len());
        pass(&mut kind, &mut firsts, false)?;
        if (&before.0, before.1) == (&kind, firsts.len()) {
            settled = true;
            break;
        }
    }
    if !settled {
        return Err((0, MIXED));
    }
    pass(&mut kind, &mut firsts, true)
}

#[derive(Debug, Clone)]
pub(super) enum MeshAllocExpr {
    Val(Value),
    Const(u32),
    Bin(Bin, Box<MeshAllocExpr>, Box<MeshAllocExpr>),
    BfeU32(Box<MeshAllocExpr>, Box<MeshAllocExpr>),
}

#[derive(Debug, Clone)]
pub(super) struct MeshAllocPlan {
    pub block: usize,
    pub after_inst: Option<usize>,
    pub expr: MeshAllocExpr,
}

impl<'a> Lower<'a> {
    pub(super) fn dominates(&self, a: usize, mut b: usize) -> bool {
        while b != a {
            let d = *self.idom.get(b).unwrap_or(&usize::MAX);
            if d == b || d == usize::MAX {
                return false;
            }
            b = d;
        }
        true
    }

    fn val_ready_at(&self, v: Value, block: usize) -> bool {
        if self.params.contains_key(&v) {
            return true;
        }
        match self.vals.get(&v) {
            Some(Val::I32(V::Const(_)) | Val::Bit(V::Const(_))) => true,
            Some(Val::I32(_) | Val::Bit(_)) => self.def_block.get(&v).is_none_or(|&db| {
                self.dominates(db, block)
            }),
            _ => false,
        }
    }

    fn can_hoist_heap_index(&self, load: Site) -> bool {
        if !self.scalar.contains_key(&load) {
            return false;
        }
        let Some(li) = self
            .x
            .p
            .blocks
            .get(load.0)
            .and_then(|b| b.insts.get(load.1))
        else {
            return false;
        };
        let Fields::Smem {
            base: Operand::Scalar { code, .. },
            soffset,
            ..
        } = &li.fields
        else {
            return false;
        };
        let Some(base_v) = li.read(Reg::S(*code)) else {
            return false;
        };
        if !self.val_ready_at(base_v, load.0) {
            return false;
        }
        match *soffset {
            Operand::Scalar { code: NULL, .. } | Operand::Literal(_) => true,
            Operand::Const(253) => li.read(Reg::Scc).is_some_and(|v| self.val_ready_at(v, load.0)),
            Operand::Const(_) => true,
            Operand::Scalar { code, .. } => li.read(Reg::S(code)).is_some_and(|v| self.val_ready_at(v, load.0)),
            Operand::Vector { reg, .. } => li.read(Reg::V(reg)).is_some_and(|v| self.val_ready_at(v, load.0)),
            _ => false,
        }
    }

    /// DXIL block to emit loop-invariant `Source::Loaded` descriptor work in:
    /// `self.tail[load.0]` before its terminator when `load.0` strictly dominates `self.cur_ir`.
    pub(super) fn hoist_loaded_block(&self, load: Site) -> usize {
        if !self.x.res.waterfall.loads.contains(&load)
            && load.0 != self.cur_ir
            && self.dominates(load.0, self.cur_ir)
            && let Some(dst_blk) = self.tail[load.0]
            && self.can_hoist_heap_index(load)
        {
            dst_blk
        } else {
            self.cur
        }
    }

    /// Converts a raw D3D12 buffer byte size (`n`) into structured element count
    /// when `props` indicates a structured-as-raw view (`props.0 & 0xFF == 11`).
    pub(super) fn scale_slot_count(
        &mut self,
        src: &Source,
        props: (u32, u32),
        used: Option<crate::native::UsedResource>,
        counted: bool,
        n: V,
    ) -> Result<V, Why> {
        let stride = used.map_or(0, |u| u.stride);
        if props.0 & 0xFF == 11 && stride > 1 {
            let k = self.s.m.i32(stride);
            Ok(self.s.m.bin(self.cur, Bin::UDiv, n, k))
        } else if props.0 & 0xFF == 11
            && counted
            && let Some(stride) = self.slot_stride(src)?
        {
            let c = self.cur;
            let (i32t, one) = (self.s.t.i32, self.s.m.i32(1));
            let k = self.s.op(c, "binary.i32", Attr::ReadNone, i32t, 39, &[stride, one]);
            Ok(self.s.m.bin(c, Bin::UDiv, n, k))
        } else {
            Ok(n)
        }
    }

    /// Element/byte count of the heap or table buffer view `src` names, from
    /// `VIEW_COUNTS` inside `SLOT_STRIDES` / `SLOT_TABLE_STRIDES`.
    pub(super) fn slot_count(&mut self, src: &Source) -> Result<Option<V>, Why> {
        let Source::Loaded { load, first } = src else {
            return Ok(None);
        };
        let srv_slot = match self
            .scalar
            .get(load)
            .and_then(|a| self.x.native.layout.get(a.param))
            .map(|p| p.root)
        {
            Some(RootType::ResourceHeap) => super::super::shader::SLOT_STRIDES,
            Some(RootType::Table) => super::super::shader::SLOT_TABLE_STRIDES,
            _ => return Ok(None),
        };
        Ok(Some(self.hoisted_slot_dword(
            *load,
            *first,
            srv_slot,
            super::super::shader::VIEW_COUNTS / 4,
        )?))
    }

    /// The host's word for the buffer view `src` names: its stride and format kind
    /// (`SLOT_STRIDES` for `ResourceHeap`, `SLOT_TABLE_STRIDES` for `Table` when `allow_table`).
    pub(super) fn slot_word(&mut self, src: &Source, allow_table: bool) -> Result<Option<V>, Why> {
        let Source::Loaded { load, first } = src else {
            return Ok(None);
        };
        let srv_slot = match self
            .scalar
            .get(load)
            .and_then(|a| self.x.native.layout.get(a.param))
            .map(|p| p.root)
        {
            Some(RootType::ResourceHeap) => super::super::shader::SLOT_STRIDES,
            Some(RootType::Table) if allow_table => super::super::shader::SLOT_TABLE_STRIDES,
            _ => return Ok(None),
        };
        Ok(Some(self.hoisted_slot_dword(*load, *first, srv_slot, 0)?))
    }

    fn hoisted_slot_dword(
        &mut self,
        load: Site,
        first: u8,
        srv_slot: u8,
        from: u32,
    ) -> Result<V, Why> {
        let target_blk = self.hoist_loaded_block(load);
        let key = (target_blk, load, first, from);
        if let Some(&v) = self.strides.get(&key) {
            return Ok(v);
        }
        let saved_cur = std::mem::replace(&mut self.cur, target_blk);
        let next_ir = if target_blk == saved_cur {
            self.cur_ir
        } else {
            load.0
        };
        let saved_ir = std::mem::replace(&mut self.cur_ir, next_ir);
        let res = (|| -> Result<V, Why> {
            let slot = self.heap_index(load, first, false)?;
            Ok(self.slot_dword(srv_slot, slot, from))
        })();
        self.cur = saved_cur;
        self.cur_ir = saved_ir;
        let v = res?;
        self.strides.insert(key, v);
        Ok(v)
    }

    fn slot_dword(&mut self, srv_slot: u8, slot: V, from: u32) -> V {
        let c = self.cur;
        let last = self.s.m.i32(super::super::shader::SLOT_STRIDES_COUNT - 1);
        let i32t = self.s.t.i32;
        let slot = self.s.op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[slot, last]);
        self.s.m.tag(slot, Tag::Clamp);
        let slot = if from != 0 {
            let from = self.s.m.i32(from);
            self.s.m.bin(c, Bin::Add, slot, from)
        } else {
            slot
        };
        let two = self.s.m.i32(2);
        let byte = self.s.m.bin(c, Bin::Shl, slot, two);
        let h = self.s.root_srv_handle(srv_slot);
        let iu = self.s.m.undef(self.s.t.i32);
        let mask = self.s.m.i8(1);
        let align = self.s.m.i32(4);
        let r = self.s.op(
            c,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            self.s.t.res_ret,
            139,
            &[h, byte, iu, mask, align],
        );
        let f = self.s.m.extract(c, r, 0);
        self.as_int(f)
    }

    /// Hoists constant identity LDS accumulator initialisations (e.g. water-tile
    /// min/max written by thread 0 after early returns) to the entry block behind
    /// a group barrier (`VESPER_LDS_INIT_HOIST=0` turns it off).
    pub(super) fn hoist_lds_inits(&mut self) {
        let StageIo::Cs(cs) = self.x.native.io else {
            return;
        };
        if self.s.mesh.is_some() || !lds_init_hoist_on() {
            return;
        }
        let inits = lds_init_hoists(self.x.p, cs.lds_bytes() / 4);
        if inits.is_empty() {
            return;
        }
        let e = self.s.entry;
        let lds = self.s.lds();
        for (dword, value) in inits {
            let (at, k) = (self.s.m.i32(dword), self.s.m.i32(value));
            let ptr = self.s.m.element(e, lds, at);
            self.s.m.store(e, ptr, k);
        }
        let mode = self.s.m.i32(super::meeting_mode());
        let void = self.s.t.void;
        self.s.op(e, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
    }

    /// Computes the minimal sound `dx.op.barrier` mode for each `s_barrier` site
    /// via CFG UAV-write reachability and console `s_waitcnt*` flags.
    pub(super) fn compute_barrier_modes(&mut self) {
        let p = self.x.p;
        if !p
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|i| i.name() == "s_barrier")
        {
            return;
        }
        let (has_waitcnt, wait_map) =
            wait_flags_by_offset(&self.x.native.code, self.x.native.wave64);
        let inst_wait = |i: &Inst| wait_map.get(&i.machine.offset).copied().unwrap_or(0);
        let is_uav_write = |i: &Inst| match &i.fields {
            Fields::Image { .. } | Fields::Buffer { .. } => {
                i.name().contains("store") || i.name().contains("atomic")
            }
            Fields::Flat { .. } => {
                i.name().starts_with("global_")
                    && (i.name().contains("store") || i.name().contains("atomic"))
            }
            Fields::Smem { .. } => i.name().contains("_store_"),
            _ => false,
        };
        let is_cache_op = |i: &Inst| {
            matches!(
                i.name(),
                "buffer_wbl2"
                    | "buffer_gl0_inv"
                    | "buffer_gl1_inv"
                    | "s_gl1_inv"
                    | "s_dcache_wb"
                    | "s_dcache_inv"
            )
        };
        let is_uav_global_write = |i: &Inst| {
            if is_cache_op(i) || i.name().contains("atomic") {
                return true;
            }
            match &i.fields {
                Fields::Image { cache, .. }
                | Fields::Buffer { cache, .. }
                | Fields::Flat { cache, .. }
                | Fields::Smem { cache, .. } => cache.glc || cache.slc,
                _ => false,
            }
        };
        let is_uav_op = |i: &Inst| {
            is_uav_write(i)
                || is_cache_op(i)
                || match &i.fields {
                    Fields::Image { .. } => !matches!(i.name(), "image_get_resinfo" | "image_get_lod"),
                    Fields::Buffer { .. } => true,
                    Fields::Flat { .. } => i.name().starts_with("global_"),
                    Fields::Smem { .. } => i.name().contains("_load_") || i.name().contains("_store_"),
                    _ => false,
                }
        };
        let is_vmem_wait = |i: &Inst| (inst_wait(i) & (wait::VM | wait::VS)) != 0 || is_cache_op(i);

        let n = p.blocks.len();
        let has_any_atomic = p
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|i| is_uav_write(i) && i.name().contains("atomic"));
        let allow_tg_only =
            !has_any_atomic && !crate::spill::is_spilled(self.x.native) && self.coherent.is_empty();
        let group_sync = super::super::group_sync();

        let block_uav_op: Vec<bool> = p
            .blocks
            .iter()
            .map(|blk| blk.insts.iter().any(is_uav_op))
            .collect();
        let mut uav_after_out = vec![false; n];
        let mut changed = true;
        while changed {
            changed = false;
            for b in (0..n).rev() {
                let mut out = false;
                for s in p.blocks[b].exit.successors() {
                    if block_uav_op[s] || uav_after_out[s] {
                        out = true;
                        break;
                    }
                }
                if out && !uav_after_out[b] {
                    uav_after_out[b] = true;
                    changed = true;
                }
            }
        }

        let is_smem_store = |i: &Inst| matches!(&i.fields, Fields::Smem { .. }) && i.name().contains("_store_");
        const BIT_WRITTEN: u8 = 1;
        const BIT_WAITED: u8 = 2;
        const BIT_GLOBAL: u8 = 4;
        const BIT_SMEM_WRITTEN: u8 = 8;
        const BIT_SMEM_WAITED: u8 = 16;
        let mut state_in = vec![0u8; n];
        let mut state_out = vec![0u8; n];
        let step = |b: usize, mut st: u8, mut record: Option<&mut HashMap<Site, u8>>| -> u8 {
            let full_sync_block = !self.no_barrier.contains(&b)
                && match group_sync {
                    0 => false,
                    1 => !self.fence_only.contains(&b),
                    _ => true,
                };
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                if (st & BIT_WRITTEN) != 0 && is_vmem_wait(inst) {
                    st |= BIT_WAITED;
                    if is_cache_op(inst) {
                        st |= BIT_GLOBAL;
                    }
                }
                // Scalar stores (`s_store_*` / `s_buffer_store_*`) complete on
                // `lgkmcnt`, not `vmcnt`/`vscnt`.
                if (st & BIT_SMEM_WRITTEN) != 0 && ((inst_wait(inst) & wait::LGKM) != 0 || is_cache_op(inst)) {
                    st |= BIT_SMEM_WAITED;
                }
                if inst.name() == "s_barrier" {
                    if let Some(rec) = record.as_deref_mut() {
                        rec.insert((b, i), st);
                    }
                    if full_sync_block {
                        if has_waitcnt && inst_wait(inst) == wait::LGKM {
                            // `lgkmcnt` only drains scalar/LDS stores; preserve any
                            // pending VMEM UAV write bits for the next VMEM barrier.
                            st &= !(BIT_SMEM_WRITTEN | BIT_SMEM_WAITED);
                        } else {
                            st = 0;
                        }
                    }
                }
                if is_uav_write(inst) {
                    if is_smem_store(inst) {
                        st |= BIT_SMEM_WRITTEN;
                    } else {
                        st |= BIT_WRITTEN;
                    }
                    if is_uav_global_write(inst) {
                        st |= BIT_GLOBAL;
                    }
                }
            }
            st
        };

        let mut changed = true;
        while changed {
            changed = false;
            for b in 0..n {
                let mut inn = 0u8;
                for &pred in &p.blocks[b].preds {
                    inn |= state_out[pred];
                }
                let out = step(b, inn, None);
                if inn != state_in[b] || out != state_out[b] {
                    state_in[b] = inn;
                    state_out[b] = out;
                    changed = true;
                }
            }
        }

        let mut at_barrier = HashMap::new();
        for b in 0..n {
            step(b, state_in[b], Some(&mut at_barrier));
        }

        for ((b, i), st) in at_barrier {
            let uav_after = uav_after_out[b]
                || p.blocks[b].insts[i + 1..].iter().any(is_uav_op);
            let inst = &p.blocks[b].insts[i];
            let vmem_needs_fence = (st & BIT_WRITTEN) != 0
                && (!has_waitcnt || (st & BIT_WAITED) != 0 || inst_wait(inst) != wait::LGKM);
            let smem_needs_fence = (st & BIT_SMEM_WRITTEN) != 0
                && (!has_waitcnt || (st & BIT_SMEM_WAITED) != 0 || (inst_wait(inst) & wait::LGKM) != 0);
            let needs_uav_fence = uav_after && (vmem_needs_fence || smem_needs_fence);
            let mode = if !needs_uav_fence {
                1 | 8
            } else if allow_tg_only && (st & BIT_GLOBAL) == 0 {
                1 | 4 | 8
            } else {
                1 | 2 | 8
            };
            self.barrier_modes.insert((b, i), mode);
        }
    }

    /// Recognizes the standard RDNA2 9-instruction IEEE-754 f32 division idiom
    /// ending at `v_div_fixup_f32` `(b, i)` within the same block.
    pub(super) fn is_ieee_fdiv_sequence(&self, b: usize, i: usize) -> bool {
        let blk = &self.x.p.blocks[b];
        let fix = &blk.insts[i];
        let Fields::Valu(fv) = &fix.fields else {
            return false;
        };
        if fv.dpp.is_some() || (fv.abs & 1) != 0 || (fv.neg & 1) != 0 {
            return false;
        }
        let read_op = |inst: &Inst, idx: usize| -> Option<Value> {
            let Fields::Valu(v) = &inst.fields else {
                return None;
            };
            match *v.src.get(idx)? {
                Operand::Vector { reg, .. } => inst.read(Reg::V(reg)),
                Operand::Scalar { code, .. } => inst.read(Reg::S(code)),
                _ => None,
            }
        };
        let is_one = |inst: &Inst, idx: usize| -> bool {
            let Fields::Valu(v) = &inst.fields else {
                return false;
            };
            if ((v.abs | v.neg) & (1 << idx)) != 0 {
                return false;
            }
            matches!(
                v.src.get(idx),
                Some(Operand::Const(242)) | Some(Operand::Literal(0x3F80_0000))
            )
        };
        let find_def = |val: Value, before: usize| -> Option<(usize, &Inst, &crate::gfx10::Valu)> {
            for idx in (0..before).rev() {
                let inst = &blk.insts[idx];
                if inst.writes.iter().any(|&(_, w)| w == val) {
                    if let Fields::Valu(v) = &inst.fields {
                        return Some((idx, inst, v));
                    }
                    return None;
                }
            }
            None
        };
        let plain_valu = |v: &crate::gfx10::Valu| -> bool {
            v.dpp.is_none() && v.abs == 0 && v.neg == 0 && !v.clamp && v.omod == 0
        };
        let same_signed_op = |inst_a: &Inst,
                              va: &crate::gfx10::Valu,
                              ia: usize,
                              inst_b: &Inst,
                              vb: &crate::gfx10::Valu,
                              ib: usize|
         -> bool {
            let abs_a = (va.abs >> ia) & 1;
            let neg_a = (va.neg >> ia) & 1;
            let abs_b = (vb.abs >> ib) & 1;
            let neg_b = (vb.neg >> ib) & 1;
            if abs_a != abs_b || neg_a != neg_b {
                return false;
            }
            match (va.src.get(ia), vb.src.get(ib)) {
                (
                    Some(Operand::Vector { .. } | Operand::Scalar { .. }),
                    Some(Operand::Vector { .. } | Operand::Scalar { .. }),
                ) => read_op(inst_a, ia).is_some() && read_op(inst_a, ia) == read_op(inst_b, ib),
                (Some(a), Some(b)) => a == b,
                _ => false,
            }
        };

        let Some(q_val) = read_op(fix, 0) else {
            return false;
        };
        let Some((fmas_i, fmas, fmas_v)) = find_def(q_val, i) else {
            return false;
        };
        if fmas.name() != "v_div_fmas_f32" || !plain_valu(fmas_v) {
            return false;
        }
        let Some(vcc_val) = fmas.read(Reg::S(crate::ir::VCC)) else {
            return false;
        };
        let Some((sden_i, sden, sden_v)) = find_def(vcc_val, fmas_i) else {
            return false;
        };
        if sden.name() != "v_div_scale_f32"
            || sden_v.dpp.is_some()
            || sden_v.clamp
            || sden_v.omod != 0
            || !same_signed_op(sden, sden_v, 0, fix, fv, 1)
            || !same_signed_op(sden, sden_v, 1, fix, fv, 1)
            || !same_signed_op(sden, sden_v, 2, fix, fv, 2)
        {
            return false;
        }
        let Some(Operand::Vector { reg: sden_reg, .. }) = sden_v.dst else {
            return false;
        };
        let Some(scaled_den) = sden.write(Reg::V(sden_reg)) else {
            return false;
        };

        let (Some(rem_val), Some(rcp1_val), Some(q0_val)) = (
            read_op(fmas, 0),
            read_op(fmas, 1),
            read_op(fmas, 2),
        ) else {
            return false;
        };
        let Some((rem_i, rem, rem_v)) = find_def(rem_val, fmas_i) else {
            return false;
        };
        if rem.name() != "v_fma_f32"
            || rem_v.dpp.is_some()
            || rem_v.abs != 0
            || rem_v.clamp
            || rem_v.omod != 0
        {
            return false;
        }
        let rem_ok = (read_op(rem, 0) == Some(scaled_den)
            && read_op(rem, 1) == Some(q0_val)
            && rem_v.neg == 1)
            || (read_op(rem, 0) == Some(q0_val)
                && read_op(rem, 1) == Some(scaled_den)
                && rem_v.neg == 2);
        if !rem_ok {
            return false;
        }
        let Some(scaled_num) = read_op(rem, 2) else {
            return false;
        };
        let Some((_snum_i, snum, snum_v)) = find_def(scaled_num, rem_i) else {
            return false;
        };
        if snum.name() != "v_div_scale_f32"
            || snum_v.dpp.is_some()
            || snum_v.clamp
            || snum_v.omod != 0
            || !same_signed_op(snum, snum_v, 0, fix, fv, 2)
            || !same_signed_op(snum, snum_v, 1, fix, fv, 1)
            || !same_signed_op(snum, snum_v, 2, fix, fv, 2)
        {
            return false;
        }

        let Some((_q0_i, q0, q0_v)) = find_def(q0_val, rem_i) else {
            return false;
        };
        if q0.name() != "v_mul_f32" || !plain_valu(q0_v) {
            return false;
        }
        let q0_ok = (read_op(q0, 0) == Some(scaled_num) && read_op(q0, 1) == Some(rcp1_val))
            || (read_op(q0, 0) == Some(rcp1_val) && read_op(q0, 1) == Some(scaled_num));
        if !q0_ok {
            return false;
        }

        let Some((rcp1_i, rcp1, rcp1_v)) = find_def(rcp1_val, fmas_i) else {
            return false;
        };
        if rcp1.name() != "v_fma_f32" || !plain_valu(rcp1_v) {
            return false;
        }
        let Some(rcp0_val) = read_op(rcp1, 2) else {
            return false;
        };
        let err_val = if read_op(rcp1, 1) == Some(rcp0_val) {
            let Some(e) = read_op(rcp1, 0) else {
                return false;
            };
            e
        } else if read_op(rcp1, 0) == Some(rcp0_val) {
            let Some(e) = read_op(rcp1, 1) else {
                return false;
            };
            e
        } else {
            return false;
        };

        let Some((err_i, err, err_v)) = find_def(err_val, rcp1_i) else {
            return false;
        };
        if err.name() != "v_fma_f32"
            || err_v.dpp.is_some()
            || err_v.abs != 0
            || err_v.clamp
            || err_v.omod != 0
            || !is_one(err, 2)
        {
            return false;
        }
        let err_ok = (read_op(err, 0) == Some(scaled_den)
            && read_op(err, 1) == Some(rcp0_val)
            && err_v.neg == 1)
            || (read_op(err, 0) == Some(rcp0_val)
                && read_op(err, 1) == Some(scaled_den)
                && err_v.neg == 2);
        if !err_ok {
            return false;
        }

        let Some((rcp0_i, rcp0, rcp0_v)) = find_def(rcp0_val, err_i) else {
            return false;
        };
        matches!(rcp0.name(), "v_rcp_f32" | "v_rcp_iflag_f32")
            && plain_valu(rcp0_v)
            && read_op(rcp0, 0) == Some(scaled_den)
            && rcp0_i > sden_i
    }

    pub(super) fn emit_mesh_zero_prims(&mut self, mesh: super::super::shader::Mesh, dyn_prims: Option<V>) {
        let threads = self.s.threads.expect("mesh")[0];
        let void = self.s.t.void;
        let flat = self.mesh_thread();
        let z = self.s.m.i32(0);
        let p_limit = dyn_prims.unwrap_or_else(|| self.s.m.i32(mesh.max_primitives));
        let passes = mesh.max_primitives.div_ceil(threads.max(1));
        for pass in 0..passes {
            let index = if pass == 0 {
                flat
            } else {
                let past = self.s.m.i32(pass * threads);
                self.s.m.bin(self.cur, Bin::Add, flat, past)
            };
            let guard = (dyn_prims.is_some() || (pass + 1) * threads > mesh.max_primitives)
                .then(|| self.s.m.cmp(self.cur, pred::IULT, index, p_limit));
            let at = self.begin_guarded(guard);
            self.s.op(
                self.cur,
                "emitIndices",
                Attr::NoUnwind,
                void,
                169,
                &[index, z, z, z],
            );
            self.end_guarded(at, &[]);
        }
    }

    pub(super) fn find_mesh_alloc_plan(&self) -> Option<MeshAllocPlan> {
        let p = self.x.p;
        let n = p.blocks.len();
        if n == 0 {
            return None;
        }
        let mut allocs = Vec::new();
        let mut exp_blocks = Vec::new();
        for (b, blk) in p.blocks.iter().enumerate() {
            if self.rpo[b] == usize::MAX {
                continue;
            }
            for (i, inst) in blk.insts.iter().enumerate() {
                if inst.name() == "s_sendmsg"
                    && matches!(inst.fields, Fields::Sopp { imm } if imm & 0xF == GS_ALLOC_REQ)
                {
                    allocs.push((b, i));
                }
                if matches!(inst.fields, Fields::Exp { .. }) && !exp_blocks.contains(&b) {
                    exp_blocks.push(b);
                }
            }
        }
        if allocs.len() != 1 || exp_blocks.is_empty() {
            return None;
        }
        let (alloc_b, alloc_i) = allocs[0];
        let all = all_lane_blocks(self.x.st)?;
        let in_loop = |target: usize| -> bool {
            let mut seen = vec![false; n];
            let mut stack = p.blocks[target].exit.successors();
            while let Some(cur) = stack.pop() {
                if cur == target {
                    return true;
                }
                if !std::mem::replace(&mut seen[cur], true) {
                    stack.extend(p.blocks[cur].exit.successors());
                }
            }
            false
        };
        let post_dominates_entry = |cand: usize| -> bool {
            if cand == 0 {
                return true;
            }
            let mut seen = vec![false; n];
            let mut stack = vec![0usize];
            while let Some(cur) = stack.pop() {
                if cur == cand || std::mem::replace(&mut seen[cur], true) {
                    continue;
                }
                // A loop-limit guard (`self.counters`) can branch to `abort_block`
                // (`ret void`) before reaching `cand`, and an `s_barrier` before
                // `SetMeshOutputCounts` synchronizes lanes before the mesh output
                // counts are declared. Fall back to static counts in entry.
                if self.counters.contains_key(&cur)
                    || p.blocks[cur].insts.iter().any(|inst| inst.name() == "s_barrier")
                {
                    return false;
                }
                match p.blocks[cur].exit {
                    Exit::End | Exit::Indirect => return false,
                    Exit::Jump(s) => stack.push(s),
                    Exit::Branch { taken, not_taken } => {
                        stack.push(taken);
                        stack.push(not_taken);
                    }
                }
            }
            true
        };

        let mut cand = alloc_b;
        let place = loop {
            let ok = all.get(cand).copied().unwrap_or(false)
                && !in_loop(cand)
                && !self.counters.contains_key(&cand)
                && post_dominates_entry(cand)
                && exp_blocks.iter().all(|&eb| self.dominates(cand, eb))
                && if cand == alloc_b {
                    !self.sections.get(&cand).is_some_and(|secs| {
                        secs.iter().any(|(&s, sec)| alloc_i > s && alloc_i < sec.end)
                    }) && !p.blocks[cand].insts[..alloc_i]
                        .iter()
                        .any(|inst| matches!(inst.fields, Fields::Exp { .. }) || inst.name() == "s_barrier")
                } else {
                    !p.blocks[cand]
                        .insts
                        .iter()
                        .any(|inst| matches!(inst.fields, Fields::Exp { .. }) || inst.name() == "s_barrier")
                };
            if ok {
                break cand;
            }
            let parent = self.idom[cand];
            if parent == cand || parent == usize::MAX {
                return None;
            }
            cand = parent;
        };

        let after_inst = (place == alloc_b).then_some(alloc_i);
        let m0 = p.blocks[alloc_b].insts[alloc_i].read(Reg::S(crate::ir::M0))?;

        let mut def_inst: HashMap<Value, (usize, usize)> = HashMap::new();
        let mut def_phi: HashMap<Value, (usize, usize)> = HashMap::new();
        for (b, blk) in p.blocks.iter().enumerate() {
            for (pi, phi) in blk.phis.iter().enumerate() {
                def_phi.insert(phi.value, (b, pi));
            }
            for (i, inst) in blk.insts.iter().enumerate() {
                for &(_, w) in &inst.writes {
                    def_inst.insert(w, (b, i));
                }
            }
        }
        let available_at_place = |v: Value| -> bool {
            if let Some(&(db, di)) = def_inst.get(&v) {
                if db == place {
                    after_inst.is_none_or(|ai| di < ai)
                } else {
                    self.dominates(db, place)
                }
            } else if let Some(&db) = self.def_block.get(&v) {
                self.dominates(db, place)
            } else {
                true
            }
        };
        let is_group_uniform = |root: Value| -> bool {
            let mut visited = HashSet::new();
            let mut ctrl_checked = HashSet::new();
            let mut stack = vec![root];
            while let Some(v) = stack.pop() {
                if !visited.insert(v) {
                    continue;
                }
                if visited.len() > 256 {
                    return false;
                }
                if self.bad.contains_key(&v) {
                    return false;
                }
                if self.x.io.inputs.iter().any(|&(iv, kind)| {
                    iv == v && !matches!(kind, Input::GroupId(_) | Input::MeshGroup)
                }) {
                    return false;
                }
                if let Some(&(db, di)) = def_inst.get(&v) {
                    if !all.get(db).copied().unwrap_or(false) {
                        return false;
                    }
                    if self
                        .sections
                        .get(&db)
                        .is_some_and(|secs| secs.iter().any(|(&s, sec)| di >= s && di <= sec.end))
                    {
                        return false;
                    }
                    let inst = &p.blocks[db].insts[di];
                    let nm = inst.name();
                    if nm.starts_with("v_mbcnt")
                        || nm == "s_get_waveid_in_workgroup"
                        || nm.contains("permlane")
                        || nm.contains("atomic")
                        || nm.contains("bcnt")
                        || nm.contains("ff1")
                        || nm.contains("flbit")
                    {
                        return false;
                    }
                    if matches!(
                        inst.fields,
                        Fields::Ds { .. }
                            | Fields::Flat { .. }
                            | Fields::Vintrp { .. }
                            | Fields::Exp { .. }
                    ) {
                        return false;
                    }
                    if matches!(&inst.fields, Fields::Valu(valu) if valu.dpp.is_some()) {
                        return false;
                    }
                    // At an all-lane block outside any whole-wave section, EXEC is
                    // identical (all-active) across every wave in the group, and
                    // inactive-lane VGPR-preserve reads in `inst.reads` are never used.
                    let op_reads = crate::ir::operand_reads(p, inst);
                    for &(reg, rv) in &inst.reads {
                        if matches!(reg, Reg::S(c) if c == EXEC || c == EXEC + 1) {
                            continue;
                        }
                        if !op_reads.contains(&reg) {
                            continue;
                        }
                        stack.push(rv);
                    }
                } else if let Some(&(pb, pi)) = def_phi.get(&v) {
                    if !all.get(pb).copied().unwrap_or(false) {
                        return false;
                    }
                    let phi = &p.blocks[pb].phis[pi];
                    for &arg in &phi.args {
                        stack.push(arg);
                    }
                    // Every branch between `idom[pb]` and `pb` controlling which
                    // incoming edge runs must also be group-uniform.
                    let stop = self.idom[pb];
                    let mut cstack: Vec<usize> = p.blocks[pb].preds.clone();
                    while let Some(cb) = cstack.pop() {
                        if self.rpo[cb] == usize::MAX || !ctrl_checked.insert((pb, cb)) {
                            continue;
                        }
                        if !all.get(cb).copied().unwrap_or(false) {
                            return false;
                        }
                        if matches!(p.blocks[cb].exit, Exit::Branch { .. }) {
                            let Some(br) = p.blocks[cb].insts.last() else {
                                return false;
                            };
                            if br.name().contains("exec") {
                                return false;
                            }
                            for &(reg, rv) in &br.reads {
                                if matches!(reg, Reg::S(c) if c == EXEC || c == EXEC + 1) {
                                    return false;
                                }
                                stack.push(rv);
                            }
                        }
                        if cb != stop && cb != 0 {
                            cstack.extend(p.blocks[cb].preds.iter().copied());
                        }
                    }
                }
            }
            true
        };

        fn trace_op(
            op: &Operand,
            inst: &Inst,
            def_inst: &HashMap<Value, (usize, usize)>,
            p: &Program,
            available: &dyn Fn(Value) -> bool,
            depth: u8,
        ) -> Option<MeshAllocExpr> {
            match *op {
                Operand::Const(c) if (128..=192).contains(&c) => {
                    Some(MeshAllocExpr::Const(u32::from(c - 128)))
                }
                Operand::Const(c) if (193..=208).contains(&c) => {
                    Some(MeshAllocExpr::Const((192i32 - i32::from(c)) as u32))
                }
                Operand::Literal(k) => Some(MeshAllocExpr::Const(k)),
                Operand::Scalar { code: NULL, .. } => Some(MeshAllocExpr::Const(0)),
                Operand::Scalar { code, .. } => {
                    let v = inst.read(Reg::S(code))?;
                    trace_val(v, def_inst, p, available, depth)
                }
                _ => None,
            }
        }

        fn trace_val(
            v: Value,
            def_inst: &HashMap<Value, (usize, usize)>,
            p: &Program,
            available: &dyn Fn(Value) -> bool,
            depth: u8,
        ) -> Option<MeshAllocExpr> {
            if available(v) {
                return Some(MeshAllocExpr::Val(v));
            }
            if depth == 0 {
                return None;
            }
            let &(db, di) = def_inst.get(&v)?;
            let inst = &p.blocks[db].insts[di];
            let Fields::Sop { src, imm, .. } = &inst.fields else {
                return None;
            };
            match inst.name() {
                "s_mov_b32" => trace_op(src.first()?, inst, def_inst, p, available, depth - 1),
                "s_movk_i32" => Some(MeshAllocExpr::Const(i32::from((*imm)? as i16) as u32)),
                "s_or_b32" | "s_and_b32" | "s_xor_b32" | "s_add_u32" | "s_add_i32"
                | "s_sub_u32" | "s_sub_i32" | "s_lshl_b32" | "s_lshr_b32" | "s_ashr_i32"
                | "s_mul_i32" => {
                    let bin = match inst.name() {
                        "s_or_b32" => Bin::Or,
                        "s_and_b32" => Bin::And,
                        "s_xor_b32" => Bin::Xor,
                        "s_add_u32" | "s_add_i32" => Bin::Add,
                        "s_sub_u32" | "s_sub_i32" => Bin::Sub,
                        "s_lshl_b32" => Bin::Shl,
                        "s_lshr_b32" => Bin::LShr,
                        "s_ashr_i32" => Bin::AShr,
                        _ => Bin::Mul,
                    };
                    let a = trace_op(src.first()?, inst, def_inst, p, available, depth - 1)?;
                    let b = trace_op(src.get(1)?, inst, def_inst, p, available, depth - 1)?;
                    Some(MeshAllocExpr::Bin(bin, Box::new(a), Box::new(b)))
                }
                "s_bfe_u32" => {
                    let a = trace_op(src.first()?, inst, def_inst, p, available, depth - 1)?;
                    let b = trace_op(src.get(1)?, inst, def_inst, p, available, depth - 1)?;
                    Some(MeshAllocExpr::BfeU32(Box::new(a), Box::new(b)))
                }
                _ => None,
            }
        }

        fn check_leaves(expr: &MeshAllocExpr, ok: &dyn Fn(Value) -> bool) -> bool {
            match expr {
                MeshAllocExpr::Val(v) => ok(*v),
                MeshAllocExpr::Const(_) => true,
                MeshAllocExpr::Bin(_, a, b) => check_leaves(a, ok) && check_leaves(b, ok),
                MeshAllocExpr::BfeU32(a, b) => check_leaves(a, ok) && check_leaves(b, ok),
            }
        }

        let expr = trace_val(m0, &def_inst, p, &available_at_place, 16)?;
        if !check_leaves(&expr, &is_group_uniform) {
            return None;
        }
        Some(MeshAllocPlan {
            block: place,
            after_inst,
            expr,
        })
    }

    fn eval_mesh_alloc_expr(&mut self, expr: &MeshAllocExpr) -> Option<V> {
        let c = self.cur;
        match expr {
            MeshAllocExpr::Val(v) => self.i32_of(*v).ok(),
            MeshAllocExpr::Const(k) => Some(self.s.m.i32(*k)),
            MeshAllocExpr::Bin(bin, a, b) => {
                let a = self.eval_mesh_alloc_expr(a)?;
                let b = self.eval_mesh_alloc_expr(b)?;
                let b = match bin {
                    Bin::Shl | Bin::LShr | Bin::AShr => {
                        let mask31 = self.s.m.i32(31);
                        self.s.m.bin(c, Bin::And, b, mask31)
                    }
                    _ => b,
                };
                Some(self.s.m.bin(c, *bin, a, b))
            }
            MeshAllocExpr::BfeU32(src, ctrl) => {
                let src = self.eval_mesh_alloc_expr(src)?;
                let ctrl = self.eval_mesh_alloc_expr(ctrl)?;
                let k31 = self.s.m.i32(31);
                let k16 = self.s.m.i32(16);
                let k7f = self.s.m.i32(0x7F);
                let k32 = self.s.m.i32(32);
                let k1 = self.s.m.i32(1);
                let k0 = self.s.m.i32(0);
                let off = self.s.m.bin(c, Bin::And, ctrl, k31);
                let w_raw = self.s.m.bin(c, Bin::LShr, ctrl, k16);
                let width = self.s.m.bin(c, Bin::And, w_raw, k7f);
                let shifted = self.s.m.bin(c, Bin::LShr, src, off);
                let lt32 = self.s.m.cmp(c, pred::IULT, width, k32);
                let w_safe = self.s.m.bin(c, Bin::And, width, k31);
                let bit = self.s.m.bin(c, Bin::Shl, k1, w_safe);
                let mask_lt = self.s.m.bin(c, Bin::Sub, bit, k1);
                let all_ones = self.s.m.i32(u32::MAX);
                let mask = self.s.m.select(c, lt32, mask_lt, all_ones);
                let zero_w = self.s.m.cmp(c, pred::EQ, width, k0);
                let res = self.s.m.bin(c, Bin::And, shifted, mask);
                Some(self.s.m.select(c, zero_w, k0, res))
            }
        }
    }

    pub(super) fn emit_dynamic_mesh_counts(&mut self, mesh: super::super::shader::Mesh, expr: &MeshAllocExpr) {
        let void = self.s.t.void;
        let max_v = self.s.m.i32(mesh.max_vertices);
        let max_p = self.s.m.i32(mesh.max_primitives);
        let Some(packed) = self.eval_mesh_alloc_expr(expr) else {
            self.s
                .op(self.cur, "setMeshOutputCounts", Attr::NoUnwind, void, 168, &[max_v, max_p]);
            self.emit_mesh_zero_prims(mesh, None);
            return;
        };
        let c = self.cur;
        let mask12 = self.s.m.i32(0xFFF);
        let k12 = self.s.m.i32(12);
        let z = self.s.m.i32(0);
        let v_raw = self.s.m.bin(c, Bin::And, packed, mask12);
        let p_sh = self.s.m.bin(c, Bin::LShr, packed, k12);
        let p_raw = self.s.m.bin(c, Bin::And, p_sh, mask12);
        let v_ok = self.s.m.cmp(c, pred::IULT, v_raw, max_v);
        let verts = self.s.m.select(c, v_ok, v_raw, max_v);
        let p_ok = self.s.m.cmp(c, pred::IULT, p_raw, max_p);
        let prims_raw = self.s.m.select(c, p_ok, p_raw, max_p);
        // Zero vertices with non-zero primitives would make `emit_mesh_zero_prims`
        // emit vertex index 0 past a 0-vertex Attribute Ring allocation.
        let has_verts = self.s.m.cmp(c, pred::NE, verts, z);
        let prims = self.s.m.select(c, has_verts, prims_raw, z);
        self.s
            .op(c, "setMeshOutputCounts", Attr::NoUnwind, void, 168, &[verts, prims]);
        self.mesh_counts = Some((verts, prims));
        self.emit_mesh_zero_prims(mesh, Some(prims));
    }

    pub(super) fn stage_loop_limit(&self) -> u32 {
        match super::super::loop_limit_here() {
            LOOP_LIMIT if self.s.pixel => 1 << 7,
            LOOP_LIMIT if self.s.mesh.is_some() || self.s.threads.is_none() => 1 << 8,
            LOOP_LIMIT => 1 << 12,
            named => named,
        }
    }

    pub(super) fn is_provably_bounded_loop(
        &self,
        header: usize,
        stage_limit: u32,
        def_site: &HashMap<Value, Site>,
    ) -> bool {
        #[derive(Clone, Copy)]
        enum LoopCmp {
            Eq,
            Ne,
            Lt,
            Le,
            Gt,
            Ge,
        }
        impl LoopCmp {
            fn invert(self) -> Self {
                match self {
                    Self::Eq => Self::Ne,
                    Self::Ne => Self::Eq,
                    Self::Lt => Self::Ge,
                    Self::Le => Self::Gt,
                    Self::Gt => Self::Le,
                    Self::Ge => Self::Lt,
                }
            }
            fn flip(self) -> Self {
                match self {
                    Self::Eq => Self::Eq,
                    Self::Ne => Self::Ne,
                    Self::Lt => Self::Gt,
                    Self::Le => Self::Ge,
                    Self::Gt => Self::Lt,
                    Self::Ge => Self::Le,
                }
            }
            fn eval(self, signed: bool, a: u32, b: u32) -> bool {
                if signed {
                    let (a, b) = (a as i32, b as i32);
                    match self {
                        Self::Eq => a == b,
                        Self::Ne => a != b,
                        Self::Lt => a < b,
                        Self::Le => a <= b,
                        Self::Gt => a > b,
                        Self::Ge => a >= b,
                    }
                } else {
                    match self {
                        Self::Eq => a == b,
                        Self::Ne => a != b,
                        Self::Lt => a < b,
                        Self::Le => a <= b,
                        Self::Gt => a > b,
                        Self::Ge => a >= b,
                    }
                }
            }
        }
        #[derive(Clone, Copy)]
        enum LoopArg {
            Val(Value),
            Const(u32),
        }
        fn eval_operand(inst: &Inst, op: &Operand) -> Option<LoopArg> {
            match *op {
                Operand::Scalar { code: NULL, .. } => Some(LoopArg::Const(0)),
                Operand::Scalar { code, .. } => inst.read(Reg::S(code)).map(LoopArg::Val),
                Operand::Vector { reg, .. } => inst.read(Reg::V(reg)).map(LoopArg::Val),
                Operand::Literal(k) => Some(LoopArg::Const(k)),
                Operand::Const(c) => crate::resource::inline(c).map(LoopArg::Const),
                _ => None,
            }
        }
        fn clean_valu(inst: &Inst) -> Option<&crate::gfx10::Valu> {
            let Fields::Valu(fv) = &inst.fields else {
                return None;
            };
            (fv.dpp.is_none()
                && fv.sdwa.is_none()
                && fv.abs == 0
                && fv.neg == 0
                && !fv.clamp
                && fv.omod == 0)
                .then_some(fv)
        }
        fn strip_copies(
            p: &Program,
            st: &Structured,
            def_site: &HashMap<Value, Site>,
            mut v: Value,
        ) -> Value {
            for _ in 0..4 {
                let Some(&(b, i)) = def_site.get(&v) else {
                    break;
                };
                if st.guards[b][i].is_some() {
                    break;
                }
                let inst = &p.blocks[b].insts[i];
                let src = match inst.name() {
                    "s_mov_b32" => match &inst.fields {
                        Fields::Sop { src, .. } if src.len() == 1 => src[0],
                        _ => break,
                    },
                    "v_mov_b32" => match clean_valu(inst) {
                        Some(fv) if fv.src.len() == 1 => fv.src[0],
                        _ => break,
                    },
                    _ => break,
                };
                match eval_operand(inst, &src) {
                    Some(LoopArg::Val(next)) => v = next,
                    _ => break,
                }
            }
            v
        }
        fn const_u32(
            p: &Program,
            st: &Structured,
            def_site: &HashMap<Value, Site>,
            v: Value,
        ) -> Option<u32> {
            let v = strip_copies(p, st, def_site, v);
            let &(b, i) = def_site.get(&v)?;
            if st.guards[b][i].is_some() {
                return None;
            }
            let inst = &p.blocks[b].insts[i];
            match inst.name() {
                "s_movk_i32" => match &inst.fields {
                    Fields::Sop { imm: Some(imm), .. } => Some(*imm as i16 as i32 as u32),
                    _ => None,
                },
                "s_mov_b32" => match &inst.fields {
                    Fields::Sop { src, .. } => match eval_operand(inst, src.first()?)? {
                        LoopArg::Const(k) => Some(k),
                        LoopArg::Val(_) => None,
                    },
                    _ => None,
                },
                "v_mov_b32" => {
                    let fv = clean_valu(inst)?;
                    match eval_operand(inst, fv.src.first()?)? {
                        LoopArg::Const(k) => Some(k),
                        LoopArg::Val(_) => None,
                    }
                }
                _ => None,
            }
        }
        fn resolve_arg(
            p: &Program,
            st: &Structured,
            def_site: &HashMap<Value, Site>,
            arg: LoopArg,
        ) -> LoopArg {
            match arg {
                LoopArg::Const(k) => LoopArg::Const(k),
                LoopArg::Val(v) => match const_u32(p, st, def_site, v) {
                    Some(k) => LoopArg::Const(k),
                    None => LoopArg::Val(strip_copies(p, st, def_site, v)),
                },
            }
        }
        fn parse_cmp(
            p: &Program,
            st: &Structured,
            site: Site,
        ) -> Option<(LoopArg, LoopArg, LoopCmp, bool)> {
            if st.guards[site.0][site.1].is_some() {
                return None;
            }
            let inst = &p.blocks[site.0].insts[site.1];
            let name = inst.name();
            if let Some(op) = name.strip_prefix("s_cmp_").or(name.strip_prefix("s_cmpk_")) {
                if !op.ends_with("_i32") && !op.ends_with("_u32") {
                    return None;
                }
                let signed = op.ends_with("_i32");
                let pred = match op.get(..2)? {
                    "eq" => LoopCmp::Eq,
                    "lg" => LoopCmp::Ne,
                    "lt" => LoopCmp::Lt,
                    "le" => LoopCmp::Le,
                    "gt" => LoopCmp::Gt,
                    "ge" => LoopCmp::Ge,
                    _ => return None,
                };
                let Fields::Sop { src, imm, .. } = &inst.fields else {
                    return None;
                };
                let a = eval_operand(inst, src.first()?)?;
                let b = if name.starts_with("s_cmpk_") {
                    let k = (*imm)?;
                    LoopArg::Const(if signed { k as i16 as i32 as u32 } else { u32::from(k) })
                } else {
                    eval_operand(inst, src.get(1)?)?
                };
                return Some((a, b, pred, signed));
            }
            if let Some(rest) = name.strip_prefix("v_cmp_").or(name.strip_prefix("v_cmpx_")) {
                let fv = clean_valu(inst)?;
                let (op, ty) = rest.rsplit_once('_')?;
                if !matches!(ty, "i32" | "u32") {
                    return None;
                }
                let signed = ty == "i32";
                let pred = match op {
                    "eq" => LoopCmp::Eq,
                    "ne" | "lg" => LoopCmp::Ne,
                    "lt" => LoopCmp::Lt,
                    "le" => LoopCmp::Le,
                    "gt" => LoopCmp::Gt,
                    "ge" => LoopCmp::Ge,
                    _ => return None,
                };
                let a = eval_operand(inst, fv.src.first()?)?;
                let b = eval_operand(inst, fv.src.get(1)?)?;
                return Some((a, b, pred, signed));
            }
            None
        }
        fn parse_step(
            p: &Program,
            st: &Structured,
            def_site: &HashMap<Value, Site>,
            step_v: Value,
            phi_v: Value,
        ) -> Option<(usize, Value, i64)> {
            let v = strip_copies(p, st, def_site, step_v);
            let &(sb, si) = def_site.get(&v)?;
            if st.guards[sb][si].is_some() {
                return None;
            }
            let inst = &p.blocks[sb].insts[si];
            let name = inst.name();
            let delta = match name {
                "s_addk_i32" => {
                    let Fields::Sop {
                        dst: Some(d),
                        imm: Some(imm),
                        ..
                    } = &inst.fields
                    else {
                        return None;
                    };
                    match resolve_arg(p, st, def_site, eval_operand(inst, d)?) {
                        LoopArg::Val(x) if x == phi_v => i64::from(*imm as i16),
                        _ => return None,
                    }
                }
                "s_add_u32" | "s_add_i32" => {
                    let Fields::Sop { src, .. } = &inst.fields else {
                        return None;
                    };
                    let a = resolve_arg(p, st, def_site, eval_operand(inst, src.first()?)?);
                    let b = resolve_arg(p, st, def_site, eval_operand(inst, src.get(1)?)?);
                    match (a, b) {
                        (LoopArg::Val(x), LoopArg::Const(k))
                        | (LoopArg::Const(k), LoopArg::Val(x))
                            if x == phi_v =>
                        {
                            i64::from(k as i32)
                        }
                        _ => return None,
                    }
                }
                "s_sub_u32" | "s_sub_i32" => {
                    let Fields::Sop { src, .. } = &inst.fields else {
                        return None;
                    };
                    let a = resolve_arg(p, st, def_site, eval_operand(inst, src.first()?)?);
                    let b = resolve_arg(p, st, def_site, eval_operand(inst, src.get(1)?)?);
                    match (a, b) {
                        (LoopArg::Val(x), LoopArg::Const(k)) if x == phi_v => -i64::from(k as i32),
                        _ => return None,
                    }
                }
                "v_add_nc_u32" => {
                    let fv = clean_valu(inst)?;
                    let a = resolve_arg(p, st, def_site, eval_operand(inst, fv.src.first()?)?);
                    let b = resolve_arg(p, st, def_site, eval_operand(inst, fv.src.get(1)?)?);
                    match (a, b) {
                        (LoopArg::Val(x), LoopArg::Const(k))
                        | (LoopArg::Const(k), LoopArg::Val(x))
                            if x == phi_v =>
                        {
                            i64::from(k as i32)
                        }
                        _ => return None,
                    }
                }
                "v_sub_nc_u32" => {
                    let fv = clean_valu(inst)?;
                    let a = resolve_arg(p, st, def_site, eval_operand(inst, fv.src.first()?)?);
                    let b = resolve_arg(p, st, def_site, eval_operand(inst, fv.src.get(1)?)?);
                    match (a, b) {
                        (LoopArg::Val(x), LoopArg::Const(k)) if x == phi_v => -i64::from(k as i32),
                        _ => return None,
                    }
                }
                "v_subrev_nc_u32" => {
                    let fv = clean_valu(inst)?;
                    let a = resolve_arg(p, st, def_site, eval_operand(inst, fv.src.first()?)?);
                    let b = resolve_arg(p, st, def_site, eval_operand(inst, fv.src.get(1)?)?);
                    match (a, b) {
                        (LoopArg::Const(k), LoopArg::Val(x)) if x == phi_v => -i64::from(k as i32),
                        _ => return None,
                    }
                }
                _ => return None,
            };
            if delta == 0 || delta.unsigned_abs() > u64::from(i32::MAX as u32) {
                return None;
            }
            Some((sb, v, delta))
        }
        fn bounded_trips(
            init: u32,
            delta: i64,
            bound: u32,
            pred: LoopCmp,
            signed: bool,
            post_inc: bool,
            stage_limit: u32,
        ) -> bool {
            if stage_limit == 0 {
                return false;
            }
            let cap = (stage_limit - 1).min(1 << 16);
            let step_no_wrap = |cur: u32| -> Option<u32> {
                if signed {
                    let next = i64::from(cur as i32) + delta;
                    (i64::from(i32::MIN)..=i64::from(i32::MAX))
                        .contains(&next)
                        .then_some(next as i32 as u32)
                } else {
                    let next = i64::from(cur) + delta;
                    (0..=i64::from(u32::MAX)).contains(&next).then_some(next as u32)
                }
            };
            let mut cur = init;
            for _ in 0..=cap {
                if post_inc {
                    let Some(next) = step_no_wrap(cur) else {
                        return false;
                    };
                    if !pred.eval(signed, next, bound) {
                        return true;
                    }
                    cur = next;
                } else {
                    if !pred.eval(signed, cur, bound) {
                        return true;
                    }
                    let Some(next) = step_no_wrap(cur) else {
                        return false;
                    };
                    cur = next;
                }
            }
            false
        }

        let p = self.x.p;
        let st = self.x.st;
        let mut back_preds = Vec::new();
        let mut entry_preds = Vec::new();
        for (idx, &q) in p.blocks[header].preds.iter().enumerate() {
            if self.block[q].is_none() {
                continue;
            }
            if self.rpo[header] <= self.rpo[q] {
                back_preds.push((idx, q));
            } else {
                entry_preds.push((idx, q));
            }
        }
        if back_preds.len() != 1 || entry_preds.is_empty() {
            return false;
        }
        let (latch_pred_idx, latch) = back_preds[0];
        if !self.dominates(header, latch) {
            return false;
        }
        let mut body = HashSet::new();
        body.insert(header);
        let mut work = Vec::new();
        if body.insert(latch) {
            work.push(latch);
        }
        while let Some(u) = work.pop() {
            if self.block[u].is_none() || !self.dominates(header, u) {
                return false;
            }
            for &pred in &p.blocks[u].preds {
                if self.block[pred].is_some() && body.insert(pred) {
                    work.push(pred);
                }
            }
        }
        let mut exit_candidates = vec![latch];
        if header != latch {
            exit_candidates.push(header);
        }
        for exit_blk in exit_candidates {
            if st.wide.contains(&exit_blk) {
                continue;
            }
            let LaneExit::Branch {
                when,
                taken,
                not_taken,
            } = st.exits[exit_blk]
            else {
                continue;
            };
            let stay_when_true = if exit_blk == latch {
                if taken == header && !body.contains(&not_taken) {
                    true
                } else if not_taken == header && !body.contains(&taken) {
                    false
                } else {
                    continue;
                }
            } else if body.contains(&taken) && !body.contains(&not_taken) {
                true
            } else if body.contains(&not_taken) && !body.contains(&taken) {
                false
            } else {
                continue;
            };
            let (atom, cmp_stay_true) = match st.bools.node(when) {
                Some((atom, Bool::FALSE, Bool::TRUE)) => (atom, stay_when_true),
                Some((atom, Bool::TRUE, Bool::FALSE)) => (atom, !stay_when_true),
                _ => continue,
            };
            let cmp_val = match atom {
                Atom::Uniform(v) | Atom::Lane(v) => v,
                _ => continue,
            };
            let Some(&cmp_site) = def_site.get(&cmp_val) else {
                continue;
            };
            if !body.contains(&cmp_site.0) || !self.dominates(cmp_site.0, exit_blk) {
                continue;
            }
            let Some((raw_a, raw_b, raw_pred, signed)) = parse_cmp(p, st, cmp_site) else {
                continue;
            };
            let mut cont_pred = if cmp_stay_true {
                raw_pred
            } else {
                raw_pred.invert()
            };
            let (tested_v, bound) = match (
                resolve_arg(p, st, def_site, raw_a),
                resolve_arg(p, st, def_site, raw_b),
            ) {
                (LoopArg::Val(v), LoopArg::Const(k)) => (v, k),
                (LoopArg::Const(k), LoopArg::Val(v)) => {
                    cont_pred = cont_pred.flip();
                    (v, k)
                }
                _ => continue,
            };
            for phi in &p.blocks[header].phis {
                if !matches!(phi.reg, Reg::S(c) if c != EXEC && c != EXEC + 1)
                    && !matches!(phi.reg, Reg::V(_))
                {
                    continue;
                }
                let Some((step_blk, step_v, delta)) =
                    parse_step(p, st, def_site, phi.args[latch_pred_idx], phi.value)
                else {
                    continue;
                };
                if !body.contains(&step_blk) || !self.dominates(step_blk, latch) {
                    continue;
                }
                let post_inc = if tested_v == phi.value {
                    false
                } else if tested_v == step_v {
                    true
                } else {
                    continue;
                };
                let mut inits = Vec::with_capacity(entry_preds.len());
                let mut all_const = true;
                for &(pred_idx, _) in &entry_preds {
                    if let Some(k) = const_u32(p, st, def_site, phi.args[pred_idx]) {
                        inits.push(k);
                    } else {
                        all_const = false;
                        break;
                    }
                }
                if !all_const {
                    continue;
                }
                if inits
                    .into_iter()
                    .all(|init| bounded_trips(init, delta, bound, cont_pred, signed, post_inc, stage_limit))
                {
                    return true;
                }
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::ComputeIo;
    use crate::{io, ir, resource, structure};

    const S_ENDPGM: u32 = 0xBF81_0000;

    fn root(root: RootType, user_data: u8, slot: u8) -> crate::native::RootParam {
        crate::native::RootParam {
            root,
            table_offset_dwords: 0,
            sgprs: if root == RootType::Descriptor { 4 } else { 1 },
            base_register: 0,
            user_data,
            slot,
        }
    }

    fn lower_cs(words: &[u32], layout: Vec<crate::native::RootParam>, used: Vec<UsedResource>, wave64: bool, threads: [u32; 3], rsrc2: u32) -> Result<Lowered, ShaderError> {
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64,
            vgprs: 16,
            layout,
            used,
            io: StageIo::Cs(ComputeIo { rsrc2, threads }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = crate::spill::build(&native)?;
        let st = structure::structure(&p)?;
        let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
        let io = io::raise(&p, &native)?;
        super::super::lower(&Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
            native16: super::super::host_native16(),
        })
    }

    #[test]
    fn lds_accumulator_inits_are_hoisted() {
        let layout = vec![root(RootType::Constants, 0, 0)];
        let make = |max_start: u32, stray: bool, atomics: bool| {
            let mut body = vec![
                0xBE8C_047E, // s_mov_b64 s[12:13], exec
                0x7DD2_0080, // v_cmpx_eq_u32 exec, 0, v0
                0x7E06_02FF, max_start,
                0x7E08_02C1, // v_mov_b32 v4, -1
                0x7E0A_0280, // v_mov_b32 v5, 0
                0xD838_0100, 0x0004_0305, // ds_write2_b32 v5, v3, v4 offset1:1
                0xBEFE_040C, // s_mov_b64 exec, s[12:13]
                0x7E0A_0280, // v_mov_b32 v5, 0
            ];
            if stray {
                body.extend([0xD834_0000, 0x0000_0000]);
            }
            if atomics {
                body.extend([
                    0xD81C_0004, 0x0000_0005, // ds_min_u32 v5, v0 offset:4
                    0xD820_0000, 0x0000_0005, // ds_max_u32 v5, v0
                ]);
            }
            body.push(S_ENDPGM);
            let native = NativeProgram {
                stage: HwStage::Cs,
                wave64: true,
                vgprs: 16,
                layout: layout.clone(),
                used: vec![],
                io: StageIo::Cs(ComputeIo {
                    rsrc2: (1 << 15) | (4 << 1),
                    threads: [64, 1, 1],
                }),
                code: body.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let p = crate::spill::build(&native).expect("spill");
            super::lds_init_hoists(&p, 128)
        };
        assert_eq!(make(0, false, true), [(0, 0), (1, u32::MAX)]);
        assert_eq!(make(5, false, true), [(1, u32::MAX)]);
        assert_eq!(make(0, false, false), []);
        assert_eq!(make(0, true, true), []);
    }

    #[test]
    fn rdna_wave32_mode1_mode2_and_lds_guard() {
        let plain = [S_ENDPGM];
        let swizzle = [0xD8D4_80E1, 0x0000_0000, S_ENDPGM];
        let mbcnt = [0xD765_0000, 0x0001_00C1, S_ENDPGM];
        let lds_rsrc2 = 1 << 15;

        let prev_rdna = TEST_RDNA.replace(Some(super::super::super::rdna::ALL));
        #[cfg(windows)]
        let prev_wave = super::super::TEST_HOST_WAVE.replace(Some(64));
        let prev_mode = TEST_RDNA_WAVE32.replace(Some(0));

        assert_eq!(lower_cs(&plain, vec![], vec![], true, [64, 1, 1], 0).unwrap().wave_size, None);
        assert_eq!(lower_cs(&plain, vec![], vec![], false, [64, 1, 1], 0).unwrap().wave_size, None);
        assert_eq!(lower_cs(&swizzle, vec![], vec![], true, [64, 1, 1], 0).unwrap().wave_size, Some(64));

        TEST_RDNA_WAVE32.set(Some(1));
        assert_eq!(lower_cs(&plain, vec![], vec![], true, [64, 1, 1], 0).unwrap().wave_size, Some(32));
        assert_eq!(lower_cs(&plain, vec![], vec![], false, [64, 1, 1], 0).unwrap().wave_size, Some(32));
        assert_eq!(lower_cs(&swizzle, vec![], vec![], true, [64, 1, 1], 0).unwrap().wave_size, Some(32));
        assert_eq!(
            with_local_waves(|| lower_cs(&mbcnt, vec![], vec![], true, [64, 1, 1], 0).unwrap()).wave_size,
            Some(64)
        );
        assert_eq!(lower_cs(&plain, vec![], vec![], true, [32, 1, 1], lds_rsrc2).unwrap().wave_size, Some(32));

        TEST_RDNA_WAVE32.set(Some(2));
        assert_eq!(
            with_local_waves(|| lower_cs(&mbcnt, vec![], vec![], true, [64, 1, 1], 0).unwrap()).wave_size,
            Some(32)
        );
        assert_eq!(
            with_local_waves_any(|| lower_cs(&mbcnt, vec![], vec![], true, [64, 1, 1], 0).unwrap()).wave_size,
            Some(64)
        );
        assert_eq!(
            with_force_wave64(|| with_local_waves(|| lower_cs(&mbcnt, vec![], vec![], true, [64, 1, 1], 0).unwrap()).wave_size),
            Some(64)
        );

        let readfirst_varying = [(0x3Fu32 << 25) | (0x02u32 << 9) | 256, S_ENDPGM];
        let native_var = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 8,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo { rsrc2: 0, threads: [64, 1, 1] }),
            code: readfirst_varying.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p_var = ir::build(&native_var.code, true, 8).unwrap();
        let st_var = structure::structure(&p_var).unwrap();
        let res_var = resource::track(&p_var, &native_var.layout, native_var.stage, Some(&st_var)).unwrap();
        assert!(wave_local(&p_var, &st_var).is_ok());
        assert!(wave_local_strict(&p_var, &st_var, &res_var).is_err());

        TEST_RDNA_WAVE32.set(prev_mode);
        #[cfg(windows)]
        super::super::TEST_HOST_WAVE.set(prev_wave);
        TEST_RDNA.set(prev_rdna);
    }

    #[test]
    fn narrow_barrier_and_fast_rcp_and_legacy_mul_plain() {
        const S_BARRIER: u32 = 0xBF8A_0000;
        const S_WAITCNT_LGKM0: u32 = 0xBF8C_C07F;
        const S_WAITCNT_VM0: u32 = 0xBF8C_3F70;

        let layout = vec![root(RootType::Table, 0, 0)];
        let used = vec![
            UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 4,
                dwords: 4,
                user_data: 0,
                slot: 0,
            },
        ];
        let pre: [u32; 4] = [
            0xBE84_0300, // s_mov_b32 s4, s0
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], null
        ];
        let store_plain: [u32; 2] = [0xE070_0000, 0x8002_0100]; // buffer_store_dword v1, v0, s[8:11], 0
        let load_uav: [u32; 2] = [0xE030_0000, 0x8002_0100]; // buffer_load_dword v1, v0, s[8:11], 0
        let ds_write: [u32; 2] = [0xD834_0000, 0x0000_0100]; // ds_write_b32 v0, v1
        let ds_read: [u32; 2] = [0xD8D8_0000, 0x0200_0000]; // ds_read_b32 v2, v0

        // (a) No UAV wait since UAV store -> barrier narrows to mode 9 (GROUP_SYNC | TGSM_FENCE).
        let mut lgkm_only = Vec::new();
        lgkm_only.extend_from_slice(&pre);
        lgkm_only.extend_from_slice(&store_plain);
        lgkm_only.extend_from_slice(&ds_write);
        lgkm_only.push(S_WAITCNT_LGKM0);
        lgkm_only.push(S_BARRIER);
        lgkm_only.extend_from_slice(&ds_read);
        lgkm_only.extend_from_slice(&load_uav);
        lgkm_only.push(S_ENDPGM);
        let lds_rsrc2 = (1 << 15) | (1 << 1);
        let prev_nb = TEST_NARROW_BARRIER.replace(Some(true));
        let l_narrow = lower_cs(&lgkm_only, layout.clone(), used.clone(), false, [64, 1, 1], lds_rsrc2).unwrap();
        assert_eq!(l_narrow.barrier_modes, vec![9]);

        // (b) Waited UAV store + UAV load after barrier -> mode 13 or 11.
        let mut waited_uav = Vec::new();
        waited_uav.extend_from_slice(&pre);
        waited_uav.extend_from_slice(&store_plain);
        waited_uav.push(S_WAITCNT_VM0);
        waited_uav.push(S_BARRIER);
        waited_uav.extend_from_slice(&load_uav);
        waited_uav.push(S_ENDPGM);
        let l_waited = lower_cs(&waited_uav, layout.clone(), used.clone(), false, [64, 1, 1], lds_rsrc2).unwrap();
        assert_eq!(l_waited.barrier_modes, vec![13]);

        // (c) NARROW_BARRIER=0 -> mode 11.
        TEST_NARROW_BARRIER.set(Some(false));
        let l_off = lower_cs(&lgkm_only, layout.clone(), used.clone(), false, [64, 1, 1], lds_rsrc2).unwrap();
        assert_eq!(l_off.barrier_modes, vec![11]);
        TEST_NARROW_BARRIER.set(prev_nb);

        // (d) Fast RCP + div collapse (`a * (1/b)` -> `a / b` and 9-op IEEE fdiv -> `fdiv`).
        let mut rcp_mul = Vec::new();
        rcp_mul.extend_from_slice(&pre);
        rcp_mul.extend_from_slice(&load_uav);
        rcp_mul.push(0x7E04_5501); // v_rcp_f32 v2, v1
        rcp_mul.push(0x1002_0500); // v_mul_f32 v1, v0, v2
        rcp_mul.extend_from_slice(&store_plain);
        rcp_mul.push(S_ENDPGM);
        let prev_rcp = TEST_FAST_RCP.replace(Some(true));
        let l_rcp = lower_cs(&rcp_mul, layout.clone(), used.clone(), false, [64, 1, 1], 1 << 1).unwrap();
        assert_eq!(l_rcp.fast_rcp_collapsed, 1);

        let mut ieee_div = Vec::new();
        ieee_div.extend_from_slice(&pre);
        ieee_div.extend_from_slice(&[0xE034_1000, 0x8002_0100]); // buffer_load_dwordx2 v[1:2]
        ieee_div.extend_from_slice(&[
            0xD56D_6A03, 0x0406_0502, // v_div_scale_f32 v3, vcc_lo, v2, v2, v1
            0xD56D_1008, 0x0406_0501, // v_div_scale_f32 v8, s16, v1, v2, v1
            0x7E08_5503,              // v_rcp_f32 v4, v3
            0xD54B_0005, 0x23CA_0903, // v_fma_f32 v5, -v3, v4, 1.0
            0xD54B_0004, 0x0412_0905, // v_fma_f32 v4, v5, v4, v4
            0x100A_0908,              // v_mul_f32 v5, v8, v4
            0xD54B_0006, 0x2422_0B03, // v_fma_f32 v6, -v3, v5, v8
            0xD56F_0004, 0x0416_0906, // v_div_fmas_f32 v4, v6, v4, v5
            0xD55F_0001, 0x0406_0504, // v_div_fixup_f32 v1, v4, v2, v1
        ]);
        ieee_div.extend_from_slice(&store_plain);
        ieee_div.push(S_ENDPGM);
        let l_div = lower_cs(&ieee_div, layout.clone(), used.clone(), false, [64, 1, 1], 1 << 1).unwrap();
        assert_eq!(l_div.collapsed_fdivs, 1);

        // (e) legacy_mul_plain_on shrinks v_mul_legacy_f32 on RDNA.
        let prev_rdna = TEST_RDNA.replace(Some(super::super::super::rdna::ALL));
        let prev_plain = TEST_LEGACY_MUL_PLAIN.replace(Some(true));
        let mut leg = Vec::new();
        leg.extend_from_slice(&pre);
        leg.extend_from_slice(&load_uav);
        leg.push(0x0E02_0101); // v_mul_legacy_f32 v1, v1, v0
        leg.extend_from_slice(&store_plain);
        leg.push(S_ENDPGM);
        let l_plain = lower_cs(&leg, layout.clone(), used.clone(), false, [64, 1, 1], 1 << 1).unwrap();
        TEST_LEGACY_MUL_PLAIN.set(Some(false));
        let l_guarded = lower_cs(&leg, layout, used, false, [64, 1, 1], 1 << 1).unwrap();
        assert!(l_plain.dxil.len() < l_guarded.dxil.len());
        TEST_LEGACY_MUL_PLAIN.set(prev_plain);
        TEST_RDNA.set(prev_rdna);
        TEST_FAST_RCP.set(prev_rcp);
    }

    #[test]
    fn bindless_skip_and_mul_hi_and_loop_limit() {
        let prev_opt = TEST_RDNA_OPT.replace(Some(true));
        let layout_mul = vec![root(RootType::Table, 0, 0)];
        let used_mul = vec![
            UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 4,
                dwords: 4,
                user_data: 0,
                slot: 0,
            },
            UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 8,
                lower_bound: 0,
                stride: 4,
                dwords: 4,
                user_data: 0,
                slot: 0,
            },
        ];
        let mul_hi_cs = [
            0xBE84_0300u32, // s_mov_b32 s4, s0
            0xBE85_0380,    // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000,    // s_load_dwordx4 s[8:11], s[4:5], null
            0xF408_0302,
            0xFA00_0020,    // s_load_dwordx4 s[12:15], s[4:5], 0x20
            0xE034_1000,
            0x8002_0100,    // buffer_load_dwordx2 v[1:2], v0, s[8:11], 0 offen
            0xD56A_0003,
            0x0002_0501,    // v_mul_hi_u32 v3, v1, v2
            0xE070_1000,
            0x8003_0300,    // buffer_store_dword v3, v0, s[12:15], 0 offen
            S_ENDPGM,
        ];
        let l_on = lower_cs(&mul_hi_cs, layout_mul.clone(), used_mul.clone(), false, [4, 1, 1], 1 << 1).unwrap();
        assert!(!l_on.uses_int64, "32-bit binaryWithTwoOuts mul_hi must not set INT64");
        TEST_RDNA_OPT.set(Some(false));
        let l_off = lower_cs(&mul_hi_cs, layout_mul, used_mul, false, [4, 1, 1], 1 << 1).unwrap();
        assert!(l_off.uses_int64);
        TEST_RDNA_OPT.set(prev_opt);

        // Bounded ascending loop elides LOOP_LIMIT counter; dynamic bound keeps it.
        let const_asc = [
            0xBE84_0380u32, // s_mov_b32 s4, 0
            0x8004_8104,    // loop: s_add_u32 s4, s4, 1
            0xBF0A_8804,    // s_cmp_lt_u32 s4, 8
            0xBF85_FFFD,    // s_cbranch_scc1 loop
            S_ENDPGM,
        ];
        let dyn_bound = [
            0xBE84_0380u32,
            0x8004_8104,
            0xBF0A_0004,    // s_cmp_lt_u32 s4, s0
            0xBF85_FFFD,
            S_ENDPGM,
        ];
        let l_asc = lower_cs(&const_asc, vec![root(RootType::Constants, 0, 0)], vec![], false, [64, 1, 1], 1 << 1).unwrap();
        let l_dyn = lower_cs(&dyn_bound, vec![root(RootType::Constants, 0, 0)], vec![], false, [64, 1, 1], 1 << 1).unwrap();
        assert_eq!(l_asc.loop_counters, 0);
        assert_eq!(l_dyn.loop_counters, 1);

        // Exercise lds_dwords == 0 on RDNA Wave32 + ResourceHeap stride_loads + dynamic_mesh_counts.
        let prev_rdna = TEST_RDNA.replace(Some(super::super::super::rdna::ALL));
        let prev_w32 = TEST_RDNA_WAVE32.replace(Some(1));
        #[cfg(windows)]
        let prev_maxw = super::super::TEST_HOST_WAVE.replace(Some(64));
        let l_swiz = lower_cs(&[0xD8D4_0000, 0x0000_0000, S_ENDPGM], vec![], vec![], true, [64, 1, 1], 0).unwrap();
        assert_eq!(l_swiz.wave_size, Some(32));
        assert_eq!(l_swiz.lds_dwords, 0);
        #[cfg(windows)]
        super::super::TEST_HOST_WAVE.set(prev_maxw);
        TEST_RDNA_WAVE32.set(prev_w32);
        TEST_RDNA.set(prev_rdna);

        let stride_words = [
            0xBE84_0300u32, 0xBE85_0380, 0xF408_0202, 0xFA00_0000,
            0xE030_2000, 0x8002_0100, 0xD834_0000, 0x0000_0100, S_ENDPGM,
        ];
        let l_stride = lower_cs(&stride_words, vec![root(RootType::ResourceHeap, 0, 0)], vec![], false, [64, 1, 1], (1 << 15) | (1 << 1)).unwrap();
        assert_eq!(l_stride.stride_loads, 1);

        // Table buffer getDimensions query routes through SLOT_TABLE_STRIDES (`t251`), not t252.
        let count_query = [
            0xBE82_0300u32, 0xBE83_0380,
            0xF408_0201, 0xFA00_0000, // s_load_dwordx4 s[8:11], s[2:3], 0
            0x7E00_020A,              // v_mov_b32 v0, s10 (read word 2 = element count)
            0xD834_0000, 0x0000_0000, // ds_write_b32 v0, v0
            S_ENDPGM,
        ];
        let used_tbl = vec![UsedResource {
            kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 0,
            lower_bound: 0, stride: 16, dwords: 4, user_data: 0, slot: 0,
        }];
        let l_cnt = lower_cs(&count_query, vec![root(RootType::Table, 0, 0)], used_tbl, false, [64, 1, 1], (1 << 15) | (1 << 1)).unwrap();
        assert!(
            l_cnt.root_srvs.contains(&crate::emit::shader::SLOT_TABLE_STRIDES),
            "Table buffer size query must route through SLOT_TABLE_STRIDES (251)"
        );

        let ms = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 10,
            layout: vec![root(RootType::Constants, 0, 0)],
            used: vec![],
            io: StageIo::Ms(crate::native::MeshIo {
                outputs: vec![],
                clip_cntl: 0,
                threads: 128,
                max_vertices: 128,
                max_primitives: 128,
                topology: 2,
                lds_bytes: 0,
            }),
            code: [
                0xBEFC_0308u32, 0xBF90_0009, 0x7E00_02F2, 0x7E02_0280,
                0xF800_0941, 0x0000_0001, 0xF800_08CF, 0x0000_0000, S_ENDPGM,
            ].iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p_ms = crate::spill::build(&ms).unwrap();
        let st_ms = structure::structure(&p_ms).unwrap();
        let res_ms = resource::track(&p_ms, &ms.layout, ms.stage, Some(&st_ms)).unwrap();
        let io_ms = io::raise(&p_ms, &ms).unwrap();
        let pos = crate::emit::container::SigElement {
            name: "SV_Position".into(), index: 0, kind: 3, comp: 9, interp: 0,
            row: Some(0), col: 0, cols: 4, usage: 0xF, half: false,
        };
        let l_ms = super::super::lower(&Parts {
            native: &ms, p: &p_ms, st: &st_ms, io: &io_ms, res: &res_ms,
            inputs: vec![], outputs: vec![pos], prims: vec![], mesh_stride: 1, native16: false,
        }).unwrap();
        assert!(l_ms.dynamic_mesh_counts);
    }

    #[test]
    fn dynamic_mesh_counts_rejects_wave_divergent_and_lds_sources() {
        let lower_ms = |words: &[u32], layout: Vec<crate::RootParam>| -> super::super::Lowered {
            let ms = NativeProgram {
                stage: HwStage::Ms,
                wave64: false,
                vgprs: 10,
                layout,
                used: vec![],
                io: StageIo::Ms(crate::native::MeshIo {
                    outputs: vec![],
                    clip_cntl: 0,
                    threads: 128,
                    max_vertices: 128,
                    max_primitives: 128,
                    topology: 2,
                    lds_bytes: 256,
                }),
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let p_ms = crate::spill::build(&ms).unwrap();
            let st_ms = structure::structure(&p_ms).unwrap();
            let res_ms = resource::track(&p_ms, &ms.layout, ms.stage, Some(&st_ms)).unwrap();
            let io_ms = io::raise(&p_ms, &ms).unwrap();
            let pos = crate::emit::container::SigElement {
                name: "SV_Position".into(), index: 0, kind: 3, comp: 9, interp: 0,
                row: Some(0), col: 0, cols: 4, usage: 0xF, half: false,
            };
            super::super::lower(&Parts {
                native: &ms, p: &p_ms, st: &st_ms, io: &io_ms, res: &res_ms,
                inputs: vec![], outputs: vec![pos], prims: vec![], mesh_stride: 1, native16: false,
            })
            .unwrap()
        };

        // 1. Uniform MeshGroup (v5 -> v_readfirstlane -> v2) -> buffer_load_dword -> v_readfirstlane -> m0: MUST accept.
        //    (In a mesh shader, user data starts at s8.)
        let uniform_buf = [
            0xBE89_0380u32,              // s_mov_b32 s9, 0 (s8 = RootType::Table user_data 0)
            0xF408_0304, 0xFA00_0000,    // s_load_dwordx4 s[12:15], s[8:9], 0
            0x7E0C_0505,                 // v_readfirstlane_b32 s6, v5 (MeshGroup)
            0x7E04_0206,                 // v_mov_b32 v2, s6
            0xE030_1000, 0x8003_0102,    // buffer_load_dword v1, v2, s[12:15], 0 offen
            0x7E08_0501,                 // v_readfirstlane_b32 s4, v1
            0xBEFC_0304,                 // s_mov_b32 m0, s4
            0xBF90_0009,                 // s_sendmsg GS_ALLOC_REQ
            0x7E00_02F2,                 // v_mov_b32 v0, 1.0
            0x7E02_0280,                 // v_mov_b32 v1, 0
            0xF800_0941, 0x0000_0001,    // exp prim
            0xF800_08CF, 0x0000_0000,    // exp pos0 done
            S_ENDPGM,
        ];
        assert!(
            lower_ms(&uniform_buf, vec![root(RootType::Table, 0, 0)]).dynamic_mesh_counts,
            "uniform MeshGroup-indexed buffer load must keep dynamic_mesh_counts"
        );

        // 2. Divergent MergedWaveInfo (s3) -> buffer_load_dword -> v_readfirstlane -> m0: MUST reject!
        let divergent_wave_buf = [
            0xBE89_0380u32,              // s_mov_b32 s9, 0
            0xF408_0304, 0xFA00_0000,    // s_load_dwordx4 s[12:15], s[8:9], 0
            0x7E04_0203,                 // v_mov_b32 v2, s3 (MergedWaveInfo)
            0xE030_1000, 0x8003_0102,    // buffer_load_dword v1, v2, s[12:15], 0 offen
            0x7E08_0501,                 // v_readfirstlane_b32 s4, v1
            0xBEFC_0304,                 // s_mov_b32 m0, s4
            0xBF90_0009,                 // s_sendmsg GS_ALLOC_REQ
            0x7E00_02F2,
            0x7E02_0280,
            0xF800_0941, 0x0000_0001,
            0xF800_08CF, 0x0000_0000,
            S_ENDPGM,
        ];
        assert!(
            !lower_ms(&divergent_wave_buf, vec![root(RootType::Table, 0, 0)]).dynamic_mesh_counts,
            "MergedWaveInfo-indexed buffer load must NOT use dynamic SetMeshOutputCounts"
        );

        // 3. Divergent v_mbcnt_lo -> v_readfirstlane -> m0: MUST reject!
        let divergent_mbcnt = [
            0xD765_0002u32, 0x0001_00C1, // v_mbcnt_lo_u32_b32 v2, -1, 0
            0x7E08_0502,                 // v_readfirstlane_b32 s4, v2
            0xBEFC_0304,                 // s_mov_b32 m0, s4
            0xBF90_0009,                 // s_sendmsg GS_ALLOC_REQ
            0x7E00_02F2,
            0x7E02_0280,
            0xF800_0941, 0x0000_0001,
            0xF800_08CF, 0x0000_0000,
            S_ENDPGM,
        ];
        assert!(
            !lower_ms(&divergent_mbcnt, vec![root(RootType::Constants, 0, 0)]).dynamic_mesh_counts,
            "v_mbcnt-derived count must NOT use dynamic SetMeshOutputCounts"
        );

        // 4. LDS ds_read_b32 -> v_readfirstlane -> m0: MUST reject!
        let lds_alloc = [
            0x7E00_0280u32,              // v_mov_b32 v0, 0
            0xD8D8_0000, 0x0100_0000,    // ds_read_b32 v1, v0
            0x7E08_0501,                 // v_readfirstlane_b32 s4, v1
            0xBEFC_0304,                 // s_mov_b32 m0, s4
            0xBF90_0009,                 // s_sendmsg GS_ALLOC_REQ
            0x7E00_02F2,
            0x7E02_0280,
            0xF800_0941, 0x0000_0001,
            0xF800_08CF, 0x0000_0000,
            S_ENDPGM,
        ];
        assert!(
            !lower_ms(&lds_alloc, vec![root(RootType::Constants, 0, 0)]).dynamic_mesh_counts,
            "LDS-derived count must NOT use dynamic SetMeshOutputCounts"
        );

        // 5. Uniform count written into a VGPR that previously held a per-lane value
        //    (`v_mbcnt` in v2, overwritten unconditionally by `v_mov_b32 v2, s8` at an
        //    all-lane block): dead inactive-lane preserve read of v2 must NOT reject!
        let overwritten_vgpr = [
            0xD765_0002u32, 0x0001_00C1, // v_mbcnt_lo_u32_b32 v2, -1, 0 (dead once overwritten)
            0x7E04_0208,                 // v_mov_b32 v2, s8 (overwrites v2 for all lanes)
            0x7E08_0502,                 // v_readfirstlane_b32 s4, v2
            0xBEFC_0304,                 // s_mov_b32 m0, s4
            0xBF90_0009,                 // s_sendmsg GS_ALLOC_REQ
            0x7E00_02F2,
            0x7E02_0280,
            0xF800_0941, 0x0000_0001,
            0xF800_08CF, 0x0000_0000,
            S_ENDPGM,
        ];
        assert!(
            lower_ms(&overwritten_vgpr, vec![root(RootType::Constants, 0, 0)]).dynamic_mesh_counts,
            "unconditional uniform overwrite of a previously per-lane VGPR must keep dynamic_mesh_counts"
        );

        // 6. s_barrier before GS_ALLOC_REQ in the same block: MUST reject!
        let barrier_before_alloc = [
            0xBF8A_0000u32,              // s_barrier
            0xBEFC_0308,                 // s_mov_b32 m0, s8
            0xBF90_0009,                 // s_sendmsg GS_ALLOC_REQ
            0x7E00_02F2,
            0x7E02_0280,
            0xF800_0941, 0x0000_0001,
            0xF800_08CF, 0x0000_0000,
            S_ENDPGM,
        ];
        assert!(
            !lower_ms(&barrier_before_alloc, vec![root(RootType::Constants, 0, 0)]).dynamic_mesh_counts,
            "s_barrier before GS_ALLOC_REQ must NOT use dynamic SetMeshOutputCounts"
        );

        // 7. Unbounded loop (gets LOOP_LIMIT abort_block -> ret void) before GS_ALLOC_REQ: MUST reject!
        //    entry (s_nop 0) -> loop_hdr (word 1): s_sub_u32 s8, s8, 1; s_cmp_gt_u32 s8, 0; s_cbranch_scc1 -3
        //    -> after: s_mov_b32 m0, s9; s_sendmsg GS_ALLOC_REQ ...
        let loop_before_alloc = [
            0xBF80_0000u32,              // s_nop 0 (keeps loop header separate from program entry)
            0x8088_8108,                 // s_sub_u32 s8, s8, 1 (SOP2: op=1, sdst=s8, ssrc0=s8, ssrc1=129 (lit 1))
            0xBF08_8008,                 // s_cmp_gt_u32 s8, 0  (SOPC: op=8, ssrc0=s8, ssrc1=128 (lit 0))
            0xBF85_FFFD,                 // s_cbranch_scc1 -3   (back to s_sub_u32 at word 1)
            0xBEFC_0309,                 // s_mov_b32 m0, s9
            0xBF90_0009,                 // s_sendmsg GS_ALLOC_REQ
            0x7E00_02F2,
            0x7E02_0280,
            0xF800_0941, 0x0000_0001,
            0xF800_08CF, 0x0000_0000,
            S_ENDPGM,
        ];
        assert!(
            !lower_ms(&loop_before_alloc, vec![root(RootType::Constants, 0, 0)]).dynamic_mesh_counts,
            "loop-limit guard before GS_ALLOC_REQ must NOT use dynamic SetMeshOutputCounts"
        );
    }

    #[test]
    fn lds_barrier_safe_allows_group64_and_commutative_atomics() {
        const S_BARRIER: u32 = 0xBF8A_0000;
        let ds_write: [u32; 2] = [0xD834_0000, 0x0000_0100]; // ds_write_b32 v0, v1
        let ds_read: [u32; 2] = [0xD8D8_0000, 0x0200_0000]; // ds_read_b32 v2, v0
        let ds_add: [u32; 2] = [0xD800_0000, 0x0000_0100]; // ds_add_u32 v0, v1
        let ds_min: [u32; 2] = [0xD81C_0000, 0x0000_0100]; // ds_min_u32 v0, v1
        let ds_add_rtn: [u32; 2] = [0xD880_0000, 0x0200_0100]; // ds_add_rtn_u32 v2, v0, v1

        let check = |words: &[u32], group: u32| -> bool {
            let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let p = ir::build(&code, true, 8).unwrap();
            let st = structure::structure(&p).unwrap();
            lds_barrier_safe(&p, &st, group)
        };

        // Barrier-separated write -> commutative atomics -> read is safe at group == 64.
        let mut safe_atomic = Vec::new();
        safe_atomic.extend_from_slice(&ds_write);
        safe_atomic.push(S_BARRIER);
        safe_atomic.extend_from_slice(&ds_add);
        safe_atomic.extend_from_slice(&ds_min);
        safe_atomic.push(S_BARRIER);
        safe_atomic.extend_from_slice(&ds_read);
        safe_atomic.push(S_ENDPGM);
        assert!(check(&safe_atomic, 64));
        assert!(check(&safe_atomic, 128));
        assert!(!check(&safe_atomic, 32));

        // Missing barrier between ds_write and ds_add_u32 must be rejected.
        let mut no_bar_wa = Vec::new();
        no_bar_wa.extend_from_slice(&ds_write);
        no_bar_wa.extend_from_slice(&ds_add);
        no_bar_wa.push(S_BARRIER);
        no_bar_wa.extend_from_slice(&ds_read);
        no_bar_wa.push(S_ENDPGM);
        assert!(!check(&no_bar_wa, 64));

        // Missing barrier between ds_add_u32 and ds_read must be rejected.
        let mut no_bar_ar = Vec::new();
        no_bar_ar.extend_from_slice(&ds_write);
        no_bar_ar.push(S_BARRIER);
        no_bar_ar.extend_from_slice(&ds_add);
        no_bar_ar.extend_from_slice(&ds_read);
        no_bar_ar.push(S_ENDPGM);
        assert!(!check(&no_bar_ar, 64));

        // Returning atomic (`_rtn`) must be rejected even with barriers.
        let mut rtn_atomic = Vec::new();
        rtn_atomic.extend_from_slice(&ds_write);
        rtn_atomic.push(S_BARRIER);
        rtn_atomic.extend_from_slice(&ds_add_rtn);
        rtn_atomic.push(S_BARRIER);
        rtn_atomic.extend_from_slice(&ds_read);
        rtn_atomic.push(S_ENDPGM);
        assert!(!check(&rtn_atomic, 64));
    }

    #[test]
    fn memory_page_cse_srv_annotation_and_wide_flat_loads() {
        let layout = vec![root(RootType::Table, 0, 0)];
        let used = vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 4,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }];
        let pre: [u32; 4] = [
            0xBE84_0300, // s_mov_b32 s4, s0
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], null
        ];
        // Build a 64-byte aligned 40-bit pointer in v[2:3]: v2 = (v0 << 6), v3 = 1 (page 0x10000).
        let align64_ptr: [u32; 2] = [
            0x3404_0086, // v_lshlrev_b32 v2, 6, v0
            0x7E06_0281, // v_mov_b32 v3, 1
        ];
        let gld4 = |vdst: u32, off: u32| -> [u32; 2] {
            [0xDC38_8000 | (off & 0xFFF), (vdst << 24) | (0x7D << 16) | 2]
        };
        let mut four_aligned = Vec::new();
        four_aligned.extend_from_slice(&pre);
        four_aligned.extend_from_slice(&align64_ptr);
        four_aligned.extend_from_slice(&gld4(4, 0));
        four_aligned.extend_from_slice(&gld4(8, 16));
        four_aligned.push(0x4A08_1104); // v_add_u32 v4, v4, v8
        four_aligned.extend_from_slice(&gld4(8, 32));
        four_aligned.push(0x4A08_1104); // v_add_u32 v4, v4, v8
        four_aligned.extend_from_slice(&gld4(8, 48));
        four_aligned.extend_from_slice(&[
            0x4A08_1104, // v_add_u32 v4, v4, v8
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0xE070_1000,
            0x8002_0401, // buffer_store_dword v4, v1, s[8:11], 0 offen
            S_ENDPGM,
        ]);

        let prev_rdna = TEST_RDNA.replace(Some(super::super::super::rdna::ALL));
        let prev_srv = TEST_MEMORY_SRV.replace(None);
        // Default on RDNA: raw UAV `(11 | 0x1000)` (no `globallycoherent` `0x4000`)
        // so random BVH/TLAS reads do not thrash L0 vector cache.
        let l_rdna_default =
            lower_cs(&four_aligned, layout.clone(), used.clone(), false, [32, 1, 1], 1 << 1)
                .expect("aligned 4x global_load_dwordx4 lowers (default UAV)");
        assert_eq!(
            l_rdna_default.memory_lookups, 1,
            "4 aligned loads in same 64B block share 1 SLOT_MEMORY lookup"
        );
        assert_eq!(l_rdna_default.memory_cache_hits, 3, "3 subsequent loads hit per-block page cache");
        assert_eq!(
            l_rdna_default.memory_props,
            vec![11 | 0x1000],
            "RDNA read-only non-spilled shader defaults to raw UAV (11 | 0x1000)"
        );

        // Opt-in `VESPER_MEMORY_SRV=1`: annotates read-only non-spilled shader as plain SRV `(11)`.
        TEST_MEMORY_SRV.set(Some(true));
        let l_rdna = lower_cs(&four_aligned, layout.clone(), used.clone(), false, [32, 1, 1], 1 << 1)
            .expect("aligned 4x global_load_dwordx4 lowers (opt-in SRV)");
        assert_eq!(l_rdna.memory_lookups, 1);
        assert_eq!(l_rdna.memory_cache_hits, 3);
        assert_eq!(
            l_rdna.memory_props,
            vec![11],
            "RDNA read-only non-spilled shader annotates as plain SRV (11) when VESPER_MEMORY_SRV=1"
        );
        // Cache keys (`host_settings` and `translation_fingerprint`) distinguish `VESPER_MEMORY_SRV`.
        let hs_srv = super::host_settings();
        let fp_srv = super::super::super::translation_fingerprint();
        TEST_MEMORY_SRV.set(Some(false));
        assert_ne!(super::host_settings(), hs_srv, "host_settings must key on VESPER_MEMORY_SRV");
        assert_ne!(
            super::super::super::translation_fingerprint(),
            fp_srv,
            "translation_fingerprint must key on VESPER_MEMORY_SRV"
        );
        TEST_MEMORY_SRV.set(Some(true));
        #[cfg(windows)]
        if let Ok(mut v) = super::super::super::validator::Validator::load(
            super::super::super::validator::Validator::default_path().as_deref(),
        ) {
            let mut dxil_uav = l_rdna_default.dxil.clone();
            v.validate(&mut dxil_uav).expect("RDNA default UAV page-CSE DXIL validates");
            let mut dxil = l_rdna.dxil.clone();
            v.validate(&mut dxil).expect("RDNA SRV-annotated page-CSE DXIL validates");
        }

        // Non-RDNA keeps UAV annotation (11 | 0x1000) even with VESPER_MEMORY_SRV=1.
        TEST_RDNA.set(Some(0));
        let l_non_rdna = lower_cs(&four_aligned, layout.clone(), used.clone(), false, [32, 1, 1], 1 << 1)
            .expect("non-RDNA lowers");
        assert_eq!(l_non_rdna.memory_lookups, 1);
        assert_eq!(l_non_rdna.memory_cache_hits, 3);
        assert_eq!(l_non_rdna.memory_props, vec![11 | 0x1000]);

        // Negative CSE test: +64 on a 64-byte aligned pointer may cross a 64 KiB page boundary.
        TEST_RDNA.set(Some(super::super::super::rdna::ALL));
        TEST_MEMORY_SRV.set(None);
        let mut straddle = Vec::new();
        straddle.extend_from_slice(&pre);
        straddle.extend_from_slice(&align64_ptr);
        straddle.extend_from_slice(&gld4(4, 0));
        straddle.extend_from_slice(&gld4(8, 64));
        straddle.extend_from_slice(&[
            0x4A08_1104, // v_add_u32 v4, v4, v8
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0xE070_1000,
            0x8002_0401,
            S_ENDPGM,
        ]);
        let l_straddle = lower_cs(&straddle, layout.clone(), used.clone(), false, [32, 1, 1], 1 << 1)
            .expect("straddle lowers");
        assert_eq!(l_straddle.memory_lookups, 2, "+64 on 64B-aligned ptr must not CSE");
        assert_eq!(l_straddle.memory_cache_hits, 0);

        // Shader that also writes guest memory must NOT annotate loads as SRV (11).
        let mut with_store = Vec::new();
        with_store.extend_from_slice(&pre);
        with_store.extend_from_slice(&align64_ptr);
        with_store.extend_from_slice(&gld4(4, 0));
        with_store.extend_from_slice(&[
            0xDC70_8000,
            0x007D_0402, // global_store_dword v[2:3], v4, off
            S_ENDPGM,
        ]);
        let l_rw = lower_cs(&with_store, layout.clone(), used.clone(), false, [32, 1, 1], 1 << 1)
            .expect("rw memory shader lowers");
        assert!(
            l_rw.memory_props.iter().all(|&p| p == (11 | 0x1000)),
            "rw non-spilled memory shader keeps UAV annotation: {:?}",
            l_rw.memory_props
        );

        // Live RDNA hardware check: reading a View::RawUav heap slot through the
        // SRV-annotated `(11, 0)` handle returns the exact expected dwords.
        #[cfg(windows)]
        {
            use super::super::super::host::{Dispatch, Host, Root, View};
            let _one = super::super::super::valu_tests::ONE_AT_A_TIME
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Ok(host) = Host::new(false)
                && host.translation_caps().is_some_and(|(_, rdna)| rdna)
            {
                let cs = super::super::super::HostShader {
                    stage: HwStage::Cs,
                    dxil: l_rdna.dxil.clone(),
                    user_data: l_rdna.user_data.clone(),
                    samplers: Vec::new(),
                    static_samplers: Vec::new(),
                    root_cbvs: l_rdna.root_cbvs.clone(),
                    root_srvs: l_rdna.root_srvs.clone(),
                    root_uavs: l_rdna.root_uavs.clone(),
                    root_indexed_views: Vec::new(),
                    half_views: Vec::new(),
                };
                let (rs, pso) = host.compute_pipeline(&cs).expect("RDNA SRV memory PSO");
                let mut ud = vec![0u32; cs.user_data_dwords().max(2) as usize];
                for u in &cs.user_data {
                    ud[u.index as usize] = match u.root {
                        RootType::Table => 0,
                        RootType::Other(k) if k == super::super::super::USER_MEMORY_BASE => 1,
                        _ => 0,
                    };
                }
                // Directory: page 0x10000 -> copy 1, start byte 0.
                let mut dir = vec![0u32; (0x10000 + 2) * 2];
                dir[0x10000 * 2] = 1;
                dir[0x10000 * 2 + 1] = 0;
                // Copy 1 buffer (raw UAV): 32 threads * 16 dwords (64 bytes each).
                let copy_dwords: Vec<u32> = (0..(32 * 16)).map(|k| (k as u32 + 1) * 7).collect();
                let out = host
                    .dispatch(
                        &rs,
                        &pso,
                        &Dispatch {
                            roots: vec![
                                (0, Root::Constants(ud.clone())),
                                (1, Root::Uav(super::super::super::MEMORY_FAULTS)),
                                (2, Root::View { srv: true, data: dir.clone() }),
                            ],
                            views: &[
                                View::RawUav(32),
                                View::RawUav(1), // slot 1 = null copy 0
                                View::Buffer {
                                    data: &copy_dwords,
                                    stride: super::super::super::host::Stride::Raw,
                                },
                            ],
                            samplers: &[],
                            groups: [1, 1, 1],
                        },
                    )
                    .expect("dispatch RDNA SRV memory shader");
                for t in 0..32usize {
                    let base = t * 16;
                    let want = copy_dwords[base]
                        .wrapping_add(copy_dwords[base + 4])
                        .wrapping_add(copy_dwords[base + 8])
                        .wrapping_add(copy_dwords[base + 12]);
                    assert_eq!(out[0][t], want, "thread {t} mismatch");
                }
                // Also verify a raw UAV descriptor at `USER_MEMORY_BASE + 1` (the
                // descriptor type `vesper-gpu/src/memory.rs` binds) reads cleanly
                // through the SRV-annotated `(11, 0)` handle on RDNA hardware.
                let out_uav = host
                    .dispatch(
                        &rs,
                        &pso,
                        &Dispatch {
                            roots: vec![
                                (0, Root::Constants(ud.clone())),
                                (1, Root::Uav(super::super::super::MEMORY_FAULTS)),
                                (2, Root::View { srv: true, data: dir.clone() }),
                            ],
                            views: &[
                                View::RawUav(32),
                                View::RawUav(1),
                                View::RawUav(32 * 16),
                            ],
                            samplers: &[],
                            groups: [1, 1, 1],
                        },
                    )
                    .expect("dispatch RDNA SRV memory shader on RawUav");
                assert!(out_uav[0].iter().all(|&w| w == 0));
            }
        }

        // `flat()` multi-dword `raw_dwords` vectorization under `WIDE`.
        let flat_layout = vec![
            crate::native::RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
            crate::native::RootParam {
                root: RootType::Descriptor,
                table_offset_dwords: 0,
                sgprs: 2,
                base_register: 0,
                user_data: 6,
                slot: 2,
            },
        ];
        let flat_used = vec![
            UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 1,
            },
            UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Descriptor,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 1,
                dwords: 4,
                user_data: 6,
                slot: 2,
            },
        ];
        let flat_code = [
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
            0x3404_0084, // v_lshlrev_b32 v2, 4, v0
            0xDC38_8000,
            0x0406_0002, // global_load_dwordx4 v[4:7], v2, s[6:7]
            0xE078_1000,
            0x8002_0402, // buffer_store_dwordx4 v[4:7], v2, s[8:11], 0 offen
            S_ENDPGM,
        ];
        let prev_opt = super::super::super::TEST_SHADER_OPT.replace(Some(
            super::super::super::bitcode::opt::DEFAULT & !super::super::super::bitcode::opt::WIDE,
        ));
        let l_narrow = lower_cs(&flat_code, flat_layout.clone(), flat_used.clone(), false, [32, 1, 1], 8 << 1)
            .expect("flat narrow lowers");
        super::super::super::TEST_SHADER_OPT.set(Some(
            super::super::super::bitcode::opt::DEFAULT,
        ));
        let l_wide = lower_cs(&flat_code, flat_layout, flat_used, false, [32, 1, 1], 8 << 1)
            .expect("flat wide lowers");
        super::super::super::TEST_SHADER_OPT.set(prev_opt);
        assert_eq!(l_narrow.raw_dwords_calls, 0);
        assert_eq!(l_wide.raw_dwords_calls, 1, "flat global_load_dwordx4 uses raw_dwords under WIDE");
        #[cfg(windows)]
        if let Ok(mut v) = super::super::super::validator::Validator::load(
            super::super::super::validator::Validator::default_path().as_deref(),
        ) {
            let mut dxil = l_wide.dxil.clone();
            v.validate(&mut dxil).expect("wide flat DXIL validates");
        }

        TEST_MEMORY_SRV.set(prev_srv);
        TEST_RDNA.set(prev_rdna);
    }

    #[test]
    fn bvh_shaders_skip_wide_loads_under_default_3071() {
        let layout = vec![
            crate::native::RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
            crate::native::RootParam {
                root: RootType::Descriptor,
                table_offset_dwords: 0,
                sgprs: 2,
                base_register: 0,
                user_data: 6,
                slot: 2,
            },
        ];
        let used = vec![
            UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 1,
            },
            UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Descriptor,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 1,
                dwords: 4,
                user_data: 6,
                slot: 2,
            },
        ];
        let bvh_code = [
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
            0x3404_0084, // v_lshlrev_b32 v2, 4, v0
            0xDC38_8000,
            0x0406_0002, // global_load_dwordx4 v[4:7], v2, s[6:7]
            0xBE98_03FF, 0x0000_0100, // s_mov_b32 s24, 0x100
            0xBE99_0B81, // s_brev_b32 s25, 1 (BOX_SORT)
            0xBE9A_03C1, // s_mov_b32 s26, -1
            0xBE9B_03FF, 0x8900_03FF, // s_mov_b32 s27, 0x890003ff
            0xF19C_9F07, 0x0006_0D01, 0x0504_0302, 0x0908_0706, 0x000C_0B0A, // image_bvh64_intersect_ray v[13:16], v[1..12], s[24:27]
            0xE078_1000,
            0x8002_0D02, // buffer_store_dwordx4 v[13:16], v2, s[8:11], 0 offen
            S_ENDPGM,
        ];
        let prev_opt = super::super::super::TEST_SHADER_OPT.replace(Some(
            super::super::super::bitcode::opt::DEFAULT,
        ));
        let lowered = lower_cs(&bvh_code, layout, used, false, [32, 1, 1], 8 << 1)
            .expect("BVH shader with global_load_dwordx4 lowers");
        super::super::super::TEST_SHADER_OPT.set(prev_opt);
        assert_eq!(
            lowered.raw_dwords_calls, 0,
            "BVH shaders must skip WIDE raw_dwords even under DEFAULT=3071"
        );
    }

    #[test]
    fn chunk_aligned_add_offset_collapses_eight_loads_to_one_memory_lookup() {
        let layout = vec![root(RootType::Table, 0, 0)];
        let used = vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 4,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }];
        let gld1 = |vdst: u32, off: u32| -> [u32; 2] {
            [0xDC30_8000 | (off & 0xFFF), (vdst << 24) | (0x7D << 16) | 2]
        };
        // Compute 64-byte-aligned address via 64-bit `v_lshlrev_b64` + 256-byte-aligned base
        // (matching `f22a76fc` / `6d7fe774`):
        //   v1 = 0; v[2:3] = v[0:1] << 6;
        //   v4 = 0xFFFF_FF (so v4 << 8 = 0xFFFF_FF00, putting thread 3 at 0xFFFF_FFC0
        //   where +64 carries across the 4 GiB 32-bit boundary into page 0x10000!);
        //   v5 = 0; v[6:7] = v[4:5] << 8;
        //   v2 = v2 + v6; v3 = 0;
        // Wait: thread 0 -> base = 0xFFFF_FF00 -> +64 = 0xFFFF_FF40 (page 0xFFFF);
        //       thread 3 -> base = 0xFFFF_FFC0 -> +64 = 0x1_0000_0000 (page 0x10000, carry!).
        // Better: compute 64-bit `v[2:3] = (v0 << 6) + (v4 << 8)` with carry into v3,
        // and issue 8 `global_load_dword`s at +64, +76, +80, +84, +88, +92, +100, +104.
        let mut code = vec![
            0xBE84_0300, // s_mov_b32 s4, s0
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], null
            0x7E02_0280, // v_mov_b32 v1, 0
            0xD6FF_0002,
            0x0002_0086, // v_lshlrev_b64 v[2:3], 6, v[0:1]
            0x7E08_02FF,
            0x00FF_FFFF, // v_mov_b32 v4, 0x00FF_FFFF
            0x7E0A_0280, // v_mov_b32 v5, 0
            0xD6FF_0006,
            0x0002_0888, // v_lshlrev_b64 v[6:7], 8, v[4:5] -> v6 = 0xFFFF_FF00, v7 = 0
            0x4A04_0D02, // v_add_nc_u32 v2, v2, v6
            0x7E06_0280, // v_mov_b32 v3, 0
            0x7E10_0280, // v_mov_b32 v8, 0 (accumulator)
        ];
        for off in [64u32, 76, 80, 84, 88, 92, 100, 104] {
            code.extend_from_slice(&gld1(9, off));
            code.push(0x4A10_1308); // v_add_nc_u32 v8, v8, v9
        }
        code.extend_from_slice(&[
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0xE070_1000,
            0x8002_0801, // buffer_store_dword v8, v1, s[8:11], 0 offen
            S_ENDPGM,
        ]);

        let lowered = lower_cs(&code, layout, used, false, [32, 1, 1], 1 << 1)
            .expect("8 chunk-aligned global loads lower");
        assert_eq!(
            lowered.memory_lookups, 1,
            "8 loads at +64..+104 off 64B-aligned 64-bit-shifted base must share 1 SLOT_MEMORY lookup"
        );
        assert_eq!(
            lowered.memory_cache_hits, 7,
            "7 subsequent loads in [64, 128) must hit per-block mem_cache"
        );
        #[cfg(windows)]
        if let Ok(mut v) = super::super::super::validator::Validator::load(
            super::super::super::validator::Validator::default_path().as_deref(),
        ) {
            let mut dxil = lowered.dxil.clone();
            v.validate(&mut dxil).expect("chunk-aligned CSE DXIL validates");
        }

        // Live GPU/WARP verification across the 32-bit 4 GiB carry boundary:
        // thread 3 has base 0x0_FFFF_FFC0 -> +64 wraps to 0x1_0000_0000 (page 0x10000),
        // threads 0..2 stay on page 0xFFFF (offsets 0xFF40, 0xFF80, 0xFFC0).
        #[cfg(windows)]
        {
            use super::super::super::host::{Dispatch, Host, Root, View};
            let _one = super::super::super::valu_tests::ONE_AT_A_TIME
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Ok(host) = Host::new(false).or_else(|_| Host::new(true)) {
                let cs = super::super::super::HostShader {
                    stage: HwStage::Cs,
                    dxil: lowered.dxil.clone(),
                    user_data: lowered.user_data.clone(),
                    samplers: Vec::new(),
                    static_samplers: Vec::new(),
                    root_cbvs: lowered.root_cbvs.clone(),
                    root_srvs: lowered.root_srvs.clone(),
                    root_uavs: lowered.root_uavs.clone(),
                    root_indexed_views: Vec::new(),
                    half_views: Vec::new(),
                };
                let (rs, pso) = host.compute_pipeline(&cs).expect("chunk-aligned CSE PSO");
                let mut ud = vec![0u32; cs.user_data_dwords().max(2) as usize];
                for u in &cs.user_data {
                    ud[u.index as usize] = match u.root {
                        RootType::Table => 0,
                        RootType::Other(k) if k == super::super::super::USER_MEMORY_BASE => 1,
                        _ => 0,
                    };
                }
                // Map page 0xFFFF -> copy 1 @ byte 0, page 0x10000 -> copy 1 @ byte 0x10000.
                let mut dir = vec![0u32; (0x10000 + 2) * 2];
                dir[0xFFFF * 2] = 1;
                dir[0xFFFF * 2 + 1] = 0;
                dir[0x10000 * 2] = 1;
                dir[0x10000 * 2 + 1] = 0x10000;
                let copy_dwords: Vec<u32> = (0..(0x20000 / 4)).map(|k| (k as u32).wrapping_mul(2654435761) ^ 0xA5A5_5A5A).collect();
                let out = host
                    .dispatch(
                        &rs,
                        &pso,
                        &Dispatch {
                            roots: vec![
                                (0, Root::Constants(ud)),
                                (1, Root::Uav(super::super::super::MEMORY_FAULTS)),
                                (2, Root::View { srv: true, data: dir }),
                            ],
                            views: &[
                                View::RawUav(32),
                                View::RawUav(1),
                                View::Buffer {
                                    data: &copy_dwords,
                                    stride: super::super::super::host::Stride::Raw,
                                },
                            ],
                            samplers: &[],
                            groups: [1, 1, 1],
                        },
                    )
                    .expect("dispatch chunk-aligned CSE shader");
                let offs = [64u64, 76, 80, 84, 88, 92, 100, 104];
                for t in 0..8u64 {
                    // `v2 = (0xFFFF_FF00 + t * 64) mod 2^32`, `v3 = 0`.
                    let lo = 0xFFFF_FF00u32.wrapping_add((t as u32) * 64);
                    let mut want = 0u32;
                    for &off in &offs {
                        let full = u64::from(lo) + off;
                        let page = (full >> 16) as usize;
                        let within = (full & 0xFFFF) as usize;
                        let val = match page {
                            0xFFFF => copy_dwords[within / 4],
                            0x10000 => copy_dwords[(0x10000 + within) / 4],
                            _ => 0,
                        };
                        want = want.wrapping_add(val);
                    }
                    assert_eq!(out[0][t as usize], want, "thread {t} mismatch (lo={lo:#010x})");
                }
            }
        }
    }
}
