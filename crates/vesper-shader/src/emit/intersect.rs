//! The console's ray-tracing node test, `image_bvh_intersect_ray` and
//! `image_bvh64_intersect_ray`, as inline DXIL: the host has no instruction
//! that tests one ray against one node of the title's own structures.
//!
//! [`crate::bvh`] says what the instruction computes and is the reference:
//! the code made here does the same float operations in the same order
//! (DXIL float operations carry no fast-math flags, so the host may not
//! reorder or fuse them), and the tests in `intersect_tests.rs` run it on
//! the card against the reference.
//!
//! The title's nodes are in title memory, named by address: they are read
//! through the host's copies of title memory ([`Lower::memory`]), one look
//! in its directory per node (two for a 128-byte box node).
//!
//! Shape of the code, under the instruction's lane guard:
//!
//! ```text
//! kind = pointer & 7
//! box (4, 5):  4 child pointers; 24 box floats (kind 5) or 24 halves widened (kind 4);
//!              four slab tests; the sorting network
//! triangle (0-3): the id dword, three vertices at the bytes it names; the watertight test
//! other (6, 7): a triangle miss
//! ```
//!
//! Each lane reads only the dwords its node's kind needs: 28 for a 32-bit
//! box node, 16 for a 16-bit one, 10 for a triangle.

use super::{Attr, Bin, Cast, Fields, Inst, Lower, Operand, Reg, Tag, Term, V, Why, pred};
use crate::bvh;
use crate::resource::BvhNodes;

#[cfg(test)]
thread_local! {
    /// The tests' stand-in for title memory ([`Lower::bvh_memory`]): a
    /// heap slot holding a raw buffer, and the title address of its first
    /// byte. (The card tests have no host to keep copies of title memory
    /// and their directory.)
    pub(in crate::emit) static TEST_MEMORY: std::cell::Cell<Option<(u32, u64)>> =
        const { std::cell::Cell::new(None) };
    /// Override for [`rt_miss`] in unit tests.
    pub(in crate::emit) static TEST_NO_HIT: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    /// Override for [`fast_bvh_on`] in unit tests.
    pub(in crate::emit) static TEST_FAST_BVH: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    /// Override for [`bvh_va_cache_on`] in unit tests.
    pub(in crate::emit) static TEST_BVH_VA_CACHE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// Whether a node test answers "no hit" and reads nothing
/// (`VESPER_BVH_NO_HIT=0` / `VESPER_RT_MISS=0` turns it off; never when
/// `VESPER_BVH_BUILDER=1`).
///
/// With the ray-tracing structure builder disabled, a box node enters no child
/// and any other node misses, so every traversal ends at its root with zero
/// title-memory directory reads.
pub fn rt_miss() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_NO_HIT.get() {
        return on;
    }
    if cfg!(test) {
        return false;
    }
    if std::env::var_os("VESPER_RT_MISS").is_some_and(|v| v == "1") {
        return true;
    }
    if std::env::var_os("VESPER_RT_MISS").is_some_and(|v| v == "0") {
        return false;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VESPER_BVH_NO_HIT").is_none_or(|v| v != "0")
            && std::env::var_os("VESPER_BVH_BUILDER").is_none_or(|v| v != "1")
    })
}

/// Whether BVH traversal uses the 64 KiB page-straddle fast path for `BOX32`
/// second halves and `FMad` arithmetic (`VESPER_FAST_BVH=0` disables; on by default).
pub fn fast_bvh_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_FAST_BVH.get() {
        return on;
    }
    if cfg!(test) {
        return false;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VESPER_FAST_BVH").is_none_or(|v| v != "0"))
}

/// Whether hardware BVH intersection (`bvh_hw`) uses the per-lane 1-entry
/// 64 KiB page-VA cache (`VESPER_BVH_VA_CACHE=0` disables; on by default).
pub fn bvh_va_cache_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_BVH_VA_CACHE.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VESPER_BVH_VA_CACHE").is_none_or(|v| v != "0"))
}

/// Where the instruction's node is.
#[derive(Clone, Copy)]
enum NodeAt {
    /// At this byte of a raw buffer of the host.
    Buffer { handle: V, byte: V },
    /// In title memory: the raw view of the host copy holding the node's
    /// first 64 bytes and the node's byte in it ([`Lower::bvh_memory`]),
    /// the node's address, for the second half of a 128-byte node, and
    /// whether there is a copy.
    Memory { handle: V, byte: V, low: V, high: V, mapped: V },
}

/// The ray operands, as floats.
struct Ray {
    extent: V,
    origin: [V; 3],
    direction: [V; 3],
    inverse: [V; 3],
}

impl<'a> Lower<'a> {
    /// `image_bvh_intersect_ray` and `image_bvh64_intersect_ray`.
    pub(super) fn bvh(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Image {
            data,
            addr,
            rsrc,
            dmask,
            a16,
            d16,
            tfe,
            lwe,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        if *a16 || *d16 || *tfe || *lwe || *dmask != 0xf {
            return Err("a ray-tracing node test with 16-bit operands or a partial result");
        }
        let wide = inst.name() == "image_bvh64_intersect_ray";
        // Operand VGPRs in order: the node pointer (two dwords in the
        // 64-bit form), the ray's extent, origin, direction and inverse
        // direction.
        let mut regs = Vec::new();
        for a in addr {
            if let Operand::Vector { reg, dwords } = *a {
                regs.extend((0..dwords).map(|k| reg + k));
            }
        }
        if regs.len() != if wide { 12 } else { 11 } {
            return Err("a ray-tracing node test's operands");
        }
        let Operand::Vector { reg: dst, .. } = *data else {
            return Err("a ray-tracing node test's result");
        };
        let site = (b, i);
        let nodes = self
            .x
            .res
            .bvh
            .iter()
            .find(|n| n.0 == site)
            .map(|n| n.1)
            .ok_or("an untracked ray-tracing structure")?;
        let (sort, barycentrics) = match nodes {
            BvhNodes::Resource => (true, true),
            BvhNodes::Memory { word1, word3 } => (
                word1 & bvh::BOX_SORT != 0,
                word3 & bvh::RETURN_BARYCENTRICS != 0,
            ),
        };
        if !barycentrics {
            // Mode 0 returns a triangle id and a hit status in the last two
            // dwords; no program of the title asks for it.
            return Err("a ray-tracing structure that returns triangle ids");
        }
        let guard = self.guard(b, i)?;
        let mut x = Vec::with_capacity(regs.len());
        for &r in &regs {
            let v = inst.read(Reg::V(r)).ok_or("an unread operand")?;
            x.push(self.i32_of(v)?);
        }
        let pointer = x[0];
        let pointer_high = wide.then(|| x[1]);
        let f: Vec<V> = x[1 + usize::from(wide)..]
            .iter()
            .map(|&v| self.as_float(v))
            .collect();
        let ray = Ray {
            extent: f[0],
            origin: [f[1], f[2], f[3]],
            direction: [f[4], f[5], f[6]],
            inverse: [f[7], f[8], f[9]],
        };
        let c = self.cur;
        if rt_miss() {
            // No structures: a box enters no child, anything else misses with
            // zero memory or directory reads.
            let _ = &ray;
            let (k4, k6) = (self.s.m.i32(4), self.s.m.i32(6));
            let pair = self.s.m.bin(c, Bin::And, pointer, k6);
            let is_box = self.s.m.cmp(c, pred::EQ, pair, k4);
            let none = self.s.m.i32(bvh::NONE);
            for (k, miss) in bvh::MISS.into_iter().enumerate() {
                let miss = self.s.m.i32(miss.to_bits());
                let r = self.s.m.select(c, is_box, none, miss);
                self.write(inst, Reg::V(dst + k as u8), r, guard);
            }
            return Ok(());
        }
        let at = match nodes {
            BvhNodes::Resource => {
                let src = self
                    .descriptors
                    .get(&(site, false))
                    .copied()
                    .ok_or("an untracked ray-tracing structure")?;
                let handle = self.handle(site, src, false, (11, 0))?;
                // (pointer >> 3) << 6 from the buffer's start.
                let (kind_bits, k3) = (self.s.m.i32(!7), self.s.m.i32(3));
                let byte = self.s.m.bin(c, Bin::And, pointer, kind_bits);
                let byte = self.s.m.bin(c, Bin::Shl, byte, k3);
                NodeAt::Buffer { handle, byte }
            }
            BvhNodes::Memory { .. } => {
                let Operand::Scalar { code, .. } = *rsrc else {
                    return Err("a ray-tracing structure descriptor not in SGPRs");
                };
                let mut words = [pointer; 2];
                for (k, w) in words.iter_mut().enumerate() {
                    let v = inst
                        .read(Reg::S(code + k as u8))
                        .ok_or("an unread operand")?;
                    *w = self.i32_of(v)?;
                }
                let (low, high) = self.bvh_address(words[0], words[1], pointer, pointer_high);
                let hw_op = super::host_hw_bvh();
                if hw_op != 0 {
                    let ray_bits = &x[1 + usize::from(wide)..];
                    let results = self.bvh_hw(
                        low, high, pointer, ray_bits, &ray, sort, guard, hw_op,
                    );
                    for (k, &r) in results.iter().enumerate() {
                        self.write(inst, Reg::V(dst + k as u8), r, guard);
                    }
                    return Ok(());
                }
                // One look for the node's copy, before the branches: a
                // node is 64 bytes on 64, so its first half lies in one
                // 64 KiB page whatever its kind.
                let (handle, byte, mapped) = self.bvh_memory(low, high, guard);
                NodeAt::Memory {
                    handle,
                    byte,
                    low,
                    high,
                    mapped,
                }
            }
        };
        let zero = self.s.m.i32(0);
        let gate = self.begin_guarded(guard);
        let head = self.cur;
        let (k4, k6, k7) = (self.s.m.i32(4), self.s.m.i32(6), self.s.m.i32(7));
        let kind = self.s.m.bin(head, Bin::And, pointer, k7);
        let pair = self.s.m.bin(head, Bin::And, pointer, k6);
        let is_box = self.s.m.cmp(head, pred::EQ, pair, k4);
        let is_triangle = self.s.m.cmp(head, pred::IULT, kind, k4);
        let (box_block, leaf_block) = (self.s.m.new_block(), self.s.m.new_block());
        let (triangle_block, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s
            .m
            .terminate(head, Term::CondBr(is_box, box_block, leaf_block));
        self.s
            .m
            .terminate(leaf_block, Term::CondBr(is_triangle, triangle_block, join));
        self.cur = box_block;
        let boxes = self.bvh_boxes(at, Some(kind), &ray, sort);
        let box_end = self.cur;
        self.s.m.terminate(box_end, Term::Br(join));
        self.cur = triangle_block;
        let triangle = self.bvh_triangle(at, kind, &ray);
        let triangle_end = self.cur;
        self.s.m.terminate(triangle_end, Term::Br(join));
        self.cur = join;
        // Kinds 6 and 7 (an instance, a procedural primitive): not known
        // what the console returns; the title's programs do not read it.
        let other = bvh::MISS.map(|f| self.s.m.i32(f.to_bits()));
        let i32t = self.s.t.i32;
        let mut results = Vec::with_capacity(4);
        for k in 0..4 {
            let phi = self.s.m.phi(join, i32t);
            self.s.m.set_phi(
                phi,
                vec![
                    (boxes[k], box_end),
                    (triangle[k], triangle_end),
                    (other[k], leaf_block),
                ],
            );
            results.push((phi, zero));
        }
        let results = self.end_guarded(gate, &results);
        for (k, &r) in results.iter().enumerate() {
            self.write(inst, Reg::V(dst + k as u8), r, guard);
        }
        Ok(())
    }

    /// Hardware BVH ray-node intersection via AMD D3D12 shader intrinsics
    /// (`AmdExtD3DShaderIntrinsics_IntersectBvhNode`, opcode `0x22`).
    ///
    /// Translates the guest 64-bit node address to a 64-bit host GPU VA via a
    /// per-lane 1-entry 64 KiB page-VA cache backed by the page VA table
    /// (`t`[`super::shader::SLOT_MEMORY_VAS`] in `ROOT_CBV_SPACE`). Bit 0 of
    /// `va_lo` (`NEXT_PAGE_CONTIGUOUS`) indicates the next 64 KiB guest page
    /// lies contiguously at `va + 0x10000`, letting straddling 128-byte
    /// `BOX32` nodes stay on the hardware path. Unmapped/out-of-directory
    /// nodes record a fault in `SLOT_FAULTS` and return `NONE`/`MISS` directly;
    /// only non-contiguous straddling `BOX32` nodes fall back to software
    /// [`Self::bvh_boxes`] (box32-only).
    #[allow(clippy::too_many_arguments)]
    fn bvh_hw(
        &mut self,
        low: V,
        high: V,
        pointer: V,
        ray_bits: &[V],
        ray: &Ray,
        sort: bool,
        guard: Option<V>,
        opcode: u8,
    ) -> Vec<V> {
        use super::super::shader::{MEMORY_FAULTS, MEMORY_PAGES, SLOT_FAULTS, SLOT_MEMORY_VAS};

        let zero = self.s.m.i32(0);
        let one = self.s.m.i32(1);
        let two = self.s.m.i32(2);
        let i32t = self.s.t.i32;
        let gate = self.begin_guarded(guard);
        let head = self.cur;
        let (k3, k4, k5, k6, k7) = (
            self.s.m.i32(3),
            self.s.m.i32(4),
            self.s.m.i32(5),
            self.s.m.i32(6),
            self.s.m.i32(7),
        );
        let kind = self.s.m.bin(head, Bin::And, pointer, k7);
        let is_valid = self.s.m.cmp(head, pred::IULT, kind, k6);
        let lookup_block = self.s.m.new_block();
        let hw_block = self.s.m.new_block();
        let slow_block = self.s.m.new_block();
        let fault_block = self.s.m.new_block();
        let straddle_box32_block = self.s.m.new_block();
        let join = self.s.m.new_block();
        self.s
            .m
            .terminate(head, Term::CondBr(is_valid, lookup_block, join));

        // Look up the 64-bit host GPU VA for this 64 KiB guest page, checking
        // the per-lane 1-entry cache first when `bvh_va_cache_on()` is enabled.
        self.cur = lookup_block;
        let lc = lookup_block;
        let (k16, k8) = (self.s.m.i32(16), self.s.m.i32(0xFF));
        let page_lo = self.s.m.bin(lc, Bin::LShr, low, k16);
        let page_hi = self.s.m.bin(lc, Bin::And, high, k8);
        let page_hi = self.s.m.bin(lc, Bin::Shl, page_hi, k16);
        let page = self.s.m.bin(lc, Bin::Or, page_lo, page_hi);
        let last = self.s.m.i32(MEMORY_PAGES - 1);
        let page = self
            .s
            .op(lc, "binary.i32", Attr::ReadNone, i32t, 40, &[page, last]);
        self.s.m.tag(page, Tag::Clamp);
        let (iu, both, align) = (
            self.s.m.undef(i32t),
            self.s.m.i8(3),
            self.s.m.i32(4),
        );

        let (cc, va_lo, va_hi) = if bvh_va_cache_on() {
            let cache_hit_block = self.s.m.new_block();
            let cache_miss_block = self.s.m.new_block();
            let check_block = self.s.m.new_block();
            let cache = self.s.bvh_va_cache();
            let p_page = self.s.m.element(lc, cache, zero);
            let cached_page = self.s.m.load(lc, p_page);
            let cache_hit = self.s.m.cmp(lc, pred::EQ, page, cached_page);
            self.s
                .m
                .terminate(lc, Term::CondBr(cache_hit, cache_hit_block, cache_miss_block));

            // Cache hit: reuse `(cached_va_lo, cached_va_hi)` without touching `SLOT_MEMORY_VAS`.
            self.cur = cache_hit_block;
            let hit_p_lo = self.s.m.element(cache_hit_block, cache, one);
            let hit_p_hi = self.s.m.element(cache_hit_block, cache, two);
            let hit_va_lo = self.s.m.load(cache_hit_block, hit_p_lo);
            let hit_va_hi = self.s.m.load(cache_hit_block, hit_p_hi);
            self.s.m.terminate(cache_hit_block, Term::Br(check_block));

            // Cache miss: load from `SLOT_MEMORY_VAS` and populate the per-lane cache.
            self.cur = cache_miss_block;
            let vas = self.s.root_srv_handle(SLOT_MEMORY_VAS);
            let va_off = self.s.m.bin(cache_miss_block, Bin::Shl, page, k3);
            let loaded = self.s.op(
                cache_miss_block,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                self.s.t.res_ret,
                139,
                &[vas, va_off, iu, both, align],
            );
            let f_lo = self.s.m.extract(cache_miss_block, loaded, 0);
            let miss_va_lo = self.as_int(f_lo);
            let f_hi = self.s.m.extract(cache_miss_block, loaded, 1);
            let miss_va_hi = self.as_int(f_hi);
            let miss_p_page = self.s.m.element(cache_miss_block, cache, zero);
            self.s.m.store(cache_miss_block, miss_p_page, page);
            let miss_p_lo = self.s.m.element(cache_miss_block, cache, one);
            self.s.m.store(cache_miss_block, miss_p_lo, miss_va_lo);
            let miss_p_hi = self.s.m.element(cache_miss_block, cache, two);
            self.s.m.store(cache_miss_block, miss_p_hi, miss_va_hi);
            self.s.m.terminate(cache_miss_block, Term::Br(check_block));

            self.cur = check_block;
            let va_lo = self.s.m.phi(check_block, i32t);
            self.s.m.set_phi(
                va_lo,
                vec![(hit_va_lo, cache_hit_block), (miss_va_lo, cache_miss_block)],
            );
            let va_hi = self.s.m.phi(check_block, i32t);
            self.s.m.set_phi(
                va_hi,
                vec![(hit_va_hi, cache_hit_block), (miss_va_hi, cache_miss_block)],
            );
            (check_block, va_lo, va_hi)
        } else {
            let vas = self.s.root_srv_handle(SLOT_MEMORY_VAS);
            let va_off = self.s.m.bin(lc, Bin::Shl, page, k3);
            let loaded = self.s.op(
                lc,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                self.s.t.res_ret,
                139,
                &[vas, va_off, iu, both, align],
            );
            let f_lo = self.s.m.extract(lc, loaded, 0);
            let va_lo = self.as_int(f_lo);
            let f_hi = self.s.m.extract(lc, loaded, 1);
            let va_hi = self.as_int(f_hi);
            (lc, va_lo, va_hi)
        };

        let mask16 = self.s.m.i32(0xFFFF);
        let within = self.s.m.bin(cc, Bin::And, low, mask16);
        let max_hi = self.s.m.i32(MEMORY_PAGES >> 16);
        let in_dir = self.s.m.cmp(cc, pred::IULT, high, max_hi);
        // Bit 0 of `va_lo` is `NEXT_PAGE_CONTIGUOUS`: mask it out of the 64-bit VA
        // and allow contiguous straddling `BOX32` nodes (`within == 0xFFC0`) on HW.
        let not1 = self.s.m.i32(!1u32);
        let va_lo_addr = self.s.m.bin(cc, Bin::And, va_lo, not1);
        let next_bit = self.s.m.bin(cc, Bin::And, va_lo, one);
        let next_contig = self.s.m.cmp(cc, pred::NE, next_bit, zero);
        let va_or = self.s.m.bin(cc, Bin::Or, va_lo_addr, va_hi);
        let mapped = self.s.m.cmp(cc, pred::NE, va_or, zero);
        let is_box32 = self.s.m.cmp(cc, pred::EQ, kind, k5);
        let btrue = self.s.m.bool(true);
        let not_contig = self.s.m.bin(cc, Bin::Xor, next_contig, btrue);
        let need_box32_fit = self.s.m.bin(cc, Bin::And, is_box32, not_contig);
        let last_slot = self.s.m.i32(0xFFC0);
        let at_end = self.s.m.cmp(cc, pred::EQ, within, last_slot);
        let straddles = self.s.m.bin(cc, Bin::And, need_box32_fit, at_end);
        let fits_in_page = self.s.m.bin(cc, Bin::Xor, straddles, btrue);
        let ok0 = self.s.m.bin(cc, Bin::And, mapped, in_dir);
        let use_hw = self.s.m.bin(cc, Bin::And, ok0, fits_in_page);
        self.s
            .m
            .terminate(cc, Term::CondBr(use_hw, hw_block, slow_block));

        // Hardware BVH4 intersection via AMD's shader-intrinsics magic UAV.
        self.cur = hw_block;
        let node_lo = self.s.m.bin(hw_block, Bin::Add, va_lo_addr, within);
        let carry_bit = self.s.m.cmp(hw_block, pred::IULT, node_lo, va_lo_addr);
        let carry = self.s.m.cast(hw_block, Cast::ZExt, carry_bit, i32t);
        let node_hi = self.s.m.bin(hw_block, Bin::Add, va_hi, carry);
        let k29 = self.s.m.i32(29);
        let sh_lo = self.s.m.bin(hw_block, Bin::LShr, node_lo, k3);
        let hi_bits = self.s.m.bin(hw_block, Bin::Shl, node_hi, k29);
        let ptr_lo_raw = self.s.m.bin(hw_block, Bin::Or, sh_lo, hi_bits);
        let ptr_lo = self.s.m.bin(hw_block, Bin::Or, ptr_lo_raw, kind);
        let ptr_hi = self.s.m.bin(hw_block, Bin::LShr, node_hi, k3);

        let amd_uav = self.s.amd_ext_handle();
        let phase0 = self.s.m.i32(0x5000_0000 | u32::from(opcode));
        let phase1 = self.s.m.i32(0x5100_0000 | u32::from(opcode));
        // AmdExtIntersectBvhNodeFlag: BoxSortEnable (1) | ReturnBarycentrics (2),
        // zero box growth (`0`).
        let flags_val = self.s.m.i32(u32::from(sort) | 2);
        let args: [V; 14] = [
            ptr_lo,
            ptr_hi,
            ray_bits[0],
            ray_bits[1],
            ray_bits[2],
            ray_bits[3],
            ray_bits[4],
            ray_bits[5],
            ray_bits[6],
            ray_bits[7],
            ray_bits[8],
            ray_bits[9],
            flags_val,
            zero,
        ];
        for (idx, &val) in args.iter().enumerate() {
            let idx_c = self.s.m.i32(idx as u32);
            self.s.op(
                hw_block,
                "atomicCompareExchange.i32",
                Attr::NoUnwind,
                i32t,
                79,
                &[amd_uav, phase0, iu, iu, idx_c, val],
            );
        }
        let mut hw_res = [zero; 4];
        for (idx, dst_val) in hw_res.iter_mut().enumerate() {
            let idx_c = self.s.m.i32(idx as u32);
            *dst_val = self.s.op(
                hw_block,
                "atomicCompareExchange.i32",
                Attr::NoUnwind,
                i32t,
                79,
                &[amd_uav, phase1, iu, iu, idx_c, zero],
            );
        }
        self.s.m.terminate(hw_block, Term::Br(join));

        // Split `!use_hw` into `fault_block` (unmapped/out-of-directory) and
        // `straddle_box32_block` (only non-contiguous straddling `BOX32`).
        self.s.m.terminate(
            slow_block,
            Term::CondBr(ok0, straddle_box32_block, fault_block),
        );

        // Unmapped or out-of-directory node: record fault (if `in_dir`) and
        // return `NONE` (box) or `MISS` (triangle) directly with zero SW BVH code.
        self.cur = fault_block;
        let faults = self.s.root_uav_handle(SLOT_FAULTS);
        let noting = self.begin_guarded(Some(in_dir));
        let fc = self.cur;
        debug_assert!(MEMORY_FAULTS.is_power_of_two());
        let mask_faults = self.s.m.i32(MEMORY_FAULTS - 1);
        let f_idx = self.s.m.bin(fc, Bin::And, page, mask_faults);
        let f_zero = self.s.m.cmp(fc, pred::EQ, f_idx, zero);
        let f_idx = self.s.m.select(fc, f_zero, one, f_idx);
        let f_place = self.s.m.bin(fc, Bin::Shl, f_idx, two);
        let void = self.s.t.void;
        let mask1 = self.s.m.i8(1);
        self.s.op(
            fc,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void,
            140,
            &[faults, f_place, iu, page, iu, iu, iu, mask1, align],
        );
        self.end_guarded(noting, &[]);
        let fault_end = self.cur;
        let pair = self.s.m.bin(fault_end, Bin::And, pointer, k6);
        let is_box = self.s.m.cmp(fault_end, pred::EQ, pair, k4);
        let none_v = self.s.m.i32(bvh::NONE);
        let fault_res: [V; 4] = std::array::from_fn(|k| {
            let miss = self.s.m.i32(bvh::MISS[k].to_bits());
            self.s.m.select(fault_end, is_box, none_v, miss)
        });
        self.s.m.terminate(fault_end, Term::Br(join));

        // Non-contiguous straddling `BOX32` (`kind == 5 && within == 0xFFC0 && !next_contig`):
        // box32-only software fallback (no triangle test, no box16).
        self.cur = straddle_box32_block;
        let (handle, byte, sw_mapped) = self.bvh_memory(low, high, None);
        let at = NodeAt::Memory {
            handle,
            byte,
            low,
            high,
            mapped: sw_mapped,
        };
        let straddle_res = self.bvh_boxes(at, None, ray, sort);
        let straddle_end = self.cur;
        self.s.m.terminate(straddle_end, Term::Br(join));

        self.cur = join;
        let other = bvh::MISS.map(|f| self.s.m.i32(f.to_bits()));
        let mut results = Vec::with_capacity(4);
        for k in 0..4 {
            let phi = self.s.m.phi(join, i32t);
            self.s.m.set_phi(
                phi,
                vec![
                    (other[k], head),
                    (hw_res[k], hw_block),
                    (fault_res[k], fault_end),
                    (straddle_res[k], straddle_end),
                ],
            );
            results.push((phi, zero));
        }
        self.end_guarded(gate, &results)
    }

    /// Title memory at `low`/`high` for a node's bytes: the raw view of the
    /// host copy holding the address and the byte in that view
    /// ([`Lower::memory`]: a page the host has no copy of reads zeros and
    /// is left for the host to fetch, for lanes that run).
    fn bvh_memory(&mut self, low: V, high: V, guard: Option<V>) -> (V, V, V) {
        #[cfg(test)]
        if let Some((slot, base)) = TEST_MEMORY.get() {
            // The buffer at heap slot `slot` holds the bytes from title
            // address `base` on; any other address reads past its end,
            // which is zeros.
            let c = self.cur;
            let slot = self.s.m.i32(slot);
            let handle = self.s.heap_handle(c, slot, false, false, (11, 0));
            let (base_low, base_high) =
                (self.s.m.i32(base as u32), self.s.m.i32((base >> 32) as u32));
            let at = self.s.m.bin(c, Bin::Sub, low, base_low);
            let in_low = self.s.m.cmp(c, pred::IUGE, low, base_low);
            let in_high = self.s.m.cmp(c, pred::EQ, high, base_high);
            let inside = self.s.m.bin(c, Bin::And, in_low, in_high);
            let outside = self.s.m.i32(0xffff_ff00);
            let at = self.s.m.select(c, inside, at, outside);
            return (handle, at, inside);
        }
        let (handle, byte) = self.memory(low, high, guard, false, false);
        let mapped = self.page_there.expect("memory says");
        (handle, byte, mapped)
    }

    /// The second 64 bytes of a 128-byte node: in a page, and in a copy, of
    /// their own maybe. Goes on in another block.
    fn bvh_second_half(&mut self, at: NodeAt) -> NodeAt {
        match at {
            NodeAt::Buffer { handle, byte } => {
                let size = self.s.m.i32(64);
                let byte = self.s.m.bin(self.cur, Bin::Add, byte, size);
                NodeAt::Buffer { handle, byte }
            }
            NodeAt::Memory { low, high, .. } => {
                let (low, high) = self.address_plus(low, high, 64);
                // Every lane in this block runs the instruction.
                let (handle, byte, mapped) = self.bvh_memory(low, high, None);
                NodeAt::Memory {
                    handle,
                    byte,
                    low,
                    high,
                    mapped,
                }
            }
        }
    }

    /// `count` dwords of 64 bytes of a node from their byte `base` + `offset`
    /// (`base` computed, `offset` fixed), read four at a time.
    fn bvh_node_words(&mut self, at: NodeAt, base: Option<V>, offset: u32, count: u32) -> Vec<V> {
        let (undef, align) = (self.s.m.undef(self.s.t.i32), self.s.m.i32(4));
        let (handle, start_byte) = match at {
            NodeAt::Buffer { handle, byte } | NodeAt::Memory { handle, byte, .. } => (handle, byte),
        };
        let mut out = Vec::with_capacity(count as usize);
        for start in (0..count).step_by(4) {
            let n = (count - start).min(4);
            let node_byte = offset + 4 * start;
            let mut byte = start_byte;
            let c = self.cur;
            if let Some(b) = base {
                byte = self.s.m.bin(c, Bin::Add, byte, b);
            }
            let k = self.s.m.i32(node_byte);
            let byte = self.s.m.bin(c, Bin::Add, byte, k);
            let mask = self.s.m.i8((1u8 << n) - 1);
            let r = self.s.op(
                c,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                self.s.t.res_ret,
                139,
                &[handle, byte, undef, mask, align],
            );
            for k in 0..n {
                let f = self.s.m.extract(c, r, k);
                out.push(self.as_int(f));
            }
        }
        out
    }

    /// The node's title address, [`bvh::node_address`]: the descriptor's
    /// base (dword 0 and the low byte of dword 1, in 256-byte units) plus
    /// `(pointer >> 3) << 6`. Computed in pure 32-bit arithmetic so RT
    /// shaders avoid `flags::INT64` and 64-bit register pairs.
    fn bvh_address(&mut self, word0: V, word1: V, pointer: V, pointer_high: Option<V>) -> (V, V) {
        let c = self.cur;
        let i32t = self.s.t.i32;
        let (k8, k24, byte) = (self.s.m.i32(8), self.s.m.i32(24), self.s.m.i32(0xff));
        let base_lo = self.s.m.bin(c, Bin::Shl, word0, k8);
        let word1_lo = self.s.m.bin(c, Bin::And, word1, byte);
        let word1_shl = self.s.m.bin(c, Bin::Shl, word1_lo, k8);
        let word0_hi = self.s.m.bin(c, Bin::LShr, word0, k24);
        let base_hi = self.s.m.bin(c, Bin::Or, word1_shl, word0_hi);

        let (mask, k3, k29) = (self.s.m.i32(!7u32), self.s.m.i32(3), self.s.m.i32(29));
        let ptr_masked = self.s.m.bin(c, Bin::And, pointer, mask);
        let p_lo = self.s.m.bin(c, Bin::Shl, ptr_masked, k3);
        let ptr_top = self.s.m.bin(c, Bin::LShr, pointer, k29);
        let p_hi = match pointer_high {
            Some(ph) => {
                let ph_shl = self.s.m.bin(c, Bin::Shl, ph, k3);
                self.s.m.bin(c, Bin::Or, ph_shl, ptr_top)
            }
            None => ptr_top,
        };

        let a_lo = self.s.m.bin(c, Bin::Add, base_lo, p_lo);
        let wrapped = self.s.m.cmp(c, pred::IULT, a_lo, base_lo);
        let carry = self.s.m.cast(c, Cast::ZExt, wrapped, i32t);
        let hi_sum = self.s.m.bin(c, Bin::Add, base_hi, p_hi);
        let a_hi = self.s.m.bin(c, Bin::Add, hi_sum, carry);
        (a_lo, a_hi)
    }

    /// The box test ([`bvh::boxes`]): four result dwords. Starts in the
    /// current block and leaves `self.cur` at the block it ends in.
    /// When `kind` is `None`, emits `BOX32`-only (used by `bvh_hw`'s
    /// non-contiguous page-straddling fallback, with no `BOX16` half path).
    fn bvh_boxes(&mut self, at: NodeAt, kind: Option<V>, ray: &Ray, sort: bool) -> [V; 4] {
        let head = self.cur;
        let children = self.bvh_node_words(at, None, 0, 4);
        let (coords, there) = if let Some(kind) = kind {
            let k5 = self.s.m.i32(5);
            let wide = self.s.m.cmp(head, pred::EQ, kind, k5);
            let (wide_block, half_block) = (self.s.m.new_block(), self.s.m.new_block());
            let join = self.s.m.new_block();
            self.s
                .m
                .terminate(head, Term::CondBr(wide, wide_block, half_block));
            // 32-bit floats: 24 dwords from byte 16.
            self.cur = wide_block;
            let k16 = self.s.m.i32(16);
            let mut words = self.bvh_node_words(at, None, 16, 12);
            let (wide_block, wide_last_mapped) = if fast_bvh_on()
                && let NodeAt::Memory {
                    handle,
                    byte,
                    low,
                    high,
                    mapped,
                } = at
            {
                // A 64-byte aligned BOX32 node straddles a 64 KiB page boundary only
                // when `(low & 0xFFFF) >= 0xFF90` (`within > 0xFF80`). For the
                // ~99.9% of nodes inside one page, reuse `(handle, byte + 64)`
                // directly without a second `SLOT_MEMORY` / `SLOT_FAULTS` lookup.
                let k_mask = self.s.m.i32(0xFFFF);
                let k_lim = self.s.m.i32(0xFF90);
                let within = self.s.m.bin(wide_block, Bin::And, low, k_mask);
                let same_page = self.s.m.cmp(wide_block, pred::IULT, within, k_lim);
                let same_blk = self.s.m.new_block();
                let straddle_blk = self.s.m.new_block();
                let wide_done = self.s.m.new_block();
                self.s
                    .m
                    .terminate(wide_block, Term::CondBr(same_page, same_blk, straddle_blk));

                self.cur = same_blk;
                let k64 = self.s.m.i32(64);
                let byte_same = self.s.m.bin(same_blk, Bin::Add, byte, k64);
                let second_same = NodeAt::Memory {
                    handle,
                    byte: byte_same,
                    low,
                    high,
                    mapped,
                };
                let words_same = self.bvh_node_words(second_same, None, 0, 12);
                self.s.m.terminate(same_blk, Term::Br(wide_done));

                self.cur = straddle_blk;
                let second_strad = self.bvh_second_half(at);
                let words_strad = self.bvh_node_words(second_strad, None, 0, 12);
                let mapped_strad = match second_strad {
                    NodeAt::Memory { mapped, .. } => mapped,
                    NodeAt::Buffer { .. } => mapped,
                };
                let strad_end = self.cur;
                self.s.m.terminate(strad_end, Term::Br(wide_done));

                let i32t = self.s.t.i32;
                for n in 0..12 {
                    let phi = self.s.m.phi(wide_done, i32t);
                    self.s
                        .m
                        .set_phi(phi, vec![(words_same[n], same_blk), (words_strad[n], strad_end)]);
                    words.push(phi);
                }
                let i1t = self.s.m.type_of(mapped);
                let last_phi = self.s.m.phi(wide_done, i1t);
                self.s
                    .m
                    .set_phi(last_phi, vec![(mapped, same_blk), (mapped_strad, strad_end)]);
                (wide_done, Some(last_phi))
            } else {
                let second = self.bvh_second_half(at);
                words.extend(self.bvh_node_words(second, None, 0, 12));
                let last_mapped = match second {
                    NodeAt::Memory { mapped, .. } => Some(mapped),
                    NodeAt::Buffer { .. } => None,
                };
                (self.cur, last_mapped)
            };
            self.cur = wide_block;
            let floats: Vec<V> = words.iter().map(|&w| self.as_float(w)).collect();
            // (The look for the second half goes on in another block.)
            self.s.m.terminate(wide_block, Term::Br(join));
            // 16-bit floats: 24 halves in 12 dwords from byte 16, the low half
            // of a dword first.
            self.cur = half_block;
            let words = self.bvh_node_words(at, None, 16, 12);
            let f32t = self.s.t.f32;
            let mut halves = Vec::with_capacity(24);
            for n in 0..24 {
                let mut h = words[n / 2];
                if n % 2 == 1 {
                    h = self.s.m.bin(half_block, Bin::LShr, h, k16);
                }
                // The conversion reads the low 16 bits.
                halves.push(self.s.op(
                    half_block,
                    "legacyF16ToF32",
                    Attr::ReadNone,
                    f32t,
                    131,
                    &[h],
                ));
            }
            self.s.m.terminate(half_block, Term::Br(join));
            self.cur = join;
            // A page that is not there reads zeros, which are a child and a box:
            // no child of it is hit. (The last two boxes of a 128-byte node are in
            // its second half.)
            let there = match (at, wide_last_mapped) {
                (NodeAt::Memory { mapped: first, .. }, Some(last)) => {
                    let i1t = self.s.m.type_of(first);
                    let mapped = self.s.m.phi(join, i1t);
                    self.s
                        .m
                        .set_phi(mapped, vec![(last, wide_block), (first, half_block)]);
                    let both = self.s.m.bin(join, Bin::And, first, mapped);
                    Some([first, first, both, both])
                }
                _ => None,
            };
            let mut coords = Vec::with_capacity(24);
            for n in 0..24 {
                let phi = self.s.m.phi(join, f32t);
                self.s
                    .m
                    .set_phi(phi, vec![(floats[n], wide_block), (halves[n], half_block)]);
                coords.push(phi);
            }
            (coords, there)
        } else {
            // BOX32-only straddling path: 12 dwords from first page, 12 from second page.
            let mut words = self.bvh_node_words(at, None, 16, 12);
            let second = self.bvh_second_half(at);
            words.extend(self.bvh_node_words(second, None, 0, 12));
            let c = self.cur;
            let coords: Vec<V> = words.iter().map(|&w| self.as_float(w)).collect();
            let there = match (at, second) {
                (NodeAt::Memory { mapped: first, .. }, NodeAt::Memory { mapped: last, .. }) => {
                    let both = self.s.m.bin(c, Bin::And, first, last);
                    Some([first, first, both, both])
                }
                _ => None,
            };
            (coords, there)
        };
        // The inverse direction held finite ([`bvh::boxes`]).
        let (most, least) = (
            self.s.m.f32(f32::MAX.to_bits()),
            self.s.m.f32((-f32::MAX).to_bits()),
        );
        let inverse = ray.inverse.map(|x| {
            let x = self.binary(35, x, least);
            self.binary(36, x, most)
        });
        let c = self.cur;
        let (none, infinity, fzero) = (
            self.s.m.i32(bvh::NONE),
            self.s.m.f32(f32::INFINITY.to_bits()),
            self.s.m.f32(0),
        );
        let mut ids = [none; 4];
        let mut distances = [infinity; 4];
        let fast = fast_bvh_on();
        let neg_orig_inv: Option<[V; 3]> = fast.then(|| {
            std::array::from_fn(|a| {
                let prod = self.s.m.bin(c, Bin::Mul, ray.origin[a], inverse[a]);
                self.s.m.bin(c, Bin::Sub, fzero, prod)
            })
        });
        for n in 0..4 {
            let bx = &coords[6 * n..6 * n + 6];
            let (mut near, mut far) = ([fzero; 3], [fzero; 3]);
            for a in 0..3 {
                let (low, high) = if let Some(neg_oi) = neg_orig_inv {
                    (
                        self.fmad(bx[a], inverse[a], neg_oi[a]),
                        self.fmad(bx[3 + a], inverse[a], neg_oi[a]),
                    )
                } else {
                    let low = self.s.m.bin(c, Bin::Sub, bx[a], ray.origin[a]);
                    let low = self.s.m.bin(c, Bin::Mul, low, inverse[a]);
                    let high = self.s.m.bin(c, Bin::Sub, bx[3 + a], ray.origin[a]);
                    let high = self.s.m.bin(c, Bin::Mul, high, inverse[a]);
                    (low, high)
                };
                near[a] = self.binary(36, low, high);
                far[a] = self.binary(35, low, high);
            }
            let enter = self.binary(35, near[0], near[1]);
            let enter = self.binary(35, enter, near[2]);
            let leave = self.binary(36, far[0], far[1]);
            let leave = self.binary(36, leave, far[2]);
            let from = self.binary(35, enter, fzero);
            // Ordered compares: a NaN anywhere is a miss.
            let through = self.s.m.cmp(c, pred::OGE, leave, from);
            let before = self.s.m.cmp(c, pred::OLT, enter, ray.extent);
            let off = self.is_nan_f32(bx[0]);
            let on = self.s.m.bool(true);
            let on = self.s.m.bin(c, Bin::Xor, off, on);
            let hit = self.s.m.bin(c, Bin::And, through, before);
            let hit = self.s.m.bin(c, Bin::And, hit, on);
            let child = self.s.m.cmp(c, pred::NE, children[n], none);
            let hit = self.s.m.bin(c, Bin::And, hit, child);
            let hit = match there {
                Some(there) => self.s.m.bin(c, Bin::And, hit, there[n]),
                None => hit,
            };
            ids[n] = self.s.m.select(c, hit, children[n], none);
            distances[n] = self.s.m.select(c, hit, enter, infinity);
        }
        if sort {
            for (a, b) in [(0, 1), (2, 3), (0, 2), (1, 3), (1, 2)] {
                let swap = self.s.m.cmp(c, pred::OLT, distances[b], distances[a]);
                let (da, db) = (distances[a], distances[b]);
                distances[a] = self.s.m.select(c, swap, db, da);
                distances[b] = self.s.m.select(c, swap, da, db);
                let (ia, ib) = (ids[a], ids[b]);
                ids[a] = self.s.m.select(c, swap, ib, ia);
                ids[b] = self.s.m.select(c, swap, ia, ib);
            }
        }
        ids
    }

    /// The triangle test ([`bvh::triangle`] of [`bvh::triangle_vertices`]):
    /// four result dwords, made in the current block.
    fn bvh_triangle(&mut self, at: NodeAt, kind: V, ray: &Ray) -> [V; 4] {
        let c = self.cur;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        // The triangle's byte of the dword at byte 60: which of its
        // vertices barycentric I and J weigh.
        let id = self.bvh_node_words(at, None, 60, 1)[0];
        let (k2, k3, k12, k15) = (k(self, 2), k(self, 3), k(self, 12), k(self, 15));
        let shift = self.s.m.bin(c, Bin::Shl, kind, k3);
        let id = self.s.m.bin(c, Bin::LShr, id, shift);
        let i = self.s.m.bin(c, Bin::And, id, k3);
        let j = self.s.m.bin(c, Bin::LShr, id, k2);
        let j = self.s.m.bin(c, Bin::And, j, k3);
        let first = self.s.m.bin(c, Bin::Sub, k3, i);
        let first = self.s.m.bin(c, Bin::Sub, first, j);
        let first = self.s.m.bin(c, Bin::And, first, k3);
        // The node's vertices the triangle is made of, four bits each.
        let (k0, k1) = (k(self, 0), k(self, 1));
        let maps: [V; 4] = std::array::from_fn(|n| k(self, bvh::vertex_map(n as u32)));
        let (is0, is1, is2) = (
            self.s.m.cmp(c, pred::EQ, kind, k0),
            self.s.m.cmp(c, pred::EQ, kind, k1),
            self.s.m.cmp(c, pred::EQ, kind, k2),
        );
        let map = self.s.m.select(c, is2, maps[2], maps[3]);
        let map = self.s.m.select(c, is1, maps[1], map);
        let map = self.s.m.select(c, is0, maps[0], map);
        let mut p = Vec::with_capacity(3);
        for n in [first, i, j] {
            let nibble = self.s.m.bin(c, Bin::Shl, n, k2);
            let vertex = self.s.m.bin(c, Bin::LShr, map, nibble);
            let vertex = self.s.m.bin(c, Bin::And, vertex, k15);
            let byte = self.s.m.bin(c, Bin::Mul, vertex, k12);
            let words = self.bvh_node_words(at, Some(byte), 0, 3);
            // Relative to the ray's origin.
            let r: Vec<V> = (0..3)
                .map(|a| {
                    let f = self.as_float(words[a]);
                    self.s.m.bin(c, Bin::Sub, f, ray.origin[a])
                })
                .collect();
            p.push([r[0], r[1], r[2]]);
        }
        // The ray's largest axis z, and x and y after it in an order that
        // keeps the winding.
        let fzero = self.s.m.f32(0);
        let size = ray.direction.map(|d| self.unary(6, d));
        let xy = self.s.m.cmp(c, pred::OGE, size[0], size[1]);
        let xz = self.s.m.cmp(c, pred::OGE, size[0], size[2]);
        let yz = self.s.m.cmp(c, pred::OGE, size[1], size[2]);
        let z0 = self.s.m.bin(c, Bin::And, xy, xz);
        let on = self.s.m.bool(true);
        let not_xy = self.s.m.bin(c, Bin::Xor, xy, on);
        let z1 = self.s.m.bin(c, Bin::And, not_xy, yz);
        // Component (kz + n) % 3 of `q`.
        let pick = |l: &mut Self, q: [V; 3], n: usize| {
            let rest = l.s.m.select(c, z1, q[(1 + n) % 3], q[(2 + n) % 3]);
            l.s.m.select(c, z0, q[n % 3], rest)
        };
        let dz = pick(self, ray.direction, 0);
        let backwards = self.s.m.cmp(c, pred::OLT, dz, fzero);
        // (x, y, z) of `q`: the two after the largest axis, swapped for a
        // ray that runs backwards along it.
        let axes = |l: &mut Self, q: [V; 3]| {
            let (x, y) = (pick(l, q, 1), pick(l, q, 2));
            [
                l.s.m.select(c, backwards, y, x),
                l.s.m.select(c, backwards, x, y),
                pick(l, q, 0),
            ]
        };
        let d = axes(self, ray.direction);
        let sz = pick(self, ray.inverse, 0);
        let sx = self.s.m.bin(c, Bin::Mul, d[0], sz);
        let sy = self.s.m.bin(c, Bin::Mul, d[1], sz);
        let fast = fast_bvh_on();
        let (neg_sx, neg_sy) = (
            self.s.m.bin(c, Bin::Sub, fzero, sx),
            self.s.m.bin(c, Bin::Sub, fzero, sy),
        );
        let mut sheared = Vec::with_capacity(3);
        for r in p {
            let r = axes(self, r);
            let x = if fast {
                self.fmad(neg_sx, r[2], r[0])
            } else {
                let x = self.s.m.bin(c, Bin::Mul, sx, r[2]);
                self.s.m.bin(c, Bin::Sub, r[0], x)
            };
            let y = if fast {
                self.fmad(neg_sy, r[2], r[1])
            } else {
                let y = self.s.m.bin(c, Bin::Mul, sy, r[2]);
                self.s.m.bin(c, Bin::Sub, r[1], y)
            };
            let z = self.s.m.bin(c, Bin::Mul, sz, r[2]);
            sheared.push((x, y, z));
        }
        let [(ax, ay, az), (bx, by, bz), (cx, cy, cz)] = sheared[..] else {
            unreachable!()
        };
        // p * q - r * s.
        let cross = |l: &mut Self, p: V, q: V, r: V, s: V| {
            let a = l.s.m.bin(c, Bin::Mul, p, q);
            let b = l.s.m.bin(c, Bin::Mul, r, s);
            l.s.m.bin(c, Bin::Sub, a, b)
        };
        let u = cross(self, cx, by, cy, bx);
        let v = cross(self, ax, cy, ay, cx);
        let w = cross(self, bx, ay, by, ax);
        let any = |l: &mut Self, p: u8| {
            let a = l.s.m.cmp(c, p, u, fzero);
            let b = l.s.m.cmp(c, p, v, fzero);
            let d = l.s.m.cmp(c, p, w, fzero);
            let a = l.s.m.bin(c, Bin::Or, a, b);
            l.s.m.bin(c, Bin::Or, a, d)
        };
        let behind = any(self, pred::OLT);
        let before = any(self, pred::OGT);
        let outside = self.s.m.bin(c, Bin::And, behind, before);
        let inside = self.s.m.bin(c, Bin::Xor, outside, on);
        let det = self.s.m.bin(c, Bin::Add, v, w);
        let det = self.s.m.bin(c, Bin::Add, u, det);
        let t = if fast {
            let t0 = self.s.m.bin(c, Bin::Mul, u, az);
            let t1 = self.fmad(v, bz, t0);
            self.fmad(w, cz, t1)
        } else {
            let t = self.s.m.bin(c, Bin::Mul, u, az);
            let t2 = self.s.m.bin(c, Bin::Mul, v, bz);
            let t = self.s.m.bin(c, Bin::Add, t, t2);
            let t2 = self.s.m.bin(c, Bin::Mul, w, cz);
            self.s.m.bin(c, Bin::Add, t, t2)
        };
        // The distance is not negative: the numerator has the
        // denominator's sign (or is 0). Ordered compares: a denominator
        // of 0 or a NaN is a miss.
        let front = self.s.m.cmp(c, pred::OGT, det, fzero);
        let front_ahead = self.s.m.cmp(c, pred::OGE, t, fzero);
        let front = self.s.m.bin(c, Bin::And, front, front_ahead);
        let back = self.s.m.cmp(c, pred::OLT, det, fzero);
        let back_ahead = self.s.m.cmp(c, pred::OLE, t, fzero);
        let back = self.s.m.bin(c, Bin::And, back, back_ahead);
        let ahead = self.s.m.bin(c, Bin::Or, front, back);
        let hit = self.s.m.bin(c, Bin::And, inside, ahead);
        let miss = bvh::MISS.map(|f| self.s.m.f32(f.to_bits()));
        let out = [t, det, v, w];
        std::array::from_fn(|n| {
            let f = self.s.m.select(c, hit, out[n], miss[n]);
            self.as_int(f)
        })
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use crate::emit::lower::{Lowered, Parts};
    use crate::native::{ComputeIo, HwStage, NativeProgram, RootParam, RootType, StageIo};

    fn lower_test_cs(native: &NativeProgram) -> Lowered {
        let p = crate::spill::build(native).expect("ir");
        let st = crate::structure::structure(&p).expect("st");
        let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).expect("res");
        let io = crate::io::raise(&p, native).expect("io");
        crate::emit::lower::lower(&Parts {
            native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
            native16: crate::emit::lower::host_native16(),
        })
        .expect("lower")
    }

    fn memory_bvh_native() -> NativeProgram {
        use crate::native::{ResourceType, UsedResource};
        let words: &[u32] = &[
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0 (UAV table entry)
            0xBE98_03FF, 0x0000_0100, // s_mov_b32 s24, 0x100
            0xBE99_0B81, // s_brev_b32 s25, 1 (BOX_SORT)
            0xBE9A_03C1, // s_mov_b32 s26, -1
            0xBE9B_03FF, 0x8900_03FF, // s_mov_b32 s27, 0x890003ff
            0xF19C_9F07, 0x0006_0D01, 0x0504_0302, 0x0908_0706, 0x000C_0B0A, // image_bvh64_intersect_ray v[13:16], v[1..12], s[24:27]
            0xE070_1000,
            0x8002_0D00, // buffer_store_dword v13, v0, s[8:11], 0 offen
            0xBF81_0000, // s_endpgm
        ];
        NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 22,
            layout: vec![
                RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 4,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 4,
                    slot: 1,
                },
            ],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 4,
                dwords: 4,
                user_data: 4,
                slot: 1,
            }],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 5 << 1,
                threads: [64, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        }
    }

    #[test]
    fn no_hit_stub_emits_zero_memory_or_fault_views() {
        let prev = TEST_NO_HIT.replace(Some(true));
        let native = memory_bvh_native();
        let shader = lower_test_cs(&native);
        TEST_NO_HIT.set(prev);
        assert!(
            !shader.root_srvs.contains(&crate::emit::SLOT_MEMORY),
            "rt_miss must not bind SLOT_MEMORY"
        );
        assert!(
            !shader.root_uavs.contains(&crate::emit::SLOT_FAULTS),
            "rt_miss must not bind SLOT_FAULTS"
        );
    }

    #[test]
    fn fast_bvh_box32_straddle_guard_distinguishes_on_and_off() {
        let prev_miss = TEST_NO_HIT.replace(Some(false));
        let prev_fast = TEST_FAST_BVH.replace(Some(true));
        let mut fast_shader = lower_test_cs(&memory_bvh_native());
        if let Ok(mut v) = crate::emit::validator::Validator::load(None) {
            v.validate(&mut fast_shader.dxil)
                .expect("fast_bvh DXIL must validate");
        }
        TEST_FAST_BVH.set(Some(false));
        let slow_shader = lower_test_cs(&memory_bvh_native());
        TEST_FAST_BVH.set(prev_fast);
        TEST_NO_HIT.set(prev_miss);
        assert_ne!(fast_shader.dxil, slow_shader.dxil);
    }

    #[test]
    fn bvh_hw_page_va_cache_fault_block_and_wave32_validate() {
        use crate::native::{ResourceType, UsedResource};
        // Two chained `image_bvh64_intersect_ray` calls so the per-lane 64 KiB
        // page-VA cache stays live across the second lookup (not folded away).
        let words: &[u32] = &[
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0 (UAV table entry)
            0xBE98_03FF, 0x0000_0100, // s_mov_b32 s24, 0x100
            0xBE99_0B81, // s_brev_b32 s25, 1 (BOX_SORT)
            0xBE9A_03C1, // s_mov_b32 s26, -1
            0xBE9B_03FF, 0x8900_03FF, // s_mov_b32 s27, 0x890003ff
            0xF19C_9F07, 0x0006_0D01, 0x0504_0302, 0x0908_0706, 0x000C_0B0A, // image_bvh64_intersect_ray v[13:16], v[1..12], s[24:27]
            0x7E02_030D, // v_mov_b32 v1, v13 (second node pointer from first hit)
            0xF19C_9F07, 0x0006_0D01, 0x0504_0302, 0x0908_0706, 0x000C_0B0A, // image_bvh64_intersect_ray v[13:16], v[1..12], s[24:27]
            0xE070_1000,
            0x8002_0D00, // buffer_store_dword v13, v0, s[8:11], 0 offen
            0xBF81_0000, // s_endpgm
        ];
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 22,
            layout: vec![
                RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 4,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 4,
                    slot: 1,
                },
            ],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 4,
                dwords: 4,
                user_data: 4,
                slot: 1,
            }],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 5 << 1,
                threads: [64, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let prev_miss = TEST_NO_HIT.replace(Some(false));
        let prev_hw = crate::emit::lower::TEST_HW_BVH.replace(Some(0x22));
        let prev_rdna = crate::emit::lower::TEST_RDNA.replace(Some(crate::emit::rdna::ALL));
        let prev_cache = TEST_BVH_VA_CACHE.replace(Some(true));
        let mut shader = lower_test_cs(&native);
        assert!(shader.has_bvh_va_cache, "default bvh_hw creates @bvh_va_cache");
        let hs_on = crate::emit::host_settings();
        let fp_on = crate::emit::translation_fingerprint();

        // `VESPER_BVH_VA_CACHE=0`: direct `SLOT_MEMORY_VAS` load, zero `@bvh_va_cache`.
        TEST_BVH_VA_CACHE.set(Some(false));
        let mut direct_shader = lower_test_cs(&native);
        let hs_off = crate::emit::host_settings();
        let fp_off = crate::emit::translation_fingerprint();
        TEST_BVH_VA_CACHE.set(prev_cache);
        crate::emit::lower::TEST_RDNA.set(prev_rdna);
        crate::emit::lower::TEST_HW_BVH.set(prev_hw);
        TEST_NO_HIT.set(prev_miss);

        assert_ne!(hs_on, hs_off, "host_settings must key on VESPER_BVH_VA_CACHE");
        assert_ne!(fp_on, fp_off, "translation_fingerprint must key on VESPER_BVH_VA_CACHE");
        assert!(!direct_shader.has_bvh_va_cache, "VESPER_BVH_VA_CACHE=0 must not create @bvh_va_cache");
        assert!(
            !direct_shader.dxil.windows(b"bvh_va_cache".len()).any(|w| w == b"bvh_va_cache"),
            "VESPER_BVH_VA_CACHE=0 DXIL must not mention bvh_va_cache"
        );
        assert_eq!(
            shader.wave_size,
            Some(32),
            "console Wave32 RT compute shader must emit explicit WaveSize(32) on RDNA"
        );
        assert!(shader.root_srvs.contains(&crate::emit::SLOT_MEMORY_VAS));
        assert!(shader.root_uavs.contains(&crate::emit::SLOT_AMD_EXT));
        assert!(shader.root_srvs.contains(&crate::emit::SLOT_MEMORY));
        assert!(shader.root_uavs.contains(&crate::emit::SLOT_FAULTS));
        assert!(direct_shader.root_srvs.contains(&crate::emit::SLOT_MEMORY_VAS));
        assert!(direct_shader.root_uavs.contains(&crate::emit::SLOT_AMD_EXT));
        let v_path = crate::emit::validator::Validator::default_path();
        if let Ok(mut v) = crate::emit::validator::Validator::load(v_path.as_deref()) {
            v.validate(&mut shader.dxil)
                .expect("chained bvh_hw with live bvh_va_cache DXIL must validate");
            v.validate(&mut direct_shader.dxil)
                .expect("chained bvh_hw with VESPER_BVH_VA_CACHE=0 DXIL must validate");
        } else {
            eprintln!("dxil.dll not found at {v_path:?}");
        }
    }
}
