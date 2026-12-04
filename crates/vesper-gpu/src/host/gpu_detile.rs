//! Batched native D3D12 compute shader texture detiler (`VESPER_GPU_DETILE`,
//! default on via [`crate::toggled!`]).
//!
//! Moves scalar CPU tile-swizzle detiling (`vesper_formats::texture::Layout::detile`)
//! off the CPU onto the host GPU's compute units. Supports linear and all
//! non-XOR GFX10 2D thin and 3D thick swizzle modes (`1/2/4/8/16`-byte texels/blocks),
//! full mip chains including mip tails, array slices, and zero-fill for unmapped
//! on-demand mips.
//!
//! Uses root constants + root SRV (`t0`) + root UAV (`u0`) so it records cleanly
//! onto direct prelude command lists without requiring a descriptor heap.
//! [`record_batch`] sub-allocates all eligible prelude uploads into disjoint
//! 512B-aligned regions of a shared 128 MiB `DEFAULT` UAV scratch ring so all
//! dispatches run in a single pass with **one** `UAV -> COPY_SOURCE` barrier and
//! **one** `COPY_SOURCE -> UAV` barrier per chunk.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use vesper_formats::texture::{Dimension, Layout, Swizzle};
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::s;

use crate::host::{Host, HostList, host, transition};

const MAX_BYTES: u64 = 64 * 1024 * 1024;
const INITIAL_SCRATCH: u64 = 16 * 1024 * 1024;
const SCRATCH_ALIGN: u64 = 4 * 1024 * 1024;
const PLACEMENT_ALIGN: u64 = 512;

static TEXTURES_DETILED: AtomicU64 = AtomicU64::new(0);
static BYTES_DETILED: AtomicU64 = AtomicU64::new(0);

/// Micro tile (256 bytes) patterns by log2 of the element size (exact copy of
/// `vesper-formats/src/texture.rs` `MICRO` table).
const MICRO: [[&[u8; 16]; 5]; 3] = [
    [
        b"x0x1x2x3y0y1y2y3",
        b"--x0x1x2y0y1y2x3",
        b"----x0x1y0y1y2x2",
        b"------x0y0y1x1x2",
        b"--------y0y1x0x1",
    ],
    [
        b"x0x1x2y1y0y2x3y3",
        b"--x0x1x2y0y1y2x3",
        b"----x0x1y0y1x2y2",
        b"------x0y0x1x2y1",
        b"--------x0y0x1y1",
    ],
    [
        b"x0x1z0y0z1y1x2z2",
        b"--x0z0y0z1y1x1z2",
        b"----x0y0z0y1x1z1",
        b"------x0z0y0x1z1",
        b"--------z0y0x0z1",
    ],
];

fn swizzle_pattern(kind: usize, element_log2: u32, block_log2: u32) -> [Vec<u32>; 3] {
    let mut axes: [Vec<u32>; 3] = Default::default();
    let micro = MICRO[kind][element_log2 as usize];
    for bit in 0..8u32 {
        let (axis, index) = (micro[2 * bit as usize], micro[2 * bit as usize + 1]);
        let axis = match axis {
            b'x' => 0,
            b'y' => 1,
            b'z' => 2,
            _ => continue,
        };
        let index = usize::from(index - b'0');
        let to = &mut axes[axis];
        if to.len() <= index {
            to.resize(index + 1, 0);
        }
        to[index] = bit;
    }
    let order: &[usize] = if kind == 2 { &[1, 0, 2] } else { &[1, 0] };
    for (bit, axis) in (8..block_log2).zip(order.iter().cycle()) {
        axes[*axis].push(bit);
    }
    axes
}

/// Computes `(x/y/z packed shift nibbles, [nx, ny, nz])` from a [`Layout`].
pub(crate) fn swizzle_shifts(layout: &Layout) -> Option<([u32; 3], [u32; 3])> {
    if !layout.addressable() {
        return None;
    }
    if layout.desc.swizzle == Swizzle::LINEAR {
        return Some(([0; 3], [0; 3]));
    }
    let element_log2 = layout.desc.element_bytes.trailing_zeros();
    let block_log2 = layout.alignment.trailing_zeros();
    if element_log2 > 4 || !(8..=16).contains(&block_log2) {
        return None;
    }
    let kind = if layout.thick {
        2
    } else if matches!(layout.desc.swizzle.0, 2 | 6 | 10 | 18 | 22 | 26) {
        1
    } else {
        0
    };
    let axes = swizzle_pattern(kind, element_log2, block_log2);
    let mut shifts = [0u32; 3];
    let mut nbits = [0u32; 3];
    for a in 0..3 {
        if axes[a].len() > 8 {
            return None;
        }
        nbits[a] = axes[a].len() as u32;
        for (i, &pos) in axes[a].iter().enumerate() {
            shifts[a] |= (pos & 0xF) << (i * 4);
        }
    }
    Some((shifts, nbits))
}

/// Returns the conservative `[start, end)` byte span in tiled title memory
/// covered by subresource `(mip, slice)` of `layout`.
pub(crate) fn subresource_byte_span(layout: &Layout, mip: u32, slice: u32) -> Option<(u64, u64)> {
    let m = layout.mips.get(mip as usize)?;
    if layout.desc.dimension == Dimension::Tex3d {
        if slice != 0 {
            return None;
        }
        let slab_count = if layout.thick {
            m.depth.div_ceil(layout.block[2]).max(1)
        } else {
            m.depth.max(1)
        };
        let slab_depth = if layout.thick { u64::from(layout.block[2]) } else { 1 };
        let (lo, one_end) = match m.tail {
            Some(_) => (0, layout.alignment),
            None => {
                let len = if layout.desc.swizzle == Swizzle::LINEAR {
                    u64::from(m.rows) * u64::from(m.pitch) * u64::from(layout.desc.element_bytes)
                } else {
                    u64::from(m.pitch)
                        * u64::from(m.rows)
                        * u64::from(layout.desc.element_bytes)
                        * slab_depth
                };
                (m.offset, m.offset + len)
            }
        };
        let hi = u64::from(slab_count - 1) * layout.slice_size + one_end;
        return Some((lo.min(layout.size), hi.min(layout.size)));
    }
    if slice >= layout.slices {
        return None;
    }
    let base = u64::from(slice) * layout.slice_size;
    let (lo, hi) = match m.tail {
        Some(_) => (base, base + layout.alignment),
        None => {
            let len = u64::from(m.pitch) * u64::from(m.rows) * u64::from(layout.desc.element_bytes);
            (base + m.offset, base + m.offset + len)
        }
    };
    Some((lo.min(layout.size), hi.min(layout.size)))
}

/// Whether subresource `(mip, slice)` overlaps relative byte range `[lo, hi)`.
pub(crate) fn subresource_overlaps(layout: &Layout, mip: u32, slice: u32, lo: u64, hi: u64) -> bool {
    subresource_byte_span(layout, mip, slice).is_some_and(|(s, e)| s < hi && lo < e)
}

/// Whether GPU compute texture detiling is enabled (`VESPER_GPU_DETILE=0`
/// disables; live toggleable via [`crate::toggled!`]).
pub(crate) fn on() -> bool {
    crate::toggled!("VESPER_GPU_DETILE")
}

/// Minimum linear footprint bytes for GPU detile (`VESPER_GPU_DETILE_MIN_KB`,
/// default 16 KiB) so tiny icons stay on the fast CPU path.
fn min_bytes() -> u64 {
    static MIN: OnceLock<u64> = OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("VESPER_GPU_DETILE_MIN_KB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(16)
            * 1024
    })
}

/// Cap for the shared batch scratch buffer (`VESPER_GPU_DETILE_BATCH_MB`,
/// default 128 MiB, clamped 64..=512).
fn batch_cap() -> u64 {
    static CAP: OnceLock<u64> = OnceLock::new();
    *CAP.get_or_init(|| {
        let mb = std::env::var("VESPER_GPU_DETILE_BATCH_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(128)
            .clamp(64, 512);
        mb * 1024 * 1024
    })
}

/// Totals for periodic telemetry: `(textures_detiled, linear_bytes_detiled)`.
pub(crate) fn stats() -> (u64, u64) {
    (
        TEXTURES_DETILED.load(Ordering::Relaxed),
        BYTES_DETILED.load(Ordering::Relaxed),
    )
}

/// Whether `layout` can be detiled by the compute shader.
pub(crate) fn supported(layout: &Layout) -> bool {
    swizzle_shifts(layout).is_some()
}

/// Whether a tiled texture upload of `read` tiled bytes and `linear_total`
/// linear footprint bytes can use GPU compute detiling on a direct prelude list.
pub(crate) fn can_use(layout: &Layout, read: usize, linear_total: u64) -> bool {
    on()
        && supported(layout)
        && layout.desc.swizzle != Swizzle::LINEAR
        && read >= 4
        && (read as u64) <= MAX_BYTES
        && linear_total >= min_bytes()
        && linear_total <= MAX_BYTES
        && u32::try_from(read).is_ok()
        && u32::try_from(linear_total.next_multiple_of(4)).is_ok()
        && pass().is_some()
}

/// One subresource detile (or zero-fill) work item for [`record_detile_subresources`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct SubresourceJob {
    pub mip: u32,
    pub slice: u32,
    pub dst_offset: u64,
    pub row_pitch: u32,
    pub depth_pitch: u32,
    pub zero: bool,
}

const FLAG_THICK: u32 = 1 << 0;
const FLAG_ZERO: u32 = 1 << 1;

const DETILE_PARAM_WORDS: u32 = 22;

#[repr(C)]
#[derive(Clone, Copy)]
struct DetileParams {
    width: u32,
    height: u32,
    depth: u32,
    element_bytes: u32,
    row_pitch: u32,
    depth_pitch: u32,
    dst_offset: u32,
    slice_size: u32,
    mip_offset: u32,
    first_slice: u32,
    mip_pitch: u32,
    block_w: u32,
    block_h: u32,
    block_d: u32,
    block_log2: u32,
    tail_x: u32,
    tail_y: u32,
    flags: u32,
    x_shifts: u32,
    y_shifts: u32,
    z_shifts: u32,
    nbits_packed: u32,
}

const _: () = assert!(size_of::<DetileParams>() == DETILE_PARAM_WORDS as usize * 4);

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=22, b0), SRV(t0), UAV(u0)"

cbuffer DetileParams : register(b0) {
    uint width;
    uint height;
    uint depth;
    uint element_bytes;
    uint row_pitch;
    uint depth_pitch;
    uint dst_offset;
    uint slice_size;
    uint mip_offset;
    uint first_slice;
    uint mip_pitch;
    uint block_w;
    uint block_h;
    uint block_d;
    uint block_log2;
    uint tail_x;
    uint tail_y;
    uint flags;
    uint x_shifts;
    uint y_shifts;
    uint z_shifts;
    uint nbits_packed;
};

ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);

uint scatter_bits(uint coord, uint shifts, uint nbits) {
    uint acc = 0u;
    [unroll]
    for (uint i = 0u; i < 8u; ++i) {
        if (i < nbits) {
            uint pos = (shifts >> (i * 4u)) & 0xFu;
            acc |= ((coord >> i) & 1u) << pos;
        }
    }
    return acc;
}

uint tiled_col_addr(uint x, uint log2_bw, uint bw_mask, uint x_nbits) {
    uint tx = x + tail_x;
    uint bx = tx >> log2_bw;
    uint lx = tx & bw_mask;
    return (bx << block_log2) + scatter_bits(lx, x_shifts, x_nbits);
}

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void detile(uint3 tid : SV_DispatchThreadID) {
    uint y = tid.y;
    uint z = tid.z;
    if (y >= height || z >= depth) {
        return;
    }

    uint elems_per_thread = (element_bytes == 1u) ? 4u : ((element_bytes == 2u) ? 2u : 1u);
    uint x0 = tid.x * elems_per_thread;
    if (x0 >= width) {
        return;
    }

    uint dst_addr = dst_offset + z * depth_pitch + y * row_pitch + x0 * element_bytes;
    if ((flags & 2u) != 0u) {
        if (element_bytes <= 4u) {
            dst.Store(dst_addr, 0u);
        } else if (element_bytes == 8u) {
            dst.Store2(dst_addr, uint2(0u, 0u));
        } else {
            dst.Store4(dst_addr, uint4(0u, 0u, 0u, 0u));
        }
        return;
    }

    uint s = first_slice + z;
    uint inner_z = 0u;
    if ((flags & 1u) != 0u) {
        uint log2_bd = firstbithigh(block_d);
        inner_z = s & (block_d - 1u);
        s = s >> log2_bd;
    }
    uint base = s * slice_size + mip_offset;

    if (block_log2 == 0u) {
        uint row_base = base + y * mip_pitch * element_bytes;
        uint src_addr = row_base + x0 * element_bytes;
        if (element_bytes == 1u) {
            uint w = src.Load(src_addr);
            uint rem = width - x0;
            if (rem < 4u) {
                w &= (1u << (rem * 8u)) - 1u;
            }
            dst.Store(dst_addr, w);
        } else if (element_bytes == 2u) {
            uint w = src.Load(src_addr);
            if (x0 + 1u >= width) {
                w &= 0xFFFFu;
            }
            dst.Store(dst_addr, w);
        } else if (element_bytes == 4u) {
            dst.Store(dst_addr, src.Load(src_addr));
        } else if (element_bytes == 8u) {
            dst.Store2(dst_addr, src.Load2(src_addr));
        } else {
            dst.Store4(dst_addr, src.Load4(src_addr));
        }
        return;
    }

    uint x_nbits = nbits_packed & 0xFFu;
    uint y_nbits = (nbits_packed >> 8u) & 0xFFu;
    uint z_nbits = (nbits_packed >> 16u) & 0xFFu;

    uint log2_bw = firstbithigh(block_w);
    uint log2_bh = firstbithigh(block_h);
    uint bw_mask = block_w - 1u;

    uint ty = y + tail_y;
    uint by = ty >> log2_bh;
    uint ly = ty & (block_h - 1u);
    uint blocks_x = mip_pitch >> log2_bw;
    uint row_base = base
        + ((by * blocks_x) << block_log2)
        + (scatter_bits(ly, y_shifts, y_nbits) | scatter_bits(inner_z, z_shifts, z_nbits));

    if (element_bytes == 1u) {
        uint packed = 0u;
        [unroll]
        for (uint k = 0u; k < 4u; ++k) {
            uint x = x0 + k;
            if (x < width) {
                uint sa = row_base + tiled_col_addr(x, log2_bw, bw_mask, x_nbits);
                uint w = src.Load(sa & ~3u);
                uint b = (w >> ((sa & 3u) * 8u)) & 0xFFu;
                packed |= b << (k * 8u);
            }
        }
        dst.Store(dst_addr, packed);
    } else if (element_bytes == 2u) {
        uint packed = 0u;
        [unroll]
        for (uint k = 0u; k < 2u; ++k) {
            uint x = x0 + k;
            if (x < width) {
                uint sa = row_base + tiled_col_addr(x, log2_bw, bw_mask, x_nbits);
                uint w = src.Load(sa & ~3u);
                uint h = (w >> ((sa & 2u) * 8u)) & 0xFFFFu;
                packed |= h << (k * 16u);
            }
        }
        dst.Store(dst_addr, packed);
    } else {
        uint sa = row_base + tiled_col_addr(x0, log2_bw, bw_mask, x_nbits);
        if (element_bytes == 4u) {
            dst.Store(dst_addr, src.Load(sa));
        } else if (element_bytes == 8u) {
            dst.Store2(dst_addr, src.Load2(sa));
        } else {
            dst.Store4(dst_addr, src.Load4(sa));
        }
    }
}
"#;

struct Scratch {
    buffer: ID3D12Resource,
    size: u64,
    in_uav: bool,
}

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    dummy_src: ID3D12Resource,
    scratch_pool: Mutex<Vec<Scratch>>,
}

// SAFETY: D3D12 objects are free-threaded; mutable scratch pool is under `Mutex`.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

fn com_refcount(res: &ID3D12Resource) -> u32 {
    use windows::core::Interface;
    let raw = res.as_raw();
    // SAFETY: `res` is a live COM object implementing `IUnknown` at vtable slots 1 (`AddRef`) and 2 (`Release`).
    unsafe {
        let vtbl = *(raw as *const *const usize);
        let add_ref: extern "system" fn(*mut std::ffi::c_void) -> u32 = std::mem::transmute(*vtbl.add(1));
        let release: extern "system" fn(*mut std::ffi::c_void) -> u32 = std::mem::transmute(*vtbl.add(2));
        let _ = add_ref(raw);
        release(raw)
    }
}

fn make_pass(host: &Host) -> windows::core::Result<Pass> {
    let code = crate::host::compile(SOURCE, s!("detile"), s!("cs_5_1"))?;
    let (dummy_src, _) = host
        .upload_buffer(256)
        .ok_or_else(|| windows::core::Error::from_hresult(windows::Win32::Foundation::E_OUTOFMEMORY))?;
    // SAFETY: valid root signature inside compiled shader bytecode and plain compute PSO.
    unsafe {
        let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code)?;
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: code.as_ptr().cast(),
                BytecodeLength: code.len(),
            },
            ..Default::default()
        };
        let pso = host.device.CreateComputePipelineState(&desc)?;
        crate::host::name(&root, || "GPU texture detile root".to_owned());
        crate::host::name(&pso, || "GPU texture detile PSO".to_owned());
        Ok(Pass {
            root,
            pso,
            dummy_src,
            scratch_pool: Mutex::new(Vec::new()),
        })
    }
}

fn pass() -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let host = host()?;
        make_pass(host)
            .inspect_err(|e| tracing::warn!(error = %e, "GPU texture detile disabled: shader/PSO build failed"))
            .ok()
    })
    .as_ref()
}

/// Checks out an idle GPU scratch UAV buffer (`com_refcount == 1`, meaning zero
/// in-flight command lists on any queue reference it) of at least `needed` bytes,
/// allocating a fresh buffer if every pooled entry is still in flight.
fn acquire_scratch(pass: &Pass, needed: u64) -> Option<Scratch> {
    let mut pool = pass.scratch_pool.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(idx) = pool
        .iter()
        .position(|s| s.size >= needed && com_refcount(&s.buffer) == 1)
    {
        return Some(pool.swap_remove(idx));
    }
    // Retire one idle undersized buffer if pool is getting large.
    if pool.len() >= 6
        && let Some(idx) = pool.iter().position(|s| com_refcount(&s.buffer) == 1)
    {
        let old = pool.swap_remove(idx);
        crate::host::retire(old.buffer);
    }
    drop(pool);
    let host = host()?;
    let size = needed.max(INITIAL_SCRATCH).next_multiple_of(SCRATCH_ALIGN);
    let buffer = host.uav_buffer(size)?;
    crate::host::name(&buffer, || format!("GPU detile scratch {size:#x}"));
    Some(Scratch {
        buffer,
        size,
        in_uav: false,
    })
}

fn release_scratch(pass: &Pass, scratch: Scratch) {
    let mut pool = pass.scratch_pool.lock().unwrap_or_else(|e| e.into_inner());
    if pool.len() < 8 {
        pool.push(scratch);
    } else {
        crate::host::retire(scratch.buffer);
    }
}

/// Single reusable device-local UAV scratch buffer (>= 64 KiB, growing on demand
/// and retiring superseded allocations; capped at 32 MiB retention).
#[allow(dead_code)]
pub(crate) fn shared_scratch(host: &Host, size: u64) -> Option<ID3D12Resource> {
    struct Single(Option<(u64, ID3D12Resource)>);
    // SAFETY: D3D12 resources are free-threaded.
    unsafe impl Send for Single {}
    static SCRATCH: Mutex<Single> = Mutex::new(Single(None));
    const MAX_RETAINED: u64 = 32 << 20;

    let min_size = size.max(1 << 16);
    let class = min_size.checked_next_power_of_two().unwrap_or(min_size);
    let mut slot = SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((cap, buffer)) = slot.0.as_ref()
        && *cap >= class
    {
        return Some(buffer.clone());
    }
    let buffer = host.uav_buffer(class)?;
    crate::host::name(&buffer, || format!("gpu detile scratch {class:#x}"));
    if class <= MAX_RETAINED
        && let Some((_, old)) = slot.0.replace((class, buffer.clone()))
    {
        crate::host::retire(old);
    }
    Some(buffer)
}

/// Records compute detile dispatches for `jobs` into `dst_uav`.
#[allow(dead_code)]
pub(crate) fn record_detile_subresources(
    list: &ID3D12GraphicsCommandList,
    layout: &Layout,
    src_gpu_va: u64,
    src_len: u64,
    dst_uav: &ID3D12Resource,
    dst_len: u64,
    jobs: &[SubresourceJob],
) -> bool {
    if jobs.is_empty() {
        return true;
    }
    let Some(pass) = pass() else {
        return false;
    };
    let Some(swizzle) = swizzle_shifts(layout) else {
        return false;
    };
    let Some(dispatches) = build_dispatches(layout, swizzle, src_len, dst_uav, dst_len, jobs, 0) else {
        return false;
    };
    let needs_src = jobs.iter().any(|j| !j.zero);
    if needs_src && (src_gpu_va == 0 || !src_gpu_va.is_multiple_of(4)) {
        return false;
    }
    // SAFETY: `dst_uav` and `dummy_src` are live D3D12 resources; `dispatches` validated above.
    unsafe {
        let dst_uav_va = dst_uav.GetGPUVirtualAddress();
        let bound_src_va = if src_gpu_va != 0 {
            src_gpu_va
        } else {
            pass.dummy_src.GetGPUVirtualAddress()
        };
        list.SetComputeRootSignature(&pass.root);
        list.SetPipelineState(&pass.pso);
        list.SetComputeRootShaderResourceView(1, bound_src_va);
        list.SetComputeRootUnorderedAccessView(2, dst_uav_va);
        for &(params, gx, gy, gz) in &dispatches {
            list.SetComputeRoot32BitConstants(0, DETILE_PARAM_WORDS, (&raw const params).cast(), 0);
            list.Dispatch(gx, gy, gz);
        }
    }
    true
}

fn build_dispatches(
    layout: &Layout,
    (shifts, nbits): ([u32; 3], [u32; 3]),
    src_len: u64,
    dst_uav: &ID3D12Resource,
    dst_len: u64,
    jobs: &[SubresourceJob],
    dst_base_off: u64,
) -> Option<Vec<(DetileParams, u32, u32, u32)>> {
    // SAFETY: reading GPU VA & buffer width from a live D3D12 resource.
    let (dst_uav_va, dst_uav_width) = unsafe { (dst_uav.GetGPUVirtualAddress(), dst_uav.GetDesc().Width) };
    if dst_uav_va == 0 || !dst_uav_va.is_multiple_of(4) || !dst_base_off.is_multiple_of(4) {
        return None;
    }
    let block_log2 = if layout.desc.swizzle == Swizzle::LINEAR {
        0
    } else {
        layout.alignment.trailing_zeros()
    };
    let nbits_packed = nbits[0] | (nbits[1] << 8) | (nbits[2] << 16);
    let bpe = layout.desc.element_bytes;
    let elems_per_thread = if bpe < 4 { 4 / bpe } else { 1 };
    let base_flags = if layout.thick { FLAG_THICK } else { 0 };

    let mut dispatches = Vec::with_capacity(jobs.len());
    for job in jobs {
        let m = layout.mips.get(job.mip as usize)?;
        let first_slice = if layout.desc.dimension == Dimension::Tex3d {
            if job.slice != 0 {
                return None;
            }
            0
        } else {
            job.slice
        };
        if first_slice >= layout.slices {
            return None;
        }
        let row_bytes = u64::from(m.width) * u64::from(bpe);
        let row_bytes_aligned = row_bytes.next_multiple_of(4);
        let rel_end_limit = job.dst_offset.checked_add(u64::from(job.depth_pitch) * u64::from(m.depth.saturating_sub(1)));
        if !job.dst_offset.is_multiple_of(4) || u64::from(job.row_pitch) < row_bytes {
            return None;
        }
        if m.height > 1 && (!job.row_pitch.is_multiple_of(4) || u64::from(job.row_pitch) < row_bytes_aligned) {
            return None;
        }
        let slice_exact = u64::from(m.height.saturating_sub(1))
            .checked_mul(u64::from(job.row_pitch))?
            .checked_add(row_bytes)?;
        let slice_aligned = u64::from(m.height.saturating_sub(1))
            .checked_mul(u64::from(job.row_pitch))?
            .checked_add(row_bytes_aligned)?;
        if m.depth > 1 && (!job.depth_pitch.is_multiple_of(4) || u64::from(job.depth_pitch) < slice_aligned) {
            return None;
        }
        let rel_exact = rel_end_limit?.checked_add(slice_exact)?;
        let rel_aligned = job
            .dst_offset
            .checked_add(u64::from(job.depth_pitch) * u64::from(m.depth.saturating_sub(1)))?
            .checked_add(slice_aligned)?;
        if rel_exact > dst_len || dst_base_off + rel_aligned > dst_uav_width {
            return None;
        }
        let abs_dst_offset = u32::try_from(dst_base_off + job.dst_offset).ok()?;

        let (slice_size, mip_offset) = if job.zero {
            (0, 0)
        } else {
            let tiled_need = layout.bytes_from(job.mip);
            if src_len < tiled_need || u32::try_from(tiled_need).is_err() {
                return None;
            }
            let max_z = first_slice + m.depth.saturating_sub(1);
            let max_s = if layout.thick { max_z / layout.block[2] } else { max_z };
            let slice_size = if max_s > 0 { u32::try_from(layout.slice_size).ok()? } else { 0 };
            let mip_offset = u32::try_from(m.offset).ok()?;
            (slice_size, mip_offset)
        };

        let (tail_x, tail_y) = m.tail.map_or((0, 0), |t| (t.x, t.y));
        let params = DetileParams {
            width: m.width,
            height: m.height,
            depth: m.depth,
            element_bytes: bpe,
            row_pitch: job.row_pitch,
            depth_pitch: job.depth_pitch,
            dst_offset: abs_dst_offset,
            slice_size,
            mip_offset,
            first_slice,
            mip_pitch: m.pitch,
            block_w: layout.block[0],
            block_h: layout.block[1],
            block_d: layout.block[2],
            block_log2,
            tail_x,
            tail_y,
            flags: base_flags | if job.zero { FLAG_ZERO } else { 0 },
            x_shifts: shifts[0],
            y_shifts: shifts[1],
            z_shifts: shifts[2],
            nbits_packed,
        };
        let gx = m.width.div_ceil(elems_per_thread).div_ceil(8);
        let gy = m.height.div_ceil(8);
        let gz = m.depth;
        dispatches.push((params, gx, gy, gz));
    }
    Some(dispatches)
}

/// Inputs for one batched `gpu_detile` texture in [`record_batch`].
pub(crate) struct BatchItem<'a> {
    pub(crate) raw_buffer: &'a ID3D12Resource,
    pub(crate) raw_base: u64,
    pub(crate) raw_size: u64,
    pub(crate) layout: &'a Layout,
    pub(crate) first: u32,
    pub(crate) level0: u32,
    pub(crate) mips: u32,
    pub(crate) held: u32,
    pub(crate) sub_mask: u64,
    pub(crate) footprints: &'a [D3D12_PLACED_SUBRESOURCE_FOOTPRINT],
    pub(crate) rows: &'a [u32],
    pub(crate) total_linear_bytes: u64,
    pub(crate) texture: &'a ID3D12Resource,
}

/// Computes the D3D12 host `SubresourceIndex` for staging footprint `i`
/// (spanning mips `first..mips` across all slices), accounting for multi-slice
/// array/cube textures even when `first > level0`.
pub(crate) fn host_subresource_index(first: u32, level0: u32, mips: u32, i: usize) -> u32 {
    let sub_mips = (mips - first).max(1);
    let mip = first + (i as u32 % sub_mips);
    let slice = i as u32 / sub_mips;
    let host_mips = (mips - level0).max(1);
    (mip - level0) + slice * host_mips
}

/// Dispatches batched GPU compute detiling for all `items` into disjoint
/// 512B-aligned regions of the shared 128 MiB `DEFAULT` UAV scratch ring,
/// emitting **one** `UAV -> COPY_SOURCE` barrier and **one**
/// `COPY_SOURCE -> UAV` barrier per chunk instead of `2*N` per-texture barriers.
///
/// Returns indices of any items that could not be recorded (e.g. OOM or unsupported).
pub(crate) fn record_batch(
    host_list: &HostList,
    cmd_list: &ID3D12GraphicsCommandList,
    items: &[BatchItem<'_>],
) -> Vec<usize> {
    if items.is_empty() {
        return Vec::new();
    }
    let Some(pass) = pass() else {
        return (0..items.len()).collect();
    };

    let mut failed = Vec::new();
    let mut valid: Vec<(usize, u64, ([u32; 3], [u32; 3]), Vec<SubresourceJob>, Vec<usize>)> =
        Vec::with_capacity(items.len());
    let mut sum_bytes = 0u64;
    let mut max_item = 0u64;

    for (idx, item) in items.iter().enumerate() {
        let Some((shifts, nbits)) = swizzle_shifts(item.layout) else {
            failed.push(idx);
            continue;
        };
        let sub_count = item.footprints.len();
        let sub_mips = (item.mips - item.first).max(1);
        let mut jobs = Vec::with_capacity(sub_count);
        let mut indices = Vec::with_capacity(sub_count);
        for (i, (footprint, &rows)) in item.footprints.iter().zip(item.rows).enumerate() {
            if sub_count <= 64 && (i >= 64 || (item.sub_mask & (1u64 << i)) == 0) {
                continue;
            }
            let mip = item.first + (i as u32 % sub_mips);
            let slice = i as u32 / sub_mips;
            let row_pitch = footprint.Footprint.RowPitch;
            let depth_pitch = row_pitch.saturating_mul(rows);
            jobs.push(SubresourceJob {
                mip,
                slice,
                dst_offset: footprint.Offset,
                row_pitch,
                depth_pitch,
                zero: mip < 32 && (item.held & (1 << mip)) == 0,
            });
            indices.push(i);
        }
        if jobs.is_empty() {
            continue;
        }
        let region = item.total_linear_bytes.next_multiple_of(PLACEMENT_ALIGN);
        if region == 0 || region > MAX_BYTES {
            failed.push(idx);
            continue;
        }
        sum_bytes = sum_bytes.saturating_add(region);
        max_item = max_item.max(region);
        valid.push((idx, region, (shifts, nbits), jobs, indices));
    }

    if valid.is_empty() {
        return failed;
    }

    let cap = batch_cap().max(max_item);
    let wanted = sum_bytes.min(cap).max(max_item);
    let Some(mut scratch_entry) = acquire_scratch(pass, wanted) else {
        return (0..items.len()).collect();
    };
    let scratch_size = scratch_entry.size;
    let mut from_common = !scratch_entry.in_uav;
    let scratch = scratch_entry.buffer.clone();
    let chunk_cap = scratch_size.min(cap).max(max_item);
    let mut used_scratch = false;

    let mut detiled_count = 0u64;
    let mut detiled_bytes = 0u64;
    let mut pos = 0usize;
    let mut placements: Vec<(usize, u64)> = Vec::with_capacity(valid.len());

    while pos < valid.len() {
        placements.clear();
        let mut cursor = 0u64;
        while pos < valid.len() {
            let region = valid[pos].1;
            if !placements.is_empty() && cursor + region > chunk_cap {
                break;
            }
            placements.push((pos, cursor));
            cursor += region;
            pos += 1;
        }

        // Validate all dispatches for this chunk before mutating command list state.
        let mut chunk_dispatches: Vec<(usize, u64, Vec<(DetileParams, u32, u32, u32)>)> =
            Vec::with_capacity(placements.len());
        let mut active_indices: Vec<(usize, u64)> = Vec::with_capacity(placements.len());
        for &(v_idx, base_off) in &placements {
            let (item_idx, _, (shifts, nbits), ref jobs, _) = valid[v_idx];
            let item = &items[item_idx];
            // SAFETY: live upload buffer.
            let raw_va = unsafe { item.raw_buffer.GetGPUVirtualAddress() } + item.raw_base;
            let needs_src = jobs.iter().any(|j| !j.zero);
            if needs_src && (raw_va == 0 || !raw_va.is_multiple_of(4)) {
                failed.push(item_idx);
                continue;
            }
            let Some(dispatches) = build_dispatches(
                item.layout,
                (shifts, nbits),
                item.raw_size,
                &scratch,
                item.total_linear_bytes,
                jobs,
                base_off,
            ) else {
                failed.push(item_idx);
                continue;
            };
            chunk_dispatches.push((item_idx, raw_va, dispatches));
            active_indices.push((v_idx, base_off));
        }

        if chunk_dispatches.is_empty() {
            continue;
        }
        if !used_scratch {
            host_list.keep(&scratch);
            used_scratch = true;
        }

        // SAFETY: open direct prelude list; disjoint scratch regions; `texture` in COPY_DEST.
        unsafe {
            if from_common {
                cmd_list.ResourceBarrier(&[transition(
                    &scratch,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
                from_common = false;
            }
            cmd_list.SetComputeRootSignature(&pass.root);
            cmd_list.SetPipelineState(&pass.pso);
            cmd_list.SetComputeRootUnorderedAccessView(2, scratch.GetGPUVirtualAddress());
            let dummy_va = pass.dummy_src.GetGPUVirtualAddress();

            for &(item_idx, raw_va, ref dispatches) in &chunk_dispatches {
                let _ = item_idx;
                cmd_list.SetComputeRootShaderResourceView(1, if raw_va != 0 { raw_va } else { dummy_va });
                for &(params, gx, gy, gz) in dispatches {
                    cmd_list.SetComputeRoot32BitConstants(0, DETILE_PARAM_WORDS, (&raw const params).cast(), 0);
                    cmd_list.Dispatch(gx, gy, gz);
                }
            }

            cmd_list.ResourceBarrier(&[transition(
                &scratch,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);

            for &(v_idx, base_off) in &active_indices {
                let (item_idx, _, _, _, ref indices) = valid[v_idx];
                let item = &items[item_idx];
                for &i in indices {
                    let footprint = &item.footprints[i];
                    let to = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(item.texture),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                            SubresourceIndex: host_subresource_index(item.first, item.level0, item.mips, i),
                        },
                    };
                    let from = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&scratch),
                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                                Offset: base_off + footprint.Offset,
                                ..*footprint
                            },
                        },
                    };
                    cmd_list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                }
                detiled_count += 1;
                detiled_bytes += item.total_linear_bytes;
            }

            // Orders this chunk's copies before the next chunk/prelude sharing `scratch`.
            cmd_list.ResourceBarrier(&[transition(
                &scratch,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
    }

    scratch_entry.in_uav = !from_common;
    release_scratch(pass, scratch_entry);
    TEXTURES_DETILED.fetch_add(detiled_count, Ordering::Relaxed);
    BYTES_DETILED.fetch_add(detiled_bytes, Ordering::Relaxed);
    failed
}

#[cfg(test)]
mod tests {
    use super::*;
    use vesper_formats::texture::Desc;

    #[test]
    fn swizzle_shifts_and_subresource_spans_match_gfx10_layouts() {
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 256,
            height: 256,
            depth: 2,
            mips: 5,
            element_bytes: 16,
            block: 4,
            samples: 1,
            swizzle: Swizzle::SW_64KB_D,
        })
        .expect("layout");
        let (shifts, nbits) = swizzle_shifts(&layout).expect("shifts");
        assert!(nbits[0] > 0 && nbits[1] > 0 && nbits[2] == 0);
        assert_ne!(shifts[0], shifts[1]);

        let s0 = subresource_byte_span(&layout, 0, 0).expect("mip 0 slice 0");
        let s1 = subresource_byte_span(&layout, 0, 1).expect("mip 0 slice 1");
        assert!(s0.1 <= s1.0, "distinct array slices must not overlap");
        assert!(subresource_overlaps(&layout, 0, 1, s1.0, s1.0 + 4096));
        assert!(!subresource_overlaps(&layout, 0, 1, 0, 4096));
    }

    #[test]
    fn linear_and_3d_thick_swizzles_produce_valid_shifts() {
        let linear = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 64,
            height: 64,
            depth: 1,
            mips: 1,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::LINEAR,
        })
        .expect("linear");
        assert_eq!(swizzle_shifts(&linear), Some(([0; 3], [0; 3])));

        let vol = Layout::new(&Desc {
            dimension: Dimension::Tex3d,
            width: 32,
            height: 32,
            depth: 16,
            mips: 2,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::SW_64KB_S,
        })
        .expect("3d");
        let (_, nbits) = swizzle_shifts(&vol).expect("3d shifts");
        assert!(nbits[2] > 0);
    }

    #[test]
    fn host_subresource_index_handles_multi_slice_with_nonzero_first_mip() {
        // Single-slice texture: 9 mips, level0=0, first=2 -> subresources 2..9.
        for i in 0..7usize {
            assert_eq!(host_subresource_index(2, 0, 9, i), 2 + i as u32);
        }
        // 6-face cubemap: 9 mips, level0=0, first=2 -> slice s, mip m -> m + s*9.
        assert_eq!(host_subresource_index(2, 0, 9, 0), 2);  // slice 0, mip 2
        assert_eq!(host_subresource_index(2, 0, 9, 6), 8);  // slice 0, mip 8
        assert_eq!(host_subresource_index(2, 0, 9, 7), 11); // slice 1, mip 2
        assert_eq!(host_subresource_index(2, 0, 9, 14), 20); // slice 2, mip 2
        // Non-zero host level0=1, first=2, mips=9 -> host_mips=8.
        assert_eq!(host_subresource_index(2, 1, 9, 0), 1);  // slice 0, host mip 1
        assert_eq!(host_subresource_index(2, 1, 9, 7), 9);  // slice 1, host mip 1
    }
}
