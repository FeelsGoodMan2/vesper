//! A stand-in for the indirect light the title traces rays for.
//!
//! With the ray-tracing structure builder off (`crate::pipeline::builder_runs`)
//! the title's rays find nothing. Its program that resolves the diffuse light
//! of its screen probes (`CS_ScreenProbes_TemporalResolve_*`) then leaves the
//! sky's light outdoors, nothing indoors (walls are black where no lamp or
//! sun reaches) and, in blocks of the picture's tiles, what the probes'
//! memory held. Right after that program the light is raised to an estimate
//! and bounded by a multiple of it.
//!
//! That a stand-in can be put there, and in which of the program's images,
//! is upstream tuning (upstream, 06031237, 4f45ab88, cd9f78ce,
//! GPL-3.0-or-later), which puts a constant there, shaded in creases from the
//! scene's depth. The estimate here is worked out from the frame instead, so
//! it follows the hour, the room and its lamps by itself: the light the
//! visible surfaces send out (the title keeps it for its own screen traces:
//! `CS_CacheScreenSpaceRadiance`, the frame before) is averaged in 64x36
//! cells, and every point gets the mean of the cells weighted by the share of
//! its surroundings they cover, as a directional value (first-order harmonics
//! at 160x90 points, taken between them by depth).
//!
//! What it assumes: what is not on screen sends out what is (with a slow
//! mean of the last seconds, so that turning into a dark corner is not black
//! at once). No occlusion but the creases'.
//!
//! `VESPER_AMBIENT`:
//! - unset or `0`/`off`: the title's own output.
//! - a number: that share of the estimate (1: all of it).
//! - `constant:<level>`: the constant, from prior tuning.
//!
//! `VESPER_AMBIENT_SHADE=<strength>,<radius in metres>` sets the creases.
//!
//! The air of a room is lit by the same probes: without rays they hold the
//! sky's light indoors too, a brown veil at sunset. `VESPER_AMBIENT_AIR`
//! bounds what the air scatters by a multiple of the light around.
//!
//! The reflections are traced too (`CS_TemporalResolve2_Opaque_*` and
//! `CS_TemporalResolve1_Alpha_*` resolve them, at the picture's size,
//! R9G9B9E5 as 32-bit integers; glossy floors, eyes and glasses read the
//! first's). Without rays every one
//! misses and takes the title's environment cube in its place: the open sky,
//! unoccluded, indoors too; a cornea showed a near-white patch three times
//! brighter than the face, a window pane the outdoors through the walls.
//! Right after that program each texel is held to no more than a multiple of
//! the light around it (the estimate's mean at the four points about it,
//! with a fifth of the room's slow mean, as the diffuse light has it), hue
//! kept. `VESPER_AMBIENT_REFLECT` sets the multiple ([`reflect`]). That the
//! reflections can be held to the ambient light, and the switch's name, are
//! upstream (upstream 44dcd437, which holds them after
//! `CS_UpdateHistory` to a part of its constant); here it is before the copy
//! the transparent materials read, to the frame's own estimate.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::s;

use crate::host::{HostList, host};

/// Programs of the title the stand-in follows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Role {
    /// Resolves the diffuse light.
    Resolve,
    /// Keeps the light visible surfaces send out.
    Radiance,
    /// Adds the lamps' light to what the air scatters (the last program
    /// that writes that volume before it is summed up along the view).
    Air,
    /// Resolves the traced reflections.
    Reflect,
}

/// The program's part in this, by its name in the container.
pub(crate) fn role(container: &[u8]) -> Option<Role> {
    let has = |name: &[u8]| container.windows(name.len()).any(|w| w == name);
    if has(b"CS_TemporalResolve2_Opaque") || has(b"CS_TemporalResolve1_Alpha") {
        Some(Role::Reflect)
    } else if has(b"CS_ScreenProbes_TemporalResolve") {
        Some(Role::Resolve)
    } else if has(b"CS_CacheScreenSpaceRadiance") {
        Some(Role::Radiance)
    } else if has(b"CS_AccumulateLocalLightInscatteringVolume") {
        Some(Role::Air)
    } else {
        None
    }
}

/// Where the resolve writes the diffuse light (R9G9B9E5 as 32-bit integers)
/// and reads the scene's depth, and where the other writes the light of
/// visible surfaces: root parameter and place in its table, in dwords.
pub(crate) const LIGHT: (u8, u32) = (1, 176);
pub(crate) const DEPTH: (u8, u32) = (0, 464);
pub(crate) const RADIANCE: (u8, u32) = (1, 16);
/// Where the light the air scatters is.
pub(crate) const AIR: (u8, u32) = (1, 32);
/// Where the reflections' resolves write them: the first of these places
/// that holds a 2D image of their format (the opaque surfaces' resolve has it
/// at the first, the transparent ones' at the second; a buffer at the first).
pub(crate) const REFLECTIONS: [(u8, u32); 2] = [(1, 128), (1, 136)];
/// Where the final reflection pass (`CS_UpdateHistory`) writes reflections
/// (R9G9B9E5 as 32-bit integers).
#[allow(dead_code)]
pub(crate) const REFLECT_HISTORY: (u8, u32) = (1, 40);

/// HDR scene-color / temporal-resolve / TAA2 / bloom / luminance compute
/// passes whose 2D float UAVs are scrubbed of NaN/Inf and clamped to stop
/// whiteout blowups (`VESPER_HDR_SCRUB`, `VESPER_HDR_SCRUB_MAX`).
///
/// Kept in its own module so `ambient::Role` remains exhaustive for existing
/// `draw.rs` match arms until Step 3 integration.
#[allow(dead_code)]
pub(crate) mod hdr {
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(crate) enum Role {
        /// Scrubs NaN/Inf and hue-preservingly clamps extreme HDR outputs.
        ScrubHdr,
    }

    /// Classifies root HDR/TAA compute programs for UAV NaN/Inf scrubbing.
    /// Downstream consumers (`CS_BloomDownsampleKaris`, `CS_ComputeLuminanceBilateralGrid`,
    /// `CS_TransmissionVolumetrics`) read already-scrubbed HDR inputs and do not
    /// need redundant per-pass scrub dispatches.
    pub(crate) fn role(container: &[u8]) -> Option<Role> {
        let has = |name: &[u8]| container.windows(name.len()).any(|w| w == name);
        if has(b"CS_ApplyCombinedDeferred")
            || has(b"CS_SceneColorTemporalResolve")
            || has(b"CS_TAA2_Resolve")
        {
            Some(Role::ScrubHdr)
        } else {
            None
        }
    }
}

#[allow(unused_imports)]
pub(crate) use hdr::{Role as HdrRole, role as hdr_role};

/// Whether `container` is the final reflection pass (`CS_UpdateHistory`).
#[allow(dead_code)]
pub(crate) fn is_reflect_history(container: &[u8]) -> bool {
    const NAME: &[u8] = b"CS_UpdateHistory";
    container.windows(NAME.len()).any(|w| w == NAME)
}

/// Element layout of a 2D float UAV scrubbed by [`scrub_2d`].
#[allow(dead_code)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ScrubKind {
    /// `DXGI_FORMAT_R11G11B10_FLOAT` (26).
    Float3,
    /// `DXGI_FORMAT_R16G16B16A16_FLOAT` (10) or `DXGI_FORMAT_R32G32B32A32_FLOAT` (2).
    Float4,
    /// `DXGI_FORMAT_R32_FLOAT` (41) or `DXGI_FORMAT_R16_FLOAT` (54).
    Float1,
}

/// Whether the HDR/TAA/Bloom UAV NaN/Inf scrubber is active
/// (`VESPER_HDR_SCRUB=1` enables; default `0`).
#[allow(dead_code)]
pub(crate) fn scrub_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VESPER_HDR_SCRUB").is_some_and(|v| v == "1"))
}

/// Maximum HDR channel value kept by [`scrub_2d`] (`VESPER_HDR_SCRUB_MAX`;
/// `0` = pure NaN/Inf-only scrubbing with zero clamping of finite values;
/// default `256.0` preserves sunlit clouds/water glints while stopping runaway whiteouts).
#[allow(dead_code)]
fn hdr_cap() -> f32 {
    static CAP: OnceLock<f32> = OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("VESPER_HDR_SCRUB_MAX")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(256.0)
    })
}

/// Whether scene-aware exposure clamping on `PS_CalculateExposure` is active
/// (`VESPER_EXPOSURE_CLAMP=0` disables; default on).
#[allow(dead_code)]
pub(crate) fn exposure_clamp_on() -> bool {
    crate::toggled!("VESPER_EXPOSURE_CLAMP")
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Set {
    Off,
    Estimate(f32),
    Constant(f32),
}

fn parse(set: &str) -> Set {
    let set = set.trim();
    let number = |t: &str| t.trim().parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0);
    match set.strip_prefix("constant:") {
        Some(level) => number(level).map_or(Set::Off, Set::Constant),
        None => number(set).map_or(Set::Off, Set::Estimate),
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct AmbientLive {
    pub(crate) enabled: bool,
    pub(crate) level: f32,
    pub(crate) floor: f32,
    pub(crate) air: f32,
    pub(crate) reflect: f32,
    pub(crate) shade: f32,
}

fn initial_set() -> Set {
    static SET: OnceLock<Set> = OnceLock::new();
    *SET.get_or_init(|| match parse(&std::env::var("VESPER_AMBIENT").unwrap_or_default()) {
        // With the RT band asked for and no share, use the band's level.
        Set::Off => rt_band().map_or(Set::Off, |b| Set::Estimate(b.level)),
        set => set,
    })
}

fn live_enabled_cell() -> &'static std::sync::atomic::AtomicBool {
    static CELL: OnceLock<std::sync::atomic::AtomicBool> = OnceLock::new();
    CELL.get_or_init(|| std::sync::atomic::AtomicBool::new(initial_set() != Set::Off))
}

fn live_level_cell() -> &'static std::sync::atomic::AtomicU32 {
    static CELL: OnceLock<std::sync::atomic::AtomicU32> = OnceLock::new();
    CELL.get_or_init(|| {
        let lvl = match initial_set() {
            Set::Off => 0.8,
            Set::Estimate(v) | Set::Constant(v) => v,
        };
        std::sync::atomic::AtomicU32::new(lvl.to_bits())
    })
}

fn set() -> Set {
    use std::sync::atomic::Ordering::Relaxed;
    if !live_enabled_cell().load(Relaxed) {
        return Set::Off;
    }
    let level = f32::from_bits(live_level_cell().load(Relaxed)).clamp(0.0, 2.5);
    match initial_set() {
        Set::Constant(_) => Set::Constant(level),
        _ => Set::Estimate(level),
    }
}

/// With ray tracing (`VESPER_AMBIENT_RT=<least>,<most>[,<level>]`; unset:
/// off): keeps traced diffuse light between `least` and `most` times the
/// estimate, preserving RT bounce detail while stopping blackouts and spikes.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct Band {
    least: f32,
    most: f32,
    level: f32,
}

pub(crate) fn rt_band() -> Option<Band> {
    static SET: OnceLock<Option<Band>> = OnceLock::new();
    *SET.get_or_init(|| {
        let band = parse_band(&std::env::var("VESPER_AMBIENT_RT").ok()?)?;
        tracing::info!(
            least = band.least,
            most = band.most,
            level = band.level,
            "the stand-in keeps the traced indirect light in a band (VESPER_AMBIENT_RT)"
        );
        Some(band)
    })
}

fn parse_band(set: &str) -> Option<Band> {
    let mut parts = set
        .split(',')
        .map(|p| p.trim().parse::<f32>().ok().filter(|v| v.is_finite() && *v >= 0.0));
    let least = parts.next().flatten()?;
    let most = parts.next().flatten().unwrap_or(4.0).max(least).max(1e-3);
    let level = parts.next().flatten().filter(|v| *v > 0.0).unwrap_or(0.8);
    Some(Band { least, most, level })
}

/// Whether the stand-in is on: set, and the title's rays find nothing (or
/// the RT band is asked for with them).
pub(crate) fn on() -> bool {
    set() != Set::Off && (rt_band().is_some() || !crate::pipeline::builder_runs())
}

fn bounds() -> (f32, f32) {
    match rt_band() {
        Some(b) if crate::pipeline::builder_runs() => (b.least, b.most),
        _ => (1.0, 4.0),
    }
}

fn initial_air() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        let set = std::env::var("VESPER_AMBIENT_AIR").unwrap_or_default();
        set.trim().parse().ok().filter(|v: &f32| v.is_finite() && *v > 0.0).unwrap_or(0.0)
    })
}

fn live_air_cell() -> &'static std::sync::atomic::AtomicU32 {
    static CELL: OnceLock<std::sync::atomic::AtomicU32> = OnceLock::new();
    CELL.get_or_init(|| std::sync::atomic::AtomicU32::new(initial_air().to_bits()))
}

/// The most the air scatters, as a multiple of the light around
/// (`VESPER_AMBIENT_AIR=<multiple>`; unset or 0: what the title has).
fn air() -> f32 {
    f32::from_bits(live_air_cell().load(std::sync::atomic::Ordering::Relaxed)).clamp(0.0, 2.0)
}

fn initial_reflect() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        let held = std::env::var("VESPER_AMBIENT_REFLECT").map_or(REFLECT, |v| parse_reflect(&v));
        if held > 0.0 && initial_set() != Set::Off {
            tracing::info!(
                held,
                "reflections held to a multiple of the light around (VESPER_AMBIENT_REFLECT)"
            );
        }
        held
    })
}

fn live_reflect_cell() -> &'static std::sync::atomic::AtomicU32 {
    static CELL: OnceLock<std::sync::atomic::AtomicU32> = OnceLock::new();
    CELL.get_or_init(|| std::sync::atomic::AtomicU32::new(initial_reflect().to_bits()))
}

/// The most a reflection may hold, as a multiple of the light around
/// (`VESPER_AMBIENT_REFLECT=<multiple>`; `0` or `off`: the title's own).
/// Unset: [`REFLECT`]. Like the rest of the stand-in it acts only while
/// `VESPER_AMBIENT` is set and the builder does not run.
fn reflect() -> f32 {
    f32::from_bits(live_reflect_cell().load(std::sync::atomic::Ordering::Relaxed)).clamp(0.0, 4.0)
}

/// The multiple when the switch is unset.
const REFLECT: f32 = 1.0;

fn parse_reflect(set: &str) -> f32 {
    let set = set.trim();
    if set.is_empty() {
        return REFLECT;
    }
    set.parse()
        .ok()
        .filter(|v: &f32| v.is_finite() && *v > 0.0)
        .unwrap_or(0.0)
}

/// How the slow mean of the light around follows the frames
/// (`VESPER_AMBIENT_SETTLE=<time constant in ms>[,<jump factor>[,<fresh
/// seconds>]]`; unset: 250,3; 0: 0.04 of the way a frame, as before, which is 25
/// frames: 0.8 s at the console's 30 frames a second, 2-4 s at 7-13). Set,
/// it is the same share of the way a second whatever the frame rate, and a
/// change by more than the jump factor (default 3; 0: none) is taken at
/// once. Fresh seconds (default 0: none): for that long after such a jump
/// the light the title's own resolve left is bounded by the estimate, not
/// four times it, rising back to four times by the end.
#[derive(Clone, Copy)]
struct Settle {
    ms: f32,
    jump: f32,
    fresh: f32,
}

fn settle() -> Option<Settle> {
    static SET: OnceLock<Option<Settle>> = OnceLock::new();
    *SET.get_or_init(|| {
        // Default on (250 ms, jump factor 3: reports/LIGHT-POPIN.md); `0`
        // gives the old 0.04 of the way a frame.
        let set = std::env::var("VESPER_AMBIENT_SETTLE").unwrap_or_else(|_| "250,3".to_owned());
        let mut parts = set.split(',').map(|p| p.trim().parse::<f32>().ok());
        let ms = parts.next().flatten().filter(|v| v.is_finite() && *v > 0.0)?;
        let jump = parts.next().flatten().filter(|v| v.is_finite() && *v >= 0.0).unwrap_or(3.0);
        let fresh = parts.next().flatten().filter(|v| v.is_finite() && *v >= 0.0).unwrap_or(0.0);
        tracing::info!(
            ms,
            jump,
            fresh,
            "the stand-in's mean of the light around settles by the clock (VESPER_AMBIENT_SETTLE)"
        );
        Some(Settle { ms, jump, fresh })
    })
}

/// The share of the way the slow mean goes at this frame's keeping
/// ([`Role::Radiance`]; the other passes do not read it).
fn follow(role: Role) -> f32 {
    match settle() {
        Some(settle) if role == Role::Radiance => 1.0 - (-frame_ms(role) / settle.ms).exp(),
        _ => 0.04,
    }
}

/// Milliseconds since the last keeping ([`Role::Radiance`], once a frame);
/// the first, and after a pause of over a second, as a frame of 30. Other
/// roles: the last answer.
fn frame_ms(role: Role) -> f32 {
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
    static LAST: AtomicU64 = AtomicU64::new(0);
    static DT: AtomicU32 = AtomicU32::new(0x4204_0000); // 33.0
    if role != Role::Radiance {
        return f32::from_bits(DT.load(Relaxed));
    }
    // (Asked twice in a keeping: the words and the share.)
    static ASKED: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    if ASKED.swap(now, Relaxed) == now {
        return f32::from_bits(DT.load(Relaxed));
    }
    let last = LAST.swap(now, Relaxed);
    let dt = match now.saturating_sub(last) {
        0 => 1.0,
        dt if last == 0 || dt > 1000 => 33.0,
        dt => dt as f32,
    };
    DT.store(dt.to_bits(), Relaxed);
    dt
}

fn initial_shade() -> [f32; 2] {
    static SET: OnceLock<[f32; 2]> = OnceLock::new();
    *SET.get_or_init(|| {
        let mut shade = [1.0, 0.6];
        let set = std::env::var("VESPER_AMBIENT_SHADE").unwrap_or_default();
        for (to, v) in shade.iter_mut().zip(set.split(',')) {
            if let Ok(v) = v.trim().parse() {
                *to = v;
            }
        }
        shade
    })
}

fn live_shade_strength_cell() -> &'static std::sync::atomic::AtomicU32 {
    static CELL: OnceLock<std::sync::atomic::AtomicU32> = OnceLock::new();
    CELL.get_or_init(|| std::sync::atomic::AtomicU32::new(initial_shade()[0].to_bits()))
}

/// Strength and radius of the creases' shade.
fn shade() -> [f32; 2] {
    let base = initial_shade();
    let strength = f32::from_bits(live_shade_strength_cell().load(std::sync::atomic::Ordering::Relaxed))
        .clamp(0.0, 3.0);
    [strength, base[1]]
}

fn initial_floor() -> f32 {
    static FLOOR: OnceLock<f32> = OnceLock::new();
    *FLOOR.get_or_init(|| {
        std::env::var("VESPER_AMBIENT_FLOOR")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(0.0)
            .clamp(0.0, 2.0)
    })
}

fn live_floor_cell() -> &'static std::sync::atomic::AtomicU32 {
    static CELL: OnceLock<std::sync::atomic::AtomicU32> = OnceLock::new();
    CELL.get_or_init(|| std::sync::atomic::AtomicU32::new(initial_floor().to_bits()))
}

/// Minimum indirect ambient floor for dark interiors without RT
/// (`VESPER_AMBIENT_FLOOR`, default `0.0`).
fn floor() -> f32 {
    f32::from_bits(live_floor_cell().load(std::sync::atomic::Ordering::Relaxed)).clamp(0.0, 2.0)
}

pub(crate) fn live_state() -> AmbientLive {
    use std::sync::atomic::Ordering::Relaxed;
    AmbientLive {
        enabled: live_enabled_cell().load(Relaxed),
        level: f32::from_bits(live_level_cell().load(Relaxed)),
        floor: floor(),
        air: air(),
        reflect: reflect(),
        shade: shade()[0],
    }
}

pub(crate) fn set_live_enabled(enabled: bool) {
    live_enabled_cell().store(enabled, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn set_live_level(v: f32) {
    live_level_cell().store(v.clamp(0.0, 2.5).to_bits(), std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn set_live_floor(v: f32) {
    live_floor_cell().store(v.clamp(0.0, 2.0).to_bits(), std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn set_live_air(v: f32) {
    live_air_cell().store(v.clamp(0.0, 2.0).to_bits(), std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn set_live_reflect(v: f32) {
    live_reflect_cell().store(v.clamp(0.0, 4.0).to_bits(), std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn set_live_shade(v: f32) {
    live_shade_strength_cell().store(v.clamp(0.0, 3.0).to_bits(), std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn reset_live() {
    set_live_enabled(initial_set() != Set::Off);
    let lvl = match initial_set() {
        Set::Off => 0.8,
        Set::Estimate(v) | Set::Constant(v) => v,
    };
    set_live_level(lvl);
    set_live_floor(initial_floor());
    set_live_air(initial_air());
    set_live_reflect(initial_reflect());
    set_live_shade(initial_shade()[0]);
}

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=17, b0), DescriptorTable(SRV(t0)), DescriptorTable(UAV(u0)), UAV(u1), UAV(u2), UAV(u3)"
#define CX 64
#define CY 36
#define CELLS (CX * CY)
#define PX 160
#define PY 90
cbuffer Set : register(b0) {
    float level; float constant; float strength; float radius;
    float near; float tan_y; uint width; uint height;
    float follow; float most; float air; uint probe;
    float jump; float fresh; float dt; float least;
    float floor_level;
};
Texture2D<float> depth : register(t0);
// Cells: the light they send out (then, at CELLS, the slow mean), from
// CELLS + 1 on where they are.
RWStructuredBuffer<float4> cells : register(u1);
// Three a point: red, green and blue, each a mean and a direction.
RWStructuredBuffer<float4> points : register(u2);
// For the light probe (`crate::lightprobe`): sampled pixels, and the sums of
// what the title's resolve left, what was found and what was written.
RWByteAddressBuffer stats : register(u3);
static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);

// The point seen at a texel, in metres from the eye (x right, y up, z away).
float3 seen(int2 p, float2 size) {
    float d = depth.Load(int3(clamp(p, int2(0, 0), int2(size) - 1), 0));
    float z = min(near / max(d, 1e-7), 1000.0);
    float2 ndc = (float2(p) + 0.5) / size * 2.0 - 1.0;
    return float3(ndc.x * tan_y * size.x / size.y * z, -ndc.y * tan_y * z, z);
}

#ifdef KEEP
RWTexture2D<float3> radiance : register(u0);
[RootSignature(RS)]
[numthreads(8, 4, 1)]
void keep(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    radiance.GetDimensions(w, h);
    float3 sum = 0;
    for (uint y = 0; y < 5; y++) for (uint x = 0; x < 5; x++) {
        uint2 p = uint2((float2(at.xy) + (float2(x, y) + 0.5) / 5.0) * float2(w, h) / float2(CX, CY));
        float3 c = max(radiance[p], 0.0);
        c = any(isnan(c)) || any(isinf(c)) ? 0.0 : c;
        // Lamps and glints count, but not for everything.
        sum += c / max(1.0, dot(c, LUMA) / 20.0);
    }
    cells[at.y * CX + at.x] = float4(sum / 25.0, 1.0);
}
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void mean() {
    float3 sum = 0;
    for (uint i = 0; i < CELLS; i++) sum += cells[i].rgb;
    float4 was = cells[CELLS];
    float3 now = sum / CELLS;
    // (`jump` > 0: a change of more than that factor either way is
    // followed at once, as a new room is.)
    float a = max(dot(now, LUMA), 1e-5), b = max(dot(was.rgb, LUMA), 1e-5);
    bool jumped = jump > 0.0 && max(a / b, b / a) > jump;
    // Its fourth part: seconds since the light around last jumped (from
    // 0.001; 0: nothing kept yet).
    float age = was.a > 0.0 && !jumped ? was.a + dt : 0.001;
    cells[CELLS] = float4(was.a > 0.0 ? lerp(was.rgb, now, jumped ? 1.0 : follow) : now, age);
}
#endif

#ifdef PLACE
[RootSignature(RS)]
[numthreads(8, 4, 1)]
void place(uint3 at : SV_DispatchThreadID) {
    float2 size = float2(width, height);
    float3 p = seen(int2((float2(at.xy) + 0.5) * size / float2(CX, CY)), size);
    cells[CELLS + 1 + at.y * CX + at.x] = float4(p, p.z * p.z);
}
#endif

#ifdef GATHER
[RootSignature(RS)]
[numthreads(8, 2, 1)]
void gather(uint3 at : SV_DispatchThreadID) {
    float2 size = float2(width, height);
    float3 p = seen(int2((float2(at.xy) + 0.5) * size / float2(PX, PY)), size);
    float r2 = 0.25 + 0.0025 * p.z * p.z;
    float whole = 0;
    float3 toward = 0, light = 0, red = 0, green = 0, blue = 0;
    for (uint i = 0; i < CELLS; i++) {
        float4 c = cells[CELLS + 1 + i];
        float3 L = cells[i].rgb;
        float3 d = c.xyz - p;
        float dd = dot(d, d);
        float w = c.w / (dd + r2);
        float3 dir = d / sqrt(dd + 0.25 * r2);
        whole += w;
        toward += w * dir;
        light += w * L;
        red += w * L.r * dir;
        green += w * L.g * dir;
        blue += w * L.b * dir;
    }
    whole = max(whole, 1e-6);
    light /= whole;
    toward /= whole;
    uint at0 = (at.y * PX + at.x) * 3;
    points[at0] = float4(red / whole - light.r * toward, light.r);
    points[at0 + 1] = float4(green / whole - light.g * toward, light.g);
    points[at0 + 2] = float4(blue / whole - light.b * toward, light.b);
}
#endif

#ifdef AIR
RWTexture3D<float3> scattered : register(u0);
// No more than a multiple of the light around: of the room as the last
// seconds showed it, and of the surface seen in this direction (towards a
// window the air outside may be as bright as the sky is).
[RootSignature(RS)]
[numthreads(8, 8, 2)]
void clear_air(uint3 at : SV_DispatchThreadID) {
    uint w, h, d;
    scattered.GetDimensions(w, h, d);
    if (at.x >= w || at.y >= h || at.z >= d) return;
    float room_luma = dot(cells[CELLS].rgb, LUMA);
    float indoor = 1.0 - smoothstep(0.25, 0.70, room_luma);
    if (indoor <= 0.01) return;
    uint2 q = min(uint2((float2(at.xy) + 0.5) / float2(w, h) * float2(PX, PY)), uint2(PX - 1, PY - 1));
    uint at0 = (q.y * PX + q.x) * 3;
    float3 seen_there = float3(points[at0].w, points[at0 + 1].w, points[at0 + 2].w);
    float far = float(at.z) / float(d);
    float cap = air * lerp(room_luma, dot(seen_there, LUMA), far);
    float3 c = scattered[at];
    float has = dot(c, LUMA);
    if (has > cap) scattered[at] = lerp(c, c * (cap / has), indoor);
}
#endif

#if defined(RAISE) || defined(HOLD) || defined(REFLECT_HISTORY)
RWTexture2D<uint> light : register(u0);
float3 unpack(uint v) {
    return float3(v & 511, (v >> 9) & 511, (v >> 18) & 511) * exp2(float(v >> 27) - 24.0);
}
uint pack(float3 c) {
    c = clamp(c, 0.0, 65408.0);
    float top = max(c.r, max(c.g, c.b));
    int e = clamp(int(floor(log2(max(top, 1e-9)))) + 16, 0, 31);
    float scale = exp2(float(24 - e));
    if (top * scale >= 511.5) { e = min(e + 1, 31); scale = exp2(float(24 - e)); }
    uint3 m = min(uint3(c * scale + 0.5), 511u);
    return m.r | (m.g << 9) | (m.b << 18) | (uint(e) << 27);
}
#endif

#ifdef REFLECT_HISTORY
// Indoor sky-miss reflection clamp after `CS_UpdateHistory` (`(1, 40)`):
// caps reflection luminance to `most` times the local/room ambient and shifts
// strong sky-miss spikes indoors toward the room's tint, while leaving bright
// outdoor sky/water reflections untouched.
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void hold_reflect(uint3 at : SV_DispatchThreadID) {
    if (at.x >= width || at.y >= height) return;
    int2 p = int2(at.xy);
    float3 c = unpack(light[p]);
    if (any(isnan(c)) || any(isinf(c))) { light[p] = 0; return; }
    // Only filter extreme magenta garbage (R & B bright, G near zero); never kill saturated blue water/sky.
    if (c.g < 0.25 * min(c.r, c.b) && min(c.r, c.b) > 0.05) { light[p] = 0; return; }
    float3 room = cells[CELLS].rgb;
    float room_luma = dot(room, LUMA);
    float indoor = 1.0 - smoothstep(0.25, 0.70, room_luma);
    if (indoor <= 0.01) return;
    uint2 q = min(uint2((float2(at.xy) + 0.5) / float2(width, height) * float2(PX, PY)), uint2(PX - 1, PY - 1));
    uint at0 = (q.y * PX + q.x) * 3;
    float3 local = float3(points[at0].w, points[at0 + 1].w, points[at0 + 2].w);
    float3 around;
    if (constant > 0.0) {
        around = float3(1.0, 0.98, 0.94) * constant;
    } else {
        float3 base = dot(local, LUMA) > 1e-5 ? lerp(room, local, 0.35) : room;
        around = base * level;
    }
    float around_luma = max(dot(around, LUMA), 1e-4);
    float cap = around_luma * most;
    float has = dot(c, LUMA);
    if (has > cap) {
        float3 clamped = c * (cap / has);
        // Strong spikes indoors are unoccluded outdoor sky-miss rays: shift toward the room's tint.
        float excess = saturate((has / cap - 1.0) / 3.0);
        float3 room_tint = around * (cap / around_luma);
        float3 fixed_c = lerp(clamped, room_tint, 0.65 * excess);
        light[p] = pack(lerp(c, fixed_c, indoor));
    }
}
#endif

#ifdef HOLD
// The reflections: no brighter than `most` times the light around, as the
// estimate has it at the four points about the texel (with a fifth of the
// room's slow mean), or the constant.
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void hold(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    light.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
    float room_luma = dot(cells[CELLS].rgb, LUMA);
    float indoor = 1.0 - smoothstep(0.25, 0.70, room_luma);
    if (indoor <= 0.01) return;
    float3 around = float3(1.0, 0.98, 0.94) * constant;
    if (constant <= 0.0) {
        float2 g = (float2(at.xy) + 0.5) / float2(w, h) * float2(PX, PY) - 0.5;
        int2 g0 = int2(floor(g));
        float2 f = g - float2(g0);
        around = 0;
        for (int k = 0; k < 4; k++) {
            int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(PX, PY) - 1);
            float2 b = float2(k & 1 ? f.x : 1 - f.x, k >> 1 ? f.y : 1 - f.y);
            uint at0 = (q.y * PX + q.x) * 3;
            around += b.x * b.y * float3(points[at0].w, points[at0 + 1].w, points[at0 + 2].w);
        }
        around = lerp(around, cells[CELLS].rgb, 0.2);
    }
    float top = most * dot(around, LUMA);
    float3 c = unpack(light[at.xy]);
    float has = dot(c, LUMA);
    if (has > top) light[at.xy] = pack(lerp(c, c * (top / has), indoor));
}
#endif

#ifdef RAISE
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void raise(uint3 at : SV_DispatchThreadID) {
    float2 size = float2(width, height);
    if (at.x >= width || at.y >= height) return;
    int2 p = int2(at.xy);
    float3 c = seen(p, size);
    float3 l = seen(p + int2(-1, 0), size), r = seen(p + int2(1, 0), size);
    float3 u = seen(p + int2(0, -1), size), d = seen(p + int2(0, 1), size);
    float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;
    float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? c - u : d - c;
    float3 n = normalize(cross(dy, dx) + float3(0, 0, -1e-9));
    if (dot(n, c) > 0.0) n = -n;
    // How open it is (as in upstream heuristic).
    float open = 1.0;
    float px = min(radius * size.y / (2.0 * tan_y * c.z), 128.0);
    float noise = frac(52.9829189 * frac(dot(float2(p), float2(0.06711056, 0.00583715))));
    if (strength > 0.0 && px >= 1.5 && c.z < 400.0) {
        float sum = 0.0;
        const int N = 12;
        for (int i = 0; i < N; i++) {
            float a = i * 2.399963 + noise * 6.2831853;
            float2 o = float2(cos(a), sin(a)) * (sqrt((i + 0.5) / N) * px);
            float3 v = seen(p + int2(round(o)), size) - c;
            float vv = dot(v, v);
            float over = dot(v, n) - 0.004 * c.z - 0.005;
            sum += max(over, 0.0) / sqrt(vv + 1e-6) * saturate(1.0 - vv / (radius * radius));
        }
        open = saturate(1.0 - strength * 2.0 * sum / N);
    }
    float3 found;
    if (constant > 0.0) {
        found = float3(1.0, 0.98, 0.94) * constant * open;
        light[p] = pack(found);
        return;
    }
    // Between the four points around, those at its own depth first; which
    // four is dithered a little.
    float2 g = (float2(p) + 0.5) / size * float2(PX, PY) - 0.5 + (noise - 0.5) * 0.5;
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float4 sr = 0, sg = 0, sb = 0;
    float sum = 0;
    for (int k = 0; k < 4; k++) {
        int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(PX, PY) - 1);
        float z = seen(int2((float2(q) + 0.5) * size / float2(PX, PY)), size).z;
        float2 b = float2(k & 1 ? f.x : 1 - f.x, k >> 1 ? f.y : 1 - f.y);
        float w = (b.x * b.y + 1e-3) / (0.02 + abs(z - c.z) / c.z);
        uint at0 = (q.y * PX + q.x) * 3;
        sr += w * points[at0];
        sg += w * points[at0 + 1];
        sb += w * points[at0 + 2];
        sum += w;
    }
    float3 all = float3(sr.w, sg.w, sb.w) / sum;
    found = all + 1.2 * float3(dot(sr.xyz, n), dot(sg.xyz, n), dot(sb.xyz, n)) / sum;
    found = clamp(found, 0.2 * all, 2.5 * all);
    found = lerp(found, cells[CELLS].rgb, 0.2) * level * open;
    float3 was = unpack(light[p]);
    if (any(isnan(was)) || any(isinf(was))) was = 0.0;
    // Filter extreme magenta garbage probes left by uninitialized memory on AMD,
    // without zeroing saturated blue sky/water reflections.
    if (was.g < 0.25 * min(was.r, was.b) && min(was.r, was.b) > 0.05) was = 0.0;
    float left = dot(was, LUMA);
    // Compute the upper clamp on `was` BEFORE applying `floor_level` so a
    // dark-interior floor never multiplies by `bound` (4x) to let leaked
    // outdoor sky probes wash out indoor rooms.
    float bound = fresh > 0.0 ? lerp(1.0, most, saturate(cells[CELLS].a / fresh)) : most;
    float top = max(dot(found, LUMA) * bound, 1e-6);
    float has = dot(was, LUMA);
    was *= min(1.0, top / max(has, 1e-6));
    float3 lo = found * least;
    if (floor_level > 0.0) {
        // Tint-preserving, hemisphere- & squared-AO-modulated soft lift so
        // dark interiors stay readable with rich crease contrast and no gray haze.
        float3 room = max(cells[CELLS].rgb, 1e-4);
        float3 tint = lerp(float3(1.0, 0.97, 0.92), room / max(dot(room, LUMA), 1e-4), 0.35);
        float dir_ao = (0.45 + 0.55 * saturate(n.y * 0.5 + 0.5)) * (open * open);
        float fl = floor_level * dir_ao;
        float lo_luma = dot(lo, LUMA);
        if (lo_luma < fl) {
            lo += tint * ((fl - lo_luma) / (1.0 + lo_luma / max(fl, 1e-4)));
        }
    }
    float3 written = max(was, lo);
    light[p] = pack(written);
    if (probe != 0 && (at.x & 15) == 0 && (at.y & 15) == 0) {
        uint ignored;
        stats.InterlockedAdd(0, 1, ignored);
        stats.InterlockedAdd(4, uint(min(left, 1000.0) * 256.0), ignored);
        stats.InterlockedAdd(8, uint(min(dot(found, LUMA), 1000.0) * 256.0), ignored);
        stats.InterlockedAdd(12, uint(min(dot(written, LUMA), 1000.0) * 256.0), ignored);
    }
}
#endif

#ifdef SCRUB_F3
RWTexture2D<float3> hdr3 : register(u0);
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void scrub_f3(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    hdr3.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
    float3 c = hdr3[at.xy];
    if (any(isnan(c)) || any(isinf(c))) { hdr3[at.xy] = 0; return; }
    float top = max(c.r, max(c.g, c.b));
    if (most > 0.0 && top > most) hdr3[at.xy] = c * (most / top);
}
#endif

#ifdef SCRUB_F4
RWTexture2D<float4> hdr4 : register(u0);
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void scrub_f4(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    hdr4.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
    float4 c = hdr4[at.xy];
    bool bad_rgb = any(isnan(c.rgb)) || any(isinf(c.rgb));
    bool bad_a = isnan(c.a) || isinf(c.a);
    if (!bad_rgb && !bad_a) return;
    hdr4[at.xy] = float4(bad_rgb ? float3(0, 0, 0) : c.rgb, bad_a ? 0.0 : c.a);
}
#endif

#ifdef SCRUB_F1
RWTexture2D<float> hdr1 : register(u0);
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void scrub_f1(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    hdr1.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
    float v = hdr1[at.xy];
    if (isnan(v) || isinf(v)) hdr1[at.xy] = 0.0;
}
#endif

#ifdef CLAMP_EXP
// Automatic scene-aware EV ceiling clamp + relative EV bias on PS_CalculateExposure's
// 1x1 RGBA32F output (`[multiplier = 2^EV, EV, EV, 1.0]`).
// Reads `points[CELLS]` (bound to `pass.cells[CELLS]` from `mean()`) to tell
// dark indoor cutscenes/interiors (~0.01-0.30) apart from bright sunlit outdoor open
// world (~1.0-3.0): indoor cutscenes stay at `constant` (-4.0 EV), while bright
// outdoor daylight smoothly ramps to `most` (`max_ev`). Only `.r = exp2(render)`
// receives `bias_ev` while `.gb = hist` stay unbiased.
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void clamp_exp() {
    float4 e = cells[0];
    float ev = e.g;
    bool bad = isnan(ev) || isinf(ev) || isnan(e.r) || isinf(e.r) || !(e.r > 0.0);

    float4 room = points[CELLS];
    bool room_ok = (fresh > 0.5) && !any(isnan(room.rgb)) && !any(isinf(room.rgb)) && (room.a > 0.0);
    float room_luma = room_ok ? dot(room.rgb, LUMA) : 0.0;

    float outdoor = smoothstep(0.30, 1.10, room_luma);
    float eff_most = lerp(constant, most, outdoor);
    float hist = bad ? eff_most : clamp(ev, -14.0, eff_most);
    float render = clamp(hist + level * outdoor, -14.0, eff_most);
    if (bad || hist != ev || render != ev) {
        cells[0] = float4(exp2(render), hist, hist, 1.0);
    }
}
#endif
"#;

/// Bytes of the cells' buffer and of the points'.
const CELLS: u64 = 64 * 36;
const CELL_BYTES: u64 = (2 * CELLS + 1) * 16;
const POINT_BYTES: u64 = 160 * 90 * 48;
/// Where the slow mean is among the cells (float4s).
pub(crate) const CELLS_AT: u32 = CELLS as u32;

#[allow(dead_code)] // Step 3 fields (`reflect_history`, `scrub_*`, `clamp_exp`, `exp_buf`) wired in `draw.rs`.
struct Pass {
    root: ID3D12RootSignature,
    keep: ID3D12PipelineState,
    mean: ID3D12PipelineState,
    place: ID3D12PipelineState,
    gather: ID3D12PipelineState,
    raise: ID3D12PipelineState,
    air: ID3D12PipelineState,
    hold: ID3D12PipelineState,
    reflect_history: ID3D12PipelineState,
    scrub_f3: ID3D12PipelineState,
    scrub_f4: ID3D12PipelineState,
    scrub_f1: ID3D12PipelineState,
    clamp_exp: ID3D12PipelineState,
    cells: ID3D12Resource,
    points: ID3D12Resource,
    stats: ID3D12Resource,
    exp_buf: ID3D12Resource,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

fn make(device: &ID3D12Device, buffer: impl Fn(u64) -> Option<ID3D12Resource>) -> windows::core::Result<Pass> {
    let mut root: Option<ID3D12RootSignature> = None;
    let mut pipeline = |part: &str, entry| -> windows::core::Result<ID3D12PipelineState> {
        let code = crate::host::compile(&format!("#define {part}\n{SOURCE}"), entry, s!("cs_5_1"))?;
        // SAFETY: the root signature is inside the shader; plain creations.
        unsafe {
            if root.is_none() {
                root = Some(device.CreateRootSignature(0, &code)?);
            }
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            };
            device.CreateComputePipelineState(&desc)
        }
    };
    let keep = pipeline("KEEP", s!("keep"))?;
    let mean = pipeline("KEEP", s!("mean"))?;
    let place = pipeline("PLACE", s!("place"))?;
    let gather = pipeline("GATHER", s!("gather"))?;
    let raise = pipeline("RAISE", s!("raise"))?;
    let air = pipeline("AIR", s!("clear_air"))?;
    let hold = pipeline("HOLD", s!("hold"))?;
    let reflect_history = pipeline("REFLECT_HISTORY", s!("hold_reflect"))?;
    let scrub_f3 = pipeline("SCRUB_F3", s!("scrub_f3"))?;
    let scrub_f4 = pipeline("SCRUB_F4", s!("scrub_f4"))?;
    let scrub_f1 = pipeline("SCRUB_F1", s!("scrub_f1"))?;
    let clamp_exp = pipeline("CLAMP_EXP", s!("clamp_exp"))?;
    let made = |bytes| buffer(bytes).ok_or_else(windows::core::Error::empty);
    Ok(Pass {
        root: root.ok_or_else(windows::core::Error::empty)?,
        keep,
        mean,
        place,
        gather,
        raise,
        air,
        hold,
        reflect_history,
        scrub_f3,
        scrub_f4,
        scrub_f1,
        clamp_exp,
        cells: made(CELL_BYTES)?,
        points: made(POINT_BYTES)?,
        stats: made(256)?,
        exp_buf: made(256)?,
    })
}

fn pass() -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let host = host()?;
        make(&host.device, |bytes| host.uav_buffer(bytes))
            .inspect_err(|e| tracing::warn!(error = %e, "no stand-in for the indirect light"))
            .ok()
    })
    .as_ref()
}

/// For the replay (`--reflect`): the root signature and the pass that holds
/// the reflections, and its constants for `most` times the light around.
#[cfg(feature = "diagnostics")]
pub(crate) fn hold_pass(
    device: &ID3D12Device,
    most: f32,
) -> windows::core::Result<(ID3D12RootSignature, ID3D12PipelineState, Vec<u32>)> {
    let code = crate::host::compile(&format!("#define HOLD\n{SOURCE}"), s!("hold"), s!("cs_5_1"))?;
    // SAFETY: the root signature is inside the shader; plain creations.
    let (root, pso) = unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: code.as_ptr().cast(),
                BytecodeLength: code.len(),
            },
            ..Default::default()
        };
        let pso = device.CreateComputePipelineState(&desc)?;
        (root, pso)
    };
    let mut words = vec![0u32; 17];
    words[9] = most.to_bits();
    Ok((root, pso, words))
}

/// The probe's sums and the cells (with the slow mean), once the passes are
/// made and the stand-in is on.
pub(crate) fn probe_buffers() -> Option<(ID3D12Resource, ID3D12Resource)> {
    if !on() {
        return None;
    }
    pass().map(|p| (p.stats.clone(), p.cells.clone()))
}

fn uav_barrier(list: &ID3D12GraphicsCommandList) {
    let barrier = D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() };
    // SAFETY: an open list; the barrier names no resource.
    unsafe { list.ResourceBarrier(&[barrier]) };
}

/// Whether the light of a frame has been kept: the estimate has something
/// to begin with.
static KEPT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// What the passes read and write, as views in the heap the list has set.
pub(crate) struct Views {
    /// The image the title's program just wrote.
    pub(crate) image: D3D12_GPU_DESCRIPTOR_HANDLE,
    /// The scene's depth, for [`Role::Resolve`].
    pub(crate) depth: D3D12_GPU_DESCRIPTOR_HANDLE,
    /// The size of the image, and how many slices it has.
    pub(crate) size: [u32; 2],
    pub(crate) slices: u32,
}

/// After the title's program of that role, in `list` with the program's view
/// heap set. Replaces the list's compute root signature and pipeline; false
/// if it recorded nothing.
pub(crate) fn after(list: &HostList, role: Role, views: &Views) -> bool {
    use std::sync::atomic::Ordering;
    let Some(pass) = pass() else {
        return false;
    };
    let (level, constant) = match set() {
        Set::Off => return false,
        Set::Estimate(level) => (level, 0.0f32),
        Set::Constant(level) => (0.0, level),
    };
    if role != Role::Radiance && constant == 0.0 && !KEPT.load(Ordering::Relaxed) {
        return false;
    }
    if role == Role::Air && (constant > 0.0 || air() == 0.0) {
        return false;
    }
    if role == Role::Reflect && reflect() == 0.0 {
        return false;
    }
    static SAID: Mutex<u32> = Mutex::new(0);
    {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if *said < 4 {
            *said += 1;
            tracing::info!(?role, size = ?views.size, level, constant, "a stand-in for the indirect light");
        }
    }
    list.keep(&pass.cells);
    list.keep(&pass.points);
    list.keep(&pass.stats);
    let [strength, radius] = shade();
    let floats = [level, constant, strength, radius, 0.1, 0.45];
    let mut words = [0u32; 17];
    for (to, v) in words.iter_mut().zip(floats) {
        *to = v.to_bits();
    }
    words[6] = views.size[0];
    words[7] = views.size[1];
    words[8] = follow(role).to_bits();
    // The most the light the title left may hold, or a reflection.
    let (least, band_most) = bounds();
    let most = match role {
        Role::Reflect => reflect(),
        _ => band_most,
    };
    words[9] = most.to_bits();
    words[10] = air().to_bits();
    words[11] = u32::from(crate::lightprobe::on());
    words[12] = settle().map_or(0.0, |s| s.jump).to_bits();
    words[13] = settle().map_or(0.0, |s| s.fresh).to_bits();
    words[14] = (frame_ms(role) / 1000.0).to_bits();
    words[15] = least.to_bits();
    words[16] = floor().to_bits();
    let l = &list.list;
    // SAFETY: an open list with the heap of the views set; the title's
    // program has just used both views, so their textures are in the states
    // these views need; buffers the list keeps.
    unsafe {
        uav_barrier(l);
        l.SetComputeRootSignature(&pass.root);
        l.SetComputeRoot32BitConstants(0, 17, words.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, views.depth);
        l.SetComputeRootDescriptorTable(2, views.image);
        l.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(4, pass.points.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(5, pass.stats.GetGPUVirtualAddress());
        let run = |pso: &ID3D12PipelineState, x, y, z| {
            l.SetPipelineState(pso);
            l.Dispatch(x, y, z);
            uav_barrier(l);
        };
        match role {
            Role::Radiance => {
                run(&pass.keep, 8, 9, 1);
                run(&pass.mean, 1, 1, 1);
                KEPT.store(true, Ordering::Relaxed);
                LAST_RADIANCE_MS.store(crate::host::now_ms(), Ordering::Relaxed);
            }
            Role::Air => run(&pass.air, views.size[0].div_ceil(8), views.size[1].div_ceil(8), views.slices.div_ceil(2)),
            Role::Reflect => {
                let [w, h] = views.size;
                run(&pass.hold, w.div_ceil(8), h.div_ceil(8), 1)
            }
            Role::Resolve => {
                if constant == 0.0 {
                    run(&pass.place, 8, 9, 1);
                    run(&pass.gather, 20, 45, 1);
                }
                run(&pass.raise, views.size[0].div_ceil(8), views.size[1].div_ceil(8), 1);
            }
        }
    }
    true
}

static LAST_RADIANCE_MS: AtomicU64 = AtomicU64::new(0);

/// Clamps the final reflection pass (`CS_UpdateHistory` at `(1, 40)`) against
/// indoor sky-miss spikes using [`reflect`] (`VESPER_AMBIENT_REFLECT`) and
/// shifts strong spikes toward the room's tint.
#[allow(dead_code)]
pub(crate) fn after_reflect_history(
    list: &HostList,
    image: D3D12_GPU_DESCRIPTOR_HANDLE,
    size: [u32; 2],
) -> bool {
    if !on() || reflect() == 0.0 || size[0] == 0 || size[1] == 0 {
        return false;
    }
    let Some(pass) = pass() else {
        return false;
    };
    let (level, constant) = match set() {
        Set::Off => return false,
        Set::Estimate(level) => (level, 0.0f32),
        Set::Constant(level) => (0.0, level),
    };
    if constant == 0.0 && !KEPT.load(Ordering::Relaxed) {
        return false;
    }
    list.keep(&pass.cells);
    list.keep(&pass.points);
    list.keep(&pass.stats);
    let mut words = [0u32; 17];
    words[0] = level.to_bits();
    words[1] = constant.to_bits();
    words[6] = size[0];
    words[7] = size[1];
    words[9] = reflect().to_bits();
    let l = &list.list;
    // SAFETY: an open list with the view heap bound and `image` already in
    // UNORDERED_ACCESS state from `CS_UpdateHistory`.
    unsafe {
        uav_barrier(l);
        l.SetComputeRootSignature(&pass.root);
        l.SetComputeRoot32BitConstants(0, 17, words.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(2, image);
        l.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(4, pass.points.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(5, pass.stats.GetGPUVirtualAddress());
        l.SetPipelineState(&pass.reflect_history);
        l.Dispatch(size[0].div_ceil(8), size[1].div_ceil(8), 1);
        uav_barrier(l);
    }
    true
}

/// Dispatches the 2D HDR NaN/Inf/clamp scrub compute shader on `image`
/// WITHOUT emitting pre/post barriers (for callers that wrap a batch of
/// UAV scrubs with one pre-barrier and one post-barrier).
#[allow(dead_code)]
pub(crate) fn scrub_2d_dispatch(
    list: &HostList,
    kind: ScrubKind,
    image: D3D12_GPU_DESCRIPTOR_HANDLE,
    size: [u32; 2],
) -> bool {
    if !scrub_on() || size[0] == 0 || size[1] == 0 {
        return false;
    }
    let Some(pass) = pass() else {
        return false;
    };
    list.keep(&pass.cells);
    list.keep(&pass.points);
    list.keep(&pass.stats);
    let mut words = [0u32; 17];
    words[6] = size[0];
    words[7] = size[1];
    words[9] = hdr_cap().to_bits();
    let pso = match kind {
        ScrubKind::Float3 => &pass.scrub_f3,
        ScrubKind::Float4 => &pass.scrub_f4,
        ScrubKind::Float1 => &pass.scrub_f1,
    };
    // SAFETY: an open list with the view heap bound and `image` already in
    // UNORDERED_ACCESS state from the compute pass that just ran.
    unsafe {
        let state = list.list.raw_state();
        state.SetComputeRootSignature(&pass.root);
        state.SetComputeRoot32BitConstants(0, 17, words.as_ptr().cast(), 0);
        state.SetComputeRootDescriptorTable(2, image);
        state.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
        state.SetComputeRootUnorderedAccessView(4, pass.points.GetGPUVirtualAddress());
        state.SetComputeRootUnorderedAccessView(5, pass.stats.GetGPUVirtualAddress());
        state.SetPipelineState(pso);
        let gx = size[0].div_ceil(8);
        let gy = size[1].div_ceil(8);
        list.list.Dispatch(gx, gy, 1);
        list.ran_dispatch(windows::core::Interface::as_raw(pso) as usize, "[vesper hdr scrub]", [gx, gy, 1], &[]);
    }
    true
}

/// Scrubs NaN/Inf/negative values and hue-preservingly clamps extreme HDR
/// blowups on a 2D float UAV just written by a deferred/TAA compute pass,
/// using scoped enhanced compute barriers (coalesced through `Rec`) instead
/// of raw legacy global UAV barriers.
#[allow(dead_code)]
pub(crate) fn scrub_2d(
    list: &HostList,
    kind: ScrubKind,
    image: D3D12_GPU_DESCRIPTOR_HANDLE,
    size: [u32; 2],
) -> bool {
    if !scrub_on() || size[0] == 0 || size[1] == 0 {
        return false;
    }
    if pass().is_none() {
        return false;
    }
    let pre = D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
    };
    let post = D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        SyncAfter: D3D12_BARRIER_SYNC_ALL_SHADING,
        AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        AccessAfter: D3D12_BARRIER_ACCESS_SHADER_RESOURCE | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
    };
    let enhanced = host().is_some_and(|h| h.enhanced_barriers());
    // SAFETY: open list; falls back to a coalesced legacy UAV barrier when
    // Enhanced Barriers are unavailable.
    unsafe {
        if !(enhanced && list.list.enhanced_global(pre)) {
            list.list.barriers(&[D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                ..Default::default()
            }]);
        }
    }
    let dispatched = scrub_2d_dispatch(list, kind, image, size);
    if dispatched {
        // SAFETY: open list.
        unsafe {
            if !(enhanced && list.list.enhanced_global(post)) {
                list.list.barriers(&[D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    ..Default::default()
                }]);
            }
        }
    }
    dispatched
}

/// Scene-aware EV ceiling clamp and relative `bias_ev` on
/// `PS_CalculateExposure`'s 1x1 `RGBA32F` render target (`[2^EV, EV, EV, 1.0]`).
/// Uses `pass.cells[CELLS]` (`2304`, mean radiance from
/// `CS_CacheScreenSpaceRadiance`) so indoor cutscenes stay at `-4.0` EV while
/// bright sunlit scenes ramp to `max_ev`, applying `bias_ev` only to `.r = exp2(render)`
/// while keeping `.gb = hist` unbiased.
#[allow(dead_code)]
pub(crate) fn clamp_exposure_1x1(
    list: &HostList,
    target: &ID3D12Resource,
    max_ev: f32,
    bias_ev: f32,
) -> bool {
    if !exposure_clamp_on() {
        return false;
    }
    let Some(pass) = pass() else {
        return false;
    };
    list.keep(&pass.exp_buf);
    list.keep(&pass.cells);
    list.keep(&pass.stats);
    let indoor_most = max_ev.max(-4.0);
    let room_fresh = if KEPT.load(Ordering::Relaxed)
        && crate::host::now_ms().saturating_sub(LAST_RADIANCE_MS.load(Ordering::Relaxed)) < 2000
    {
        1.0f32
    } else {
        0.0f32
    };
    let mut words = [0u32; 17];
    words[0] = bias_ev.to_bits();
    words[1] = indoor_most.to_bits();
    words[9] = max_ev.to_bits();
    words[13] = room_fresh.to_bits();
    let tex_loc = D3D12_TEXTURE_COPY_LOCATION {
        pResource: std::mem::ManuallyDrop::new(Some(target.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    };
    let buf_loc = D3D12_TEXTURE_COPY_LOCATION {
        pResource: std::mem::ManuallyDrop::new(Some(pass.exp_buf.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32B32A32_FLOAT,
                    Width: 1,
                    Height: 1,
                    Depth: 1,
                    RowPitch: 256,
                },
            },
        },
    };
    let barrier = |res: &ID3D12Resource, before, after| D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: std::mem::ManuallyDrop::new(Some(res.clone())),
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    };
    let l = &list.list;
    // SAFETY: `target` is a 1x1 RGBA32F RTV currently in RENDER_TARGET state;
    // `pass.exp_buf` is a 256-byte default-heap UAV buffer in COMMON state.
    unsafe {
        let b1 = [
            barrier(target, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE),
            barrier(&pass.exp_buf, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST),
        ];
        l.ResourceBarrier(&b1);
        l.CopyTextureRegion(&buf_loc, 0, 0, 0, &tex_loc, None);
        let b2 = [
            barrier(&pass.exp_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        ];
        l.ResourceBarrier(&b2);
        l.SetComputeRootSignature(&pass.root);
        l.SetComputeRoot32BitConstants(0, 17, words.as_ptr().cast(), 0);
        l.SetComputeRootUnorderedAccessView(3, pass.exp_buf.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(4, pass.cells.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(5, pass.stats.GetGPUVirtualAddress());
        l.SetPipelineState(&pass.clamp_exp);
        l.Dispatch(1, 1, 1);
        let b3 = [
            barrier(&pass.exp_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
            barrier(target, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST),
        ];
        l.ResourceBarrier(&b3);
        l.CopyTextureRegion(&tex_loc, 0, 0, 0, &buf_loc, None);
        let b4 = [
            barrier(target, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_RENDER_TARGET),
            barrier(&pass.exp_buf, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON),
        ];
        l.ResourceBarrier(&b4);
        for mut b in b1.into_iter().chain(b2).chain(b3).chain(b4) {
            let t = &mut *b.Anonymous.Transition;
            std::mem::ManuallyDrop::drop(&mut t.pResource);
            std::mem::ManuallyDrop::drop(&mut b.Anonymous.Transition);
        }
        let mut tex_loc = tex_loc;
        let mut buf_loc = buf_loc;
        std::mem::ManuallyDrop::drop(&mut tex_loc.pResource);
        std::mem::ManuallyDrop::drop(&mut buf_loc.pResource);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings() {
        assert_eq!(parse(""), Set::Off);
        assert_eq!(parse("off"), Set::Off);
        assert_eq!(parse("0"), Set::Off);
        assert_eq!(parse("0.8"), Set::Estimate(0.8));
        assert_eq!(parse("constant:0.3"), Set::Constant(0.3));
        assert_eq!(parse("constant:nan"), Set::Off);
        assert_eq!(parse_reflect(""), REFLECT);
        assert_eq!(parse_reflect("off"), 0.0);
        assert_eq!(parse_reflect("0"), 0.0);
        assert_eq!(parse_reflect("1.5"), 1.5);
    }

    #[test]
    fn the_band_with_rays() {
        assert_eq!(
            parse_band("0.5,1.5"),
            Some(Band { least: 0.5, most: 1.5, level: 0.8 })
        );
        assert_eq!(
            parse_band("1,1,0.6"),
            Some(Band { least: 1.0, most: 1.0, level: 0.6 })
        );
        assert_eq!(
            parse_band("2,1"),
            Some(Band { least: 2.0, most: 2.0, level: 0.8 })
        );
        assert_eq!(
            parse_band("0.7"),
            Some(Band { least: 0.7, most: 4.0, level: 0.8 })
        );
        assert_eq!(parse_band(""), None);
        assert_eq!(parse_band("x,1"), None);
    }

    #[test]
    fn roles_by_name() {
        assert_eq!(role(b"..CS_ScreenProbes_TemporalResolve_a911b49c_Wrapped.."), Some(Role::Resolve));
        assert_eq!(role(b"..CS_CacheScreenSpaceRadiance_eed2fc35.."), Some(Role::Radiance));
        assert_eq!(role(b"CS_AccumulateLocalLightInscatteringVolume_7e2f5eef"), Some(Role::Air));
        let opaque = b"CS_TemporalResolve2_Opaque_FrameStatistics_357e0818";
        assert_eq!(role(opaque), Some(Role::Reflect));
        assert_eq!(role(b"CS_TemporalResolve1_Alpha_68979fba"), Some(Role::Reflect));
        assert_eq!(role(b"CS_TemporalResolve"), None);
        assert!(is_reflect_history(b"..CS_UpdateHistory_3c1d.."));
        assert!(!is_reflect_history(b"..CS_TemporalResolve.."));
    }

    #[test]
    fn scrub_hdr_roles_by_name() {
        use hdr::Role;
        assert_eq!(hdr::role(b"..CS_ApplyCombinedDeferred_1e5750b4.."), Some(Role::ScrubHdr));
        assert_eq!(hdr::role(b"..CS_SceneColorTemporalResolve_abcd1234.."), Some(Role::ScrubHdr));
        assert_eq!(hdr::role(b"..CS_TAA2_Resolve_12345678.."), Some(Role::ScrubHdr));
        assert_eq!(hdr::role(b"..CS_BloomDownsampleKaris_d9c717d8.."), None);
        assert_eq!(hdr::role(b"..CS_ComputeLuminanceBilateralGrid_00112233.."), None);
        assert_eq!(hdr::role(b"..CS_TransmissionVolumetrics_Tiled_5dc3b259.."), None);
        assert_eq!(hdr::role(b"CS_TemporalResolve"), None);
        assert!(!scrub_on());
        assert_eq!(hdr_cap(), 256.0);
        assert!(exposure_clamp_on());
    }

    /// The passes compile with the system's compiler and the host takes them.
    #[test]
    fn the_passes_build() {
        let Some(host) = host() else {
            return;
        };
        make(&host.device, |bytes| host.uav_buffer(bytes)).expect("the passes");
    }
}
