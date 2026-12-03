// The launch of one mesh draw by the card (`indirect::launch`): an amplification
// shader of ours in front of every translated mesh shader. It reads the
// title's record where the title's passes wrote it, bounds it as the clamp
// of `indirect.rs` bounds a mesh record, charges the list's budget the same
// way, and launches the mesh groups. Nothing runs between the draws: no
// pass of ours, no wait for every earlier shader write.
//
// Compiled with the Windows SDK's dxc (signed by its dxil.dll) and kept as
// decimal u32 words in `launch.rs`; a test in `pipeline::host` runs those
// bytes on the card and checks they do what this source says.

#ifndef CHECK_BUDGET
#define CHECK_BUDGET 1
#endif

// The payload every translated mesh shader declares and never reads
// (`vesper_shader::emit::mesh_payload_bytes`, 4 bytes).
struct Payload {
    uint unused;
};
groupshared Payload payload;

// `direct`: the group count of a mesh dispatch the CPU knows (the title's
// DispatchMesh), or 0xffffffff for a record the card reads at `record`.
cbuffer Launch : register(b0, space9) {
    uint direct;
};
// The record: three words, x, y, z (the console's mesh dispatches are
// one-dimensional).
ByteAddressBuffer record : register(t0, space9);
#if CHECK_BUDGET
// The list's work so far in its first word; the largest group count a
// record asked for and the groups asked in all in the next two (read back
// when the list has run, as the clamp leaves them).
RWByteAddressBuffer budget : register(u0, space9);

static const uint BUDGET = 1u << 27;
#endif
static const uint DIRECT_NONE = 0xffffffffu;

[numthreads(1, 1, 1)]
void main() {
    uint3 g = uint3(0, 0, 0);
    if (direct != DIRECT_NONE) {
        // Known on the CPU, as before: no budget, the host's limit only.
        g = uint3(min(direct, 65535u), 1u, 1u);
    } else {
        uint3 asked = record.Load3(0);
        // A record over the most a dispatch runs is a slot the title has not
        // filled (the title leaves all ones there): empty, and not counted
        // below either, matching `indirect.rs` and `indirect/batch.rs`.
        if (asked.x > 65535u) {
            asked = uint3(0, 0, 0);
        }
        g = uint3(asked.x, min(asked.y, 1u), min(asked.z, 1u));
#if CHECK_BUDGET
        uint cost = g.x * g.y * g.z * 128u;
        // As the clamp charges one record: a record that does not fit whole
        // runs empty and takes the rest of the budget. A non-atomic guard stops
        // unbounded accumulation once the budget is exhausted (avoiding u32
        // wraparound), while the common path charges in one InterlockedAdd.
        bool fit = true;
        if (cost > 0) {
            if (budget.Load(0) >= BUDGET) {
                fit = false;
            } else {
                uint before;
                budget.InterlockedAdd(0, cost, before);
                fit = (before < BUDGET) && (BUDGET - before >= cost);
            }
        }
        if (!fit) {
            g = uint3(0, 0, 0);
        }
#ifdef DIAGNOSTICS
        uint was;
        budget.InterlockedMax(4, asked.x, was);
        budget.InterlockedAdd(8, min(asked.x, 1u << 24), was);
#endif
#endif
    }
    if (g.x == 0u || g.y == 0u || g.z == 0u) {
        g = uint3(0, 0, 0);
    }
    payload.unused = 0;
    DispatchMesh(g.x, g.y, g.z, payload);
}
