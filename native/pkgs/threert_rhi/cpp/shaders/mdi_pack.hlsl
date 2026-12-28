// Phase 11.2: GPU-Driven ExecuteIndirect Multi-Draw-Indirect (MDI) Argument Compaction
// Compacts non-empty meshlet and indexed draw buckets into contiguous per-PSO ExecuteIndirect
// streams with embedded 32-bit root constant (draw_mesh_id) + atomic draw counts.
// Dual-compiled via DXC (-WX -O3) to DXIL and Vulkan 1.3 SPIR-V.

struct MdiPackPush {
    uint entry_count;
    uint bucket_stride;
    uint pad0;
    uint pad1;
};
#ifdef __spirv__
[[vk::push_constant]] MdiPackPush pack_push;
#else
ConstantBuffer<MdiPackPush> pack_push : register(b0);
#endif

struct DispatchMeshArgsIn {
    uint gx;
    uint gy;
    uint gz;
};

struct MdiMeshletCmdOut {
    uint draw_mesh_id;
    uint gx;
    uint gy;
    uint gz;
};

struct DrawIndexedArgsIn {
    uint index_count;
    uint instance_count;
    uint first_index;
    int  base_vertex;
    uint start_instance;
};

struct MdiDrawIndexedCmdOut {
    uint draw_mesh_id;
    uint index_count;
    uint instance_count;
    uint first_index;
    int  base_vertex;
    uint start_instance;
};

StructuredBuffer<uint2>                mdi_entries_in   : register(t0);
StructuredBuffer<DispatchMeshArgsIn>   meshlet_args_in  : register(t1);
RWStructuredBuffer<MdiMeshletCmdOut>   mdi_meshlet_out  : register(u0);
RWStructuredBuffer<uint>               mdi_counts_out   : register(u1);

[numthreads(64, 1, 1)]
void cs_mdi_pack_meshlet(uint3 dtid : SV_DispatchThreadID) {
    uint idx = dtid.x;
    if (idx >= pack_push.entry_count) return;
    uint2 ent = mdi_entries_in[idx];
    uint mid = ent.x;
    uint bkt = ent.y;
    DispatchMeshArgsIn a = meshlet_args_in[mid];
    if (a.gx == 0u || a.gy == 0u || a.gz == 0u) return;

    uint dst = 0u;
    InterlockedAdd(mdi_counts_out[bkt], 1u, dst);
    if (dst < pack_push.bucket_stride) {
        MdiMeshletCmdOut o;
        o.draw_mesh_id = mid;
        o.gx = a.gx;
        o.gy = a.gy;
        o.gz = a.gz;
        mdi_meshlet_out[bkt * pack_push.bucket_stride + dst] = o;
    }
}

StructuredBuffer<DrawIndexedArgsIn>    indexed_args_in  : register(t2);
RWStructuredBuffer<MdiDrawIndexedCmdOut> mdi_indexed_out : register(u2);

[numthreads(64, 1, 1)]
void cs_mdi_pack_indexed(uint3 dtid : SV_DispatchThreadID) {
    uint idx = dtid.x;
    if (idx >= pack_push.entry_count) return;
    uint2 ent = mdi_entries_in[idx];
    uint mid = ent.x;
    uint bkt = ent.y;
    DrawIndexedArgsIn a = indexed_args_in[mid];
    if (a.index_count == 0u || a.instance_count == 0u) return;

    uint dst = 0u;
    InterlockedAdd(mdi_counts_out[bkt], 1u, dst);
    if (dst < pack_push.bucket_stride) {
        MdiDrawIndexedCmdOut o;
        o.draw_mesh_id   = mid;
        o.index_count    = a.index_count;
        o.instance_count = a.instance_count;
        o.first_index    = a.first_index;
        o.base_vertex    = a.base_vertex;
        o.start_instance = a.start_instance;
        mdi_indexed_out[bkt * pack_push.bucket_stride + dst] = o;
    }
}
