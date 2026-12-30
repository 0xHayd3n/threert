// Phase 4: 16K Virtual Shadow Maps (4 Directional Clipmaps x 32x32 Pages x 128x128 = 4096^2/clipmap)
// Depth-driven demand paging, static page caching, moving-entity invalidation, dirty-tile depth clear,
// per-page light-space culling, and hardware D32_FLOAT SV_ClipDistance rasterization.
// Dual-compiled via DXC (-WX -O3) to DXIL and Vulkan 1.3 SPIR-V.
#include "common.hlsli"

cbuffer SceneCB : register(b0) {
    SceneParams scene;
};

cbuffer LightingCB : register(b2) {
    LightingParams lp;
};

struct DrawPush {
    uint draw_mesh_id;
};
#ifdef __spirv__
[[vk::push_constant]] DrawPush draw_push;
#else
ConstantBuffer<DrawPush> draw_push : register(b1);
#endif

// ============================================================================
// Pass V0: Scroll & Invalidate Static Cache (32x32x4 virtual pages)
// Static cache validity, dynamic-only invalidation and deferred dirty work use PTE bits 20..22.
static const uint VSM_PTE_STATIC_VALID   = (1u << 20u);
static const uint VSM_PTE_DYN_ONLY       = (1u << 21u);
// Invalidated but not yet refreshed (not requested, or beyond the dirty budget).
static const uint VSM_PTE_PENDING        = (1u << 22u);

Texture2DArray<uint>           vsm_pt_prev    : register(t0);
StructuredBuffer<MovingSphere> moving_spheres : register(t1);
RWTexture2DArray<uint>         vsm_pt_curr    : register(u0);
RWStructuredBuffer<uint>       vsm_counters   : register(u1); // [0]=req, [1]=cached, [2]=emitted, [3]=phys_cursor, [4]=dyn_only, [5]=full_static, [6]=reservations

[numthreads(8, 8, 1)]
void cs_vsm_scroll_invalidate(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= VSM_VPAGES || dtid.y >= VSM_VPAGES || dtid.z >= VSM_CLIPMAPS) return;

    uint c = dtid.z;
    int4 sh = lp.vsm_shift_xy[c];
    if (sh.z != 0) {
        vsm_pt_curr[dtid] = 0u;
        return;
    }

    int2 src = int2(dtid.xy) + sh.xy;
    if (src.x < 0 || src.x >= int(VSM_VPAGES) || src.y < 0 || src.y >= int(VSM_VPAGES)) {
        vsm_pt_curr[dtid] = 0u;
        return;
    }

    uint prev = vsm_pt_prev[uint3(uint2(src), c)];
    if ((prev & VSM_PTE_ALLOCATED) == 0u) {
        vsm_pt_curr[dtid] = 0u;
        return;
    }

    bool split_on = (lp.lighting_flags.y & 0x80000000u) != 0u;
    uint static_bit = split_on ? (prev & VSM_PTE_STATIC_VALID) : 0u;

    // Preserve static cached physical page unless a moving entity or crater overlaps this virtual page!
    uint pte = (prev & 0x3FFu) | VSM_PTE_ALLOCATED | VSM_PTE_CACHED | static_bit;
    if ((prev & VSM_PTE_PENDING) != 0u) {
        pte = (prev & 0x3FFu) | VSM_PTE_ALLOCATED | VSM_PTE_DIRTY | static_bit | (prev & VSM_PTE_DYN_ONLY);
    }
    uint m_cnt = uint(lp.vsm_tuning.z + 0.5);
    if (m_cnt > 0u) {
        float p_min_x = float(dtid.x);
        float p_max_x = p_min_x + 1.0;
        float p_min_y = float(dtid.y);
        float p_max_y = p_min_y + 1.0;
        float inv_ext = 1.0 / max(lp.vsm_extents[c], 1.0);
        // Scale sphere radius into virtual page units (32 pages span 2 * extent)
        float rad_to_pages = float(VSM_VPAGES) * 0.5 * inv_ext;

        bool hit_dyn = false;
        bool hit_static = false;
        uint lim = min(m_cnt, 512u);
        for (uint mi = 0u; mi < lim; ++mi) {
            float4 ms = moving_spheres[mi].xyz_rad;
            bool is_crater = (ms.w < 0.0);
            float rad_w = abs(ms.w);
            float4 lc = mul_col(lp.vsm_vp[c], float4(ms.xyz, 1.0));
            float2 lndc = lc.xy / max(abs(lc.w), 1e-5);
            float2 pg = float2(lndc.x * 0.5 + 0.5, 0.5 - lndc.y * 0.5) * float(VSM_VPAGES);
            float pr = rad_w * rad_to_pages + 0.35;
            if (pg.x + pr >= p_min_x && pg.x - pr <= p_max_x &&
                pg.y + pr >= p_min_y && pg.y - pr <= p_max_y) {
                if (is_crater) {
                    hit_static = true;
                    break;
                }
                hit_dyn = true;
            }
        }
        if (hit_static) {
            pte = (prev & 0x3FFu) | VSM_PTE_ALLOCATED | VSM_PTE_DIRTY;
        } else if (hit_dyn) {
            if (split_on && static_bit != 0u) {
                pte = (prev & 0x3FFu) | VSM_PTE_ALLOCATED | VSM_PTE_STATIC_VALID | VSM_PTE_DIRTY | VSM_PTE_DYN_ONLY;
            } else {
                pte = (prev & 0x3FFu) | VSM_PTE_ALLOCATED | VSM_PTE_DIRTY;
            }
        }
    }
    if ((pte & VSM_PTE_DIRTY) != 0u) pte |= VSM_PTE_PENDING;
    vsm_pt_curr[dtid] = pte;
}

// Pass V1: Depth-Driven Page Marking (reads Z-Prepass depth_tex)
Texture2D<float> depth_tex_mark : register(t2);

void vsm_request_page(uint2 pg, uint c) {
    uint3 coord = uint3(pg, c);
    if ((vsm_pt_curr[coord] & VSM_PTE_REQUESTED) == 0u) {
        InterlockedOr(vsm_pt_curr[coord], VSM_PTE_REQUESTED);
    }
}

void vsm_mark_pixel_depth(uint2 px, uint rw, uint rh) {
    float d = depth_tex_mark.Load(int3(px, 0));
    if (d >= 0.99995 || d <= 0.0) return;

    float2 uv = (float2(px) + 0.5) / float2(float(rw), float(rh));
    float4 ndc = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
    float4 wp4 = mul_col(scene.inv_view_proj, ndc);
    if (abs(wp4.w) < 1e-6) return;
    float3 wp = wp4.xyz / wp4.w;
    float cam_dist = length(wp - scene.cam_pos.xyz);

    // Choose finest clipmap whose extent comfortably covers the pixel's world distance & bounds
    [unroll]
    for (uint c = 0u; c < VSM_CLIPMAPS; ++c) {
        if (c < 3u && cam_dist > lp.vsm_extents[c] * 1.35) continue;
        float4 lc = mul_col(lp.vsm_vp[c], float4(wp, 1.0));
        float3 lndc = lc.xyz / max(abs(lc.w), 1e-5);
        float2 suv = float2(lndc.x * 0.5 + 0.5, 0.5 - lndc.y * 0.5);
        if (suv.x > 0.008 && suv.x < 0.992 && suv.y > 0.008 && suv.y < 0.992 && lndc.z > 0.0 && lndc.z < 1.0) {
            float2 pf = suv * float(VSM_VPAGES);
            uint2 pg = min(uint2(pf), uint2(VSM_VPAGES - 1u, VSM_VPAGES - 1u));
            vsm_request_page(pg, c);

            // Dilate requests across page borders so normal-biased shadow lookup never lands in an unallocated neighbor
            float2 fp = frac(pf);
            int nx = (fp.x < 0.14) ? -1 : ((fp.x > 0.86) ? 1 : 0);
            int ny = (fp.y < 0.14) ? -1 : ((fp.y > 0.86) ? 1 : 0);
            if (nx != 0) {
                uint2 pgn = uint2(clamp(int(pg.x) + nx, 0, int(VSM_VPAGES) - 1), pg.y);
                vsm_request_page(pgn, c);
            }
            if (ny != 0) {
                uint2 pgn = uint2(pg.x, clamp(int(pg.y) + ny, 0, int(VSM_VPAGES) - 1));
                vsm_request_page(pgn, c);
            }
            if (nx != 0 && ny != 0) {
                uint2 pgn = uint2(clamp(int(pg.x) + nx, 0, int(VSM_VPAGES) - 1), clamp(int(pg.y) + ny, 0, int(VSM_VPAGES) - 1));
                vsm_request_page(pgn, c);
            }

            // Also request next coarser clipmap near borders OR distance transition for seamless blending
            float edge = min(min(suv.x, 1.0 - suv.x), min(suv.y, 1.0 - suv.y));
            if ((edge < 0.14 || cam_dist > lp.vsm_extents[c] * 1.15) && c + 1u < VSM_CLIPMAPS) {
                float4 lc2 = mul_col(lp.vsm_vp[c + 1u], float4(wp, 1.0));
                float2 s2 = float2(lc2.x / max(abs(lc2.w), 1e-5) * 0.5 + 0.5, 0.5 - lc2.y / max(abs(lc2.w), 1e-5) * 0.5);
                if (s2.x > 0.008 && s2.x < 0.992 && s2.y > 0.008 && s2.y < 0.992) {
                    uint2 pg2 = min(uint2(s2 * float(VSM_VPAGES)), uint2(VSM_VPAGES - 1u, VSM_VPAGES - 1u));
                    vsm_request_page(pg2, c + 1u);
                }
            }
            break;
        }
    }
}

[numthreads(8, 8, 1)]
void cs_vsm_mark_pages(uint3 dtid : SV_DispatchThreadID) {
    uint rw = uint(max(scene.viewport_params.x, 1.0));
    uint rh = uint(max(scene.viewport_params.y, 1.0));
    uint2 px0 = dtid.xy * 2u;
    if (px0.x >= rw || px0.y >= rh) return;
    vsm_mark_pixel_depth(px0, rw, rh);
    uint2 px1 = min(px0 + uint2(1u, 1u), uint2(rw - 1u, rh - 1u));
    vsm_mark_pixel_depth(px1, rw, rh);
}

// Pass V2: Physical Page Allocator (LRU Ring Pool + Static Cache Preservation)
RWStructuredBuffer<VsmDirtyPage> vsm_dirty_out  : register(u2);
RWStructuredBuffer<uint>         vsm_phys_owner : register(u3);

[numthreads(8, 8, 1)]
void cs_vsm_alloc_pages(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= VSM_VPAGES || dtid.y >= VSM_VPAGES || dtid.z >= VSM_CLIPMAPS) return;

    uint pte = vsm_pt_curr[dtid];
    if ((pte & VSM_PTE_REQUESTED) == 0u) return;

    uint dummy = 0u;
    InterlockedAdd(vsm_counters[0], 1u, dummy); // requested

    bool allocated = (pte & VSM_PTE_ALLOCATED) != 0u;
    bool dirty     = (pte & VSM_PTE_DIRTY) != 0u;
    bool split_on  = (lp.lighting_flags.y & 0x80000000u) != 0u;
    bool is_dyn_only = split_on && allocated && dirty &&
                       ((pte & VSM_PTE_DYN_ONLY) != 0u) &&
                       ((pte & VSM_PTE_STATIC_VALID) != 0u);
    uint phys_idx  = pte & 0x3FFu;

    uint ox = (uint(lp.vsm_shift_xy[dtid.z].w) >> 12u) & 0xFFFu;
    uint oy = uint(lp.vsm_shift_xy[dtid.z].w) & 0xFFFu;
    uint wx = (ox + dtid.x) & 0xFFFu;
    uint wy = (oy + dtid.y) & 0xFFFu;
    uint my_tag = (1u << 31u) | (dtid.z << 24u) | (wy << 12u) | wx;
    if (allocated && vsm_phys_owner[phys_idx] != my_tag) {
        allocated = false;
        is_dyn_only = false;
    }

    if (allocated && !dirty) {
        InterlockedAdd(vsm_counters[1], 1u, dummy); // static cache HIT!
        return;
    }

    // Reserve budget before allocating physical storage, but publish a dense slot
    // only on success. A failed allocation must never leave a hole in the list.
    uint ticket;
    InterlockedAdd(vsm_counters[6], 1u, ticket);
    if (ticket >= VSM_MAX_DIRTY_PAGES) {
        if (!allocated) {
            vsm_pt_curr[dtid] = 0u;
        }
        return;
    }

    if (!allocated) {
        uint cur = 0u;
        InterlockedAdd(vsm_counters[3], 1u, cur);
        // Never wrap & clobber a live cached tile mid-dispatch! Host triggers atomic reset before pool fills.
        if (cur >= VSM_PHYS_TOTAL) {
            // Saturate the cursor and return this reservation. Existing pages
            // can still refresh without consuming new physical storage.
            InterlockedMin(vsm_counters[3], VSM_PHYS_TOTAL);
            InterlockedAdd(vsm_counters[6], 0xFFFFFFFFu);
            vsm_pt_curr[dtid] = 0u;
            return;
        }
        phys_idx = cur;
        vsm_phys_owner[phys_idx] = my_tag;
        is_dyn_only = false;
    }

    uint dirty_slot;
    InterlockedAdd(vsm_counters[2], 1u, dirty_slot);
    vsm_pt_curr[dtid] = phys_idx | VSM_PTE_ALLOCATED | VSM_PTE_DIRTY | VSM_PTE_REQUESTED | (split_on ? VSM_PTE_STATIC_VALID : 0u);

    VsmDirtyPage dp;
    dp.clip_idx = dtid.z;
    dp.vx = dtid.x;
    dp.vy = dtid.y;
    dp.phys_idx = phys_idx;
    vsm_dirty_out[dirty_slot] = dp;
    if (is_dyn_only) {
        InterlockedAdd(vsm_counters[4], 1u, dummy);
    } else {
        // Static and dynamic allocations interleave. Keep a separate dense static
        // range for both clear and cull rather than taking a prefix of all pages.
        uint static_slot;
        InterlockedAdd(vsm_counters[5], 1u, static_slot);
        if (split_on) vsm_dirty_out[VSM_MAX_DIRTY_PAGES + static_slot] = dp;
    }
}

// Pass V3: Per-Page Light-Space Culling -> Disjoint Per-Mesh Indirect Pairs
struct DrawIndexedIndirectArgsVsm {
    uint index_count;
    uint instance_count;
    uint first_index;
    int  base_vertex;
    uint first_instance;
};

StructuredBuffer<InstanceData>                 vsm_instances  : register(t3);
StructuredBuffer<CullMeshMeta>              vsm_cull_metas : register(t4);
StructuredBuffer<VsmDirtyPage>                 vsm_dirty_in   : register(t5);
StructuredBuffer<uint>                         vsm_cnt_in     : register(t6);
StructuredBuffer<DrawMeta>                     vsm_draw_metas : register(t7);
StructuredBuffer<Mat4Cols>                     vsm_rast_skins : register(t8);
StructuredBuffer<VsmPageDrawPair>              vsm_rast_pairs : register(t9);
StructuredBuffer<uint>                         zpre_vis_idx   : register(t10);
StructuredBuffer<uint2>                        vsm_mesh_slices: register(t11); // x=base_pair, y=max_pairs
RWStructuredBuffer<VsmPageDrawPair>            vsm_pairs_out  : register(u4);
RWStructuredBuffer<DrawIndexedIndirectArgsVsm> vsm_ind_out    : register(u5);

RWStructuredBuffer<uint> vsm_work_args : register(u6);

// 3 x DrawIndirectArguments followed by 3 x DispatchIndirectArguments.
[numthreads(1, 1, 1)]
void cs_vsm_build_indirect_args() {
    uint dirty = min(vsm_cnt_in[2], VSM_MAX_DIRTY_PAGES);
    uint full = min(vsm_cnt_in[5], dirty);
    uint total = scene.total_instances;
    uint statics = (lp.lighting_flags.y & 0x80000000u) ? min(lp.lighting_flags.y & 0x7FFFFFFFu, total) : 0u;
    [unroll] for (uint i = 0u; i < 3u; ++i) {
        uint count = i == 0u ? full : dirty;
        uint instances = i == 0u ? statics : (i == 1u ? total - statics : total);
        vsm_work_args[4u * i + 0u] = 6u;
        vsm_work_args[4u * i + 1u] = count;
        vsm_work_args[4u * i + 2u] = 0u;
        vsm_work_args[4u * i + 3u] = 0u;
        vsm_work_args[12u + 3u * i] = count != 0u ? (instances + 63u) / 64u : 0u;
        vsm_work_args[13u + 3u * i] = 1u;
        vsm_work_args[14u + 3u * i] = 1u;
    }
}

[numthreads(64, 1, 1)]
void cs_vsm_build_draws(uint3 dtid : SV_DispatchThreadID) {
    // Phase 11.3: draw_push.draw_mesh_id encodes pass_mode: 0 = unified all, 1 = static-only, 2 = dynamic-only
    uint pass_mode = draw_push.draw_mesh_id;
    uint n_static  = lp.lighting_flags.y & 0x7FFFFFFFu;
    uint iid = (pass_mode == 2u) ? (n_static + dtid.x) : dtid.x;
    if (iid >= scene.total_instances) return;
    if (pass_mode == 1u && iid >= n_static) return;

    uint dirty_base = pass_mode == 1u ? VSM_MAX_DIRTY_PAGES : 0u;
    uint dirty_cnt = min(vsm_cnt_in[pass_mode == 1u ? 5u : 2u], VSM_MAX_DIRTY_PAGES);
    if (dirty_cnt == 0u) return;

    InstanceData inst = vsm_instances[iid];
    uint mid = uint(inst.mat_meta.z + 0.5);
    if (mid >= 16384u) return;
    if (mid == 4u && (scene.feature_flags & 16u) != 0u) return;

    DrawMeta dm = vsm_draw_metas[mid];
    if ((dm.pbr_flags & (128u | 256u | 512u | 1024u)) != 0u) return;

    CullMeshMeta cm = vsm_cull_metas[mid];
    if (cm.index_count == 0u) return;

    float3 wc = inst.m3.xyz;
    float sx = length(inst.m0.xyz);
    float sy = length(inst.m1.xyz);
    float sz = length(inst.m2.xyz);
    float wr = max(cm.bound_radius * max(sx, max(sy, sz)), 0.75);

    float2 pg_c[4];
    float  pg_r[4];
    [unroll]
    for (uint c = 0u; c < VSM_CLIPMAPS; ++c) {
        float4 lc = mul_col(lp.vsm_vp[c], float4(wc, 1.0));
        float2 lndc = lc.xy / max(abs(lc.w), 1e-5);
        pg_c[c] = float2(lndc.x * 0.5 + 0.5, 0.5 - lndc.y * 0.5) * float(VSM_VPAGES);
        pg_r[c] = wr * (float(VSM_VPAGES) * 0.5 / max(lp.vsm_extents[c], 1.0)) + 0.65;
    }

    uint2 sl = vsm_mesh_slices[mid];
    if (sl.y == 0u) return;
    for (uint di = 0u; di < dirty_cnt; ++di) {
        if (vsm_ind_out[mid].instance_count >= sl.y) break;
        VsmDirtyPage dp = vsm_dirty_in[dirty_base + di];
        float2 pc = pg_c[dp.clip_idx];
        float  pr = pg_r[dp.clip_idx];
        float x0 = float(dp.vx);
        float y0 = float(dp.vy);
        if (pc.x + pr >= x0 && pc.x - pr <= x0 + 1.0 &&
            pc.y + pr >= y0 && pc.y - pr <= y0 + 1.0) {
            uint local_idx = 0u;
            InterlockedAdd(vsm_ind_out[mid].instance_count, 1u, local_idx);
            if (local_idx < sl.y) {
                VsmPageDrawPair pair;
                pair.instance_idx = iid;
                pair.dirty_page_idx = dirty_base + di;
                vsm_pairs_out[sl.x + local_idx] = pair;
            }
        }
    }
}

// Pass V4a: Hardware D32_FLOAT Dirty-Tile Depth Clear (all dirty tiles OR static-only dirty tiles)
float4 vsm_clear_vertex(uint vid, uint dirty_index) {
    VsmDirtyPage dp = vsm_dirty_in[dirty_index];
    uint phys = dp.phys_idx & 0x3FFu;
    uint px = phys % VSM_PHYS_X;
    uint py = phys / VSM_PHYS_X;

    static const float2 kTri[6] = {
        float2(0.0, 0.0), float2(1.0, 0.0), float2(1.0, 1.0),
        float2(0.0, 0.0), float2(1.0, 1.0), float2(0.0, 1.0)
    };
    float2 q = kTri[vid % 6u];
    float nx = ((float(px) + q.x) / float(VSM_PHYS_X)) * 2.0 - 1.0;
    float ny = 1.0 - ((float(py) + q.y) / float(VSM_PHYS_Y)) * 2.0;
    return float4(nx, ny, 1.0, 1.0);
}

float4 vs_vsm_clear_tile(uint vid : SV_VertexID, uint iid : SV_InstanceID) : SV_Position {
    return vsm_clear_vertex(vid, iid);
}

float4 vs_vsm_clear_static_tile(uint vid : SV_VertexID, uint iid : SV_InstanceID) : SV_Position {
    return vsm_clear_vertex(vid, VSM_MAX_DIRTY_PAGES + iid);
}

Texture2D<float> vsm_static_copy_src : register(t12);

float ps_vsm_copy_static(float4 pos : SV_Position) : SV_Depth {
    return vsm_static_copy_src.Load(int3(int2(pos.xy), 0));
}

// Pass V4b: Hardware D32_FLOAT VSM Rasterizers with SV_ClipDistance0..3
struct VsmVertOut {
    float4 pos       : SV_Position;
    float4 clip_dist : SV_ClipDistance0;
};

VsmVertOut project_to_vsm_tile(float4 world_pos, VsmDirtyPage dp) {
    float4 lc = mul_col(lp.vsm_vp[dp.clip_idx], world_pos);
    float inv_w = 1.0 / max(abs(lc.w), 1e-6);
    float lx = lc.x * inv_w;
    float ly = lc.y * inv_w;
    float lz = lc.z * inv_w;

    float u_page = (lx * 0.5 + 0.5) * float(VSM_VPAGES) - float(dp.vx);
    float v_page = (0.5 - ly * 0.5) * float(VSM_VPAGES) - float(dp.vy);

    uint phys = dp.phys_idx & 0x3FFu;
    uint px = phys % VSM_PHYS_X;
    uint py = phys / VSM_PHYS_X;
    float atlas_x = ((float(px) + u_page) / float(VSM_PHYS_X)) * 2.0 - 1.0;
    float atlas_y = 1.0 - ((float(py) + v_page) / float(VSM_PHYS_Y)) * 2.0;

    VsmVertOut o;
    o.pos = float4(atlas_x, atlas_y, lz, 1.0);
    o.clip_dist = float4(u_page, 1.0 - u_page, v_page, 1.0 - v_page);
    return o;
}

struct VsmRigidIn {
    float3 pos    : POSITION;
    float3 normal : NORMAL;
    float2 uv     : TEXCOORD0;
};

struct VsmSkinnedIn {
    float3 pos     : POSITION;
    float3 normal  : NORMAL;
    float2 uv      : TEXCOORD0;
    uint4  joints  : BLENDINDICES;
    float4 weights : BLENDWEIGHT;
};

struct VsmPbrIn {
    float3 pos    : POSITION;
    float3 normal : NORMAL;
    float2 uv     : TEXCOORD0;
    float2 uv2    : TEXCOORD1;
    uint   color  : COLOR0;
};

VsmVertOut vs_vsm_rigid(VsmRigidIn v, uint iid : SV_InstanceID) {
    uint2 sl = vsm_mesh_slices[draw_push.draw_mesh_id];
    if (iid >= sl.y) {
        VsmVertOut d; d.pos = float4(2.0, 2.0, 2.0, 1.0); d.clip_dist = float4(-1.0, -1.0, -1.0, -1.0); return d;
    }
    VsmPageDrawPair pair = vsm_rast_pairs[sl.x + iid];
    InstanceData inst = vsm_instances[pair.instance_idx];
    Mat4Cols model = { inst.m0, inst.m1, inst.m2, inst.m3 };
    float4 world = mul_col(model, float4(v.pos, 1.0));
    return project_to_vsm_tile(world, vsm_dirty_in[pair.dirty_page_idx]);
}

VsmVertOut vs_vsm_skinned(VsmSkinnedIn v, uint iid : SV_InstanceID) {
    uint2 sl = vsm_mesh_slices[draw_push.draw_mesh_id];
    if (iid >= sl.y) {
        VsmVertOut d; d.pos = float4(2.0, 2.0, 2.0, 1.0); d.clip_dist = float4(-1.0, -1.0, -1.0, -1.0); return d;
    }
    DrawMeta dm = vsm_draw_metas[draw_push.draw_mesh_id];
    VsmPageDrawPair pair = vsm_rast_pairs[sl.x + iid];
    InstanceData inst = vsm_instances[pair.instance_idx];
    uint sb = resolve_instance_skin_base(inst, dm);
    Mat4Cols skin_m = blend_skin4(
        vsm_rast_skins[sb + min(v.joints.x, 127u)], v.weights.x,
        vsm_rast_skins[sb + min(v.joints.y, 127u)], v.weights.y,
        vsm_rast_skins[sb + min(v.joints.z, 127u)], v.weights.z,
        vsm_rast_skins[sb + min(v.joints.w, 127u)], v.weights.w
    );
    float3 local_p = mul_col(skin_m, float4(v.pos, 1.0)).xyz;
    Mat4Cols model = { inst.m0, inst.m1, inst.m2, inst.m3 };
    float4 world = mul_col(model, float4(local_p, 1.0));
    return project_to_vsm_tile(world, vsm_dirty_in[pair.dirty_page_idx]);
}

VsmVertOut vs_vsm_pbr(VsmPbrIn v, uint iid : SV_InstanceID) {
    uint2 sl = vsm_mesh_slices[draw_push.draw_mesh_id];
    if (iid >= sl.y) {
        VsmVertOut d; d.pos = float4(2.0, 2.0, 2.0, 1.0); d.clip_dist = float4(-1.0, -1.0, -1.0, -1.0); return d;
    }
    DrawMeta dm = vsm_draw_metas[draw_push.draw_mesh_id];
    VsmPageDrawPair pair = vsm_rast_pairs[sl.x + iid];
    InstanceData inst = vsm_instances[pair.instance_idx];
    Mat4Cols model = { inst.m0, inst.m1, inst.m2, inst.m3 };
    float4 world = mul_col(model, float4(v.pos, 1.0));
    if ((dm.pbr_flags & 512u) != 0u) {
        float sway_h = max(v.pos.y, 0.0) * 0.065;
        float ph = scene.time_sec * 1.85 + world.x * 0.32 + world.z * 0.25;
        world.x += sin(ph) * sway_h;
        world.z += cos(ph * 0.82 + 1.1) * sway_h * 0.72;
    }
    return project_to_vsm_tile(world, vsm_dirty_in[pair.dirty_page_idx]);
}

// Pass Z-Prepass: Ultra-Fast Depth-Only Prepass for Exact Current-Frame VSM Marking
float4 vs_zpre_rigid(VsmRigidIn v, uint iid : SV_InstanceID) : SV_Position {
    DrawMeta dm = vsm_draw_metas[draw_push.draw_mesh_id];
    bool use_gpu_cull = (scene.feature_flags & 4u) != 0u;
    uint slot_idx = dm.mesh_offset + iid;
    uint idx = use_gpu_cull ? zpre_vis_idx[slot_idx] : slot_idx;
    InstanceData inst = vsm_instances[idx];
    if ((uint(inst.mat_meta.w + 0.5) & 256u) != 0u) return float4(2.0, 2.0, 2.0, 1.0);
    Mat4Cols model = { inst.m0, inst.m1, inst.m2, inst.m3 };
    return mul_col(scene.view_proj, mul_col(model, float4(v.pos, 1.0)));
}

float4 vs_zpre_skinned(VsmSkinnedIn v, uint iid : SV_InstanceID) : SV_Position {
    DrawMeta dm = vsm_draw_metas[draw_push.draw_mesh_id];
    bool use_gpu_cull = (scene.feature_flags & 4u) != 0u;
    uint slot_idx = dm.mesh_offset + iid;
    uint idx = use_gpu_cull ? zpre_vis_idx[slot_idx] : slot_idx;
    InstanceData inst = vsm_instances[idx];
    if ((uint(inst.mat_meta.w + 0.5) & 256u) != 0u) return float4(2.0, 2.0, 2.0, 1.0);
    uint sb = resolve_instance_skin_base(inst, dm);
    Mat4Cols skin_m = blend_skin4(
        vsm_rast_skins[sb + min(v.joints.x, 127u)], v.weights.x,
        vsm_rast_skins[sb + min(v.joints.y, 127u)], v.weights.y,
        vsm_rast_skins[sb + min(v.joints.z, 127u)], v.weights.z,
        vsm_rast_skins[sb + min(v.joints.w, 127u)], v.weights.w
    );
    float3 local_p = mul_col(skin_m, float4(v.pos, 1.0)).xyz;
    Mat4Cols model = { inst.m0, inst.m1, inst.m2, inst.m3 };
    return mul_col(scene.view_proj, mul_col(model, float4(local_p, 1.0)));
}

float4 vs_zpre_pbr(VsmPbrIn v, uint iid : SV_InstanceID) : SV_Position {
    DrawMeta dm = vsm_draw_metas[draw_push.draw_mesh_id];
    bool use_gpu_cull = (scene.feature_flags & 4u) != 0u;
    uint slot_idx = dm.mesh_offset + iid;
    uint idx = use_gpu_cull ? zpre_vis_idx[slot_idx] : slot_idx;
    InstanceData inst = vsm_instances[idx];
    Mat4Cols model = { inst.m0, inst.m1, inst.m2, inst.m3 };
    float4 world = mul_col(model, float4(v.pos, 1.0));
    if ((dm.pbr_flags & 512u) != 0u) {
        float sway_h = max(v.pos.y, 0.0) * 0.065;
        float ph = scene.time_sec * 1.85 + world.x * 0.32 + world.z * 0.25;
        world.x += sin(ph) * sway_h;
        world.z += cos(ph * 0.82 + 1.1) * sway_h * 0.72;
    }
    return mul_col(scene.view_proj, world);
}
