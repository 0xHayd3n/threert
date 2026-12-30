// Phase 17: Premultiplied-Alpha Fullscreen UI Composite Pass
// Composites the dedicated HUD/UI render target (`fg_ui_tex`) onto the swapchain
// backbuffer with exact Porter-Duff Over blending when Frame Generation uses
// separate HUD-less color + UI surfaces (zero HUD ghosting on generated frames).

Texture2D<float4> fg_ui_src : register(t0);

struct UiCompositeOut {
    float4 clip_pos : SV_Position;
};

UiCompositeOut vs_ui_composite(uint vid : SV_VertexID) {
    UiCompositeOut o;
    float2 p = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? 3.0 : -1.0);
    o.clip_pos = float4(p, 0.0, 1.0);
    return o;
}

float4 fs_ui_composite(UiCompositeOut i) : SV_Target0 {
    return fg_ui_src.Load(int3(int2(i.clip_pos.xy), 0));
}
