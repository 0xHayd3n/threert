// Weighted blended order-independent transparency (McGuire & Bavoil, 2013).
// Feed straight RGB, coverage alpha and normalized depth into oitOutput.
export const OIT_WEIGHT_WGSL = /* wgsl */ `
struct OitOutput {
  @location(0) accum: vec4f,
  @location(1) reveal: f32,
}

fn oitWeight(depthZ: f32, alpha: f32, reversedDepth: bool) -> f32 {
  let linearZ = clamp(select(depthZ, 1.0 - depthZ, reversedDepth), 0.0, 1.0);
  return clamp(alpha * max(1e-2, 3e3 * pow(1.0 - linearZ, 3.0)), 1e-2, 3e3);
}

fn oitOutput(color: vec3f, alpha: f32, depthZ: f32, reversedDepth: bool) -> OitOutput {
  let w = oitWeight(depthZ, alpha, reversedDepth);
  return OitOutput(vec4f(color.rgb * alpha, alpha) * w, alpha);
}`;

// MRT 0 sums weighted, premultiplied fragments. MRT 1 stores the product
// of (1 - alpha); the fragment's scalar alpha arrives in red, not in .a.
export const OIT_BLEND_STATES = [
  {
    format: 'rgba16float',
    blend: {
      color: { operation: 'add', srcFactor: 'one', dstFactor: 'one' },
      alpha: { operation: 'add', srcFactor: 'one', dstFactor: 'one' }
    }
  },
  {
    format: 'r8unorm',
    blend: {
      color: { operation: 'add', srcFactor: 'zero', dstFactor: 'one-minus-src' },
      alpha: { operation: 'add', srcFactor: 'zero', dstFactor: 'one-minus-src' }
    }
  }
];

export const OIT_COMPOSITE_WGSL = /* wgsl */ `
@group(0) @binding(0) var accumTex: texture_2d<f32>;
@group(0) @binding(1) var revealTex: texture_2d<f32>;

@vertex fn vs(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
  let corner = vec2f(vec2u((index << 1u) & 2u, index & 2u));
  return vec4f(corner * 2.0 - vec2f(1.0), 0.0, 1.0);
}

@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let pixel = vec2i(pos.xy);
  let accum = textureLoad(accumTex, pixel, 0);
  let reveal = textureLoad(revealTex, pixel, 0).r;
  // Output a straight average. The src-alpha blend premultiplies it exactly once.
  return vec4f(accum.rgb / max(accum.a, 1e-4), 1.0 - reveal);
}`;

function createCompositePipeline(device, format) {
  const module = device.createShaderModule({ label: 'oit-composite', code: OIT_COMPOSITE_WGSL });
  return device.createRenderPipeline({
    label: 'oit-composite', layout: 'auto',
    vertex: { module, entryPoint: 'vs' },
    fragment: {
      module, entryPoint: 'fs',
      targets: [{
        format,
        blend: {
          color: { operation: 'add', srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' },
          alpha: { operation: 'add', srcFactor: 'one', dstFactor: 'one-minus-src-alpha' }
        }
      }]
    }
  });
}

export class WebGpuOitSystem {
  static enable(renderer, options) { return renderer.oit = new this(renderer.device, options); }
  _blendStates = OIT_BLEND_STATES;
  _fragment(reverse) {
    return `${OIT_WEIGHT_WGSL}
@fragment fn fsOit(i: Surface, @builtin(front_facing) front: bool) -> OitOutput {
  let color = shade(i,front).hdr;
  return oitOutput(color.rgb,saturate(color.a),i.clip.z,${reverse});
}`;
  }
  constructor(device, { format = 'rgba16float' } = {}) {
    this.device = device;
    this.format = format;
    this.depthCompare = 'less-equal';
    this.width = this.height = 0;
    this.accumTex = this.revealTex = this.accumView = this.revealView = null;
    this.compositePipeline = this.compositeBindGroup = null;
  }

  ensureTargets(width, height) {
    if (!(Number.isInteger(width) && width > 0 && Number.isInteger(height) && height > 0)) {
      throw new RangeError('OIT requires positive integer dimensions');
    }
    if (width === this.width && height === this.height) return;
    const device = this.device;
    this.compositePipeline ??= createCompositePipeline(device, this.format);
    const size = [width, height];
    const usage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
    // Construct a complete replacement before retiring the previous pair.
    const accumTex = device.createTexture({ label: 'oit-accum', format: OIT_BLEND_STATES[0].format, size, usage });
    let revealTex, accumView, revealView, group;
    try {
      revealTex = device.createTexture({ label: 'oit-reveal', format: OIT_BLEND_STATES[1].format, size, usage });
      accumView = accumTex.createView();
      revealView = revealTex.createView();
      group = device.createBindGroup({
        label: 'oit-composite', layout: this.compositePipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: accumView }, { binding: 1, resource: revealView }]
      });
    } catch (error) {
      accumTex.destroy();
      revealTex?.destroy();
      throw error;
    }
    this.accumTex?.destroy();
    this.revealTex?.destroy();
    this.width = width;
    this.height = height;
    this.accumTex = accumTex;
    this.revealTex = revealTex;
    this.accumView = accumView;
    this.revealView = revealView;
    this.compositeBindGroup = group;
  }

  /** Caller binds a matching, non-depth-writing pipeline, draws, then ends the pass. */
  beginTransparentPass(encoder, depthView, reversedDepth = false) {
    if (!this.accumView) throw new Error('Call ensureTargets before the OIT pass');
    // WebGPU puts the comparison on the draw pipeline, not the pass descriptor.
    this.depthCompare = reversedDepth ? 'greater-equal' : 'less-equal';
    return encoder.beginRenderPass({
      label: 'oit-transparent',
      colorAttachments: [
        { view: this.accumView, loadOp: 'clear', clearValue: [0, 0, 0, 0], storeOp: 'store' },
        { view: this.revealView, loadOp: 'clear', clearValue: [1, 1, 1, 1], storeOp: 'store' }
      ],
      depthStencilAttachment: { view: depthView, depthReadOnly: true }
    });
  }

  composite(encoder, hdrView) {
    if (!this.compositeBindGroup) throw new Error('Call ensureTargets before OIT composite');
    const pass = encoder.beginRenderPass({
      label: 'oit-composite',
      colorAttachments: [{ view: hdrView, loadOp: 'load', storeOp: 'store' }]
    });
    pass.setPipeline(this.compositePipeline);
    pass.setBindGroup(0, this.compositeBindGroup);
    pass.draw(3);
    pass.end();
  }

  dispose() {
    this.accumTex?.destroy();
    this.revealTex?.destroy();
    this.width = this.height = 0;
    this.accumTex = this.revealTex = this.accumView = this.revealView = null;
    // WebGPU pipelines, views and bind groups have no destroy() method.
    this.compositePipeline = this.compositeBindGroup = null;
  }
}
