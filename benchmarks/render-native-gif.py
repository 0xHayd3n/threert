"""Generate an animated dark-mode Native DX12 / Vulkan 1.3 RHI benchmark dashboard GIF
directly from benchmarks/native-rhi-results.json using Pillow + FFmpeg.
"""
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
RESULTS = json.loads((ROOT / "benchmarks" / "native-rhi-results.json").read_text("utf-8"))
OUT_GIF = ROOT / "docs" / "media" / "native-rhi-benchmark.gif"
OUT_GIF.parent.mkdir(parents=True, exist_ok=True)

W, H = 900, 510
FPS = 20
HOLD_START = 8
RACE_FRAMES = 48
HOLD_END = 40
TOTAL_FRAMES = HOLD_START + RACE_FRAMES + HOLD_END

BG = (13, 17, 23)          # GitHub dark canvas #0d1117
CARD = (22, 27, 34)        # #161b22
CARD_ALT = (18, 23, 30)
BORDER = (48, 54, 61)      # #30363d
TEXT = (240, 246, 252)     # #f0f6fc
MUTED = (139, 148, 158)    # #8b949e
GRID = (36, 42, 52)

CYAN = (56, 245, 215)
SKY = (88, 166, 255)
AMBER = (246, 184, 72)
PURPLE = (168, 130, 255)
CORAL = (255, 138, 76)
EMERALD = (74, 222, 128)

FONT_DIRS = [
    Path(os.environ.get("WINDIR", "")) / "Fonts" if os.environ.get("WINDIR") else None,
    Path("/usr/share/fonts/truetype/dejavu"),
    Path("/System/Library/Fonts"),
]


def load_font(size, bold=False):
    names = ["segoeuib.ttf", "DejaVuSans-Bold.ttf", "consolab.ttf"] if bold else ["segoeui.ttf", "DejaVuSans.ttf", "consola.ttf"]
    for d in FONT_DIRS:
        if not d:
            continue
        for name in names:
            p = d / name
            if p.exists():
                return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def load_mono(size, bold=False):
    names = ["consolab.ttf", "DejaVuSansMono-Bold.ttf"] if bold else ["consola.ttf", "DejaVuSansMono.ttf"]
    for d in FONT_DIRS:
        if not d:
            continue
        for name in names:
            p = d / name
            if p.exists():
                return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


F_TITLE = load_font(20, bold=True)
F_SUB = load_font(12, bold=False)
F_SEC = load_font(13, bold=True)
F_LABEL = load_font(12, bold=True)
F_MONO = load_mono(11, bold=True)
F_BIG = load_mono(15, bold=True)
F_SMALL = load_mono(10, bold=False)


def ease_out_cubic(x):
    x = max(0.0, min(1.0, x))
    return 1.0 - (1.0 - x) ** 3


env = RESULTS["environment"]
b = RESULTS["benchmarks"]

def fps_row(key, label, color):
    r = b[key]
    return label, r['fps'], f"{r['wall_ms']:.2f} ms wall", color


FPS_ROWS = [
    fps_row('gpu_vt_flora_1440p', f"DX12 1440p VT + {b['gpu_vt_flora_1440p']['floraInstances']:,} flora", EMERALD),
    fps_row('megascale_65k_1080p', 'DX12 65,536 interpolated poses (1080p)', SKY),
    fps_row('dx12_1440p_ultra_rt', 'DX12 1440p Ultra RT (VSM + GI + DXR)', AMBER),
    fps_row('vulkan_1440p_ultra_rt', 'Vulkan 1.3 1440p Ultra RT (SPIR-V)', PURPLE),
    fps_row('megascale_65k_1440p', 'DX12 65,536 interpolated poses (1440p)', CORAL),
]
FPS_ROWS.sort(key=lambda row: row[1], reverse=True)


def sdf_card(dim, color):
    r = b[f'gpu_sdf_{dim}']
    if not r['watertight'] or not r['skinned']:
        raise ValueError('Unverified SDF mesh')
    return (f'SDF + Surface Nets ({dim}³)', f"{r['gpu_ms']:.3f} ms GPU",
            f"{r['vertices']:,} verts · {r['triangles']:,} tris · {r['wall_ms']:.2f} ms wall", color)

COMPUTE_CARDS = [
    (
        "BC7 Mode 5/6 submission",
        f"{b['gpu_bc7_1k']['submitMpixPerSec']:.0f} MPix/s",
        f"{b['gpu_bc7_1k']['cpu_submit_ms']:.3f} ms CPU submit / 1024² + mips",
        CYAN,
    ),
    (
        "Skinning + two-bone IK",
        f"{b['gpu_skin_ik_1024']['cpu_submit_ms']:.3f} ms CPU",
        f"{b['gpu_skin_ik_1024']['slotsSolved']:,} chains · combined dispatch recording",
        EMERALD,
    ),
    sdf_card(64, SKY),
    sdf_card(128, PURPLE),
    (
        "Terrain clipmap bake",
        f"{b['gpu_vt_flora_1440p']['vtBake']['cpu_submit_ms']:.3f} ms CPU",
        "Last bake · CPU recording, not GPU execution",
        AMBER,
    ),
]


def render_frame(frame_idx):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)

    # Header
    d.text((22, 14), "three.rt (3RT) Native DX12 & Vulkan 1.3 RHI Benchmarks", fill=TEXT, font=F_TITLE)
    sub = (
        f"{env['adapter']} ({env['vramMb']} MB) · DX12 Agility SDK {env['agilitySdk']} · SM {env['shaderModel']}"
        f" · Mesh Tier {env['meshShaderTier']} · DXR 1.1 · Vulkan 1.3 SPIR-V"
    )
    d.text((22, 41), sub, fill=MUTED, font=F_SUB)

    raw_p = 0.0 if frame_idx < HOLD_START else min(1.0, (frame_idx - HOLD_START) / RACE_FRAMES)
    anim = ease_out_cubic(raw_p)

    # Left panel: frame throughput derived from wall time.
    lx0, ly0, lx1, ly1 = 22, 68, 520, 446
    d.rounded_rectangle([lx0, ly0, lx1, ly1], radius=10, fill=CARD, outline=BORDER, width=1)
    d.text((lx0 + 14, ly0 + 11), "1080p / 1440p render throughput · wall time per frame", fill=TEXT, font=F_SEC)

    max_fps = max(240.0, 1.05 * FPS_ROWS[0][1])
    bar_x0 = lx0 + 16
    bar_x1 = lx1 - 16
    bar_span = bar_x1 - bar_x0

    # Reference vertical ticks (60, 120, 144, 200 FPS)
    chart_top = ly0 + 36
    chart_bot = ly1 - 76
    for ref in (60, 120, 144, 200):
        rx = int(bar_x0 + (ref / max_fps) * bar_span)
        d.line([(rx, chart_top), (rx, chart_bot)], fill=GRID, width=1)
        d.text((rx - 10, chart_bot + 3), f"{ref}", fill=MUTED, font=F_SMALL)
    d.text((bar_x0, chart_bot + 3), "0 FPS", fill=MUTED, font=F_SMALL)

    row_y = ly0 + 40
    row_h = 52
    for idx, (label, fps_val, ms_str, col) in enumerate(FPS_ROWS):
        row_p = ease_out_cubic(max(0.0, min(1.0, (raw_p - idx * 0.06) / 0.70)))
        d.text((bar_x0, row_y), label, fill=(215, 224, 234), font=F_LABEL)
        cur_fps = fps_val * row_p
        val_txt = f"{cur_fps:5.1f} FPS ({ms_str})"
        tw = int(d.textlength(val_txt, font=F_MONO))
        d.text((bar_x1 - tw, row_y + 1), val_txt, fill=col, font=F_MONO)

        ty0 = row_y + 20
        ty1 = ty0 + 18
        d.rounded_rectangle([bar_x0, ty0, bar_x1, ty1], radius=5, fill=CARD_ALT, outline=GRID, width=1)
        bw = max(6, int(min(1.0, cur_fps / max_fps) * bar_span))
        d.rounded_rectangle([bar_x0, ty0, bar_x0 + bw, ty1], radius=5, fill=col)
        if bw > 14:
            hi = tuple(min(255, c + 55) for c in col)
            d.line([(bar_x0 + 4, ty0 + 2), (bar_x0 + bw - 4, ty0 + 2)], fill=hi, width=1)
        row_y += row_h

    # Dedicated highlight for the verified 720p swapchain run.
    p720 = b["instanced_25k_720p"]
    bx0, by0, bx1, by1 = bar_x0, ly1 - 54, bar_x1, ly1 - 12
    d.rounded_rectangle([bx0, by0, bx1, by1], radius=7, fill=(14, 30, 36), outline=(56, 245, 215), width=1)
    d.text((bx0 + 10, by0 + 5), f"DX12 25,000 poses · 720p · {p720['verifiedFrames']} verified frames", fill=(205, 238, 235), font=F_LABEL)
    p720_fps = p720["fps"] * anim
    p720_txt = f"{p720_fps:5.1f} FPS"
    ptw = int(d.textlength(p720_txt, font=F_BIG))
    d.text((bx1 - ptw - 10, by0 + 4), p720_txt, fill=CYAN, font=F_BIG)
    d.text((bx0 + 10, by0 + 23), f"{p720['wall_ms']:.3f} ms wall · {p720['gpu_ms']:.3f} ms GPU · {p720['cpu_submit_ms']:.3f} ms CPU encode", fill=MUTED, font=F_SMALL)

    # Right panel: GPU Compute Kernels & Asset Pipeline
    rx0, ry0, rx1, ry1 = 536, 68, W - 22, 446
    d.rounded_rectangle([rx0, ry0, rx1, ry1], radius=10, fill=CARD, outline=BORDER, width=1)
    d.text((rx0 + 14, ry0 + 11), "GPU Compute Kernels & Asset Pipeline", fill=TEXT, font=F_SEC)

    cy = ry0 + 36
    card_h = 60
    card_gap = 7
    for title, metric, detail, col in COMPUTE_CARDS:
        cx0, cx1 = rx0 + 12, rx1 - 12
        d.rounded_rectangle([cx0, cy, cx1, cy + card_h], radius=7, fill=CARD_ALT, outline=GRID, width=1)
        d.rounded_rectangle([cx0, cy + 6, cx0 + 4, cy + card_h - 6], radius=2, fill=col)
        d.text((cx0 + 12, cy + 10), title, fill=(215, 224, 234), font=F_LABEL)
        mw = int(d.textlength(metric, font=F_BIG))
        d.text((cx1 - mw - 10, cy + 9), metric, fill=col, font=F_BIG)
        d.text((cx0 + 12, cy + 34), detail, fill=MUTED, font=F_SMALL)
        cy += card_h + card_gap

    # Bottom highlights strip (reproducible solo RTX 3070 suite telemetry)
    d.rounded_rectangle([22, 458, W - 22, H - 14], radius=8, fill=CARD, outline=BORDER, width=1)
    foot = (
        "Instancing: hidden DX12 swapchain · RT & terrain: offscreen · GPU: timestamps · SDF wall: incl. readback, validation and upload"
    )
    d.text((34, 469), foot, fill=(192, 206, 222), font=F_SMALL)

    return img


def main():
    tmp = Path(tempfile.mkdtemp(prefix="threert-native-gif-"))
    try:
        for i in range(TOTAL_FRAMES):
            render_frame(i).save(tmp / f"f_{i:03d}.png", compress_level=1)
        palette = tmp / "palette.png"
        subprocess.run(
            [
                "ffmpeg", "-y", "-framerate", str(FPS),
                "-i", str(tmp / "f_%03d.png"),
                "-vf", "palettegen=max_colors=128:stats_mode=diff",
                str(palette),
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-framerate", str(FPS),
                "-i", str(tmp / "f_%03d.png"),
                "-i", str(palette),
                "-lavfi", "paletteuse=dither=bayer:bayer_scale=3",
                "-loop", "0",
                str(OUT_GIF),
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        print(f"Wrote {OUT_GIF} ({OUT_GIF.stat().st_size / 1024:.1f} KB)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
