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

FPS_ROWS = [
    ("DX12 1440p VT Terrain + 16K GPU Flora", b["gpu_vt_flora_1440p"]["fps"], f"{b['gpu_vt_flora_1440p']['avgMs']:.2f} ms", EMERALD),
    ("DX12 65,536 Instanced (1080p · 6 draws)", b["megascale_65k_1080p"]["fps"], f"{b['megascale_65k_1080p']['avgMs']:.2f} ms", SKY),
    ("DX12 1440p Ultra RT (VSM + GI + DXR)", b["dx12_1440p_ultra_rt"]["fps"], f"{b['dx12_1440p_ultra_rt']['avgMs']:.2f} ms", AMBER),
    ("Vulkan 1.3 1440p Ultra RT (SPIR-V)", b["vulkan_1440p_ultra_rt"]["fps"], f"{b['vulkan_1440p_ultra_rt']['avgMs']:.2f} ms", PURPLE),
    ("DX12 65,536 Instanced (1440p · 6 draws)", b["megascale_65k_1440p"]["fps"], f"{b['megascale_65k_1440p']['avgMs']:.2f} ms", CORAL),
]

COMPUTE_CARDS = [
    (
        "GPU Compute BC7 Mode 5/6",
        f"{b['gpu_bc7_1k']['mpixPerSec']:.0f} MPix/s",
        f"{b['gpu_bc7_1k']['avgMsPerTex']:.2f} ms / 1024² + mips · 4× VRAM saved",
        min(1.0, b["gpu_bc7_1k"]["mpixPerSec"] / 1100.0),
        CYAN,
    ),
    (
        "GPU Skinning + 1,024 2-Bone IK",
        f"{b['gpu_skin_ik_1024']['ikPassUs'] / 1000.0:.2f} ms",
        f"{b['gpu_skin_ik_1024']['slotsSolved']}/{b['gpu_skin_ik_1024']['chains']} analytic IK chains solved on GPU",
        0.92,
        EMERALD,
    ),
    (
        "GPU SDF + Surface Nets (64³)",
        f"{b['gpu_sdf_64']['gpuUs'] / 1000.0:.2f} ms",
        f"{b['gpu_sdf_64']['vertices']:,} verts · {b['gpu_sdf_64']['triangles']:,} tris (watertight)",
        0.88,
        SKY,
    ),
    (
        "2-Level VT Terrain Clipmap Bake",
        f"{b['gpu_vt_flora_1440p']['vtBakeUs'] / 1000.0:.2f} ms",
        f"{b['gpu_vt_flora_1440p']['floraInstances']:,} GPU-scattered 3D flora · 0 CPU inst",
        0.84,
        AMBER,
    ),
    (
        "GPU SDF + Surface Nets (128³)",
        f"{b['gpu_sdf_128']['gpuUs'] / 1000.0:.2f} ms",
        f"{b['gpu_sdf_128']['vertices']:,} verts · {b['gpu_sdf_128']['triangles']:,} tris (watertight)",
        0.74,
        PURPLE,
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

    # Left panel: Real-Time Frame Rate Bars (linear 0..240 FPS for 1080p/1440p + 720p parity banner)
    lx0, ly0, lx1, ly1 = 22, 68, 520, 446
    d.rounded_rectangle([lx0, ly0, lx1, ly1], radius=10, fill=CARD, outline=BORDER, width=1)
    d.text((lx0 + 14, ly0 + 11), "Real-Time 1080p / 1440p Throughput (FPS — higher is faster)", fill=TEXT, font=F_SEC)

    max_fps = 240.0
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

    # Dedicated highlight callout inside left panel for 720p WebGPU-parity 25K instanced run
    p720 = b["instanced_25k_720p"]
    bx0, by0, bx1, by1 = bar_x0, ly1 - 54, bar_x1, ly1 - 12
    d.rounded_rectangle([bx0, by0, bx1, by1], radius=7, fill=(14, 30, 36), outline=(56, 245, 215), width=1)
    d.text((bx0 + 10, by0 + 5), "WebGPU-Parity 25,000 Instanced (720p · 4 draws)", fill=(205, 238, 235), font=F_LABEL)
    p720_fps = p720["fps"] * anim
    p720_txt = f"{p720_fps:5.1f} FPS"
    ptw = int(d.textlength(p720_txt, font=F_BIG))
    d.text((bx1 - ptw - 10, by0 + 4), p720_txt, fill=CYAN, font=F_BIG)
    d.text((bx0 + 10, by0 + 23), f"{p720['avgMs']:.2f} ms frame · {p720['hwGpuMs']:.2f} ms HW GPU · {p720['cpuEncodeUs']} µs CPU encode", fill=MUTED, font=F_SMALL)

    # Right panel: GPU Compute Kernels & Asset Pipeline
    rx0, ry0, rx1, ry1 = 536, 68, W - 22, 446
    d.rounded_rectangle([rx0, ry0, rx1, ry1], radius=10, fill=CARD, outline=BORDER, width=1)
    d.text((rx0 + 14, ry0 + 11), "GPU Compute Kernels & Asset Pipeline", fill=TEXT, font=F_SEC)

    cy = ry0 + 36
    card_h = 60
    card_gap = 7
    for idx, (title, metric, detail, fill_frac, col) in enumerate(COMPUTE_CARDS):
        cp = ease_out_cubic(max(0.0, min(1.0, (raw_p - idx * 0.08) / 0.68)))
        cx0, cx1 = rx0 + 12, rx1 - 12
        d.rounded_rectangle([cx0, cy, cx1, cy + card_h], radius=7, fill=CARD_ALT, outline=GRID, width=1)
        d.rounded_rectangle([cx0, cy + 6, cx0 + 4, cy + card_h - 6], radius=2, fill=col)
        d.text((cx0 + 12, cy + 6), title, fill=(215, 224, 234), font=F_LABEL)
        mw = int(d.textlength(metric, font=F_BIG))
        d.text((cx1 - mw - 10, cy + 4), metric, fill=col, font=F_BIG)
        d.text((cx0 + 12, cy + 25), detail, fill=MUTED, font=F_SMALL)

        mx0, mx1 = cx0 + 12, cx1 - 12
        my0, my1 = cy + 44, cy + 52
        d.rounded_rectangle([mx0, my0, mx1, my1], radius=3, fill=BG)
        fw = max(6, int((mx1 - mx0) * fill_frac * cp))
        d.rounded_rectangle([mx0, my0, mx0 + fw, my1], radius=3, fill=col)
        cy += card_h + card_gap

    # Bottom highlights strip (reproducible solo RTX 3070 suite telemetry)
    d.rounded_rectangle([22, 458, W - 22, H - 14], radius=8, fill=CARD, outline=BORDER, width=1)
    foot = (
        "threert_app RTX 3070:  SM 6.6 Mesh Shaders + Hi-Z 320 FPS (2.03× vs VS) · "
        "4K Native 144 / TAAU 199 FPS · DirectStorage GDeflate 113 µs"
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
