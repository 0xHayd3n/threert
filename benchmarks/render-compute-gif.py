"""Generate an animated dark-mode head-to-head compute benchmark race GIF
directly from benchmarks/compute-results.json using Pillow + FFmpeg.
"""
import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
RESULTS = json.loads((ROOT / "benchmarks" / "compute-results.json").read_text("utf-8"))
OUT_GIF = ROOT / "docs" / "media" / "compute-benchmark-race.gif"
OUT_GIF.parent.mkdir(parents=True, exist_ok=True)

W, H = 860, 570
FPS = 20
HOLD_START = 8
RACE_FRAMES = 52
HOLD_END = 36
TOTAL_FRAMES = HOLD_START + RACE_FRAMES + HOLD_END

BG = (13, 17, 23)          # GitHub dark canvas #0d1117
CARD = (22, 27, 34)        # #161b22
BORDER = (48, 54, 61)      # #30363d
TEXT = (240, 246, 252)     # #f0f6fc
MUTED = (139, 148, 158)    # #8b949e
GRID = (36, 42, 52)

SERIES = [
    ("bloodWasm", "three.rt Blood WASM (0 unsafe)", (56, 245, 215)),
    ("rustWasm", "Rust WASM SIMD128 (unsafe)", (255, 138, 76)),
    ("assemblyScript", "AssemblyScript SIMD128", (168, 130, 255)),
    ("rattleWasm", "three.rt Rattle WASM", (88, 166, 255)),
    ("pureJs", "Pure JS (Node 22 V8)", (242, 201, 76)),
    ("threeJs", "Three.js r182 CPU", (255, 102, 130)),
    ("rustNative", "Native Rust x64", (159, 220, 134)),
]

WORKLOAD_IDS = [
    ("frustum_cull", "Frustum Cull (10k × 400)", ["bloodWasm", "rustWasm", "rattleWasm", "assemblyScript", "pureJs", "threeJs"]),
    ("mat4_batch", "4×4 Matrix Batch (8k × 100)", ["bloodWasm", "rustWasm", "assemblyScript", "rattleWasm", "threeJs", "pureJs"]),
    ("bc3_decode", "BC3/DXT5 Decode (256² × 80)", ["bloodWasm", "assemblyScript", "rustWasm", "rattleWasm", "pureJs"]),
    ("f32_to_f16", "Float32 → FP16 (262k × 80)", ["bloodWasm", "assemblyScript", "rustWasm", "threeJs", "pureJs"]),
    ("radix_sort", "LSD Radix Sort (100k × 20)", ["bloodWasm", "rustWasm", "assemblyScript", "pureJs"]),
    ("particles_soa", "SoA Particles (50k × 200)", ["bloodWasm", "assemblyScript", "rustWasm", "pureJs"]),
]

by_id = {w["id"]: w for w in RESULTS["workloads"]}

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
F_LABEL = load_font(12, bold=True)
F_MONO = load_mono(11, bold=True)
F_SMALL = load_mono(10, bold=False)

color_map = {k: col for k, _, col in SERIES}
short_map = {
    "bloodWasm": "Blood WASM",
    "rustWasm": "Rust WASM",
    "assemblyScript": "AssemblyScript",
    "rattleWasm": "Rattle WASM",
    "pureJs": "Pure JS",
    "threeJs": "Three.js r182",
    "rustNative": "Native Rust x64",
}

def ease_out_cubic(x):
    return 1.0 - (1.0 - max(0.0, min(1.0, x))) ** 3

def render_frame(frame_idx):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)

    # Header
    d.text((22, 16), "three.rt Head-to-Head Compute Throughput Race", fill=TEXT, font=F_TITLE)
    shared = [w['timings'] for w in by_id.values() if w['timings'].get('rustWasm')]
    wins = sum(t['bloodWasm'] < t['rustWasm'] for t in shared)
    top_badge = f"Blood WASM · {wins}/{len(shared)} faster vs Rust WASM"
    tbw = int(d.textlength(top_badge, font=F_SMALL)) + 16
    d.rounded_rectangle([W - 22 - tbw, 16, W - 22, 36], radius=7, fill=(18, 52, 54), outline=(56, 245, 215), width=1)
    d.text((W - 22 - tbw + 8, 20), top_badge, fill=(130, 255, 236), font=F_SMALL)
    env = RESULTS["environment"]
    sub = f"{env['cpu']} · Node {env['node']} · {env['rustc'].split('(')[0].strip()} · Three.js {env['three']}  (Higher bar = faster)"
    d.text((22, 42), sub, fill=MUTED, font=F_SUB)

    # Legend pills
    lx, ly = 22, 64
    for key, _label, col in SERIES:
        txt = short_map[key]
        d.ellipse([lx, ly + 3, lx + 9, ly + 12], fill=col)
        d.text((lx + 13, ly + 1), txt, fill=(208, 218, 230), font=F_SMALL)
        lx += int(d.textlength(txt, font=F_SMALL)) + 24

    # Animation clock: 0..1 across RACE_FRAMES
    raw_p = 0.0 if frame_idx < HOLD_START else min(1.0, (frame_idx - HOLD_START) / RACE_FRAMES)
    anim = ease_out_cubic(raw_p)

    # 2 columns x 3 rows grid of workload cards
    cols, rows = 2, 3
    pad_x, pad_y = 22, 92
    gap_x, gap_y = 14, 12
    card_w = (W - pad_x * 2 - gap_x) // cols
    card_h = (H - pad_y - 26 - gap_y * (rows - 1)) // rows

    for idx, (wid, title, keys) in enumerate(WORKLOAD_IDS):
        w = by_id[wid]
        timings = w["timings"]
        js_ms = timings["pureJs"]
        blood_ms = timings["bloodWasm"]
        cx = pad_x + (idx % cols) * (card_w + gap_x)
        cy = pad_y + (idx // cols) * (card_h + gap_y)

        d.rounded_rectangle([cx, cy, cx + card_w, cy + card_h], radius=10, fill=CARD, outline=BORDER, width=1)
        d.text((cx + 12, cy + 8), title, fill=TEXT, font=F_LABEL)

        # Speedup badge for Blood vs Rust WASM and Pure JS / Three.js
        vs_js = js_ms / blood_ms
        rust_ms = timings.get("rustWasm")
        if rust_ms:
            vs_rust = rust_ms / blood_ms
            if wid == "frustum_cull" and timings.get("threeJs"):
                badge = f"{vs_rust:.2f}× Rust · {timings['threeJs']/blood_ms:.1f}× Three"
            else:
                badge = f"{vs_rust:.2f}× Rust · {vs_js:.1f}× JS"
        else:
            badge = f"Blood {vs_js:.2f}× vs JS"
        bw = int(d.textlength(badge, font=F_SMALL)) + 12
        d.rounded_rectangle([cx + card_w - bw - 10, cy + 6, cx + card_w - 10, cy + 22], radius=6, fill=(18, 52, 54), outline=(56, 245, 215), width=1)
        d.text((cx + card_w - bw - 4, cy + 8), badge, fill=(130, 255, 236), font=F_SMALL)

        # Compute speedups normalized against pureJs (so Pure JS = 1.0x; bars grow proportional to throughput = 1/ms!)
        entries = sorted(
            [(k, timings[k]) for k in [*keys, 'rustNative'] if timings.get(k) is not None],
            key=lambda kv: kv[1],
        )
        max_thr = max(js_ms / ms for _, ms in entries)

        bar_top = cy + 28
        avail_h = card_h - 34
        row_h = min(17, max(12, avail_h // max(1, len(entries))))
        label_w = 108
        val_w = 60
        track_x = cx + label_w
        track_w = card_w - label_w - val_w - 14

        for r_i, (k, ms) in enumerate(entries):
            ry = bar_top + r_i * row_h
            col = color_map[k]
            thr = js_ms / ms
            # Racing animation: faster engines reach finish line proportionally earlier!
            # Scale fill to max_thr with smooth animation
            target_frac = thr / max_thr
            fill_frac = min(target_frac, anim * target_frac)
            d.text((cx + 12, ry + 1), short_map[k], fill=TEXT if k == "bloodWasm" else MUTED, font=F_SMALL)
            # Track background
            bh = max(7, row_h - 5)
            d.rounded_rectangle([track_x, ry + 2, track_x + track_w, ry + 2 + bh], radius=3, fill=GRID)
            fill_w = max(3, int(track_w * fill_frac))
            d.rounded_rectangle([track_x, ry + 2, track_x + fill_w, ry + 2 + bh], radius=3, fill=col)
            # Right numeric label
            val_txt = f"{ms:.2f}ms"
            d.text((track_x + track_w + 6, ry + 1), val_txt, fill=col if k == "bloodWasm" else (196, 206, 218), font=F_SMALL)

    # Footer bar
    d.text((22, H - 19), "Median ms · 9 rounds · Native Rust timed separately · Particles: 100% survival · Reproduce: npm run bench", fill=MUTED, font=F_SMALL)
    return img

tmp_dir = Path(tempfile.mkdtemp(prefix="threert-compute-gif-"))
try:
    for i in range(TOTAL_FRAMES):
        render_frame(i).save(tmp_dir / f"f{i:03d}.png")
    pal = tmp_dir / "pal.png"
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(FPS), "-i", str(tmp_dir / "f%03d.png"),
        "-vf", "palettegen=max_colors=192:stats_mode=diff", str(pal),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(FPS), "-i", str(tmp_dir / "f%03d.png"), "-i", str(pal),
        "-lavfi", "paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle", str(OUT_GIF),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"Rendered {OUT_GIF} ({OUT_GIF.stat().st_size / 1024:.0f} KB)")
finally:
    shutil.rmtree(tmp_dir, ignore_errors=True)
