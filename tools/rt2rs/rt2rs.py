#!/usr/bin/env python3
"""Lower the threers Rattle subset to Rust 2021 and build it with rustc alone."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
CRATES = HERE.parents[1] / "crates"
DEFAULT_OUT = HERE / "out"
MODES = {"exact-soft-math": "soft", "hw-math": "hw"}
WASM = "wasm32-unknown-unknown"
STANDALONE = {"eaw": "wasm_fleet.rs", "engine": "wasm_engine.rs"}

# Keep source offsets intact while looking for syntax. In particular, braces in
# doc comments, byte literals, raw strings and nested comments aren't delimiters.
NON_CODE = re.compile(
    r'//[^\n]*|/\*|(?:b|c)?r(?P<hash>\#*)".*?"(?P=hash)|"(?:[^"\\]|\\.)*"'
    r"|'(?:\\(?:x..|u\{[\da-fA-F_]+\}|.)|[^'\\])'", re.S)
COMMENT_EDGE = re.compile(r"/\*|\*/")


def mask(source):
    pieces = []
    pos = 0
    while match := NON_CODE.search(source, pos):
        end = match.end()
        if match[0] == "/*":
            depth = 1
            for edge in COMMENT_EDGE.finditer(source, end):
                depth += 1 if edge[0] == "/*" else -1
                if not depth:
                    end = edge.end()
                    break
            else:
                raise ValueError("unclosed block comment")
        pieces.extend((source[pos:match.start()], " " * (end - match.start())))
        pos = end
    return "".join(pieces) + source[pos:]


def after_block(code, opening):
    """Return the offset just past the balanced block starting at opening."""
    depth = 0
    for i in range(opening, len(code)):
        if code[i] == "{":
            depth += 1
        elif code[i] == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    raise ValueError(f"unclosed block at offset {opening}")


ATTR = re.compile(r"#!\s*\[\s*(?:dialect\s*\(\s*Rust\s*\)|targets\s*\([^)]*\))\s*\]"
                  r"|#\s*\[\s*(?:total|ghost)\s*\]")
ALLOC = re.compile(r"\balloc::global_allocator!\s*\{|\bstatic\s+HEAP\s*:\s*heap::Heap\s*=[^;]*;")
# A semicolon in an array type like [u8; 64] isn't the end of a declaration.
FUNCTION = re.compile(r"\bfn\s+(\w+)\b(?:[^;{\[]|\[[^\]]*\])*\{")
SPACE = re.compile(r"\s*")
CLAUSE = re.compile(r"\b(?:requires|ensures|decreases)\s*\{")
MAIN = re.compile(r"\bfn\s+(main)\s*\(\s*\)\s*->\s*u8\b")
LINUX = re.compile(r"\buse\s+std::os::linux::\{\s*read\s+as\s+linux_read\s*,\s*"
                   r"write\s+as\s+linux_write\s*,?\s*\}\s*;")
IO_SHIM = """mod rt2rs_io {
    use std::io::{stdin, stdout, Read, Write};

    pub fn linux_read(fd: u32, buf: &mut [u8]) -> isize {
        if fd != 0 { return -1; }
        stdin().read(buf).map_or(-1, |n| n as isize)
    }

    pub fn linux_write(fd: u32, buf: &[u8]) -> isize {
        if fd != 1 { return -1; }
        let mut out = stdout().lock();
        match out.write(buf) {
            Ok(n) if out.flush().is_ok() => n as isize,
            _ => -1,
        }
    }
}
use rt2rs_io::{linux_read, linux_write};"""
ENTRY = """
fn main() -> std::process::ExitCode {
    std::process::ExitCode::from(__rattle_main())
}
"""

# Only primitive bodies are replaced. Leave public wrappers, signatures, LUTs,
# geometry, renderer, benchmarks, and verification checks in the input crates.
# Standalone WASM modules need no JS Math imports: reuse the SIMD sqrt
# helpers from hw_math.rs, but keep scalar.rt's Horner trig functions intact.
WASM_BODIES = {
    "u8_to_f32": "b as f32",
    "u24_to_f32": "(v & 0x00ff_ffff) as f32",
    "u32_to_f64": "v as f64",
    "usize_to_f64": "v as f64",
    "usize_to_f32": "v as f32",
    "u32_to_f32": "v as f32",
    "f32_to_u8_clamped": "x as u8",
    "f32_to_usize_clamped": "(x as usize).min(max_val)",
    "soft_sqrt_f32": "if x <= 0.0 { 0.0 } else { crate::hw_math::sqrtf(x) }",
    "soft_sqrt_f64": "if x <= 0.0 { 0.0 } else { crate::hw_math::sqrt(x) }",
    "inv_sqrt_f32": "if x > 0.0 { 1.0 / crate::hw_math::sqrtf(x) } else { 0.0 }",
}
HW_BODIES = {
    **WASM_BODIES,
    "soft_sin_f64": "crate::hw_math::sin(x)",
    "soft_cos_f64": "crate::hw_math::cos(x)",
    "soft_sin_f32": "soft_sin_f64(x as f64) as f32",
    "soft_cos_f32": "soft_cos_f64(x as f64) as f32",
    "soft_tan_f32": "crate::hw_math::tan(x as f64) as f32",
    "soft_atan_f64": "crate::hw_math::atan(x)",
    "soft_atan2_f32": """if x == 0.0 || x.is_nan() {
        if y > 0.0 { FRAC_PI_2 } else if y < 0.0 { -FRAC_PI_2 } else { 0.0 }
    } else if y == 0.0 && x < 0.0 {
        PI
    } else if y.is_infinite() && x.is_infinite() {
        f32::NAN
    } else {
        crate::hw_math::atan2(y as f64, x as f64) as f32
    }""",
    "soft_asin_f32": "crate::hw_math::asin(clamp_f64(x as f64, -1.0, 1.0)) as f32",
    "soft_acos_f32": "crate::hw_math::acos(clamp_f64(x as f64, -1.0, 1.0)) as f32",
    "soft_ln_f64": "if x > 0.0 { crate::hw_math::log(x) } else { 0.0 }",
    "soft_exp_f64": """if x < -708.0 { 0.0 } else if x > 709.0 { f64::INFINITY }
    else { crate::hw_math::exp(x) }""",
    "soft_powf_f32": """if !(base > 0.0) || exp.is_nan() { 0.0 }
    else if base == 1.0 && exp.is_infinite() { f32::NAN }
    else { crate::hw_math::powf(base, exp) }""",
}


def lower_flag_loops(code):
    """Express a move-on-hit / insert-on-miss loop as disjoint Rust paths.

    Rust's borrow checker doesn't infer from a boolean that the assignment in
    BufferGeometry::set_attribute and its fallback push are mutually exclusive.
    Break from a labelled block instead; no clone, extra storage or early return.
    """
    pattern = r"\blet\s+mut\s+(\w+)\s*=\s*false\s*;(?=(?:\s*let\s+[^;{}]+;)*\s*while\b[^;{}]*\{)"
    for init in re.finditer(pattern, code):
        flag = init[1]
        start = code.index("{", init.end())
        end = after_block(code, start)
        fallback = re.match(rf"\s*if\s*!\s*{flag}\s*\{{", code[end:])
        hit = re.match(rf"\{{\s*if\b[^{{}}]+\{{[^{{}}]*?(?P<exit>\b{flag}\s*=\s*true\s*;\s*break\s*;)\s*\}}",
                       code[start:end])
        if not fallback or not hit:
            continue
        label = f"'rt2rs_{flag}"
        yield init.start(), init.end(), f"{label}: {{"
        yield start + hit.start("exit"), start + hit.end("exit"), f"break {label};"
        yield end, end + fallback.end(), ""


def lower(source, *, root=None, hardware=False, wasm32=False, bodies=HW_BODIES):
    """Translate a single source module. root is the crate name for roots only."""
    code = mask(source)
    edits = [(m.start(), m.end(), "") for m in ATTR.finditer(code)]
    edits.extend(lower_flag_loops(code))
    pos = 0
    while m := ALLOC.search(code, pos):
        pos = after_block(code, m.end() - 1) if m[0].endswith("{") else m.end()
        edits.append((m.start(), pos, ""))
    replaced = set()
    for fn in FUNCTION.finditer(code):
        name = fn[1]
        opening = fn.end() - 1
        # Contracts occur after a signature and *before* the actual body.
        clause = CLAUSE.search(code, fn.start(), fn.end())
        while clause:
            end = after_block(code, clause.end() - 1)
            edits.append((clause.start(), end, ""))
            opening = SPACE.match(code, end).end()
            clause = CLAUSE.match(code, opening)
        if code[opening:opening + 1] != "{":
            raise ValueError(f"expected body of {name} after contract")
        if hardware and name in bodies:
            end = after_block(code, opening)
            edits.append((opening + 1, end - 1, f"\n    {bodies[name]}\n"))
            replaced.add(name)
        elif wasm32 and name == "usize_to_f64":
            # Only for a 32-bit target: 2^52 is not representable as usize.
            bound = code.index("v < 4503599627370496", opening, after_block(code, opening))
            edits.append((bound, bound + 1, "(v as u64)"))
    if hardware and replaced != bodies.keys():
        raise ValueError(f"missing scalar primitives: {sorted(bodies.keys() - replaced)}")
    for m in LINUX.finditer(code):
        edits.append((m.start(), m.end(), IO_SHIM))
    if root in ("demo_scene", "verify_runner"):
        main = MAIN.search(code)
        if not main:
            raise ValueError("expected fn main() -> u8")
        edits.append((*main.span(1), "__rattle_main"))
        edits.append((len(source), len(source), ENTRY))
    if root in ("core", "verify_runner", "demo_scene"):
        # Insert after inner docs and attributes, before the first item.
        item = re.search(r"\S", ATTR.sub(lambda m: " " * len(m[0]), code))
        edits.append((item.start(), item.start(), "extern crate alloc;\n\n"))
    parts = ["#![no_std]\n"] if root in ("math", "core") else []
    pos = 0
    for start, end, replacement in sorted(edits):
        if start < pos:
            raise ValueError(f"overlapping edits at offset {start}")
        parts.extend((source[pos:start], replacement))
        pos = end
    return "".join(parts) + source[pos:]


def generate(build, mode, wasm32, *, standalone=None):
    crates = ("math", "core") if standalone else ("math", "core", "verify_runner", "demo_scene")
    for crate in crates:
        src = CRATES / crate / "src"
        dest = build / crate / "src"
        dest.mkdir(parents=True, exist_ok=True)
        files = sorted(src.rglob("*.rt"))
        root = src / ("lib.rt" if crate in ("core", "math") else "main.rt")
        if root not in files:
            raise ValueError(f"missing crate root: {root}")
        for path in files:
            relative = path.relative_to(src)
            scalar = crate == "math" and relative == Path("scalar.rt")
            try:
                text = lower(path.read_bytes().decode(), root=crate if path == root else None,
                             hardware=scalar and mode == "hw-math", wasm32=scalar and wasm32,
                             bodies=WASM_BODIES if standalone else HW_BODIES)
            except ValueError as err:
                raise ValueError(f"{path}: {err}") from err
            if crate == "math" and path == root and mode == "hw-math":
                text += "\nmod hw_math;\n"
                (dest / "hw_math.rs").write_bytes((HERE / "hw_math.rs").read_bytes())
            out = dest / relative.with_suffix(".rs")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(text.encode())  # Keep source UTF-8 and newlines on Windows too.
        print(f"{crate}: {len(files)} Rattle modules -> {dest}", flush=True)


def emit_abi(build):
    # Reuse the very same scene as the executable; don't fork the demo in Rust.
    src = (build / "demo_scene/src/main.rs").read_text(encoding="utf-8")
    code = mask(src)
    builder = next((m for m in FUNCTION.finditer(code) if m[1] == "build_demo_scene"), None)
    if not builder:
        raise ValueError("no build_demo_scene function in demo_scene/src/main.rt")
    body = src[builder.start():after_block(code, builder.end() - 1)]
    (build / "demo_builder.rs").write_text(body + "\n", encoding="utf-8")
    (build / "wasm_exports.rs").write_bytes((HERE / "wasm_exports.rs").read_bytes())


def compile_crates(out, mode, emit_wasm_abi, wasm32, *, standalone=None, no_tests=False):
    build = out / mode
    if wasm32:
        build /= WASM
    if standalone:
        build /= standalone
    generate(build, mode, wasm32, standalone=standalone)
    flags = ["rustc", "--edition", "2021", "-C", "opt-level=3", "-L", f"dependency={build}"]
    if wasm32:
        flags += ["--target", WASM, "-C", "target-feature=+simd128", "-C", "panic=abort"]
    else:
        flags += ["-C", "target-cpu=native"]

    if standalone:
        flags += ["-D", "warnings"]
        sysroot = subprocess.check_output(["rustc", "--print", "sysroot"], text=True).strip()
        for src, alias in ((HERE, "/threert/tools/rt2rs"), (out, "/threert/build"), (sysroot, "/rust")):
            flags += ["--remap-path-prefix", f"{src}={alias}"]

    def rustc(name, src, kind, output, *extra):
        cmd = flags + ["--crate-name", name, "--crate-type", kind, build / src, "-o", output, *extra]
        env = {**os.environ, "TMPDIR": str(build)}
        if os.name == "nt":
            env.update(TMP=str(build), TEMP=str(build))
        subprocess.run(cmd, check=True, env=env)
        print(f"{kind}: {output}", flush=True)

    for crate in ("math", "core"):
        name = f"threers_{crate}"
        lib = build / f"lib{name}.rlib"
        # Keep the Rattle imports and scalar signatures intact, even where
        # an imported sqrt, software-only constant or `mut` becomes unused.
        extra = ["-A", "unused_imports"]
        if crate == "math" and mode == "hw-math":
            extra.extend(["-A", "dead_code", "-A", "unused_mut"])
        rustc(name, f"{crate}/src/lib.rs", "rlib", lib, *extra)
        flags.extend(("--extern", f"{name}={lib}"))
    if standalone:
        name = f"rattle_{standalone}"
        output = out / f"{name}.wasm"
        if standalone == "engine" and out == DEFAULT_OUT:
            output = HERE.parents[1] / "wasm/threert_engine.wasm"
            output.parent.mkdir(exist_ok=True)
        if no_tests:
            flags.extend(("--cfg", "threert_no_tests"))
        rustc(name, HERE / STANDALONE[standalone], "cdylib", output,
              "-C", "lto=fat", "-C", "strip=symbols")
        print(f"{output.stat().st_size} bytes")
        return
    if not wasm32:
        for crate in ("verify_runner", "demo_scene"):
            rustc(crate, f"{crate}/src/main.rs", "bin", out / f"{crate}_rt2rs_{MODES[mode]}")
    if emit_wasm_abi or wasm32:
        emit_abi(build)
        if wasm32:
            rustc("wasm_exports", "wasm_exports.rs", "cdylib", build / "threers.wasm")
        else:
            rustc("wasm_exports", "wasm_exports.rs", "rlib", build / "libwasm_exports.rlib")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path,
                        help=f"output directory (default: {DEFAULT_OUT}, or ./out beside rt2rs.py for --eaw/--engine)")
    parser.add_argument("--math-mode", choices=MODES, help="default: exact-soft-math, or hw-math for --eaw/--engine")
    abi = parser.add_mutually_exclusive_group()
    abi.add_argument("--emit-wasm-abi", action="store_true", help="emit the WebGPU ABI and check it as a native rlib")
    for name in STANDALONE:
        abi.add_argument(f"--{name}", dest="standalone", action="store_const", const=name,
                         help=f"build the standalone wasm32 {name} module")
    parser.add_argument("--no-tests", action="store_true",
                        help="omit the four test_* exports from --engine (production only)")
    parser.add_argument("--target", choices=("native", WASM),
                        help="build a WASM cdylib instead of native binaries (requires target stdlib)")
    args = parser.parse_args()
    if args.no_tests and args.standalone != "engine":
        parser.error("--no-tests requires --engine")
    if args.standalone and args.target == "native":
        parser.error(f"--{args.standalone} requires wasm32")
    out = args.out_dir or (HERE / "out" if args.standalone else DEFAULT_OUT)
    mode = args.math_mode or ("hw-math" if args.standalone else "exact-soft-math")
    wasm32 = bool(args.standalone) or args.target == WASM
    try:
        compile_crates(out.resolve(), mode, args.emit_wasm_abi, wasm32,
                       standalone=args.standalone, no_tests=args.no_tests)
    except (ValueError, OSError) as err:
        parser.error(str(err))
    except subprocess.CalledProcessError as err:
        return err.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
