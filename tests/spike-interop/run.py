"""Compile bare-metal AME operators and check native Spike results against a host reference."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess

from elftools.elf.elffile import ELFFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INT = ROOT / "examples/integer"
FP = ROOT / "examples/floating"
GUARDS = [0xfeed1212, 0xef19beef, 0x12549807, 0xde8600a9]
MAGIC = 0x414d4550
SOURCES = {"full": INT/"typed-operators.c", "i8": INT/"tail-operators.c",
           "mixed": INT/"tail-operators.c", "bf16": FP/"bf16-tail.c"}
CASES = ["scalar-gemm", "scalar-gemv", "geometry", "short", "long"] + [
    f"{family}-{op}{suffix}" for family, suffix in [
        ("full", ""), ("i8", ""), ("i8", "-update"), ("mixed", "-update"),
        ("bf16", ""), ("bf16", "-update")] for op in ("gemm", "gemv")]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def command(args, log, timeout=60, check=True):
    cmd = list(map(str, args))
    with log.parent.joinpath("commands.jsonl").open("a") as history:
        print(json.dumps(cmd), file=history)
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, timeout=timeout)
    log.write_text(p.stdout)
    if check and p.returncode:
        raise RuntimeError(f"{p.returncode}: {cmd}\n{p.stdout[-2400:]}")
    return p.returncode


def float_bits(x):
    return int.from_bytes(struct.pack(">f", x), "big")


def dataset(name, tile, rowbytes, path):
    family = name.split("-")[0]
    vector, update, fp = "gemv" in name, "update" in name, family == "bf16"
    probe = family in ("geometry", "short", "long")
    rows = tile if probe else 2 * tile if family == "full" else tile + 1
    cols = 1 if vector else tile if family == "full" or probe else tile + 2
    k = 2 * rowbytes if family == "full" else rowbytes // (2 if fp else 1) + 3
    count = rows * cols
    case_id = (CASES.index(name) + 1) << 20 | tile << 10 | rowbytes
    defines = {"TILE": tile, "ROW_BYTES": rowbytes, "ROWS": rows, "COLS": cols,
               "DEPTH": k, "VECTOR": int(vector), "CASE_ID": case_id}
    if family in ("scalar", "full") or probe:
        defines[family.upper()] = 1
    else:
        suffix = "i8_u8" if family == "mixed" else family
        defines["KERNEL"] = f"amept_{'gemv' if vector else 'gemm'}_{suffix}_tail" + ("_update" if update else "")
    a = [(i * 13 + i // k * 5 + 2) % 23 - 11 for i in range(rows * k)]
    b = [(i * 7 + i // cols * 3 + 5) % 19 - 9 for i in range(k * cols)]
    if family == "mixed":
        b = [(v * 13 + 129) % 256 for v in b]
    start = [(i * 5) % 27 - 13 for i in range(count)]
    if fp:
        a, b, start = ([x / 4 for x in a], [x / 2 for x in b], [x / 8 for x in start])
    to_bits = float_bits if fp else lambda v: v & 0xffffffff
    if family == "short":
        expected = [0] * count
    elif family == "long":
        expected = [0x8324ff00 ^ (i * 719) for i in range(count)]
    elif family == "geometry":
        expected = list(map(to_bits, start))
    else:
        expected = [to_bits((start[r*cols+c] if update else 0)
                            + sum(a[r*k+h]*b[h*cols+c] for h in range(k)))
                    for r in range(rows) for c in range(cols)]

    def csv(data):
        return ",".join(map(str, data))
    outs = [v.hex() + "f" for v in start] if fp else list(map(to_bits, start))
    lines = [f"#define {key} {val}" for key, val in defines.items()]
    if family == "long":
        lines.append("static const unsigned src_words[] = {" + csv(expected) + "};")
    elif not probe:
        for key, data, typ in (("lhs", a, "signed char"), ("rhs", b, "unsigned char" if family == "mixed" else "signed char")):
            if fp:
                typ, data = "unsigned short", [float_bits(x) >> 16 for x in data]
            lines.append(f"static const {typ} {key}[] __attribute__((aligned(64))) = {{{csv(data)}}};")
    # Keep both guard bands contiguous with C in the signature for both integer and float.
    lines += [f"struct result {{ unsigned left[4]; {'float' if fp else 'unsigned'} data[{count}]; unsigned right[4]; }};",
              "static struct result output __attribute__((section(\".case_output\"),aligned(4),used)) = {"
              + "{" + csv(GUARDS) + "},{" + csv(outs) + "},{" + csv(GUARDS[::-1]) + "}};"]
    path.write_text("\n".join(lines) + "\n")
    return dict(id=case_id, rows=rows, cols=cols, inner=k, tile=tile, row_bytes=rowbytes,
                output=expected)


def executable(elf, dis):
    """Only the instruction addresses positively disassembled in this linked test's .text."""
    with elf.open("rb") as f:
        s = ELFFile(f).get_section_by_name(".text")
        base, code = s["sh_addr"], s.data()
    words = {}
    for addr, lo, hi, name in re.findall(
            r"^\s*([0-9a-f]+):\s+([0-9a-f]{4,8})(?: ([0-9a-f]{8}))?\s+(\S+)",
            dis.read_text(), re.M):
        pc, w = int(addr, 16), int(hi+lo, 16)
        n = (len(lo) + len(hi)) // 2
        if not 0 <= pc-base < len(code) or int.from_bytes(code[pc-base:pc-base+n], "little") != w:
            raise ValueError(f"disassembly disagrees with .text at {addr}")
        words[pc] = name
    return words


def build(name, common, directory, tile, rowbytes, xlen, common_objs, ld, objdump):
    d = directory / name
    d.mkdir(parents=True, exist_ok=True)
    expected = dataset(name, tile, rowbytes, d/"dataset.h")
    save(d/"expected.json", expected)
    command([*common, "-I"+str(d), "-c", HERE/"guest.c", "-o", d/"guest.o"], d/"cc.log")
    kernel = common_objs.get(name.split("-")[0])
    elf = d/"native.elf"
    command([ld, "-m", f"elf{xlen}lriscv", "--gc-sections", "--no-relax", "-T",
             HERE/"link.ld", directory/"start.o", d/"guest.o", *([kernel] if kernel else []),
             "-o", elf], d/"link.log")
    command([objdump, "-d", "-z", "-j", ".text", elf], d/"native.dis")
    return elf, expected, executable(elf, d/"native.dis")


def inspect(words, sig, expected, name, rc):
    if len(sig) < 16 or sig[0] != MAGIC or sig[5] != expected["id"]:
        return dict(status="BAD_SIGNATURE", rc=rc)
    if sig[1] == 2:
        cause, pc, tval = (sig[i] | sig[i+1] << 32 for i in (6, 8, 10))
        return dict(status="TRAP", rc=rc, mcause=cause, mepc=hex(pc), mtval=hex(tval),
                    instruction=words.get(pc))
    if rc or sig[1] != 1 or sig[2] != 0:
        return dict(status="GUEST_ERROR", rc=rc, state=sig[1], kernel_rc=sig[2])
    target = [*GUARDS, *expected["output"], *reversed(GUARDS)]
    if sig[16:] != target:
        pos = next((i for i,(a,b) in enumerate(zip(sig[16:],target)) if a != b), None)
        return dict(status="MISMATCH", index_with_guards=pos, observed_words=len(sig[16:]),
                    expected=hex(target[pos]) if pos is not None else None,
                    observed=hex(sig[16+pos]) if pos is not None else None)
    if name == "geometry" and sig[3:5] != [expected["tile"], expected["row_bytes"]]:
        return dict(status="BAD_GEOMETRY", observed=sig[3:5])
    return dict(status="PASS", output_words=len(expected["output"]), guard_words=8)


def execute(spike, flags, elf, label, words, expected, name, directory=None):
    d = directory or elf.parent
    sigpath = d/(label+".signature")
    trace = d/(label+".trace")
    rc = command([spike, *flags, "-m16", "--instructions=2000000", "-l", "--log="+str(trace),
                  "+signature="+str(sigpath), "+signature-granularity=4", elf], d/(label+".log"),
                 check=False, timeout=25)
    sig = [int(line,16) for line in sigpath.read_text().splitlines()] if sigpath.exists() else []
    result = inspect(words, sig, expected, name, rc)
    if result["status"] == "PASS":
        pcs = {int(s,16) for s in re.findall(r"core\s+0:\s+0x([0-9a-f]+)\s+\(", trace.read_text())}
        names = {words[pc] for pc in pcs if pc in words}
        if name.split("-")[0] in SOURCES and not {"mmacc"} <= names:
            raise ValueError(f"{name}: successful kernel trace did not contain mmacc")
        result["matrix_ops_seen"] = sorted(n for n in names if n.startswith(
            ("mls.", "mla.", "msa.", "mss.", "mzero", "mmacc")))
        altered = dict(expected, output=list(expected["output"]))
        altered["output"][0] ^= 1
        if inspect(words, sig, altered, name, rc)["status"] != "MISMATCH":
            raise ValueError("corrupt golden was not detected")
        result["bad_golden_rejected"] = True
    return dict(lane=label, elf_sha256=sha(elf), **result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spike", required=True, help="Spike executable with the GNU draft allocations")
    p.add_argument("--cc", default=None, help="cross GCC driver (default: riscv64-amept-elf-gcc)")
    p.add_argument("--ld", default="riscv64-amept-elf-ld", help="matching GNU linker")
    p.add_argument("--objdump", default="riscv64-amept-elf-objdump")
    p.add_argument("--gcc-build", type=Path, help="optional build directory containing xgcc and cc1")
    p.add_argument("--header-dir", type=Path, help="optional directory containing riscv_ame_pt.h")
    p.add_argument("--out", required=True, type=Path, help="new result directory")
    p.add_argument("--xlen", type=int, choices=(32,64), nargs="+", default=[32,64])
    p.add_argument("--tile", type=int, default=4)
    p.add_argument("--ratio", type=int, choices=(2,4,8,16), default=16)
    p.add_argument("--language", choices=("c", "c++"), default="c")
    p.add_argument("--case", action="append", choices=CASES)
    args = p.parse_args()
    prefix = []
    if args.gcc_build:
        bindir = args.gcc_build.resolve()
        prefix.append(f"-B{bindir}/")
        args.cc = args.cc or str(bindir/"xgcc")
    args.cc = args.cc or "riscv64-amept-elf-gcc"
    for attr in ("cc", "ld", "objdump", "spike"):
        name = getattr(args, attr)
        path = shutil.which(name)
        if not path:
            p.error(f"--{attr}: executable not found: {name}")
        setattr(args, attr, Path(path).absolute())
    includes = ["-I"+str(args.header_dir.resolve())] if args.header_dir else []
    tile, ratio = args.tile, args.ratio
    if not (4 <= tile <= 128 and tile % 4 == 0 and tile*ratio % 64 == 0):
        p.error("choose a geometry with whole 64-bit rows")
    if len(set(args.xlen)) != len(args.xlen):
        p.error("specify each XLEN only once")
    cases = list(dict.fromkeys(args.case or CASES))
    args.out = args.out.resolve()
    if args.out.exists():
        p.error("--out must be a new directory")
    args.out.mkdir(parents=True)
    audit = dict(spike_sha256=sha(args.spike), gcc_driver_sha256=sha(args.cc),
                 objdump_sha256=sha(args.objdump), ld_sha256=sha(args.ld),
                 language=args.language, tile=tile, row_bits=tile*ratio, probes={}, runs=[])
    for x in args.xlen:
        directory = args.out/f"rv{x}"
        directory.mkdir()
        flags = [args.cc, *prefix, f"-march=rv{x}imf_xamepte0p4",
                 "-mabi="+("lp64" if x == 64 else "ilp32"), f"-mamept-row-bits-per-n={ratio}",
                 *includes, "-I"+str(FP), "-I"+str(INT),
                 "-O2", "-mcmodel=medany", "-msmall-data-limit=0", "-mno-relax", "-ffreestanding",
                 "-fno-pic", "-fno-exceptions", "-fno-asynchronous-unwind-tables",
                 "-ffunction-sections", "-fdata-sections"]
        command([*flags, "-c", HERE/"start.S", "-o", directory/"start.o"], directory/"start.log")
        common_objs = {}
        for family in sorted({name.split("-")[0] for name in cases} & SOURCES.keys()):
            obj = directory/(family+".o")
            command([*flags, "-x", args.language, "-c", SOURCES[family], "-o", obj], directory/(family+".log"))
            common_objs[family] = obj
        baseline = [f"--isa=rv{x}gc"]
        isa = [f"--isa=rv{x}gc_ztte"]
        geom = [*isa, f"--ztt-n={tile}", f"--ztt-rlen={tile*ratio}"]
        def build_case(name):
            return build(name, flags, directory, tile, tile*ratio//8, x, common_objs, args.ld, args.objdump)

        control, scalar_ref, ctrl_words = build_case("scalar-gemm")
        # Check the whole guest/HTIF path before interpreting any feature-option error.
        check = execute(args.spike, baseline, control, "control", ctrl_words, scalar_ref, "scalar-gemm")
        if check["status"] != "PASS":
            raise RuntimeError(f"RV{x} scalar control failed: {check}")
        boot = {}
        for kind, opts in (("isa",isa), ("geometry",geom)):
            boot[kind] = command([args.spike,*opts,"-m16","--instructions=2000000",control],
                                 directory/(kind+"-probe.log"), check=False)
        audit["probes"][str(x)] = dict(scalar_control=check, **boot)
        if any(boot.values()):
            save(args.out/"RESULT.json", audit)
            raise RuntimeError(f"RV{x}: Spike rejected Ztt or its geometry; see {directory}/*-probe.log")
        for name in cases:
            if name == "scalar-gemm":
                elf, ref, words = control, scalar_ref, ctrl_words
            else:
                elf, ref, words = build_case(name)
            opts, lane = (baseline, "scalar") if name.startswith("scalar") else (geom, "native")
            run = execute(args.spike, opts, elf, lane, words, ref, name)
            audit["runs"].append(dict(xlen=x, case=name, **run))
        save(args.out/"RESULT.json", audit)
    audit["counts"] = dict(Counter(r["lane"]+":"+r["status"] for r in audit["runs"]))
    save(args.out/"RESULT.json", audit)
    print(json.dumps(audit["counts"]))
    return int(any(r["status"] != "PASS" for r in audit["runs"]))


if __name__ == "__main__":
    raise SystemExit(main())
