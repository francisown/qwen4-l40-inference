"""Compile an isolated SM89 library from an existing b13084 Makefiles build."""

import argparse
import hashlib
import json
import shlex
import subprocess
from pathlib import Path

src = Path(__file__).resolve().parent
tag = "ggml_cuda_mmq_load_tiles_iq3_s("
expected = {
    "mmq.cu": "58f68d497f4a4828a13d9ce90780050f554b494dc02470b0c2474924b2a485f9",
    "mmq.cuh": "f3f4544de566183048bc3cdaee6ccdfe734cd7e301421a5d9c521b5b66a810d5",
    "mmq-load-tiles.cuh": "2583bb2f978afafc8bbcd9cba40e4cd7c1abbecfaba1bfc93bb2b420ee31f283",
    "ggml-common.h": "0061131b615c5721fc88a78feeb22c1f8c450f1c2646a317d80796a653bf595c",
}


def generate(cu, folder, packed):
    for p in cu.iterdir():
        if p.is_file() and p.suffix in (".cuh", ".h", ".hpp"):
            (folder / p.name).write_bytes(p.read_bytes())
    text = (cu / "mmq-load-tiles.cuh").read_text()
    header = (cu / "mmq.cuh").read_text()
    if packed:
        marker = text.index(tag)
        start = text.rindex("template <", 0, marker)
        p = text.index("        const block_iq3_s * bxi", marker)
        q = text.index("\n    }\n}", p)
        path = """#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
        static_assert(sram_stride%4==0 && I==128, "unexpected tile shape");
        l40_load_group(x,kbx0,stride,i,kqsx,x_qs+i*sram_stride+8*kqsx,x_df+i*sram_stride+kqsx);
#else
"""
        text = (
            text[:start]
            + (src / "pair4.cuh").read_text()
            + "\n"
            + text[start:p]
            + path
            + text[p:q]
            + "\n#endif"
            + text[q:]
        )
    (folder / "mmq-load-tiles.cuh").write_text(text)
    (folder / "mmq.cuh").write_text(header)


def prepare(source, build):
    cu = source / "ggml/src/ggml-cuda"
    for name, digest in expected.items():
        path = (cu.parent if name == "ggml-common.h" else cu) / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{path.name} has changed. Review the b13084 ABI and tile layout.")
    db = json.loads((build / "compile_commands.json").read_bytes())
    record = next(x for x in db if x["file"].endswith("/mmq-instance-iq3_s.cu"))
    flags = shlex.split(record["command"])
    if "compute_89" not in record["command"]:
        raise ValueError("Need an SM89 CUDA build")
    return cu, flags[: flags.index("-c")]


def compile_target(source, build, output, target):
    cu, cmd = prepare(source, build)
    folder = output / target
    folder.mkdir(parents=True, exist_ok=False)
    generate(cu, folder, packed=target != "reference")
    cmd.insert(1, "-I" + str(folder))
    cmd += ["-I" + str(cu)]
    if target in ("full", "gate"):
        dispatch = (src / "dispatch.cuh").read_text()
        if target == "gate":
            marker = "if (a.type_x!=GGML_TYPE_IQ3_S"
            if dispatch.count(marker) != 1:
                raise ValueError("could not specialize dispatch")
            dispatch = dispatch.replace(marker, "if (a.ncols_x!=2048 || a.type_x!=GGML_TYPE_IQ3_S")
        source = (cu / "mmq.cu").read_text()
        pos = source.index("static void ggml_cuda_mul_mat_q_switch_type")
        source = (
            "#include <cuda.h>\n#define mul_mat_q l40_pair_mmq\n"
            + source[:pos]
            + dispatch
            + "\n"
            + source[pos:]
        )
        hook = "    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);"
        pos = source.index(
            hook,
            source.index("ntj, J_best, fusion_device};", source.index("const int64_t ne11_flat")),
        )
        source = (
            source[:pos]
            + "    if(l40_try_moe(ctx,args,stream,src0,prec_src1)) return;\n"
            + source[pos:]
        )
        (folder / "mmq.cu").write_text(source)
        obj = folder / "mmq.cu.o"
        cmd += ["-c", str(folder / "mmq.cu"), "-o", str(obj)]
        subprocess.run(cmd, cwd=folder, check=True)
        cwd = build / "ggml/src/ggml-cuda"
        link = shlex.split((cwd / "CMakeFiles/ggml-cuda.dir/link.txt").read_text())
        index = next(i for i, x in enumerate(link) if x.endswith("/mmq.cu.o"))
        link[index] = str(obj)
        binary = folder / "libggml-cuda.so.1"
        link[link.index("-o") + 1] = str(binary)
        subprocess.run(link, cwd=cwd, check=True)
    else:
        binary = folder / "bench"
        if target == "packed":
            cmd += ["-DL40_PAIR=1"]
        cmd += [
            "-I" + str(folder),
            str(src / "bench.cu"),
            "-o",
            str(binary),
            "-L" + str(build / "bin"),
            "-lggml-base",
        ]
        subprocess.run(cmd, cwd=folder, check=True)
    print(binary, hashlib.sha256(binary.read_bytes()).hexdigest())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path, help="llama.cpp source tree")
    ap.add_argument("build", type=Path, help="existing CMake Makefiles build directory")
    ap.add_argument("--output", type=Path, default=Path("build"))
    ap.add_argument(
        "--targets",
        nargs="+",
        choices=["reference", "packed", "full", "gate"],
        default=["reference", "packed", "full", "gate"],
    )
    args = ap.parse_args()
    for target in args.targets:
        compile_target(args.source.resolve(), args.build.resolve(), args.output.resolve(), target)


if __name__ == "__main__":
    main()
