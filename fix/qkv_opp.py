"""Reproduce the v12 TP4 host patch and v17 checked QKV embedding step."""
import argparse
import hashlib
import subprocess
from pathlib import Path


OP = Path("experimental/attention/split_qkv_rmsnorm_mrope")
TILING = OP / "op_host/split_qkv_rmsnorm_mrope_tiling.cpp"
SHAPE = OP / "op_host/split_qkv_rmsnorm_mrope_infershape.cpp"
HEADER = OP / "op_kernel/split_qkv_rmsnorm_mrope_tiling_data.h"
KERNEL = OP / "op_kernel/split_qkv_rmsnorm_mrope.cpp"
COMMIT = "db36b2181ed0a6d11096d94adf8709572035e81c"
SOURCE = {
    TILING: "0ed47f7abdff18212207838307d28f7214437f9c05575552b26b7acc344c082c",
    SHAPE: "bbded46c10b5fd17347b350ed9715cce91453027446b3ed6e8f3199482255240",
    HEADER: "618ce16c7b48dc91b7152345800a25221e8989224fa583ff63674327ec988dff",
}
QKV_SHA = "f8ebef9264c2c4b27e769503260f5d25fbd9c8632e50dd5a582371661cb865ae"


def checked(data, expected, label):
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected:
        raise SystemExit(f"Unexpected SHA-256 for {label} ({digest})")
    return data


def patch(text, old, new):
    if text.count(old) != 1:
        raise SystemExit(f"Expected one occurrence of {old!r}")
    return text.replace(old, new)


def prepare(read, toolkit):
    """Apply patches in memory before writing anything to the private export."""
    data = {k: checked(read(k), digest, k).decode() for k, digest in SOURCE.items()}
    t = patch(data[TILING], '''    if (*qHeadsAttr != Q_HEADS || (*kvHeadsAttr != 2 && *kvHeadsAttr != 4)) {
        OP_LOGE(context, "num_q_heads must be 16 and num_kv_heads must be 2 or 4");''',
              '''    const bool tp4Qwen38 = *qHeadsAttr == 6 && *kvHeadsAttr == 1;
    const bool v11 = *qHeadsAttr == Q_HEADS && (*kvHeadsAttr == 2 || *kvHeadsAttr == 4);
    if (!v11 && !tp4Qwen38) {
        OP_LOGE(context, "unsupported Q/KV partition, expected 16/2, 16/4 or 6/1");''')
    t = patch(t, '* Q_HEADS * HEAD_DIM + 2 * *kvHeadsAttr',
              '* *qHeadsAttr * HEAD_DIM + 2 * *kvHeadsAttr')
    t = patch(t, '    if ((hasQBias &&', '''    if (tp4Qwen38 && (hasQBias || hasKBias || !*hasGateAttr || !*interleavedAttr)) {
        OP_LOGE(context, "6/1 requires Gate, interleaved MRoPE and no bias");
        return ge::GRAPH_FAILED;
    }
    if ((hasQBias &&''')
    s = patch(data[SHAPE], '''hasGate == nullptr || *qHeads != Q_HEADS ||
        (*kvHeads != 2 && *kvHeads != 4))''', '''hasGate == nullptr ||
        !((*qHeads == Q_HEADS && (*kvHeads == 2 || *kvHeads == 4)) ||
          (*qHeads == 6 && *kvHeads == 1 && *hasGate)))''')
    cmake = Path("CMakeLists.txt")
    text = patch(read(cmake).decode(), "set(ASCEND_INSTALL_PATH $ENV{ASCEND_HOME_PATH})",
                 f'set(ASCEND_INSTALL_PATH "{toolkit}")')
    env = "".join(f'set(ENV{{{var}}} "{toolkit}")\n' for var in
                  ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_AICPU_PATH"))
    text = patch(text, "init_cann_project()",
                 env + f'set(ENV{{ASCEND_OPP_PATH}} "{toolkit}/opp")\ninit_cann_project()')
    kernel = Path(__file__).with_name(KERNEL.name).read_bytes()
    return {TILING: t.encode(), SHAPE: s.encode(), KERNEL: kernel, cmake: text.encode()}


def embed(image):
    print("#include <cstddef>\nnamespace q38fix {")
    print("alignas(64) extern const unsigned char image[] = {")
    for i in range(0, len(image), 64):
        print(",".join(map(str, image[i:i+64])) + ",")
    print("};\nextern const std::size_t imageSize = sizeof(image);\n}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("revision")
    for mode in ("check-object", "embed", "check-source", "prepare"):
        cmd = sub.add_parser(mode)
        cmd.add_argument("path", type=Path)
        if mode == "prepare":
            cmd.add_argument("toolkit")
    args = parser.parse_args()
    if args.command == "revision":
        print(COMMIT)
    elif args.command in ("check-object", "embed"):
        image = checked(args.path.read_bytes(), QKV_SHA, args.path)
        if args.command == "embed":
            embed(image)
    elif args.command == "check-source":
        def read(name):
            return subprocess.check_output(
                ["git", "-C", str(args.path), "cat-file", "blob", f"{COMMIT}:{name.as_posix()}"])
        prepare(read, "/toolkit")
    else:
        root = args.path.resolve(strict=True)
        if (root / ".git").exists() or root.name != "ops" or not (root.parent / "runtime").is_dir():
            raise SystemExit("Use only a fresh private ops export created by build.sh")
        files = prepare(lambda name: (root / name).read_bytes(), args.toolkit)
        for name, payload in files.items():
            target = root / name
            if target.resolve(strict=True) != target:
                raise SystemExit(f"Refusing a linked build destination {target}")
            target.write_bytes(payload)


if __name__ == "__main__":
    main()
