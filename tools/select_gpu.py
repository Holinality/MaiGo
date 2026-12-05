"""Select a Windows CUDA wheel before installing Torch."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "work"))
from hardware_policy import gpu_policy


def nvidia_smi():
    command = shutil.which("nvidia-smi")
    if command:
        return command
    for variable, relative in (
        ("ProgramFiles", "NVIDIA Corporation/NVSMI/nvidia-smi.exe"),
        ("SystemRoot", "System32/nvidia-smi.exe"),
    ):
        root = os.environ.get(variable)
        if root:
            path = Path(root) / relative
            if path.is_file():
                return str(path)
    raise RuntimeError("找不到 nvidia-smi。请先安装该显卡适用的 NVIDIA 驱动。")


def select_gpu(output, index):
    for row in csv.reader(output.splitlines(), skipinitialspace=True):
        if len(row) != 5:
            continue
        number, uuid, name, capability, driver = (item.strip() for item in row)
        if number != str(index):
            continue
        if not uuid.startswith("GPU-") or "." not in capability:
            raise RuntimeError(f"显卡 {index} 的驱动未返回 UUID 或计算能力。请检查驱动。")
        major, minor = capability.split(".", 1)
        policy = gpu_policy(major, minor)
        return dict(policy, gpu_index=index, gpu_uuid=uuid, name=name, driver_version=driver)
    raise RuntimeError(f"找不到 NVIDIA 显卡索引 {index}。请使用 nvidia-smi -L 查看显卡列表。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    try:
        result = subprocess.run(
            [nvidia_smi(), "--query-gpu=index,uuid,name,compute_cap,driver_version",
             "--format=csv,noheader,nounits"],
            capture_output=True, encoding="utf-8", errors="replace", timeout=10,
        )
        if result.returncode:
            detail = result.stderr.strip() or result.stdout.strip()
            raise RuntimeError("无法读取 NVIDIA 显卡。请检查驱动或运行 nvidia-smi。" + detail)
        print(json.dumps(select_gpu(result.stdout, args.index)))
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
