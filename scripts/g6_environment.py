"""Record both Python environments, local hardware and CUDA software without starting a GPU job."""

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV_PROBE = """import json, platform, sys
from importlib.metadata import distributions
pkgs = sorted([(d.metadata['Name'],d.version) for d in distributions() if d.metadata['Name']], key=lambda r:r[0].lower())
print(json.dumps(dict(python=sys.version, platform=platform.platform(), machine=platform.machine(), packages=pkgs)))"""


def capture(cmd):
    return subprocess.check_output(
        cmd, text=True, encoding="utf8", errors="replace"
    ).strip()


def main():
    solver = str(ROOT / "artifacts/s4_solver/env/Scripts/python.exe")
    result = {
        "training": json.loads(capture([sys.executable, "-c", ENV_PROBE])),
        "reference": json.loads(capture([solver, "-c", ENV_PROBE])),
        "host_architecture": platform.machine(),
        "cpu": capture(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_Processor).Name",
            ]
        ),
        "physical_memory_B": int(
            capture(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory",
                ]
            )
        ),
        "gpu": capture(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version,compute_cap",
                "--format=csv",
            ]
        ),
        "torch_build_cuda": capture(
            [sys.executable, "-c", "import torch; print(torch.version.cuda)"]
        ),
        "solver_lock_lf_sha256": hashlib.sha256(
            (ROOT / "data/metadata/independent_lbm_v1.json")
            .read_bytes()
            .replace(b"\r\n", b"\n")
        ).hexdigest(),
    }
    path = ROOT / "reports/g6_environment.json"
    path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )
    print(result["cpu"], result["gpu"], result["torch_build_cuda"])
    for role in ("training", "reference"):
        print(role, len(result[role]["packages"]), "packages")


if __name__ == "__main__":
    main()
