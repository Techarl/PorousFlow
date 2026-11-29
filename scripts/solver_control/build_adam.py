"""Build the pinned publisher FVM with a lossless control-mask reader and read-only dumps."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time


ROOT = Path(__file__).resolve().parents[2]
SOURCES = {
    "Perm2D.cu": "14582dd9f8c222b03a4197178d05d50a20717799abd583739a11c9c25b62c998",
    "Perm2D.cuh": "0e511ba19b637579d98bca46ac260588f6ff1cce6e6d7cca41b7444cfb36146f",
}
# Only this manufactured binary PGM layout is accepted. The author's wrapper hardcodes .jpg.
PGM_READER = r'''
static unsigned char* stbi_load(const char* name, int* w, int* h, int* channels, int desired) {
    FILE* f = fopen(name, "rb");
    int maximum;
    if (!f || fscanf(f, "P5 %d %d %d", w, h, &maximum) != 3 ||
        *w != 32 || *h != 32 || maximum != 255 || desired != 1 || fgetc(f) != '\n') abort();
    *channels = 1;
    unsigned char* pixels = (unsigned char*)malloc(*w * *h);
    if (!pixels || fread(pixels, 1, *w * *h, f) != (size_t)(*w * *h) || fgetc(f) != EOF) abort();
    fclose(f);
    return pixels;
}
'''

DUMP = r'''
        // Read-only observation after the author solver has completed its loop.
        FILE* raw = fopen("state.bin", "wb");
        if (!raw) abort();
        if (fwrite(Grid, sizeof(unsigned int), simInfo.nElements, raw) != (size_t)simInfo.nElements ||
            fwrite(Pressure, sizeof(float), simInfo.nElements, raw) != (size_t)simInfo.nElements ||
            fwrite(U, sizeof(float), (simInfo.numCellsX+1)*simInfo.numCellsY, raw) != (size_t)((simInfo.numCellsX+1)*simInfo.numCellsY) ||
            fwrite(V, sizeof(float), (simInfo.numCellsY+1)*simInfo.numCellsX, raw) != (size_t)((simInfo.numCellsY+1)*simInfo.numCellsX) ||
            fclose(raw) != 0) abort();
'''


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path,
                        default=ROOT / "artifacts/adam_fvm_reference_v1/raw/rec_729_Permeability")
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--nvcc", type=Path, default=shutil.which("nvcc"))
    args = parser.parse_args()
    if not args.nvcc:
        parser.error("Select a CUDA toolkit with --nvcc.")
    args.build.mkdir(parents=True, exist_ok=False)
    build = args.build.resolve()
    for name, expected in SOURCES.items():
        if sha(args.source / name) != expected:
            raise ValueError(f"Publisher source hash mismatch for {name}")
        shutil.copyfile(args.source / name, build / name)
    main_file = build / "Perm2D.cu"
    source = main_file.read_bytes()
    # MSVC's OpenMP 2 runtime rejects schedule(auto). The control has one thread and one image.
    assert source.count(b"schedule(auto)") == 1
    source = source.replace(b"schedule(auto)", b"schedule(static)")
    hook = b"// Print PUV Map"
    assert source.count(hook) == 1
    main_file.write_bytes(source.replace(hook, DUMP.encode() + b"\n\t\t" + hook))
    (build / "stb_image.h").write_text(PGM_READER, encoding="ascii")
    vswhere = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    vs_root = subprocess.check_output(
        [vswhere, "-latest", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
         "-property", "installationPath"], text=True,
    ).strip()
    vcvars = Path(vs_root) / "VC/Auxiliary/Build/vcvars64.bat"
    nvcc = Path(args.nvcc).resolve()
    command = f'"{nvcc}" -arch=sm_86 -O2 -Xcompiler /openmp Perm2D.cu -o adam_control.exe'
    bat = build / "compile.bat"
    bat.write_text(f'@echo off\ncall "{vcvars}"\nif errorlevel 1 exit /b 1\n{command}\n', encoding="ascii")
    started = time.perf_counter()
    with (build / "compile.log").open("w") as log:
        result = subprocess.run(["cmd", "/d", "/c", bat.name], cwd=build, stdout=log, stderr=subprocess.STDOUT)
    metadata = {
        "source_sha256": SOURCES, "vcvars": str(vcvars), "compile_command": command,
        "nvcc_version": subprocess.check_output([nvcc, "--version"], text=True).strip(),
        "returncode": result.returncode, "wall_seconds": time.perf_counter() - started,
        "build_sha256": {p.name: sha(p) for p in [main_file, build / "Perm2D.cuh", build / "stb_image.h"]},
    }
    if result.returncode == 0:
        metadata["executable_sha256"] = sha(build / "adam_control.exe")
    (build / "build.json").write_text(json.dumps(metadata, indent=2))
    result.check_returncode()


if __name__ == "__main__":
    main()
