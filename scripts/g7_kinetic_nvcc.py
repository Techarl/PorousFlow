"""Compile unmodified pystencils strings using the installed native CUDA/MSVC toolchain."""

import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from unittest.mock import patch


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def note(out, event, **details):
    with (out / "phases.jsonl").open("a", encoding="utf8") as f:
        f.write(json.dumps({"unix_s": time.time(), "event": event, **details}) + "\n")
    print(event, details, flush=True)


def toolchain(out):
    prog = Path(os.environ["ProgramFiles(x86)"])
    vswhere = prog / "Microsoft Visual Studio/Installer/vswhere.exe"
    vs = Path(
        subprocess.check_output(
            [
                str(vswhere),
                "-latest",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property",
                "installationPath",
            ],
            text=True,
        ).strip()
    )
    vcvars = vs / "VC/Auxiliary/Build/vcvars64.bat"
    nvcc = Path(os.environ["CUDA_PATH"]) / "bin/nvcc.exe"
    if not nvcc.is_file() or not vcvars.is_file():
        raise FileNotFoundError(
            "The registered CUDA and Visual Studio toolchain is unavailable"
        )
    bat = out / "nvcc_env.cmd"
    bat.write_text(
        f'@echo off\ncall "{vcvars}" >nul\nif errorlevel 1 exit /b 1\nset\n',
        encoding="ascii",
    )
    raw = subprocess.check_output(
        [os.environ["COMSPEC"], "/d", "/u", "/c", bat.name], cwd=out
    )
    env = {
        k.upper(): v
        for line in raw.decode("utf-16le").splitlines()
        if "=" in line and not line.startswith("=")
        for k, v in [line.split("=", 1)]
    }
    cl = shutil.which("cl.exe", path=env["PATH"])
    if not cl:
        raise ValueError("MSVC x64 host compiler missing after vcvars64")
    inc = Path(env["VCTOOLSINSTALLDIR"]) / "include"
    hdr = {
        str(p): digest(p) for p in [inc / "cstdint", inc / "stdint.h", Path(cl), nvcc]
    }
    ver = subprocess.check_output([str(nvcc), "--version"], env=env, text=True)
    return (
        nvcc,
        env,
        {
            "nvcc_version": ver.strip(),
            "vcvars": str(vcvars),
            "cl": cl,
            "toolchain_sha256": hdr,
        },
    )


def compiler(cp, out):
    """Only intercept the pinned package's generated FP64 kernel creation."""
    from pystencils.include import get_pystencils_include_path

    start = time.perf_counter()
    note(out, "prepare_nvcc")
    nvcc, env, meta = toolchain(out)
    arch = cp.cuda.Device().compute_capability
    if arch != "86":
        raise ValueError(f"Expected local CUDA compute capability 8.6, got {arch}")
    include = Path(get_pystencils_include_path())
    header = include / "gpu_defines.h"
    meta.update(
        gpu_defines_sha256=digest(header), gpu_defines_path=str(header), arch=arch
    )
    (out / "toolchain.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf8"
    )
    note(out, "nvcc_ready", seconds=time.perf_counter() - start)
    saved = {}
    upstream = cp.RawKernel

    def make(code, name, *args, **kwargs):
        if kwargs.get("jitify") is not True or '#include "gpu_defines.h"' not in code:
            return upstream(code, name, *args, **kwargs)
        opts = tuple(kwargs["options"])
        if (
            args
            or kwargs.get("backend") != "nvrtc"
            or set(opts)
            != {"-w", "-std=c++11", "-I" + str(get_pystencils_include_path())}
        ):
            raise ValueError(f"Unexpected pystencils compile options {opts}")
        key = hashlib.sha256(
            json.dumps([code, opts, arch, meta], sort_keys=True).encode()
        ).hexdigest()
        if key in saved:
            return saved[key][1]
        stem = "kernel-" + key[:16]
        cu = out / (stem + ".cu")
        cubin = out / (stem + ".cubin")
        cmd = [
            str(nvcc),
            "--cubin",
            f"-arch=sm_{arch}",
            *opts,
            str(cu),
            "-o",
            str(cubin),
        ]
        cu.write_bytes(code.encode())
        build = out / (stem + ".json")
        rec = {
            "compiler": "nvcc",
            "source_sha256": digest(cu),
            "input_options": opts,
            "argv": cmd,
            "kernel": name,
            "cache_key": key,
        }

        def store():
            build.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf8")

        store()
        # Check a prior successful binary's full build identity before reusing it.
        cached = None
        campaign = out.parent.parent
        for previous in sorted(campaign.glob("*/attempt-*/" + build.name)):
            if previous == build:
                continue
            q = json.loads(previous.read_bytes())
            binary = previous.with_suffix(".cubin")
            if (
                q.get("cache_key") == key
                and q.get("returncode") == 0
                and binary.is_file()
                and digest(binary) == q.get("cubin_sha256")
            ):
                cached = binary
                break
        t = time.perf_counter()
        if cached:
            shutil.copyfile(cached, cubin)
            rec.update(returncode=0, reused_from=str(cached))
            note(out, "reused_cubin", kernel=name, key=key)
        else:
            note(out, "nvcc_start", kernel=name, key=key)
            with (out / (stem + ".log")).open("wb") as log:
                r = subprocess.run(
                    cmd,
                    cwd=out,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            rec.update(returncode=r.returncode, compiler_wall_s=time.perf_counter() - t)
            store()
            r.check_returncode()
        rec["cubin_sha256"] = digest(cubin)
        store()
        note(out, "load_cubin", kernel=name, seconds=time.perf_counter() - t)
        module = cp.RawModule(path=str(cubin))
        fn = module.get_function(name)
        saved[key] = (module, fn)
        note(out, "cubin_loaded", kernel=name)
        return fn

    return patch.object(cp, "RawKernel", make)
