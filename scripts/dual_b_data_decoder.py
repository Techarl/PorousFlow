"""Replay the release's stb_image grayscale decoder and retain the PIL audit for comparison.

The native image orientation uses y increasing down rows and x increasing to
the right. Carbon reads one grayscale channel and treats intensity <150 as fluid.
Use the released decoder as a tested candidate for the folders without decks.
"""

import csv
import ctypes
import io
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from audit_adam_fvm import read_deck
from dual_b_data_audit import CARBON, audit, read_summaries
from dual_b_data_restore import CACHE, CAT, DATA, META, ROOT, verify, write_tsv
from PIL import Image


def decoder():
    header = DATA / CARBON / "stb_image.h"
    with CAT.open(encoding="utf8") as fh:
        ref = next(
            r
            for r in csv.DictReader(fh, delimiter="\t")
            if r["folder"] == CARBON and r["filename"] == header.name
        )
    if not verify(header, ref):
        raise ValueError("Released image decoder digest mismatch")
    compiler = shutil.which("gcc") or shutil.which("clang")
    if not compiler:
        raise RuntimeError(
            "A C compiler (GCC or Clang) is required for the released image decoder."
        )
    lib = CACHE / ("decoder.dll" if sys.platform == "win32" else "decoder.so")
    subprocess.run(
        [
            compiler,
            "-x",
            "c",
            "-shared",
            *(["-static-libgcc"] if sys.platform == "win32" else []),
            "-fPIC",
            "-O2",
            "-DSTB_IMAGE_IMPLEMENTATION",
            str(header),
            "-o",
            str(lib),
            "-lm",
        ],
        check=True,
    )
    if sys.platform == "win32":
        with os.add_dll_directory(str(Path(compiler).parent)):
            stbi = ctypes.CDLL(str(lib))
    else:
        stbi = ctypes.CDLL(str(lib))
    pointer = ctypes.POINTER(ctypes.c_int)
    stbi.stbi_load_from_memory.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        pointer,
        pointer,
        pointer,
        ctypes.c_int,
    ]
    stbi.stbi_load_from_memory.restype = ctypes.c_void_p
    stbi.stbi_image_free.argtypes = [ctypes.c_void_p]
    return stbi


def gray(stbi, data):
    width, height, channels = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    buf = stbi.stbi_load_from_memory(
        data,
        len(data),
        ctypes.byref(width),
        ctypes.byref(height),
        ctypes.byref(channels),
        1,
    )
    if not buf:
        raise ValueError("Published JPEG decode failed")
    try:
        if (width.value, height.value) != (128, 128):
            raise ValueError("Unexpected geometry size")
        return np.frombuffer(ctypes.string_at(buf, 128 * 128), np.uint8).reshape(
            128, 128
        ), channels.value
    finally:
        stbi.stbi_image_free(buf)


def main():
    started = time.monotonic()
    stbi = decoder()
    with (META / "dual_b_rows.tsv").open(encoding="utf8") as fh:
        initial = {r["sample_id"]: r for r in csv.DictReader(fh, delimiter="\t")}
    deck = read_deck(DATA / CARBON / "input.txt")
    rows = []
    for entry in read_summaries():
        row = initial[entry[0]["sample_id"]].copy()
        p = ROOT / row["geometry_path"]
        with Image.open(p) as image:
            pil = np.asarray(image.convert("L"))
        exact, channels = gray(stbi, p.read_bytes())
        different = int(np.count_nonzero((pil < 150) != (exact < 150)))
        if different:
            # A lossless in-memory PNG feeds the unchanged native-grid audit.
            fp = io.BytesIO()
            Image.fromarray(exact).save(fp, format="PNG")
            fp.seek(0)
            row = audit(entry, deck, geometry=fp)
        row.update(pil_to_stb_changed_pixels=different, stb_source_channels=channels)
        rows.append(row)
    write_tsv(META / "dual_b_rows_stb.tsv", rows)
    report = {}
    for role in ("synthetic", "external_dev", "external"):
        cohort = [r for r in rows if r["role"] == role]
        report[role] = {
            "rows": len(cohort),
            "tier": Counter(str(r["tier"]) for r in cohort),
            "rows_with_different_masks": sum(
                r["pil_to_stb_changed_pixels"] > 0 for r in cohort
            ),
            "changed_pixels": sum(r["pil_to_stb_changed_pixels"] for r in cohort),
            "max_changed_pixels": max(r["pil_to_stb_changed_pixels"] for r in cohort),
            "source_channels": Counter(r["stb_source_channels"] for r in cohort),
            "reasons": Counter(r["reason"] for r in cohort),
        }
    report["wall_seconds"] = round(time.monotonic() - started, 2)
    (ROOT / "reports/dual_b_data_stb.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
