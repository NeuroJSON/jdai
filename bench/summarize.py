#!/usr/bin/env python3
# Copyright (c) 2026 Qianqian Fang. All rights reserved.
# Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

"""Markdown tables from the CSV files bench/compare.sh writes (standard library only).

    python summarize.py RESULTS_FOLDER > summary.md

Reads cpp.csv and python.csv (case,format,save_s,load_s,bytes) and volume.csv
(family,engine,operation,seconds,bytes), whichever are there; times in milliseconds, sizes in MB.
Lines starting with # are printed as notes (versions, threads, repeats)."""

import csv
import os
import sys


def read(path):
    notes, rows = [], []
    with open(path) as f:
        body = []
        for line in f:
            (notes if line.startswith("#") else body).append(line)
    rows = list(csv.DictReader(body))
    return [n.lstrip("# ").strip() for n in notes], rows


def ms(s):
    try:
        return "%.2f" % (float(s) * 1e3)
    except (TypeError, ValueError):
        return ""


def mb(b):
    try:
        return "%.2f" % (int(b) / 1e6)
    except (TypeError, ValueError):
        return ""


def save_load(path, title):
    notes, rows = read(path)
    out = ["## " + title, ""] + ["_%s_" % n for n in notes] + [""]
    cases = []
    for r in rows:
        if r["case"] not in cases:
            cases.append(r["case"])
    for c in cases:
        out += ["### " + c, "", "| format | save ms | load ms | MB |", "|---|---:|---:|---:|"]
        for r in rows:
            if r["case"] == c:
                out.append(
                    "| %s | %s | %s | %s |"
                    % (r["format"], ms(r["save_s"]), ms(r["load_s"]), mb(r["bytes"]))
                )
        out.append("")
    return out


def volume(path):
    notes, rows = read(path)
    ops = []
    for r in rows:
        if r["operation"] not in ops:
            ops.append(r["operation"])
    # the reads side by side, the updates in a second table
    reads = [o for o in ops if not o.startswith("update ")]
    updates = [o for o in ops if o.startswith("update ")]
    engines = []
    for r in rows:
        if r["engine"] not in engines:
            engines.append(r["engine"])
    t = {(r["engine"], r["operation"]): r for r in rows}
    out = (
        ["## Chunked 3-D volume: jdai vs Blosc2 vs HDF5 (ms)", ""]
        + ["_%s_" % n for n in notes]
        + [""]
    )
    for title, cols in (("reads", reads), ("updates", updates)):
        if not cols:
            continue
        out += [
            "### " + title,
            "",
            "| engine | MB | " + " | ".join(cols) + " |",
            "|---|---:|" + "---:|" * len(cols),
        ]
        for e in engines:
            if not any((e, o) in t for o in cols):
                continue
            size = next((t[(e, o)]["bytes"] for o in cols if (e, o) in t), "")
            out.append(
                "| %s | %s | %s |"
                % (
                    e,
                    mb(size),
                    " | ".join(ms(t[(e, o)]["seconds"]) if (e, o) in t else "" for o in cols),
                )
            )
        out.append("")
    return out


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "."
    out = ["# jdai benchmark", ""]
    m = os.path.join(d, "machine.txt")
    if os.path.exists(m):
        out += ["```", open(m).read().strip(), "```", ""]
    for name, fn in (
        ("cpp.csv", lambda p: save_load(p, "jdai in C++ (bench_jdai)")),
        (
            "python.csv",
            lambda p: save_load(
                p, "Python: jdai vs npz, HDF5, Arrow, Parquet, pyjdata, bjdata, json"
            ),
        ),
        ("volume.csv", volume),
    ):
        p = os.path.join(d, name)
        if os.path.exists(p):
            out += fn(p)
    print("\n".join(out))


if __name__ == "__main__":
    main()
