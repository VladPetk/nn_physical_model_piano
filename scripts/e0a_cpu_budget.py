"""E0a (docs/likelihood.md): the CPU budget of the per-sample likelihood model on the laptop target.

Runs ``vst/build/Release/ar_bench.exe`` (AVX2 only) over sizes N, block densities d and fp32 / int8, on the E-core
(the stand-in for one core of a typical 2020-25 laptop), the E-core with its L2 cluster busy, and a P-core (upper
reference); paced like an audio callback (64-sample buffers at 24 kHz). Writes ``results.jsonl`` and ``table.md`` to
``--out``.

    .venv/Scripts/python.exe scripts/e0a_cpu_budget.py --out runs/likelihood/e0a_cpu
    .venv/Scripts/python.exe scripts/e0a_cpu_budget.py --out runs/likelihood/e0a_cpu --table   # table only
"""

import argparse
import json
import os
import subprocess

BENCH = os.path.join(os.path.dirname(__file__), "..", "vst", "build", "Release", "ar_bench.exe")
L2_TARGET = 512 * 1024  # the weakest common target: Zen 2 / Zen 3 laptop cores, 512 KB L2 per core
PERIOD_64 = 64 / 24000 * 1e6  # us
CRIT = PERIOD_64 / 2  # p99.9 of a 64-sample buffer <= half its period, on the E-core


def run(args, out):
    with open(os.path.join(out, "results.jsonl"), "a") as f:
        for core in ("E", "P", "Eload"):
            r = subprocess.run([BENCH, "--bw", "--core", core], capture_output=True, text=True, check=True)
            for line in r.stdout.splitlines():
                f.write(line + "\n")
        f.flush()
        for n in args.N:
            for d in args.d:
                for q in (1, 0):
                    for core in args.cores:
                        cmd = [BENCH, "--N", str(n), "--d", str(d), "--int8", str(q), "--core", core,
                               "--seconds", str(args.seconds)]
                        r = subprocess.run(cmd, capture_output=True, text=True, check=True)
                        line = r.stdout.strip().splitlines()[-1]
                        f.write(line + "\n")
                        f.flush()
                        j = json.loads(line)
                        print(f"N={n} d={d} int8={q} {core}: {j['us_per_sample']:.2f} us/sample, "
                              f"p99.9 {j['buf64_us']['p999']:.0f} us, off_core {j['off_core']}", flush=True)


def table(out):
    rows = [json.loads(l) for l in open(os.path.join(out, "results.jsonl")) if l.strip()]
    runs = {(r["N"], r["d"], r["int8"], r["core"]): r for r in rows if "N" in r and "profile" not in r}
    bw = {}
    for r in rows:
        if r.get("bw"):
            bw.setdefault(r["core"], {})[r["kb"]] = r["gb_s"]
    lines = ["# E0a: CPU budget (paced 64-sample buffers at 24 kHz; times in us)", "",
             f"Criterion: per-sample weights <= {L2_TARGET // 1024} KB and p99.9 of a 64-sample buffer <= "
             f"{CRIT:.0f} us (half the {PERIOD_64:.0f} us period) on the E-core.", "",
             "| N | d | int8 | weights/sample KB | MAC/sample k | E us/sample | E p99.9 | E max | E-load p99.9 | "
             "P us/sample | P p99.9 | fits 512 KB | passes |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    keys = sorted({k[:3] for k in runs})
    for n, d, q in keys:
        e, p, el = runs.get((n, d, q, "E")), runs.get((n, d, q, "P")), runs.get((n, d, q, "Eload"))
        ref = e or p or el
        kb = ref["bytes_sample"] / 1024
        fits = ref["bytes_sample"] <= L2_TARGET
        ok = bool(e) and fits and e["buf64_us"]["p999"] <= CRIT and e["off_core"] == 0
        f = lambda r, k: (f"{r['buf64_us'][k]:.0f}" if r else "-")
        lines.append(f"| {n} | {d:g} | {q} | {kb:.0f} | {ref['macs_sample'] / 1e3:.0f} | "
                     f"{e['us_per_sample']:.2f} | {f(e, 'p999')} | {f(e, 'max')} | {f(el, 'p999')} | "
                     f"{p['us_per_sample']:.2f} | {f(p, 'p999')} | {'yes' if fits else 'no'} | {'**yes**' if ok else 'no'} |"
                     if e and p else f"| {n} | {d:g} | {q} | {kb:.0f} | - | - | - | - | - | - | - | - | - |")
    lines += ["", "Read bandwidth of one core (GB/s) by working set:", "",
              "| KB | " + " | ".join(sorted(bw)) + " |", "|---|" + "---|" * len(bw)]
    for kb in sorted(next(iter(bw.values()), {})):
        lines.append(f"| {kb} | " + " | ".join(f"{bw[c].get(kb, 0):.0f}" for c in sorted(bw)) + " |")
    open(os.path.join(out, "table.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/likelihood/e0a_cpu")
    ap.add_argument("--N", type=int, nargs="+", default=[256, 384, 512, 768, 1024, 1280, 1536])
    ap.add_argument("--d", type=float, nargs="+", default=[1.0, 0.25, 0.1])
    ap.add_argument("--cores", nargs="+", default=["E", "P", "Eload"])
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if not a.table:
        run(a, a.out)
    table(a.out)
