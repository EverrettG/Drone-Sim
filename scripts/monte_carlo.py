"""Monte Carlo studies. Results go to results/*.csv, figures to docs/*.png.

    python scripts/monte_carlo.py fleet  --trials 40     # policy vs traffic density
    python scripts/monte_carlo.py margin --trials 30     # RVO safety-margin trade study
    python scripts/monte_carlo.py plot                   # redraw figures from the CSVs
"""
import argparse
import csv
import pathlib
import sys
import time
from dataclasses import replace
from multiprocessing import Pool

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dronesim import POLICIES, AvoidanceParams, SimConfig, run, scenarios, viz  # noqa: E402

FLEET_SIZES = (4, 8, 16, 24, 32)
MARGINS = (0.0, 0.3, 0.6, 0.9, 1.2, 1.5)
MARGIN_FLEET = 16


def _fleet_job(args):
    policy, n, trial = args
    # the scenario depends only on (n, trial): every policy flies identical traffic
    starts, goals = scenarios.random_transit(n, np.random.default_rng([n, trial]))
    return run(starts, goals, SimConfig(policy=policy, seed=trial)).metrics


def _margin_job(args):
    margin, trial = args
    starts, goals = scenarios.antipodal(MARGIN_FLEET, rng=np.random.default_rng(trial), jitter=0.1)
    cfg = SimConfig(policy="rvo", seed=trial, avoid=replace(AvoidanceParams(), rvo_margin=margin))
    return {"margin": margin, **run(starts, goals, cfg).metrics}


def _run(job, jobs, workers, out_csv):
    t0 = time.time()
    with Pool(workers) as pool:
        rows = []
        for k, row in enumerate(pool.imap_unordered(job, jobs, chunksize=2), 1):
            rows.append(row)
            if k % 25 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)} runs  ({time.time() - t0:.0f} s)", flush=True)
    rows.sort(key=lambda r: tuple(r[k] for k in ("margin", "policy", "n", "seed") if k in r))
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def _load(path):
    ints = {"n", "seed", "collisions", "drones_lost", "near_misses", "arrived"}
    with open(path) as fh:
        return [
            {k: (v if k == "policy" else int(v) if k in ints else float(v)) for k, v in row.items()}
            for row in csv.DictReader(fh)
        ]


def _summarise(rows, key, values, by="policy", groups=None):
    groups = groups or sorted({r[by] for r in rows}, key=str)
    print(f"\n{by:<18}{key:>6}{'lost %':>9}{'arrived %':>11}{'transit s':>11}{'min sep m':>11}{'runs':>6}")
    for g in groups:
        for val in values:
            sel = [r for r in rows if r[by] == g and r[key] == val]
            if not sel:
                continue
            m = lambda k: np.nanmean([r[k] for r in sel])  # noqa: E731
            print(f"{str(g):<18}{val:>6}{100 * m('loss_rate'):>9.1f}{100 * m('arrival_rate'):>11.1f}"
                  f"{m('mean_arrival_time'):>11.2f}{m('min_separation'):>11.2f}{len(sel):>6}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("study", choices=["fleet", "margin", "plot"])
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    fleet_csv, margin_csv = ROOT / "results" / "fleet_study.csv", ROOT / "results" / "margin_study.csv"
    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)

    if args.study == "fleet":
        jobs = [(p, n, t) for p in POLICIES for n in FLEET_SIZES for t in range(args.trials)]
        _run(_fleet_job, jobs, args.workers, fleet_csv)
    elif args.study == "margin":
        jobs = [(m, t) for m in MARGINS for t in range(args.trials)]
        _run(_margin_job, jobs, args.workers, margin_csv)

    if fleet_csv.exists():
        rows = _load(fleet_csv)
        trials = len({r["seed"] for r in rows})
        _summarise(rows, "n", FLEET_SIZES, groups=list(POLICIES))
        viz.plot_fleet_study(rows, str(docs / "fleet_study.png"),
                             f"random point-to-point traffic, {trials} trials per point, band = 95% CI of the mean")
    if margin_csv.exists():
        rows = _load(margin_csv)
        trials = len({r["seed"] for r in rows})
        for r in rows:
            r["policy"] = "rvo"
        _summarise(rows, "margin", MARGINS)
        viz.plot_margin_study(rows, str(docs / "margin_study.png"),
                              f"{MARGIN_FLEET}-drone antipodal swap, {trials} trials per point, band = 95% CI of the mean")


if __name__ == "__main__":
    main()
