"""Fly one scenario under every avoidance policy and save an animation + separation plot.

    python scripts/run_demo.py --scenario antipodal --n 12
"""
import argparse
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from dronesim import POLICIES, SimConfig, run, scenarios, viz  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", choices=["antipodal", "crossing", "random"], default="antipodal")
    ap.add_argument("--n", type=int, default=12, help="fleet size")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="docs", help="output directory")
    ap.add_argument("--no-gif", action="store_true", help="skip the animation (the slow part)")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    if args.scenario == "antipodal":
        starts, goals = scenarios.antipodal(args.n)
    elif args.scenario == "crossing":
        starts, goals = scenarios.crossing(args.n)
    else:
        starts, goals = scenarios.random_transit(args.n, rng)

    results = {pol: run(starts, goals, SimConfig(policy=pol, seed=args.seed)) for pol in POLICIES}

    cols = ["collisions", "drones_lost", "near_misses", "min_separation", "arrived", "mean_arrival_time", "path_ratio"]
    print(f"\n{args.scenario}, {args.n} drones, seed {args.seed}")
    print(f"{'policy':<18}" + "".join(f"{c:>19}" for c in cols))
    for pol, r in results.items():
        row = "".join(f"{r.metrics[c]:>19.2f}" if isinstance(r.metrics[c], float) else f"{r.metrics[c]:>19}" for c in cols)
        print(f"{pol:<18}{row}")

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    viz.plot_separation(results, str(out / f"separation_{args.scenario}.png"))
    if not args.no_gif:
        viz.animate(results, str(out / f"demo_{args.scenario}.gif"))
    print(f"\nwrote figures to {out}/")


if __name__ == "__main__":
    main()
