"""Configurations covered by the equilibrium benchmarks (Section 4.2).

Counts, from the released configuration grid, the cells scored by each closed-form
benchmark: infinite-horizon bargaining (interior / boundary / non-unique), known
deadline bargaining and persuasion with a myopic buyer and an informed seller.

Usage:  python analyze/benchmark_configurations.py --release DATASET_DIR
Output: output/equilibrium/benchmark_configurations.csv
"""
import argparse
import os

import pandas as pd


def benchmark(b, p):
    ci = b.game_args_complete_information.astype(bool)
    inf, dl = ci & (b.game_args_max_rounds > 20), ci & (b.game_args_max_rounds == 12)
    ones = (b.game_args_delta_1 == 1).astype(int) + (b.game_args_delta_2 == 1)
    pers = p.game_args_is_myopic.astype(bool) & p.game_args_is_seller_know_cv.astype(bool)
    return pd.DataFrame([
        ("bargaining, infinite horizon", int(inf.sum()), len(b)),
        ("  interior (both deltas < 1)", int((inf & (ones == 0)).sum()), len(b)),
        ("  boundary (one delta = 1)", int((inf & (ones == 1)).sum()), len(b)),
        ("  non-unique (both deltas = 1)", int((inf & (ones == 2)).sum()), len(b)),
        ("bargaining, T = 12", int(dl.sum()), len(b)),
        ("persuasion, myopic buyer and informed seller", int(pers.sum()), len(p)),
    ], columns=["benchmark", "configurations", "of"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", default="hf://datasets/EilamSha/GLEE")
    a = ap.parse_args()
    b, p = (pd.read_csv(f"{a.release}/manifests/configurations_{f}.csv") for f in ("bargaining", "persuasion"))
    t = benchmark(b, p)
    os.makedirs("output/equilibrium", exist_ok=True)
    t.to_csv("output/equilibrium/benchmark_configurations.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
