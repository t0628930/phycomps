"""Recompute Full–IID comparisons after allowing small numerical deviations from the bounds."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from canonical_metrics import CANONICAL_FEATURES, OPERATIONAL_BOUNDS, array_sha256
from verify_tables import IID, METRICS, ROOT, SEEDS


def exceedances(fake):
    x = fake.astype(np.float64)
    low, high = np.array([OPERATIONAL_BOUNDS[name] for name in CANONICAL_FEATURES]).T
    return np.maximum(np.maximum(low - x, x - high), 0.0)


def strict_checks(root, tolerance):
    source = pd.read_csv(root / "02_resultats/canonical_metrics_by_seed.csv", float_precision="round_trip")
    reference = source.set_index(["variant", "seed"])
    rows = []
    for model in ("full", IID):
        for seed in SEEDS:
            listed = reference.loc[(model, seed)]
            fake = np.load(root / "07_fichiers_originaux" / model / f"seed_{seed}" /
                           "fake_sequences_real_unit.npy", allow_pickle=False)
            assert array_sha256(fake) == listed.fake_sha256
            distance = exceedances(fake)
            v = (distance > 0).mean()
            epsilon_v = (distance > tolerance).mean()
            np.testing.assert_allclose(v, listed.violation_score, atol=1e-13, rtol=0)
            # Bounds contribute 0.5*(1-v); hold increments and humidity deficit fixed.
            epsilon_opi = np.clip(listed.operational_plausibility_index + 0.5 * (v - epsilon_v), 0, 1)
            result = {metric: float(listed[metric]) for metric in METRICS}
            result[METRICS[-1]] = float(epsilon_opi)
            result["violation_score"] = float(epsilon_v)
            rows.append({"variant": model, "seed": seed, "tolerance": tolerance,
                         "strict_violation": float(v), "strict_opi": float(listed[METRICS[-1]]),
                         "max_excess": float(distance.max()), **result})
    return pd.DataFrame(rows)


def comparison(results):
    rows = []
    for key in METRICS:
        pairs = results.pivot(index="seed", columns="variant", values=key).loc[SEEDS]
        delta = (pairs["full"] - pairs[IID]).to_numpy()
        if key != METRICS[-1]:
            delta = -delta
        mean, se = delta.mean(), delta.std(ddof=1) / np.sqrt(len(delta))
        if se == 0 and mean != 0:
            raise ValueError(f"Paired t test undefined for zero variance and a nonzero mean: {key}")
        p = float(2 * t.sf(abs(mean / se), df=len(delta) - 1)) if se > 0 else 1.0
        rows.append({"metric": key, "full_mean": pairs["full"].mean(), "iid_mean": pairs[IID].mean(),
                     "mean_advantage_full": mean, "ci95_halfwidth": t.ppf(0.975, 4) * se,
                     "p_raw": p, "all_seed_differences_zero": bool(np.all(delta == 0))})
    so_far = 0.0
    for index, record in enumerate(sorted(rows, key=lambda row: row["p_raw"])):
        so_far = max(so_far, min(1, (len(rows) - index) * record["p_raw"]))
        record["p_holm"] = so_far
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "verification")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results = strict_checks(ROOT, tolerance=1e-6)
    tests = comparison(results)
    results.to_csv(args.out / "full_iid_sensitivity_by_seed.csv", index=False)
    tests.to_csv(args.out / "full_iid_sensitivity_paired_tests.csv", index=False)
    summary = {
        "absolute_tolerance_per_channel": 1e-6,
        "strict_and_tolerance_summary": results.groupby("variant")[
            ["strict_violation", "violation_score", "strict_opi", METRICS[-1]]].mean().to_dict("index"),
        "holm_significant_after_tolerance": tests[tests.p_holm < 0.05].metric.tolist(),
        "zero_difference_metrics": tests[tests.all_seed_differences_zero].metric.tolist(),
    }
    (args.out / "full_iid_sensitivity_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
