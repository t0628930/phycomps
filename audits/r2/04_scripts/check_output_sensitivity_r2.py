"""Recompute multiplicity and inspect frozen outputs with water temperature omitted."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from canonical_metrics import (CANONICAL_FEATURES, OPERATIONAL_BOUNDS,
    SMOOTH_THRESHOLDS, acf_error, delta_std_ratio_error, stat_fid, std_ratio_error, array_sha256)
from posthoc_dataset import reconstruct_dataset
from verify_tables import ROOT, SEEDS

SCORES = ("stat_fid", "acf_error", "std_ratio_error", "delta_std_ratio_error",
          "violation_tolerant", "fraction_large_step")
VARIANTS = ("full", "no_bound_exact", "prior_iid_uniform")


def holm(values):
    p = np.asarray(values, dtype=float)
    order = np.argsort(p, kind="stable")
    out = np.empty_like(p)
    out[order] = np.minimum(1, np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p)))))
    return out


def outputs_on_four_channels(output):
    split = reconstruct_dataset(ROOT / "03_donnees/hydro_dataset_pcwgan_gap_clean.csv")
    features = tuple(k for k in CANONICAL_FEATURES if k != "water_temp")
    keep = [CANONICAL_FEATURES.index(k) for k in features]
    scaler = split.scaler
    real = scaler.transform(split.holdout_unit)[..., keep]
    lower, upper = np.array([OPERATIONAL_BOUNDS[k] for k in features]).T
    reference = pd.read_csv(ROOT / "02_resultats/canonical_metrics_by_seed.csv").set_index(["variant", "seed"])
    limits = np.array([SMOOTH_THRESHOLDS[k] for k in features])

    rows = []
    for variant, seed in product(VARIANTS, SEEDS):
        path = ROOT / "07_fichiers_originaux" / variant / f"seed_{seed}/fake_sequences_real_unit.npy"
        values = np.load(path, allow_pickle=False)
        assert array_sha256(values) == reference.loc[(variant, seed), "fake_sha256"]
        physical = values[..., keep].astype(np.float64)
        fake = scaler.transform(values)[..., keep]
        rows.append(dict(variant=variant, seed=seed,
                         stat_fid=stat_fid(real, fake), acf_error=acf_error(real, fake),
                         std_ratio_error=std_ratio_error(real, fake),
                         delta_std_ratio_error=delta_std_ratio_error(real, fake),
                         violation_tolerant=float(((physical < lower - 1e-6) | (physical > upper + 1e-6)).mean()),
                         fraction_large_step=float((np.abs(np.diff(physical, axis=1)) > limits).mean())))
    data = pd.DataFrame(rows)
    data.to_csv(output / "four_channel_output_metrics_by_seed.csv", index=False)
    tests = []
    for variant in VARIANTS[1:]:
        for metric in SCORES:
            paired = data.pivot(index="seed", columns="variant", values=metric).loc[SEEDS]
            delta = (paired[variant] - paired["full"]).to_numpy()
            mean = delta.mean()
            se = delta.std(ddof=1) / np.sqrt(len(SEEDS))
            p = 2 * t.sf(abs(mean / se), len(SEEDS) - 1) if se > 0 else (1.0 if mean == 0 else 0.0)
            tests.append(dict(variant=variant, metric=metric, full_mean=float(paired["full"].mean()),
                              variant_mean=float(paired[variant].mean()), mean_advantage_full=mean,
                              ci95_halfwidth=t.ppf(.975, len(SEEDS) - 1) * se, p_raw=float(p)))
    tested = pd.DataFrame(tests)
    tested["p_holm_within_six"] = tested.groupby("variant")["p_raw"].transform(holm)
    tested["p_holm_across_twelve"] = holm(tested.p_raw)
    tested.to_csv(output / "four_channel_output_tests.csv", index=False)


def global_statistics(output):
    source = ROOT / "01_manuscrit/supplement/ESM_4.csv"
    tests = pd.read_csv(source)
    assert len(tests) == 42
    tests["p_holm_all_42"] = holm(tests.p_raw)
    signs = np.array(list(product((-1, 1), repeat=len(SEEDS))))
    vals = (tests[[f"full_s{i}" for i in SEEDS]].to_numpy() -
            tests[[f"abl_s{i}" for i in SEEDS]].to_numpy())
    permuted = np.abs(vals @ signs.T)
    observed = np.abs(vals.sum(axis=1, keepdims=True))
    tests["p_sign_flip_two_sided"] = (permuted >= observed - 1e-12).mean(axis=1)
    assert tests.p_sign_flip_two_sided.min() >= 0.0625
    tests[["ablation", "metric", "p_raw", "p_holm_six_metrics", "p_holm_all_42",
           "p_sign_flip_two_sided"]].to_csv(output / "statistical_sensitivity_42_tests.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "verification")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    outputs_on_four_channels(args.out)
    global_statistics(args.out)
    print("Four-channel sensitivity and global 42-test adjustment verified.")


if __name__ == "__main__":
    main()
