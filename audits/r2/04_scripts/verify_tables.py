"""Recalculate the publication tables and the paired tests from frozen exports."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [42, 43, 44, 45, 46]
METRICS = ["stat_fid", "acf_error", "std_ratio_error", "delta_std_ratio_error",
           "violation_score", "operational_plausibility_index"]
DIRECT = "non_residual_decoder"
IID = "prior_iid_uniform"
NO_EXACT = "no_bound_exact"
CONFIGURATIONS = [DIRECT, NO_EXACT, "K1", "gate_constant", "no_code", "no_phys_continuous"]
BASELINES = [DIRECT, "Bootstrap", "TimeGAN", "TimeVAE", "Diffusion-TS", "RCGAN",
             "pc_cwgan_gp", "pc_mps_only"]
TABLE_LABELS = ["thresholds", "training", "iid", "ablations", "direct", "audit_by_seed", "external"]
TIE_TOLERANCE = 1e-12
T_CRIT = t.ppf(0.975, len(SEEDS) - 1)
TOKEN = re.compile(r'([+-]?\s*\d+(?:\.\d+)?)(?:\\times10\^\{(-?\d+)\})?')


def compare_close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-10)


def compare_rounded(cell, expected):
    normalized = re.sub(r'\\approx\s*', '', cell.replace('$', '').strip())
    match = TOKEN.fullmatch(normalized)
    assert match, cell
    number, scale = match.groups()
    decimals = len(number.split(".")[-1]) if "." in number else 0
    multiplier = 10.0 ** int(scale or 0)
    shown = float(number.replace(" ", "")) * multiplier
    allowance = multiplier * 0.5 * 10.0 ** -decimals
    assert abs(shown - expected) <= allowance + 1e-13, (cell, expected)


def table_rows(tex, label):
    pattern = r'\\label\{tab:' + label + r'\}\}\n\{\\begin\{tabular\}[^\n]+\n(.*?)\\end\{tabular\}'
    match = re.search(pattern, tex, re.S)
    assert match, label
    return [line.split(r'\\', 1)[0].strip().split(' & ') for line in match[1].splitlines()][1:]


def paired_checks(metrics, esm2, esm4):
    rows = []
    labels = esm4.ablation.unique().tolist()
    assert len(labels) == 7 and len(esm2) == 30 and len(esm4) == 42
    for label in labels:
        variant = NO_EXACT if label == "no_exact_prior" else label
        pair = []
        for old in esm4.loc[esm4.ablation == label].itertuples(index=False):
            key = old.metric
            assert key in METRICS
            full, variant_values = (metrics.loc[name, key].to_numpy(float) for name in ("full", variant))
            delta = full - variant_values
            mean = float(delta.mean())
            se = float(delta.std(ddof=1) / np.sqrt(len(delta)))
            p_value = float(2 * t.sf(abs(mean / se), len(SEEDS) - 1)) if se else float(mean == 0)
            ci_halfwidth = T_CRIT * se
            sign = -1 if key == METRICS[-1] else 1
            wins_variant = int((sign * delta > TIE_TOLERANCE).sum())
            wins_full = int((sign * delta < -TIE_TOLERANCE).sum())
            ties = len(delta) - wins_variant - wins_full
            compare_close(full, [getattr(old, f"full_s{seed}") for seed in SEEDS])
            compare_close(variant_values, [getattr(old, f"abl_s{seed}") for seed in SEEDS])
            compare_close([mean, ci_halfwidth, p_value], [old.mean_diff_full_minus_abl, old.ci_halfwidth, old.p_raw])
            assert bool(old.ci_excludes_zero) == (abs(mean) > ci_halfwidth)
            if hasattr(old, "ties_at_1e_12"):
                assert (old.full_wins, old.abl_wins, old.ties_at_1e_12) == (wins_full, wins_variant, ties)
            if variant == IID:
                paired = esm2[esm2.metric == ("opi" if key == METRICS[-1] else key)].sort_values("seed")
                assert paired.seed.tolist() == SEEDS
                compare_close(paired.residual_full, full)
                compare_close(paired.residual_iid, variant_values)
                compare_close(paired.paired_advantage_full, -sign * delta)
            pair.append(dict(variant=variant, metric=key, mean_advantage_variant=sign * mean,
                             ci95_halfwidth=ci_halfwidth, p_raw=p_value,
                             p_holm_expected=old.p_holm_six_metrics, wins_variant=wins_variant,
                             wins_full=wins_full, ties_at_1e_12=ties, archived_full_wins=old.full_wins,
                             archived_variant_wins=old.abl_wins, ci_excludes_zero=abs(mean) > ci_halfwidth))
        previous = 0.0
        for i, record in enumerate(sorted(pair, key=lambda row: row["p_raw"])):
            previous = max(previous, min(1.0, (len(METRICS) - i) * record["p_raw"]))
            compare_close(previous, record.pop("p_holm_expected"))
            record["p_holm"] = previous
        rows.extend(pair)
    return pd.DataFrame(rows)


def verify_printed_tables(tex, metrics, prior, paired, details):
    means = metrics[METRICS].groupby(level="variant").mean()
    for cells, values in zip(table_rows(tex, "thresholds"), details["table_1"].values(), strict=True):
        for cell, value in zip(cells[1:5], values.values(), strict=True):
            compare_rounded(cell, value)
    for cells, metric in zip(table_rows(tex, "iid"), METRICS, strict=True):
        for cell, variant in zip(cells[1:], [DIRECT, "full", IID], strict=True):
            compare_rounded(cell, means.loc[variant, metric])
    for label, variants in [("ablations", CONFIGURATIONS), ("external", BASELINES)]:
        for cells, variant in zip(table_rows(tex, label), variants, strict=True):
            for cell, metric in zip(cells[1:], METRICS, strict=True):
                compare_rounded(cell, means.loc[variant, metric])
    direct_tests = paired[paired.variant == DIRECT].set_index("metric")
    for cells, metric in zip(table_rows(tex, "direct"), METRICS, strict=True):
        correct = direct_tests.loc[metric]
        scale = 1e5 if metric == "violation_score" else 1
        for cell, variant in zip(cells[1:3], [DIRECT, "full"], strict=True):
            avg = means.loc[variant, metric]
            halfwidth = T_CRIT * metrics.loc[variant, metric].std(ddof=1) / np.sqrt(len(SEEDS))
            components = cell.strip().rstrip(")").split(" (")
            compare_rounded(components[0], scale * avg)
            compare_rounded(components[1] if len(components) == 2 else "0", scale * halfwidth)
        delta, halfwidth = cells[3].strip().rstrip(")").split(" (")
        compare_rounded(delta, scale * correct.mean_advantage_variant)
        compare_rounded(halfwidth, scale * correct.ci95_halfwidth)
        assert cells[4] == f"{correct.wins_variant}/{correct.wins_full}"
    direct_prior, full_prior, unrestricted_prior = [prior.loc[name] for name in [DIRECT, "full", "no_exact_prior"]]
    variants = [direct_prior, full_prior, unrestricted_prior]
    rows = table_rows(tex, "audit_by_seed")
    for seed, cells in zip(SEEDS, rows[:5], strict=True):
        assert int(cells[0]) == seed
        for cell, variant in zip(cells[1:], variants, strict=True):
            compare_rounded(cell, float(variant.loc[seed, "joint_allowed_mass"]))
    for cells, key in zip(rows[5:], ["joint_allowed_mass", "joint_forbidden_mass", "mean_log10_allowed_mass"], strict=True):
        for cell, variant in zip(cells[1:], variants, strict=True):
            compare_rounded(cell, float(variant[key].mean()))
    return means


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "verification")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    supp = ROOT / "01_manuscrit/supplement"
    canonical = pd.read_csv(ROOT / "02_resultats/canonical_metrics_by_seed.csv", float_precision="round_trip")
    metrics = canonical.set_index(["variant", "seed"], verify_integrity=True).sort_index()
    assert len(metrics) == 75 and all(x.index.get_level_values("seed").tolist() == SEEDS for _, x in metrics.groupby(level=0))
    assert set(canonical.metric_contract) == {"canonical_posthoc_v1"}
    assert canonical[canonical.variant == "TimeVAE"].fake_sha256.nunique() == 1
    prior = pd.read_csv(supp / "ESM_3.csv").set_index(["variant", "seed"], verify_integrity=True).sort_index()
    assert len(prior) == 15 and set(prior.n_conditions) == {234}
    mass_complement_error = float((prior.joint_allowed_mass + prior.joint_forbidden_mass - 1).abs().max())
    assert mass_complement_error < 2e-7, mass_complement_error
    paired = paired_checks(metrics, pd.read_csv(supp / "ESM_2.csv"), pd.read_csv(supp / "ESM_4.csv"))
    text = (ROOT / "01_manuscrit/PhyCoMPS_VJCS.tex").read_text(encoding="utf-8")
    details = json.loads((args.out / "checks_data_and_figure.json").read_text())
    means = verify_printed_tables(text, metrics, prior, paired, details)
    opi = pd.read_csv(ROOT / "06_traces/opi_without_hd.csv")
    compare_close(opi.opi_without_hd, (opi.operational_plausibility_index - 0.3) / 0.7)
    decoded = opi.groupby("variant")["opi_without_hd"].mean().to_dict()
    contrast = paired.assign(holm_below_05=paired.p_holm < 0.05).groupby("variant")
    win_differences = paired[(paired.wins_full != paired.archived_full_wins) |
                             (paired.wins_variant != paired.archived_variant_wins)]
    summary = {
        "metrics_rows": len(metrics),
        "n_metrics_per_family": len(METRICS),
        "n_paired_tests_recalculated": len(paired),
        "win_count_discrepancies_at_tie_tolerance_1e_12": win_differences[
            ["variant", "metric", "wins_full", "wins_variant", "ties_at_1e_12",
             "archived_full_wins", "archived_variant_wins"]].to_dict("records"),
        "tables_checked_against_displayed_precision": [1, 3, 4, 5, 6, 7],
        "table_2_evidence": "Archived training code and protocol; exact per-run configs are unavailable.",
        "nominal_results_by_variant": contrast.ci_excludes_zero.sum().to_dict(),
        "holm_results_by_variant": contrast.holm_below_05.sum().to_dict(),
        "max_abs_allowed_plus_forbidden_minus_one": mass_complement_error,
        "mean_allowed_mass": prior.groupby(level="variant").joint_allowed_mass.mean().to_dict(),
        "full_over_no_exact_mean_ratio": float(prior.loc["full"].joint_allowed_mass.mean()
                                              / prior.loc["no_exact_prior"].joint_allowed_mass.mean()),
        "opi_without_hd_from_archived_components": decoded,
        "distinct_timevae_fake_hashes": int(canonical[canonical.variant == "TimeVAE"].fake_sha256.nunique()),
        "iid_mean_strict_violation": float(means.loc[IID, "violation_score"]),
    }
    paired.to_csv(args.out / "paired_tests_recalculated.csv", index=False)
    means.to_csv(args.out / "model_means_recalculated.csv")
    (args.out / "checks_tables.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Tables 1 and 3–7 match the manuscript precision. Recalculated 42 paired tests and verified the ESM 4 tie counts.")


if __name__ == "__main__":
    main()
