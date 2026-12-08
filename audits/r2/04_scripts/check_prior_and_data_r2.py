"""Post-hoc audit sensitivity and train-only categorical prior comparisons."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import kstest

from canonical_metrics import CANONICAL_FEATURES, OPERATIONAL_BOUNDS
from posthoc_dataset import reconstruct_dataset
from verify_prior import gate_weights, read_prior
from verify_tables import ROOT

FEATURES = list(CANONICAL_FEATURES)
BINS = 8
PSEUDOCOUNT = 0.5
WATER = FEATURES.index("water_temp")


def quantization(train):
    """Construct physical-unit bins with the original padded affine geometry."""
    envelope = np.array([OPERATIONAL_BOUNDS[f] for f in FEATURES])
    low = np.minimum(train.min(axis=(0, 1)), envelope[:, 0])
    high = np.maximum(train.max(axis=(0, 1)), envelope[:, 1])
    padding = 0.1 * (high - low)
    low -= padding
    high += padding
    edges = np.linspace(low, high, BINS + 1, axis=1, dtype=np.float32)
    return low, high, edges, envelope


def encode(values, low, high):
    return np.floor((values - low) / (high - low) * BINS).astype(int).clip(0, BINS - 1)


def build_masks(edges, envelope):
    centers = (edges[:, 1:] + edges[:, :-1]) / 2
    lower, upper = envelope.T
    overlap = np.minimum(edges[:, 1:], upper[:, None]) - np.maximum(edges[:, :-1], lower[:, None])
    return {"center": (centers >= lower[:, None]) & (centers <= upper[:, None]),
            "overlap": overlap > 0}


def masks_and_observations(split, low, high, edges, envelope, output):
    masks = build_masks(edges, envelope)
    for name, mask in list(masks.items()):
        masked = mask.copy()
        masked[WATER] = True
        masks[f"{name}_four_channels"] = masked
    envelope_train = np.quantile(split.train_unit, [.01, .99], axis=(0, 1)).T
    for name, mask in build_masks(edges, envelope_train).items():
        masks[f"{name}_train_q01_q99"] = mask
    records = []
    for sample, values in [("train", split.train_unit), ("holdout", split.holdout_unit)]:
        codes = encode(values, low, high)
        for name, mask in masks.items():
            each_code = mask[np.arange(len(FEATURES)), codes]
            records.append(dict(split=sample, rule=name, windows=len(values),
                                passing_windows=int(each_code.all(axis=(1, 2)).sum()),
                                passing_sites=float(each_code.mean())))
        for name, active in [("continuous", list(range(len(FEATURES)))),
                             ("continuous_four_channels", [i for i in range(len(FEATURES)) if i != WATER])]:
            inside = ((values.astype(np.float64) >= envelope[:, 0] - 1e-6) &
                      (values.astype(np.float64) <= envelope[:, 1] + 1e-6))[..., active]
            records.append(dict(split=sample, rule=name, windows=len(values),
                                passing_windows=int(inside.all(axis=(1, 2)).sum()),
                                passing_sites=float(inside.mean())))
    pd.DataFrame(records).to_csv(output / "observed_box_acceptance.csv", index=False)
    pd.DataFrame([dict(rule=name, feature=feature, bins_allowed=int(mask[f].sum()),
                       bin_indices=" ".join(str(x) for x in np.flatnonzero(mask[f])))
                  for name, mask in masks.items() for f, feature in enumerate(FEATURES)]
                 ).to_csv(output / "box_masks.csv", index=False)
    return masks


def water_diagnostics(split, path, output):
    frame = pd.read_csv(path)
    companion = pd.read_csv(path.parent / "Kaggle_v1_companion_flags_water.csv")
    aligned = companion.set_index("timestamp").loc[frame.timestamp]
    assert len(aligned) == len(frame)
    rows = []
    for name, indices in [("train", split.train_indices), ("holdout", split.holdout_indices)]:
        metadata = split.metadata.loc[indices]
        covered = np.zeros(len(frame), dtype=bool)
        for first, last in zip(metadata.source_start_row, metadata.source_end_row, strict=True):
            covered[first:last + 1] = True
        source = frame.loc[covered]
        values = source.water_temp.to_numpy()
        flags = aligned.isDefault.to_numpy()[covered].astype(bool)
        companion_values = aligned.water_temp.to_numpy()[covered]
        row = dict(split=name, companion_flagged_rows=int(flags.sum()),
                   companion_changed_water_values=int((values != companion_values).sum()), unique_rows=len(values), minimum=float(values.min()),
                   maximum=float(values.max()), ks_d_uniform_18_25=float(kstest(values, "uniform", args=(18, 7)).statistic))
        for lag in [1, 2, 3, 5, 10, 12]:
            contiguous = (np.diff(source.index.to_numpy(), n=1) == 1)
            valid = np.ones(len(values) - lag, dtype=bool)
            for i in range(lag):
                valid &= contiguous[i:i + len(valid)]
            seg = source.segment_id.to_numpy()
            valid &= seg[lag:] == seg[:-lag]
            row[f"pearson_lag_{lag}"] = float(np.corrcoef(values[:-lag][valid], values[lag:][valid])[0, 1])
            row[f"pairs_lag_{lag}"] = int(valid.sum())
            if lag == 1:
                clean_pair = valid & ~flags[:-1] & ~flags[1:]
                row["pearson_lag_1_excluding_flagged_pairs"] = float(
                    np.corrcoef(values[:-1][clean_pair], values[1:][clean_pair])[0, 1])
                row["ks_d_uniform_excluding_flagged_rows"] = float(
                    kstest(values[~flags], "uniform", args=(18, 7)).statistic)
                row["fraction_steps_over_3c"] = float((np.abs(values[lag:][valid] - values[:-lag][valid]) > 3 + 1e-12).mean())
        windows = split.train_unit if name == "train" else split.holdout_unit
        # Temperature values in the CSV are decimal; use float64 for the strict threshold.
        water = np.round(windows[..., WATER].astype(np.float64), 2)
        row["windows"] = len(water)
        row["windows_with_step_over_3c"] = int((np.abs(np.diff(water, axis=1)) > 3 + 1e-12).any(axis=1).sum())
        rows.append(row)
    pd.DataFrame(rows).to_csv(output / "water_temperature_diagnostics.csv", index=False)


def fit_references(train, holdout, masks, output):
    """Featurewise pooled frequencies and independent first-order categorical chains."""
    rows, masses = [], []
    t = train.shape[1]
    for variant in ("uniform", "learned_independent", "feature_markov"):
        sums = np.zeros(len(holdout))
        box_masses = dict.fromkeys(masks, 1.0)
        for f, feature in enumerate(FEATURES):
            train_f, held = train[..., f], holdout[..., f]
            if variant == "feature_markov":
                init_counts = PSEUDOCOUNT + np.bincount(train_f[:, 0], minlength=BINS)
                init = init_counts / init_counts.sum()
                counts = PSEUDOCOUNT + np.bincount(
                    (BINS * train_f[:, :-1] + train_f[:, 1:]).ravel(), minlength=BINS**2
                ).reshape(BINS, BINS)
                kernel = counts / counts.sum(axis=1, keepdims=True)
                likelihood = np.log(init[held[:, 0]]) + np.log(kernel[held[:, :-1], held[:, 1:]]).sum(axis=1)
                for name, mask in masks.items():
                    allowed = mask[f]
                    stay = kernel[np.ix_(allowed, allowed)]
                    box_masses[name] *= float((init[allowed] @ np.linalg.matrix_power(stay, t - 1)).sum())
            else:
                counts = (PSEUDOCOUNT + np.bincount(train_f.ravel(), minlength=BINS)
                          if variant == "learned_independent" else np.ones(BINS))
                pmf = counts / counts.sum()
                likelihood = np.log(pmf[held]).sum(axis=1)
                for name, mask in masks.items():
                    box_masses[name] *= float(pmf[mask[f]].sum()) ** t
            sums += likelihood
            rows.append(dict(variant=variant, feature=feature, nll_nats_per_site=-float(likelihood.mean()) / t))
        rows.append(dict(variant=variant, feature="joint", nll_nats_per_site=-float(sums.mean()) / (t * len(FEATURES))))
        masses.extend(dict(variant=variant, rule=name, mass=min(value, 1.0)) for name, value in box_masses.items())
    pd.DataFrame(rows).to_csv(output / "learned_prior_nll.csv", index=False)
    pd.DataFrame(masses).to_csv(output / "learned_prior_box_masses.csv", index=False)


def contract_multiple(cores, masks, codes):
    """Propagate full/masked environments and amplitudes of individual observations."""
    norm = {name: (np.ones(1), 0.0) for name in masks}
    norm["unrestricted"] = (np.ones(1), 0.0)
    amps = np.ones((len(codes), 1))
    log_amp_scale = np.zeros(len(codes))
    tiny = np.finfo(float).tiny
    for j, core in enumerate(cores):
        incoming, _, outgoing = core.shape
        transfers = np.einsum("asr,bst->sabrt", core, core).reshape(BINS, incoming**2, outgoing**2)
        for name, (vector, lnscale) in norm.items():
            switches = transfers if name == "unrestricted" else transfers[masks[name][j % len(FEATURES)]]
            vector = vector @ switches.sum(axis=0)
            scale = float(np.abs(vector).max())
            assert scale > 0, (name, j)
            norm[name] = (vector / scale, lnscale + np.log(scale))
        selected = core.transpose(1, 0, 2)[codes[:, j]]
        amps = np.einsum("ni,nij->nj", amps, selected)
        scale = np.maximum(np.abs(amps).max(axis=1), tiny)
        amps /= scale[:, None]
        log_amp_scale += np.log(scale)
    assert all(np.isclose(v[0], 1).all() for v, _ in norm.values())
    log_z = norm.pop("unrestricted")[1]
    return {k: lnscale - log_z for k, (_, lnscale) in norm.items()}, 2 * log_amp_scale - log_z


def verify_small_contract():
    """Cross-check the contraction against all 64 paths of a two-site network."""
    rng = np.random.default_rng(42)
    cores = [rng.normal(size=(1, BINS, 2)), rng.normal(size=(2, BINS, 1))]
    codes = np.array([(i, j) for i in range(BINS) for j in range(BINS)])
    mask = np.ones((len(FEATURES), BINS), dtype=bool)
    mask[0, ::2] = False
    mask[1, 5:] = False
    masses, log_prob = contract_multiple(cores, {"mask": mask}, codes)
    grams = np.array([(cores[0][:, i, :] @ cores[1][:, j, :]).item() ** 2 for i, j in codes])
    probs = grams / grams.sum()
    allowed = mask[0, codes[:, 0]] & mask[1, codes[:, 1]]
    np.testing.assert_allclose(np.exp(log_prob), probs, rtol=1e-10)
    np.testing.assert_allclose(np.exp(masses["mask"]), probs[allowed].sum(), rtol=1e-10)


def replay_mps(split, codes, masks, output):
    root = ROOT / "07_fichiers_originaux"
    reference = pd.read_csv(ROOT / "01_manuscrit/supplement/ESM_3.csv").set_index(["variant", "seed"])
    conditions = np.unique(split.holdout_conditions, axis=0)
    assert len(conditions) == 1
    records, likelihood = [], []
    codes = codes.reshape(len(codes), -1)
    for (label, seed), row in reference.iterrows():
        variant = "no_bound_exact" if label == "no_exact_prior" else label
        path = root / variant / f"seed_{seed}/pc_cmps_rwgan_final.pt"
        if not path.is_file():
            assert pd.isna(row.replay_checkpoint_sha256)
            continue
        with path.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == row.replay_checkpoint_sha256
        prior, cfg = read_prior(path)
        assert cfg["seed"] == seed
        pi = gate_weights(prior, conditions[0])
        audits = []
        for k in range(3):
            cores = [prior[f"experts.{k}.cores.{i}"] for i in range(codes.shape[1])]
            audits.append(contract_multiple(cores, masks, codes))
        for name in masks:
            mass = float(pi @ np.exp([x[0][name] for x in audits]))
            if name == "center":
                np.testing.assert_allclose(mass, row.replay_joint_allowed_mass_float64, rtol=2e-8)
            records.append(dict(variant=variant, seed=seed, rule=name, mass=mass))
        log_prob = logsumexp(np.stack([x[1] for x in audits], axis=1) + np.log(pi), axis=1)
        likelihood.append(dict(variant=variant, seed=seed, nll_nats_per_site=-float(log_prob.mean())/codes.shape[1]))
    pd.DataFrame(records).to_csv(output / "mps_box_replay_by_seed.csv", index=False)
    pd.DataFrame(likelihood).to_csv(output / "mps_prior_nll.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "verification")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    verify_small_contract()
    path = ROOT / "03_donnees/hydro_dataset_pcwgan_gap_clean.csv"
    split = reconstruct_dataset(path)
    low, high, edges, envelope = quantization(split.train_unit)
    masks = masks_and_observations(split, low, high, edges, envelope, args.out)
    water_diagnostics(split, path, args.out)
    train, test = [encode(x, low, high) for x in [split.train_unit, split.holdout_unit]]
    fit_references(train, test, masks, args.out)
    replay_mps(split, test, masks, args.out)
    print("Empirical boxes, exact checkpoint audits, and train-fitted prior scores verified.")


if __name__ == "__main__":
    main()
