"""Recompute exact box mass and mean forbidden-site probability from archived MPS tensors."""
import argparse
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import io
import pickle
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.special import expit, softmax

from posthoc_dataset import reconstruct_dataset
from verify_tables import ROOT


@dataclass(frozen=True)
class Storage:
    key: str
    dtype: np.dtype


@dataclass(frozen=True)
class Tensor:
    storage: Storage
    offset: int
    shape: tuple
    strides: tuple


def tensor_ref(storage, offset, shape, strides, requires_grad=False, hooks=None, metadata=None):
    return Tensor(storage, offset, tuple(shape), tuple(strides))


class RestrictedCheckpointReader(pickle.Unpickler):
    """Read these archives as tensor metadata, with an allowlist and no Torch imports."""

    TYPES = {"FloatStorage": "<f4", "DoubleStorage": "<f8", "LongStorage": "<i8",
             "IntStorage": "<i4", "ByteStorage": "u1", "BoolStorage": "?"}

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return tensor_ref
        if module == "torch" and name in self.TYPES:
            return np.dtype(self.TYPES[name])
        raise ValueError(f"Unsupported checkpoint global {module}.{name}")

    def persistent_load(self, item):
        tag, dtype, key, _location, _length = item
        assert tag == "storage" and isinstance(dtype, np.dtype) and key.isdigit()
        return Storage(key, dtype)


def read_prior(file):
    with ZipFile(file) as z:
        pickle_path = next(p for p in z.namelist() if p.endswith("/data.pkl"))
        prefix = pickle_path.rsplit("/", 1)[0]
        payload = RestrictedCheckpointReader(io.BytesIO(z.read(pickle_path))).load()
        assert payload["epoch"] == 150 and payload["phase"] == "complete"
        prior = {}
        for name, tensor in payload["prior"].items():
            dtype = tensor.storage.dtype
            raw = z.read(f"{prefix}/data/{tensor.storage.key}")
            values = np.ndarray(tensor.shape, dtype=dtype, buffer=raw, offset=tensor.offset * dtype.itemsize,
                                strides=tuple(s * dtype.itemsize for s in tensor.strides))
            prior[name] = values.astype(np.float64)
        cfg = payload["config"]
    return prior, cfg


def gate_weights(weights, trace):
    get = lambda name: weights[f"gate.{name}"]
    hidden = np.zeros(len(get("encoder.bias_hh_l0")) // 3)
    for x in trace:
        a = get("encoder.weight_ih_l0") @ x + get("encoder.bias_ih_l0")
        b = get("encoder.weight_hh_l0") @ hidden + get("encoder.bias_hh_l0")
        ar, az, an = np.split(a, 3)
        br, bz, bn = np.split(b, 3)
        reset = expit(ar + br)
        update = expit(az + bz)
        candidate = np.tanh(an + reset * bn)
        hidden = (1 - update) * candidate + update * hidden
    layer = np.tanh(get("head.0.weight") @ hidden + get("head.0.bias"))
    return softmax(get("head.2.weight") @ layer + get("head.2.bias"))


def expert_audit(cores, masks):
    transfers = [
        np.einsum("asr,bst->sabrt", core, core).reshape(core.shape[1], core.shape[0]**2, core.shape[2]**2)
        for core in cores
    ]
    summed = [block.sum(axis=0) for block in transfers]
    masked = [block[mask].sum(axis=0) for block, mask in zip(transfers, masks, strict=True)]
    def scaled(vector, matrix):
        value = vector @ matrix
        scale = np.max(np.abs(value))
        assert scale > 0
        return value / scale, np.log(scale)
    full_env = [np.ones(1)]
    box_env = np.ones(1)
    norm = restricted = 0.0
    for matrix, box in zip(summed, masked, strict=True):
        value, term = scaled(full_env[-1], matrix)
        full_env.append(value)
        norm += term
        box_env, term = scaled(box_env, box)
        restricted += term

    # Per-site marginals are computed under the unrestricted prior.
    suffix = np.ones(1)
    forbidden = []
    for matrix, blocks, left, mask in zip(summed[::-1], transfers[::-1], full_env[-2::-1], masks[::-1], strict=True):
        mass = np.einsum("a,sab,b->s", left, blocks, suffix)
        forbidden.append(mass[~mask].sum() / mass.sum())
        suffix, _ = scaled(suffix, matrix.T)
    assert np.isclose(box_env[0], 1) and np.isclose(full_env[-1][0], 1)
    return restricted - norm, float(np.mean(forbidden))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "verification")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    source = pd.read_csv(ROOT / "01_manuscrit/supplement/ESM_3.csv").set_index(["variant", "seed"])
    split = reconstruct_dataset(ROOT / "03_donnees/hydro_dataset_pcwgan_gap_clean.csv")
    conditions_hash = hashlib.sha256(np.ascontiguousarray(split.holdout_conditions).tobytes()).hexdigest()
    assert set(source.conditions_sha256.dropna()) == {conditions_hash}
    traces = np.unique(split.holdout_conditions, axis=0)
    assert len(traces) == 1 and len(split.holdout_conditions) == 234
    bins = pd.read_csv(args.out / "bin_centers_from_training.csv")
    mask = bins.allowed.to_numpy().reshape(5, 8)
    site_masks = np.tile(mask, (120, 1))
    calculated = []
    for (label, seed), record in source.iterrows():
        variant = "no_bound_exact" if label == "no_exact_prior" else label
        f = ROOT / "07_fichiers_originaux" / variant / f"seed_{seed}" / "pc_cmps_rwgan_final.pt"
        if not f.is_file():
            continue
        digest = hashlib.sha256(f.read_bytes()).hexdigest()
        assert pd.isna(record.checkpoint_sha256) or digest == record.checkpoint_sha256
        if "replay_checkpoint_sha256" in record:
            assert record.replay_checkpoint_sha256 == digest
            assert record.replay_conditions_sha256 == conditions_hash
        prior, cfg = read_prior(f)
        assert cfg["seed"] == seed and cfg["seq_len"] == 120
        assert cfg["bins"] == 8 and cfg["mps_experts"] == 3 and cfg["mps_bond_dim"] == 4
        assert cfg["non_residual_decoder"] == (variant == "non_residual_decoder")
        assert cfg["lambda_mps_bound"] == (0.0 if variant == "no_bound_exact" else 1.0)
        weights = gate_weights(prior, traces[0])
        audit = []
        for expert in range(3):
            cores = [prior[f"experts.{expert}.cores.{i}"] for i in range(len(site_masks))]
            audit.append(expert_audit(cores, site_masks))
        log_masses, forbidden_sites = np.array(audit).T
        mass = weights @ np.exp(log_masses)
        marginal = weights @ forbidden_sites
        if "replay_joint_allowed_mass_float64" in record:
            np.testing.assert_allclose(
                [mass, marginal],
                [record.replay_joint_allowed_mass_float64, record.replay_site_marginal_forbidden_fraction_float64],
                rtol=1e-8, atol=0,
            )
        rel = abs(mass - record.joint_allowed_mass) / record.joint_allowed_mass
        np.testing.assert_allclose(mass, record.joint_allowed_mass, rtol=1e-3, atol=0)
        np.testing.assert_allclose(marginal, record.site_marginal_forbidden_fraction, rtol=1e-4, atol=1e-8)
        calculated.append(dict(variant=label, seed=seed, checkpoint_sha256=digest, conditions_sha256=conditions_hash,
                               esm3_checkpoint_hash_match=not pd.isna(record.checkpoint_sha256),
                               mass_recomputed_float64=mass, mass_esm3=record.joint_allowed_mass,
                               mass_relative_error=rel, marginal_recomputed_float64=marginal,
                               marginal_esm3=record.site_marginal_forbidden_fraction))
    result = pd.DataFrame(calculated)
    result.to_csv(args.out / "prior_recomputed_from_checkpoints.csv", index=False)
    print(f"Exact MPS audit reproduced for {len(result)} runs; max relative discrepancy in joint mass "
          f"{result.mass_relative_error.max():.3g}.")


if __name__ == "__main__":
    main()
