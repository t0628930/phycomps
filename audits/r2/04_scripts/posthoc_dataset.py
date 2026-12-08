#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Gap-safe dataset reconstruction used by the post-hoc evaluation pipeline."""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from canonical_metrics import (
    CANONICAL_FEATURES,
    OPERATIONAL_BOUNDS,
    CanonicalScaler,
    violation_score,
)


CONDITION_COLUMNS: Tuple[str, ...] = (
    "condition_ph_reducer",
    "condition_add_water",
    "condition_nutrients_adder",
    "condition_humidifier",
    "condition_ex_fan",
)

EXPECTED_PROTOCOL_COUNTS: Dict[str, Any] = {
    "rows": 50238,
    "segments": 62,
    "windows_total": 1560,
    "train_windows": 1323,
    "purge_windows": 3,
    "holdout_windows": 234,
    "train_active_windows": 267,
    "holdout_active_windows": 0,
    "train_exhaust_fan_windows": 5,
    "holdout_duration_19_21": 233,
    "holdout_duration_19_5_20_5": 228,
    "holdout_segments": [58, 60],
}


@dataclass
class DatasetProtocol:
    seq_len: int = 120
    stride: int = 30
    max_gap_seconds: float = 60.0
    holdout_ratio: float = 0.15
    time_col: str = "timestamp"
    segment_col: str = "segment_id"

    @property
    def purge_windows(self) -> int:
        return max(0, int(math.ceil(self.seq_len / self.stride)) - 1)


@dataclass
class DatasetSplit:
    features: np.ndarray
    conditions: np.ndarray
    metadata: pd.DataFrame
    train_indices: np.ndarray
    purge_indices: np.ndarray
    holdout_indices: np.ndarray
    scaler: CanonicalScaler
    counts: Dict[str, Any]

    @property
    def train_unit(self) -> np.ndarray:
        return self.features[self.train_indices]

    @property
    def holdout_unit(self) -> np.ndarray:
        return self.features[self.holdout_indices]

    @property
    def holdout_conditions(self) -> np.ndarray:
        return self.conditions[self.holdout_indices]


def _validate_columns(frame: pd.DataFrame, protocol: DatasetProtocol) -> None:
    required = {
        protocol.time_col,
        protocol.segment_col,
        *CANONICAL_FEATURES,
        *CONDITION_COLUMNS,
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Dataset columns missing: {missing}")


def _window_frame(frame: pd.DataFrame, protocol: DatasetProtocol) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    _validate_columns(frame, protocol)
    work = frame.copy()
    work[protocol.time_col] = pd.to_datetime(work[protocol.time_col], errors="raise")
    work["_source_row"] = np.arange(len(work), dtype=int)
    work = work.sort_values([protocol.segment_col, protocol.time_col], kind="stable").reset_index(drop=True)

    feature_windows: List[np.ndarray] = []
    condition_windows: List[np.ndarray] = []
    records: List[Dict[str, Any]] = []
    window_id = 0
    for segment, group in work.groupby(protocol.segment_col, sort=True):
        group = group.sort_values(protocol.time_col, kind="stable").reset_index(drop=True)
        if len(group) < protocol.seq_len:
            continue
        feature_values = group.loc[:, list(CANONICAL_FEATURES)].to_numpy(np.float32)
        condition_values = group.loc[:, list(CONDITION_COLUMNS)].to_numpy(np.float32)
        timestamps = group[protocol.time_col].to_numpy()
        source_rows = group["_source_row"].to_numpy(int)
        for start in range(0, len(group) - protocol.seq_len + 1, protocol.stride):
            end = start + protocol.seq_len
            x = feature_values[start:end]
            c = condition_values[start:end]
            ts0 = pd.Timestamp(timestamps[start])
            ts1 = pd.Timestamp(timestamps[end - 1])
            delta_seconds = np.diff(timestamps[start:end]).astype("timedelta64[ns]").astype(np.int64) / 1e9
            active_by_condition = np.any(c > 0.5, axis=0)
            record: Dict[str, Any] = {
                "window_id": window_id,
                "segment_id": int(segment),
                "source_start_row": int(source_rows[start]),
                "source_end_row": int(source_rows[end - 1]),
                "timestamp_start": ts0.isoformat(),
                "timestamp_end": ts1.isoformat(),
                "duration_minutes": float((ts1 - ts0).total_seconds() / 60.0),
                "median_delta_seconds": float(np.median(delta_seconds)) if delta_seconds.size else 0.0,
                "max_delta_seconds": float(np.max(delta_seconds)) if delta_seconds.size else 0.0,
                "any_actuator_active": bool(active_by_condition.any()),
            }
            for index, name in enumerate(CONDITION_COLUMNS):
                record[f"active_{name}"] = bool(active_by_condition[index])
            feature_windows.append(x)
            condition_windows.append(c)
            records.append(record)
            window_id += 1
    if not feature_windows:
        raise ValueError("No gap-safe windows could be constructed")
    return (
        np.stack(feature_windows).astype(np.float32),
        np.stack(condition_windows).astype(np.float32),
        pd.DataFrame.from_records(records),
    )


def reconstruct_dataset(csv_path: Path, protocol: DatasetProtocol | None = None) -> DatasetSplit:
    protocol = protocol or DatasetProtocol()
    frame = pd.read_csv(csv_path)
    features, conditions, metadata = _window_frame(frame, protocol)
    n_total = len(features)
    n_holdout = max(1, int(n_total * protocol.holdout_ratio))
    holdout_start = n_total - n_holdout
    train_end = max(0, holdout_start - protocol.purge_windows)
    if train_end < 2:
        raise ValueError("Not enough training windows after purge")
    train_indices = np.arange(0, train_end, dtype=int)
    purge_indices = np.arange(train_end, holdout_start, dtype=int)
    holdout_indices = np.arange(holdout_start, n_total, dtype=int)
    metadata = metadata.copy()
    metadata["split"] = "train"
    metadata.loc[purge_indices, "split"] = "purge"
    metadata.loc[holdout_indices, "split"] = "holdout"

    scaler = CanonicalScaler.fit(features[train_indices], CANONICAL_FEATURES)
    train_meta = metadata.iloc[train_indices]
    holdout_meta = metadata.iloc[holdout_indices]
    counts: Dict[str, Any] = {
        "rows": int(len(frame)),
        "segments": int(frame[protocol.segment_col].nunique()),
        "windows_total": int(n_total),
        "train_windows": int(len(train_indices)),
        "purge_windows": int(len(purge_indices)),
        "holdout_windows": int(len(holdout_indices)),
        "train_active_windows": int(train_meta["any_actuator_active"].sum()),
        "holdout_active_windows": int(holdout_meta["any_actuator_active"].sum()),
        "train_exhaust_fan_windows": int(train_meta["active_condition_ex_fan"].sum()),
        "holdout_duration_19_21": int(holdout_meta["duration_minutes"].between(19.0, 21.0, inclusive="both").sum()),
        "holdout_duration_19_5_20_5": int(holdout_meta["duration_minutes"].between(19.5, 20.5, inclusive="both").sum()),
        "holdout_segments": sorted(int(x) for x in holdout_meta["segment_id"].unique()),
        "seq_len": int(protocol.seq_len),
        "stride": int(protocol.stride),
        "max_gap_seconds": float(protocol.max_gap_seconds),
        "holdout_ratio": float(protocol.holdout_ratio),
    }
    return DatasetSplit(
        features=features,
        conditions=conditions,
        metadata=metadata,
        train_indices=train_indices,
        purge_indices=purge_indices,
        holdout_indices=holdout_indices,
        scaler=scaler,
        counts=counts,
    )


def validate_expected_counts(split: DatasetSplit) -> List[str]:
    errors = []
    for key, expected in EXPECTED_PROTOCOL_COUNTS.items():
        actual = split.counts.get(key)
        if actual != expected:
            errors.append(f"{key}: expected {expected!r}, got {actual!r}")
    return errors


def bounds_audit(split: DatasetSplit) -> pd.DataFrame:
    train = split.train_unit
    holdout = split.holdout_unit
    rows = []
    for feature_index, feature in enumerate(CANONICAL_FEATURES):
        train_values = train[:, :, feature_index].reshape(-1)
        q01, q99 = np.quantile(train_values, [0.01, 0.99])
        historical_low, historical_high = OPERATIONAL_BOUNDS[feature]
        holdout_values = holdout[:, :, feature_index]
        hist_violation = float(np.mean((holdout_values < historical_low) | (holdout_values > historical_high)))
        train_violation = float(np.mean((holdout_values < q01) | (holdout_values > q99)))
        rows.append({
            "feature": feature,
            "historical_low": float(historical_low),
            "historical_high": float(historical_high),
            "training_q01": float(q01),
            "training_q99": float(q99),
            "holdout_violation_historical_feature": hist_violation,
            "holdout_violation_training_quantiles_feature": train_violation,
            "provenance": "historical_envelope_vs_training_only_sensitivity",
        })
    return pd.DataFrame(rows)


def write_data_audit(split: DatasetSplit, outdir: Path, strict: bool = False) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    errors = validate_expected_counts(split)
    payload = dict(split.counts)
    payload["expected_profile_errors"] = errors
    payload["strict_profile_passed"] = not errors
    (outdir / "protocol_counts.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    split.metadata.iloc[split.holdout_indices].to_csv(outdir / "holdout_window_metadata.csv", index=False)

    supports = []
    for column in CONDITION_COLUMNS:
        active_col = f"active_{column}"
        supports.append({
            "condition": column,
            "train_windows_active": int(split.metadata.iloc[split.train_indices][active_col].sum()),
            "holdout_windows_active": int(split.metadata.iloc[split.holdout_indices][active_col].sum()),
        })
    pd.DataFrame(supports).to_csv(outdir / "actuator_support.csv", index=False)
    bounds_audit(split).to_csv(outdir / "bounds_audit.csv", index=False)

    regular_mask = split.metadata.iloc[split.holdout_indices]["duration_minutes"].between(
        19.5, 20.5, inclusive="both"
    ).to_numpy(bool)
    np.save(outdir / "regular_holdout_indices.npy", np.flatnonzero(regular_mask).astype(np.int64))
    (outdir / "canonical_scaler.json").write_text(
        json.dumps(split.scaler.as_dict(), indent=2), encoding="utf-8"
    )
    if strict and errors:
        raise ValueError("Dataset protocol mismatch:\n- " + "\n- ".join(errors))


def main() -> int:
    parser = argparse.ArgumentParser(description="Reconstruct and audit the canonical hydroponic hold-out")
    parser.add_argument("--data-csv", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--seq-len", type=int, default=120)
    parser.add_argument("--stride", type=int, default=30)
    parser.add_argument("--holdout", type=float, default=0.15)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    split = reconstruct_dataset(
        args.data_csv,
        DatasetProtocol(seq_len=args.seq_len, stride=args.stride, holdout_ratio=args.holdout),
    )
    write_data_audit(split, args.outdir, strict=args.strict)
    print(json.dumps(split.counts, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
