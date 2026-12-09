"""Evaluate Fusion windows and export conservative box decisions to Excel."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from dbfread import DBF
from openpyxl import Workbook

from .features import extract_sample, read_fusion
from .model import load_model, predict

EXCEL_DATA_ROWS = 1_048_575


def load_exchange(path):
    """Load and validate exchange box IDs and geometry."""
    table = DBF(str(path), load=False, char_decode_errors="ignore", ignore_missing_memofile=True)
    needed = ["ID", "DISTANCE", "LENGTH", "ANGLE", "WIDTH"]
    missing = set(needed) - set(table.field_names)
    if missing:
        raise ValueError(f"Exchange is missing fields: {sorted(missing)}")
    boxes = pd.DataFrame.from_records(
        ((r["ID"], r["DISTANCE"], r["LENGTH"], r["ANGLE"], r["WIDTH"]) for r in table),
        columns=needed,
    )
    if boxes.empty or boxes.ID.isna().any() or (boxes.ID.astype(str).str.strip() == "").any():
        raise ValueError("Exchange has no records or contains empty IDs")
    if boxes.ID.duplicated().any():
        raise ValueError("Exchange box IDs must be unique")
    for column in needed[1:]:
        boxes[column] = pd.to_numeric(boxes[column], errors="raise")
    if not np.isfinite(boxes[needed[1:]].to_numpy()).all() or (boxes.LENGTH < 0).any() or (boxes.WIDTH < 0).any():
        raise ValueError("Exchange contains invalid coordinates, lengths or widths")
    boxes["x1"] = boxes.DISTANCE + boxes.LENGTH / 1000
    return boxes.sort_values("DISTANCE").reset_index(drop=True)


def write_rows(workbook, name, headers, rows):
    """Write rows to numbered worksheets, respecting Excel's row limit."""
    sheet = None
    count = 0
    part = 0
    for row in rows:
        if sheet is None or count == EXCEL_DATA_ROWS:
            part += 1
            sheet = workbook.create_sheet(f"{name}_{part}")
            sheet.append(headers)
            count = 0
        sheet.append([None if pd.isna(value) else value for value in row])
        count += 1
    if sheet is None:
        sheet = workbook.create_sheet(f"{name}_1")
        sheet.append(headers)


def _validate_paths(mfl_dir, fusion_dir, mask_dir, exchange, output):
    for folder in (mfl_dir, fusion_dir, mask_dir / "cf_mask", mask_dir / "ro_mask"):
        if not folder.is_dir():
            raise FileNotFoundError(f"Required directory does not exist: {folder}")
    if not exchange.is_file():
        raise FileNotFoundError(f"Exchange file not found: {exchange}")
    if output.suffix.lower() != ".xlsx":
        raise ValueError("Output must be an .xlsx file")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")


def _fusion_files(fusion_dir, samples):
    files = sorted(fusion_dir.glob("*.csv"))
    if samples is not None:
        requested = set(samples)
        files = [p for p in files if p.stem in requested]
        missing = requested - {p.stem for p in files}
        if missing:
            raise FileNotFoundError(f"Fusion samples not found: {sorted(missing)}")
    if not files:
        raise ValueError(f"No Fusion CSV files found in {fusion_dir}")
    return files


def _collect_windows(files, boxes, mfl_dir, mask_dir):
    distances = boxes.DISTANCE.to_numpy()
    prefix_max_end = np.maximum.accumulate(boxes.x1.to_numpy())
    evaluated, incomplete, issues = [], [], []
    for index, file in enumerate(files, 1):
        image, axial, circ = read_fusion(file)
        first = np.searchsorted(prefix_max_end, axial.min(), side="left")
        last = np.searchsorted(distances, axial.max(), side="right")
        overlapping = boxes.iloc[first:last]
        overlapping = overlapping[overlapping.x1 >= axial.min()]
        if overlapping.empty:
            continue
        paths = {
            "MFLA": mfl_dir / f"{file.stem}.npy",
            "CF mask": mask_dir / "cf_mask" / f"{file.stem}.npy",
            "RO mask": mask_dir / "ro_mask" / f"{file.stem}.npy",
        }
        missing = [f"{name}: {path}" for name, path in paths.items() if not path.is_file()]
        if missing:
            reason = "Missing " + "; ".join(missing)
            issues.append((file.stem, reason, len(overlapping)))
            incomplete.extend((box_id, file.stem, reason) for box_id in overlapping.ID)
            continue
        mfl = np.load(paths["MFLA"], allow_pickle=False).astype(float)
        cf = np.load(paths["CF mask"], allow_pickle=False).astype(bool)
        ro = np.load(paths["RO mask"], allow_pickle=False).astype(bool)
        if not cf.any():
            reason = "Empty CF mask"
            issues.append((file.stem, reason, len(overlapping)))
            incomplete.extend((box_id, file.stem, reason) for box_id in overlapping.ID)
            continue
        rows = extract_sample(image, axial, circ, mfl, cf, ro, overlapping)
        for row in rows:
            row["sample"] = file.stem
        evaluated.extend(rows)
        ids = {row["box_id"] for row in rows}
        incomplete.extend(
            (box_id, file.stem, "Outside RO mask or no Fusion data") for box_id in overlapping.ID if box_id not in ids
        )
        if index % 250 == 0:
            print(f"Processed {index}/{len(files)} Fusion samples", flush=True)

    if issues:
        warnings.warn(f"{len(issues)} samples skipped; see Excel SampleIssues sheet", stacklevel=2)
    if not evaluated:
        raise ValueError("No boxes were eligible for model evaluation; no output written")
    return evaluated, incomplete, issues


def _score_windows(evaluated, incomplete, model):
    features = pd.DataFrame(evaluated)
    grouped = features.groupby("sample")
    features["peak_rel"] = features.peak / grouped.peak.transform("median")
    median_mean = grouped["mean"].transform("median")
    features["mean_rel"] = features["mean"] / median_mean.where(median_mean > 0)
    features["n_boxes"] = grouped.peak.transform("size")
    features["score"], features["model_removed"], features["filtered"] = predict(features, model)
    summary = (
        features.groupby("box_id", sort=False)
        .agg(
            evaluated_windows=("sample", "size"),
            model_removed_windows=("model_removed", "sum"),
            removed_windows=("filtered", "sum"),
            all_removed=("filtered", "all"),
        )
        .reset_index()
    )
    unknown = pd.DataFrame(incomplete, columns=["box_id", "sample", "reason"])
    if unknown.empty:
        summary["unevaluated_windows"] = 0
    else:
        counts = unknown.groupby("box_id").size().rename("unevaluated_windows")
        summary = summary.join(counts, on="box_id")
        summary["unevaluated_windows"] = summary.unevaluated_windows.fillna(0).astype(int)
    summary["status"] = np.where(summary.unevaluated_windows > 0, "incomplete", "evaluated")
    summary["filtered"] = pd.Series(
        [
            None if incomplete_count else bool(removed)
            for incomplete_count, removed in zip(summary.unevaluated_windows, summary.all_removed, strict=True)
        ],
        dtype=object,
    )
    return features, summary, unknown


def _write_results(output, scored, issues, run_info):
    features, summary, unknown = scored
    output.parent.mkdir(parents=True, exist_ok=True)
    workbook = Workbook(write_only=True)
    summary_cols = ["box_id", "filtered"]
    detail_cols = [
        "box_id",
        "status",
        "evaluated_windows",
        "unevaluated_windows",
        "model_removed_windows",
        "removed_windows",
    ]
    window_cols = ["box_id", "sample", "peak", "area", "score", "model_removed", "filtered"]
    write_rows(workbook, "BoxResults", summary_cols, summary[summary_cols].itertuples(index=False, name=None))
    write_rows(workbook, "BoxDetails", detail_cols, summary[detail_cols].itertuples(index=False, name=None))
    write_rows(workbook, "WindowResults", window_cols, features[window_cols].itertuples(index=False, name=None))
    unknown = unknown[unknown.box_id.isin(summary.box_id)]
    write_rows(workbook, "IncompleteWindows", list(unknown.columns), unknown.itertuples(index=False, name=None))
    write_rows(workbook, "SampleIssues", ["sample", "reason", "overlapping_box_count"], issues)
    write_rows(
        workbook,
        "RunInfo",
        ["key", "value"],
        [
            ("model", "mono+pw; base+rel+mfl+fcontrast"),
            ("train_projects", run_info["model"]["training_projects"]),
            ("training_non_noth_limit_pct", run_info["model"]["limit_pct"]),
            ("model_threshold", run_info["model"]["threshold"]),
            ("peak_protection", "Fusion peak >= 25 is kept after model scoring"),
            ("aggregation", "delete only if all overlapping windows are evaluated and deleted"),
            ("fusion_samples_considered", run_info["sample_count"]),
            ("evaluated_box_ids", len(summary)),
            ("skipped_samples", len(issues)),
            ("exchange", str(run_info["exchange"])),
            ("fusion", str(run_info["fusion_dir"])),
            ("mfla", str(run_info["mfl_dir"])),
            ("masks", str(run_info["mask_dir"])),
        ],
    )
    workbook.save(output)
    print(
        f"Saved {output}: {len(summary)} evaluated IDs, {len(features)} window results, "
        f"{int((summary.status == 'incomplete').sum())} incomplete IDs",
        flush=True,
    )
    return output


def run_filter(mfla_path, fusion_path, exchange_path, mask_path, output_path, model_path=None, samples=None):  # noqa: PLR0913
    """Run per-window model scores and conservatively merge by exchange ID."""
    mfl_dir, fusion_dir, mask_dir = map(Path, (mfla_path, fusion_path, mask_path))
    exchange, output = Path(exchange_path), Path(output_path)
    _validate_paths(mfl_dir, fusion_dir, mask_dir, exchange, output)
    model = load_model(model_path) if model_path else load_model()
    files = _fusion_files(fusion_dir, samples)
    evaluated, incomplete, issues = _collect_windows(files, load_exchange(exchange), mfl_dir, mask_dir)
    scored = _score_windows(evaluated, incomplete, model)
    run_info = {
        "model": model,
        "sample_count": len(files),
        "exchange": exchange,
        "fusion_dir": fusion_dir,
        "mfl_dir": mfl_dir,
        "mask_dir": mask_dir,
    }
    return _write_results(output, scored, issues, run_info)
