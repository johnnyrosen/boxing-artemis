# Copilot Instructions — boxing-artemis

## Project Overview
Pure Python algorithmic library (v0.3.2, Python 3.12+) for anomaly detection, boxing, and clustering in MFL pipeline inspection data. No gRPC, no file I/O — consumed as a dependency by `data-fusion-writer` and other Artemis services.

## Build and Test Workflow
```bash
# Install (base — no ROSEN deps needed):
python -m pip install -e .[dev]

# Install with ropc (required for pre_classifier and utils/anomalies.py):
python -m pip install -e .[ropc]

# Run tests:
pytest tests/unit_tests

# Lint/format (must be clean before commit):
ruff check src/
ruff format --check src/
```

## Package Structure
- `src/boxing_artemis/algorithms/` — Core algorithms:
  - `dbscan_clustering.py` — `DBSCANClustering.cluster_boxes()`, the main DBSCAN entry point
  - `pre_classifier/anom_pre_classifier.py` — `run_pre_classifier()`, the public API consumed by `data-fusion-writer`
  - `pace.py`, `pixel_boxing.py` — Other algorithm implementations
- `src/boxing_artemis/utils/` — Shared helpers:
  - `anomalies.py` — `ropc.rpc.MflAnomaly` ↔ `PipeCoordinates` conversion; uses `ropc` (optional extra)
  - `coordinates.py` — `PipeCoordinates`, `ToolCoordinates`, `convert_angle_to_meters()`
  - `statistics.py` — `estimate_eps()` via `kneed` knee-point detection
  - `box_operations.py` — `combine_boxes()` (merges boxes into bounding envelope)

## Key Domain Concepts
- **`PipeCoordinates`**: fundamental box type — `x_min`, `x_max` (distances), `angle_min`, `angle_max`, `sp_distance`, `sp_angle`, `sp_depth`, `type`, `tool_top`.
- **`convert_angle_to_meters(angle, diameter)`**: converts angular position to arc length for DBSCAN — raw angle differences are not metric distances.
- **`estimate_eps()`**: uses `kneed` on k-NN distance graph to auto-select DBSCAN `eps`. Returns `None` if no knee found — DBSCAN falls back to default behaviour.
- **NOTH**: "Nothing" anomaly type — filtered out before matching, as they are non-features (alongside `MELO-NOTC`).
- **Pre-classifier pipeline** (`run_pre_classifier`): filters NOTH/MELO-NOTC → converts both MFL-A and Data Fusion anomalies to `PipeCoordinates` → buckets by weld segment → matches boxes via `box_operations.overlap()` (no clustering) → stamps fusion anomaly `comment` with the semicolon-separated types of all overlapping MFL boxes. `DBSCANClustering` still exists as a standalone utility but is no longer used by the pre-classifier.

## Code Conventions
- `ropc` is **optional**: base installs work without it; only `utils/anomalies.py` and `algorithms/pre_classifier/` require `[ropc]`.
- Logging: `logger = logging.getLogger(__name__)` per module, `%s`-style format strings.
- Type hints throughout: `list[T]`, `float | None` union syntax (not `Optional`).
- `DBSCANClustering.cluster_boxes` is a `@classmethod` — clustering is stateless.
- `assert` is allowed for internal contract checking (`S101` is ignored).
- Tests are excluded from ruff rules — magic numbers and relative imports are fine in `tests/`.

## Common Pitfalls
- **DBSCAN short-circuit**: if `len(boxes) < 2 * min_samples` (default: fewer than 4 boxes), clustering is skipped and boxes are returned as-is.
- **`numpy<2.0.0`** pinned — stricter than `data-fusion-writer` (`<2.2.0`); the stricter bound wins in a shared venv.
- **`angle_max += 360` wrap-around**: ROPC rejects `angle_max < angle_min`, so boxes crossing 0°/360° need correction in `utils/anomalies.py`.
- **`type` field mutated in-place** by `_clean_cluster_type()` — callers that reuse cluster objects will see the cleaned type.
- **`estimate_eps` returning `None`**: always verify in tests; `None` does not mean an error.
