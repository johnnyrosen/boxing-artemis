"""Boxing algorithm for Data Fusion data."""

import logging
from collections import deque
from collections.abc import Callable, Generator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import xarray as xr

from boxing_artemis.utils.array_operations import get_subarray, get_subarray_peak
from boxing_artemis.utils.box_operations import (
    convert_to_coords_box,
)
from boxing_artemis.utils.coordinates import (
    ToolCoordinates,
    get_feature_bounds,
)
from boxing_artemis.utils.debug.extract_debugging import SplitDebugInputs, save_split_pixelized_debug_plots
from boxing_artemis.utils.debug.split_debugging import (
    get_feature_boxes_before_splitting,
    save_labeled_overview_image,
    save_split_debug_image,
    write_split_debug_manifest,
)
from boxing_artemis.utils.image_manipulation import (
    calculate_s3,
    density,
    find_best_split,
    label_with_wraparound,
    pixelate,
)

logger = logging.getLogger(__name__)


@dataclass
class SplitRunState:
    """Run-scoped settings and split processing state."""

    min_dim: int
    scale: int
    threshold: int
    scaling: tuple[int, int]
    step: int
    test_func: Callable[[np.ndarray], float]
    comparison_mode: str
    stopping_threshold: float
    axial_min_size: int
    circ_min_size: int
    chunk_label: str | None
    debug_step: int = 0
    debug_events: list[dict] = field(default_factory=list)
    feature_bounds_for_overview: list[tuple[int, int, int, int, int]] = field(default_factory=list)
    labeled_width: int = 0


@dataclass
class FeatureState:
    """Mutable state while processing a single connected feature."""

    feature_index: int
    min_row: int
    min_col: int
    max_row: int
    max_col: int
    features_array: np.ndarray
    original_box: np.ndarray
    queue: deque[tuple[int, int, int, int]]
    height: int
    width: int
    split_count: int = 0
    final_boxes_local: list[tuple[int, int, int, int]] = field(default_factory=list)


@dataclass
class SplitDecision:
    """Decision payload for whether a box should be finalized or split."""

    idx_0: int
    val_0: float
    idx_1: int
    val_1: float
    score: float
    under_stopping_threshold: bool
    no_good_split: bool
    under_min_dimensions: bool
    has_large_empty_half: bool
    split_row_wise: bool
    chosen_axis: int
    chosen_idx: int
    should_finalize: bool


class PixelBoxing:
    """Base class for boxing algorithms."""

    depth_threshold = 10.0
    scale = 25

    def __init__(
        self,
        profile_dataset: xr.Dataset,
        diameter: float,
        start_index: int = 0,
    ):
        """
        Initialize the boxing algorithm with data.

        Parameters
        ----------
        data : np.ndarray
            The 2D NumPy array containing the data.
        start_index : int
            Global row of the first sample, so pixelation blocks line up with the extract and reader.
        """
        self.data = profile_dataset["profile"].data
        self.diameter = diameter
        self.start_index = start_index
        self.logdistance = profile_dataset.log_distance.data
        self.angles = profile_dataset.angles.data
        self.top = profile_dataset["tool_top"].data.reshape(-1, 1)
        self.debug = False
        self.debug_output_dir: str | None = None
        self._resolved_debug_output_dir: str | None = None

    def _get_offset_tool_coords(
        self, box: tuple, offset: tuple, max_width: int, mask: np.ndarray | None = None
    ) -> ToolCoordinates:
        """Convert a box to tool coordinates with an offset.

        Parameters
        ----------
        box : tuple
            The box to convert. A tuple of (x_min, y_min, x_max, y_max) coordinates.
        offset : tuple
            The offset to apply to the box. A tuple of (x_offset, y_offset) coordinates.
        max_width : int
            The maximum width of the box.

        Returns
        -------
        ToolCoordinates
            The converted box in tool coordinates.
        """
        box_coords = (
            offset[0] + box[0],
            (offset[1] + box[1]) % max_width,
            offset[0] + box[2],
            (offset[1] + box[3]) % max_width,
        )
        box = convert_to_coords_box(box_coords, self.logdistance, self.angles)
        top = self.top[np.argmin(np.abs(self.logdistance - box[0]))][0]
        tool_box = ToolCoordinates(box[0], box[1], box[2], box[3], top)
        sp_dist, sp_angle, sp_depth = self._get_subarray_peak(tool_box, mask=mask)
        tool_box.sp_distance = sp_dist
        tool_box.sp_angle = sp_angle
        tool_box.sp_depth = sp_depth / 100

        return tool_box

    def _split_box(
        self,
        split_row_wise: bool,
        current_box: tuple,
        feature_array: np.ndarray,
        idx_0: int,
        idx_1: int,
    ) -> Generator[tuple]:
        """Split the current box either row-wise or column-wise."""
        density_threshold = 0.01
        min_dim = 3
        debug = self.debug

        if split_row_wise:
            # Split along rows
            box1 = (current_box[0], current_box[1], current_box[0] + idx_0 - 1, current_box[3])
            box2 = (current_box[0] + idx_0, current_box[1], current_box[2], current_box[3])
            # Check if we should keep the boxes
            feature_array_1 = feature_array[:idx_0, :]
            feature_array_2 = feature_array[idx_0:, :]
            split_axis = 0
            split_index = idx_0
        else:
            # Split along columns
            box1 = (current_box[0], current_box[1], current_box[2], current_box[1] + idx_1 - 1)
            box2 = (current_box[0], current_box[1] + idx_1, current_box[2], current_box[3])
            # Check if we should keep the boxes
            feature_array_1 = feature_array[:, :idx_1]
            feature_array_2 = feature_array[:, idx_1:]
            split_axis = 1
            split_index = idx_1

        density_1 = density(feature_array_1)
        density_2 = density(feature_array_2)
        box1_dims = (box1[2] - box1[0], box1[3] - box1[1])
        box2_dims = (box2[2] - box2[0], box2[3] - box2[1])
        box1_acceptable = box1_dims[0] > min_dim and box1_dims[1] > min_dim and density_1 > density_threshold
        box2_acceptable = box2_dims[0] > min_dim and box2_dims[1] > min_dim and density_2 > density_threshold

        if debug:
            logger.debug(
                "Split axis=%s idx=%s current=%s child1=%s accepted=%s density=%.4f child2=%s accepted=%s density=%.4f",
                split_axis,
                split_index,
                current_box,
                box1,
                box1_acceptable,
                density_1,
                box2,
                box2_acceptable,
                density_2,
            )

        if box1_acceptable:
            yield box1
        if box2_acceptable:
            yield box2
        if not box1_acceptable and not box2_acceptable:
            # If neither box is acceptable, keep the original box
            if debug:
                logger.debug(
                    "Rejected both child boxes, preserving current box=%s because density/size checks failed.",
                    current_box,
                )
            yield current_box

    def _build_split_run_state(
        self,
        scale: int,
        threshold: int,
        use_density_separation: bool,
    ) -> SplitRunState:
        min_dim = 3
        axial_scaling_factor = 0.9144
        if use_density_separation:
            test_func = density
            comparison_mode = "density_separation"
            stopping_threshold = 0.08
            axial_min_size = 2 * scale
            circ_min_size = 2 * round(scale * self.diameter / axial_scaling_factor)
        else:
            test_func = calculate_s3
            comparison_mode = "max_improvement"
            stopping_threshold = 100
            axial_min_size = 5 * scale
            circ_min_size = 5 * round(scale * self.diameter / axial_scaling_factor)

        chunk_label = None
        if self.debug:
            chunk_label = f"dist_{float(np.min(self.logdistance)):.2f}_{float(np.max(self.logdistance)):.2f}".replace(
                "-", "m"
            ).replace(".", "p")
            if self.debug_output_dir is None:
                self._resolved_debug_output_dir = f"{chunk_label}_{comparison_mode}"
            else:
                self._resolved_debug_output_dir = str(Path(self.debug_output_dir) / f"{chunk_label}_{comparison_mode}")
        else:
            self._resolved_debug_output_dir = None

        scaling = (scale, round(scale * self.diameter / axial_scaling_factor))
        return SplitRunState(
            min_dim=min_dim,
            scale=scale,
            threshold=threshold,
            scaling=scaling,
            step=1,
            test_func=test_func,
            comparison_mode=comparison_mode,
            stopping_threshold=stopping_threshold,
            axial_min_size=axial_min_size,
            circ_min_size=circ_min_size,
            chunk_label=chunk_label,
        )

    def _record_debug_event(  # noqa: PLR0913
        self,
        run_state: SplitRunState,
        *,
        feature_index: int,
        event: str,
        reason: str,
        current_box: tuple[int, int, int, int] | None = None,
        original_box: np.ndarray | None = None,
        min_row: int | None = None,
        min_col: int | None = None,
        split_axis: int | None = None,
        split_idx: int | None = None,
        boxes_to_draw: list[tuple[tuple[int, int, int, int], str]] | None = None,
        extra: dict | None = None,
    ) -> None:
        if not self.debug:
            return

        image_path = None
        if original_box is not None:
            image_path = save_split_debug_image(
                original_box,
                feature_index=feature_index,
                step_index=run_state.debug_step,
                event=event,
                current_box=current_box,
                split_axis=split_axis,
                split_idx=split_idx,
                boxes_to_draw=boxes_to_draw,
                reason=reason,
                output_dir=self._resolved_debug_output_dir,
                global_row_offset=min_row or 0,
                global_col_offset=min_col or 0,
                logdistance=self.logdistance,
                angles=self.angles,
            )

        event_row = {
            "step": run_state.debug_step,
            "feature": feature_index,
            "event": event,
            "reason": reason,
            "current_box": list(current_box) if current_box is not None else None,
            "split_axis": split_axis,
            "split_idx": split_idx,
            "image": image_path,
        }
        if extra is not None:
            event_row["details"] = extra

        run_state.debug_events.append(event_row)
        run_state.debug_step += 1

    def _create_feature_state(
        self,
        labeled_array: np.ndarray,
        feature_index: int,
        run_state: SplitRunState,
    ) -> FeatureState:
        bounds_buffer = (0, 0)
        min_row, min_col, max_row, max_col = get_feature_bounds(
            labeled_array, feature=feature_index + 1, buffer=bounds_buffer
        )
        if self.debug:
            run_state.feature_bounds_for_overview.append((feature_index, min_row, min_col, max_row, max_col))

        features_array = np.zeros_like(labeled_array)
        features_array[labeled_array == feature_index + 1] = 1

        original_box = get_subarray(features_array, (min_row, min_col, max_row, max_col), threshold=run_state.min_dim)
        height, width = original_box.shape

        self._record_debug_event(
            run_state,
            feature_index=feature_index,
            event="feature_start",
            reason=f"bounds=({min_row},{min_col},{max_row},{max_col})",
            current_box=(0, 0, height - 1, width - 1),
            original_box=original_box,
            min_row=min_row,
            min_col=min_col,
            extra={"bounds": [min_row, min_col, max_row, max_col], "shape": [height, width]},
        )

        return FeatureState(
            feature_index=feature_index,
            min_row=min_row,
            min_col=min_col,
            max_row=max_row,
            max_col=max_col,
            features_array=features_array,
            original_box=original_box,
            queue=deque([(0, 0, height - 1, width - 1)]),
            height=height,
            width=width,
        )

    def _evaluate_split(
        self,
        feature_array: np.ndarray,
        current_box: tuple[int, int, int, int],
        run_state: SplitRunState,
    ) -> SplitDecision:
        idx_0, val_0 = find_best_split(
            feature_array,
            axis=0,
            step=run_state.step,
            mode=run_state.comparison_mode,
            min_split_size=10,
        )
        idx_1, val_1 = find_best_split(
            feature_array,
            axis=1,
            step=run_state.step,
            mode=run_state.comparison_mode,
            min_split_size=10,
        )
        score = run_state.test_func(feature_array)

        best_split_value = max(val_0, val_1)
        if run_state.comparison_mode == "density_separation":
            under_stopping_threshold = best_split_value <= run_state.stopping_threshold
        else:
            under_stopping_threshold = best_split_value <= (score + run_state.stopping_threshold)

        row_split_is_edge = idx_0 <= 1 or idx_0 >= feature_array.shape[0] - 1
        col_split_is_edge = idx_1 <= 1 or idx_1 >= feature_array.shape[1] - 1
        no_good_split = row_split_is_edge and col_split_is_edge
        under_min_dimensions = (
            current_box[2] - current_box[0] < run_state.axial_min_size
            and current_box[3] - current_box[1] < run_state.circ_min_size
        )

        empty_half_density_threshold = 0.05
        split_row_wise = val_0 > val_1
        chosen_axis = 0 if split_row_wise else 1
        chosen_idx = idx_0 if split_row_wise else idx_1
        if chosen_idx > 1:
            part_a = feature_array[:chosen_idx, :] if chosen_axis == 0 else feature_array[:, :chosen_idx]
            part_b = feature_array[chosen_idx:, :] if chosen_axis == 0 else feature_array[:, chosen_idx:]
            has_large_empty_half = (
                density(part_a) < empty_half_density_threshold or density(part_b) < empty_half_density_threshold
            )
        else:
            has_large_empty_half = False

        should_finalize = self._if_should_finalize(
            under_min_dimensions=under_min_dimensions,
            under_stopping_threshold=under_stopping_threshold,
            no_good_split=no_good_split,
            has_large_empty_half=has_large_empty_half,
        )

        return SplitDecision(
            idx_0=idx_0,
            val_0=val_0,
            idx_1=idx_1,
            val_1=val_1,
            score=score,
            under_stopping_threshold=under_stopping_threshold,
            no_good_split=no_good_split,
            under_min_dimensions=under_min_dimensions,
            has_large_empty_half=has_large_empty_half,
            split_row_wise=split_row_wise,
            chosen_axis=chosen_axis,
            chosen_idx=chosen_idx,
            should_finalize=should_finalize,
        )

    def _if_should_finalize(
        self,
        *,
        under_min_dimensions: bool,
        under_stopping_threshold: bool,
        no_good_split: bool,
        has_large_empty_half: bool,
    ) -> bool:
        """Return whether a box should be finalized instead of split."""
        return under_min_dimensions or ((under_stopping_threshold or no_good_split) and not has_large_empty_half)

    def _get_triggered_finalize_conditions(self, decision: SplitDecision) -> list[str]:
        """Return the stopping conditions that caused a box to be finalized."""
        triggered_conditions: list[str] = []
        if decision.under_min_dimensions:
            triggered_conditions.append("under_min_dimensions")
        if decision.under_stopping_threshold and not decision.has_large_empty_half:
            triggered_conditions.append("under_stopping_threshold")
        if decision.no_good_split and not decision.has_large_empty_half:
            triggered_conditions.append("no_good_split")
        if len(triggered_conditions) == 0:
            triggered_conditions.append("unknown")
        return triggered_conditions

    def _debug_log_split_decision(
        self,
        feature_state: FeatureState,
        run_state: SplitRunState,
        current_box: tuple[int, int, int, int],
        decision: SplitDecision,
    ) -> None:
        if not self.debug:
            return

        logger.debug(
            "Feature %s step=%s box=%s score=%.3f row_split=(idx=%s,val=%.3f) col_split=(idx=%s,val=%.3f) "
            "stopping=%s no_good=%s under_min=%s force_split=%s threshold=%s mode=%s",
            feature_state.feature_index,
            run_state.debug_step,
            current_box,
            decision.score,
            decision.idx_0,
            decision.val_0,
            decision.idx_1,
            decision.val_1,
            decision.under_stopping_threshold,
            decision.no_good_split,
            decision.under_min_dimensions,
            decision.has_large_empty_half,
            run_state.stopping_threshold,
            run_state.comparison_mode,
        )

    def _build_finalize_extra_from_decision(
        self,
        decision: SplitDecision,
        current_box: tuple[int, int, int, int],
        run_state: SplitRunState,
    ) -> dict:
        if not self.debug:
            return {"reason": "finalized"}

        triggered_conditions = self._get_triggered_finalize_conditions(decision)
        return {
            "reason": (
                "finalized due to stopping condition(s): "
                f"triggered_by={','.join(triggered_conditions)} "
                f"(force_split={decision.has_large_empty_half})"
            ),
            "score": decision.score,
            "row_split": [decision.idx_0, decision.val_0],
            "col_split": [decision.idx_1, decision.val_1],
            "under_stopping_threshold": decision.under_stopping_threshold,
            "no_good_split": decision.no_good_split,
            "under_min_dimensions": decision.under_min_dimensions,
            "has_large_empty_half": decision.has_large_empty_half,
            "triggered_conditions": triggered_conditions,
            "comparison_mode": run_state.comparison_mode,
            "stopping_threshold": run_state.stopping_threshold,
            "current_box_dims": [
                current_box[2] - current_box[0],
                current_box[3] - current_box[1],
            ],
            "axial_min_size": run_state.axial_min_size,
            "circ_min_size": run_state.circ_min_size,
        }

    def _build_rejected_split_extra(self, decision: SplitDecision) -> dict:
        if not self.debug:
            return {"reason": "finalized"}
        return {
            "reason": "finalized because split_box rejected both child boxes due to density/size constraints",
            "score": decision.score,
            "row_split": [decision.idx_0, decision.val_0],
            "col_split": [decision.idx_1, decision.val_1],
            "split_outcome": "split_box rejected all children",
        }

    def _debug_record_split_candidate_events(
        self,
        feature_state: FeatureState,
        run_state: SplitRunState,
        current_box: tuple[int, int, int, int],
        decision: SplitDecision,
        next_boxes: list[tuple[int, int, int, int]],
    ) -> None:
        if not self.debug:
            return

        split_candidates = (
            [
                (current_box[0], current_box[1], current_box[0] + decision.idx_0 - 1, current_box[3]),
                (current_box[0] + decision.idx_0, current_box[1], current_box[2], current_box[3]),
            ]
            if decision.split_row_wise
            else [
                (current_box[0], current_box[1], current_box[2], current_box[1] + decision.idx_1 - 1),
                (current_box[0], current_box[1] + decision.idx_1, current_box[2], current_box[3]),
            ]
        )
        candidate_draw = [(candidate, "candidate") for candidate in split_candidates]
        accepted_set = set(next_boxes)
        result_draw = [
            (candidate, "accepted" if candidate in accepted_set else "rejected") for candidate in split_candidates
        ]
        self._record_debug_event(
            run_state,
            feature_index=feature_state.feature_index,
            event="split_candidate",
            reason=f"evaluating split axis={decision.chosen_axis} idx={decision.chosen_idx}",
            current_box=current_box,
            original_box=feature_state.original_box,
            min_row=feature_state.min_row,
            min_col=feature_state.min_col,
            split_axis=decision.chosen_axis,
            split_idx=decision.chosen_idx,
            boxes_to_draw=candidate_draw,
        )
        self._record_debug_event(
            run_state,
            feature_index=feature_state.feature_index,
            event="split_result",
            reason=f"kept={len(next_boxes)} dropped={2 - len(next_boxes)}",
            current_box=current_box,
            original_box=feature_state.original_box,
            min_row=feature_state.min_row,
            min_col=feature_state.min_col,
            split_axis=decision.chosen_axis,
            split_idx=decision.chosen_idx,
            boxes_to_draw=result_draw,
            extra={"next_boxes": [list(box) for box in next_boxes]},
        )

    def _debug_record_feature_completion(
        self,
        feature_state: FeatureState,
        run_state: SplitRunState,
    ) -> None:
        if not self.debug:
            return

        completion_box = (
            feature_state.final_boxes_local[0]
            if feature_state.final_boxes_local
            else (0, 0, feature_state.height - 1, feature_state.width - 1)
        )
        split_state = "with split" if feature_state.split_count > 0 else "without split"
        self._record_debug_event(
            run_state,
            feature_index=feature_state.feature_index,
            event="feature_complete",
            reason=(
                f"feature finished {split_state} "
                f"(split_count={feature_state.split_count}, final_boxes={len(feature_state.final_boxes_local)})"
            ),
            current_box=completion_box,
            original_box=feature_state.original_box,
            min_row=feature_state.min_row,
            min_col=feature_state.min_col,
            boxes_to_draw=[(box, "finalized") for box in feature_state.final_boxes_local],
            extra={
                "split_count": feature_state.split_count,
                "final_boxes": [list(box) for box in feature_state.final_boxes_local],
                "comparison_mode": run_state.comparison_mode,
            },
        )

    def _finalize_current_box(
        self,
        current_box: tuple[int, int, int, int],
        feature_state: FeatureState,
        run_state: SplitRunState,
        boxes: list[ToolCoordinates],
        extra: dict,
    ) -> None:
        final_box = self._get_offset_tool_coords(
            current_box,
            (feature_state.min_row, feature_state.min_col),
            run_state.labeled_width,
            mask=feature_state.features_array,
        )
        boxes.append(final_box)

        if self.debug:
            feature_state.final_boxes_local.append(current_box)
            self._record_debug_event(
                run_state,
                feature_index=feature_state.feature_index,
                event="finalize",
                reason=extra.get("reason", "finalized"),
                current_box=current_box,
                original_box=feature_state.original_box,
                min_row=feature_state.min_row,
                min_col=feature_state.min_col,
                boxes_to_draw=[(current_box, "finalized")],
                extra=extra,
            )

    def _process_feature(
        self,
        feature_state: FeatureState,
        run_state: SplitRunState,
        boxes: list[ToolCoordinates],
    ) -> None:
        skip = feature_state.height <= run_state.min_dim or feature_state.width <= run_state.min_dim
        if skip:
            logger.debug(
                "Box is too small to split, preserving as-is, %i, %i, %i, %i",
                feature_state.min_row,
                feature_state.min_col,
                feature_state.max_row,
                feature_state.max_col,
            )
            boxes.append(
                self._get_offset_tool_coords(
                    feature_state.queue[0], (feature_state.min_row, feature_state.min_col), run_state.labeled_width
                )
            )
            if self.debug:
                feature_state.final_boxes_local.append(feature_state.queue[0])
                self._record_debug_event(
                    run_state,
                    feature_index=feature_state.feature_index,
                    event="feature_preserved",
                    reason="feature dimensions under minimum split size",
                    current_box=feature_state.queue[0],
                    original_box=feature_state.original_box,
                    min_row=feature_state.min_row,
                    min_col=feature_state.min_col,
                    boxes_to_draw=[(feature_state.queue[0], "finalized")],
                )
                self._record_debug_event(
                    run_state,
                    feature_index=feature_state.feature_index,
                    event="feature_complete",
                    reason=(
                        "feature finished without split "
                        f"(split_count={feature_state.split_count}, final_boxes={len(feature_state.final_boxes_local)})"
                    ),
                    current_box=feature_state.queue[0],
                    original_box=feature_state.original_box,
                    min_row=feature_state.min_row,
                    min_col=feature_state.min_col,
                    boxes_to_draw=[(box, "finalized") for box in feature_state.final_boxes_local],
                    extra={
                        "split_count": feature_state.split_count,
                        "final_boxes": [list(box) for box in feature_state.final_boxes_local],
                        "comparison_mode": run_state.comparison_mode,
                    },
                )
            return

        while feature_state.queue:
            current_box = feature_state.queue.popleft()
            feature_array = get_subarray(feature_state.original_box, current_box)
            decision = self._evaluate_split(feature_array, current_box, run_state)
            self._debug_log_split_decision(feature_state, run_state, current_box, decision)

            if decision.should_finalize:
                self._finalize_current_box(
                    current_box,
                    feature_state,
                    run_state,
                    boxes,
                    extra=self._build_finalize_extra_from_decision(decision, current_box, run_state),
                )
                continue

            if self.debug:
                feature_state.split_count += 1
            next_boxes = list(
                self._split_box(
                    decision.split_row_wise,
                    current_box,
                    feature_array,
                    decision.idx_0,
                    decision.idx_1,
                )
            )

            if len(next_boxes) == 1 and next_boxes[0] == current_box:
                self._finalize_current_box(
                    current_box,
                    feature_state,
                    run_state,
                    boxes,
                    extra=self._build_rejected_split_extra(decision),
                )
                continue
            self._debug_record_split_candidate_events(
                feature_state,
                run_state,
                current_box,
                decision,
                next_boxes,
            )

            feature_state.queue.extend(next_boxes)
        self._debug_record_feature_completion(feature_state, run_state)

    def _write_debug_artifacts(
        self,
        run_state: SplitRunState,
        labeled_array: np.ndarray,
        num_features: int,
        box_count: int,
    ) -> None:
        if not self.debug:
            return

        overview_path = save_labeled_overview_image(
            labeled_array,
            feature_bounds=run_state.feature_bounds_for_overview,
            output_dir=self._resolved_debug_output_dir,
            chunk_label=run_state.chunk_label,
            logdistance=self.logdistance,
            angles=self.angles,
        )
        run_state.debug_events.append(
            {
                "step": run_state.debug_step,
                "feature": -1,
                "event": "labeled_overview",
                "reason": "full labeled array overview with feature bounds",
                "current_box": None,
                "split_axis": None,
                "split_idx": None,
                "image": overview_path,
                "details": {"feature_count": num_features},
            }
        )
        manifest_path = write_split_debug_manifest(
            run_state.debug_events,
            output_dir=self._resolved_debug_output_dir,
            run_metadata={
                "scale": run_state.scale,
                "threshold": run_state.threshold,
                "feature_count": num_features,
                "box_count": box_count,
            },
        )
        logger.debug("Split debug manifest written to %s", manifest_path)

    def split_pixelized(
        self,
        scale: int,
        threshold: int,
        use_density_separation: bool = True,
    ) -> list[ToolCoordinates]:
        """Split a 2d array in to smaller blocks.

        Iteratively split a pixelized 2D array into smaller blocks based on a threshold,
        continuing until no further improved splitting can be done.

        Parameters
        ----------
        scale : int
            The size of the blocks to split the array into.
        threshold : int
            The threshold value for splitting.
        use_density_separation : bool, optional
            If True, use density separation metric instead of S3 for split evaluation.
            This will prefer splits that maximize the difference between empty and full regions.
            Default is True (use density separation).

        Returns
        -------
        list[coordinates.ToolCoordinates]
            A list of ToolCoordinates representing the final split boxes.
        """
        run_state = self._build_split_run_state(
            scale=scale,
            threshold=threshold,
            use_density_separation=use_density_separation,
        )

        if self.debug:
            logger.debug(
                "split_pixelized debug enabled with scale=%s threshold=%s output_dir=%s mode=%s",
                scale,
                threshold,
                self._resolved_debug_output_dir,
                run_state.comparison_mode,
            )

        try:
            grid_offset = (self.start_index, 0)
            pixelized_data = pixelate(self.data, run_state.scaling, threshold=threshold, offset=grid_offset)
            if self.debug:
                pixelized_raw = pixelate(self.data, run_state.scaling, offset=grid_offset)
            labeled_array, num_features = label_with_wraparound(pixelized_data, axis=1)
        except (ValueError, IndexError) as e:
            logger.error(
                "Labeling failed at distance range %s - %s: %s", np.min(self.logdistance), np.max(self.logdistance), e
            )
            return []

        if self.debug:
            logger.debug(
                "Pixelized array shape=%s, non_zero=%s, connected_features=%s",
                pixelized_data.shape,
                int(np.count_nonzero(pixelized_data)),
                num_features,
            )
        _, run_state.labeled_width = labeled_array.shape

        pre_split_boxes: list[ToolCoordinates] = []
        if self.debug:
            pre_split_boxes = get_feature_boxes_before_splitting(
                labeled_array,
                num_features,
                lambda box, feature_mask: self._get_offset_tool_coords(
                    box,
                    (0, 0),
                    run_state.labeled_width,
                    mask=feature_mask,
                ),
            )

        boxes: list[ToolCoordinates] = []

        for i in range(num_features):
            feature_state = self._create_feature_state(labeled_array, i, run_state)
            self._process_feature(feature_state, run_state, boxes)

        if self.debug:
            save_split_pixelized_debug_plots(
                SplitDebugInputs(
                    pixelized_data=pixelized_data,
                    pixelized_raw=pixelized_raw,
                    logdistance=self.logdistance,
                    angles=self.angles,
                    pre_split_boxes=pre_split_boxes,
                    boxes=boxes,
                ),
                self._resolved_debug_output_dir,
            )

        self._write_debug_artifacts(run_state, labeled_array, num_features, len(boxes))

        logger.debug("Boxes added: %s with threshold %s", len(boxes), threshold)

        return boxes

    def _get_subarray_peak(self, box: ToolCoordinates, mask: np.ndarray | None = None) -> tuple:
        """Get the peak of a subarray.

        Parameters
        ----------
        box : ToolCoordinates
            The box to get the peak from.
        mask : np.ndarray | None, optional
            A mask to apply to the data before finding the peak, by default None.

        Returns
        -------
            tuple
                A tuple containing the distance, angle, and depth of the peak.
        """
        data = self.data
        if mask is not None:
            data = np.where(mask, data, 0)
        return get_subarray_peak(data, box, self.logdistance, self.angles)

    def find_anomalies(
        self,
        use_density_separation: bool = True,
    ) -> list[ToolCoordinates]:
        """Get the boxes from the data.

        Parameters
        ----------
        use_density_separation : bool, optional
            If True, use density separation, by default True. Setting to false uses the old method of
            splitting based on pixel counts.

        Returns
        -------
            list
                A list of tuples (min_x, min_y, max_x, max_y) representing the bounding boxes.
        """
        metric = np.percentile(self.data, 95.0)
        if metric > self.depth_threshold:
            self.depth_threshold = metric
            logger.debug("Metric is above threshold, setting to %f", metric)

        pixel_boxes = self.split_pixelized(
            self.scale,
            self.depth_threshold,
            use_density_separation=use_density_separation,
        )

        return pixel_boxes
