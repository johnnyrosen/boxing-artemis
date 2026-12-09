"""Various image manipulation functions."""

import numpy as np
from scipy import ndimage


def global_row_origin(log_distance: np.ndarray) -> int:
    """Global row index of ``log_distance[0]``, assuming uniform axial sampling counted from distance 0."""
    if len(log_distance) < 2:  # noqa: PLR2004
        return 0
    sample_step = float(np.median(np.diff(log_distance)))
    return round(float(log_distance[0]) / sample_step)


def _block_starts(length: int, block: int, offset: int) -> np.ndarray:
    """Start indices of blocks on a grid whose boundaries fall at global multiples of ``block``."""
    first = -offset % block
    starts = np.arange(first, length, block)
    return starts if first == 0 else np.r_[0, starts]


def block_aligned_range(start: int, end: int, block: int, origin: int, length: int) -> tuple[int, int]:
    """Widen inclusive ``start..end`` to whole global blocks, clipped to ``0..length - 1``.

    ``origin`` is the global index of local index 0.
    """
    first = (origin + start) // block * block - origin
    last = ((origin + end) // block + 1) * block - 1 - origin
    return max(first, 0), min(last, length - 1)


def pixelate_rows_aligned(  # noqa: PLR0913, PLR0917
    data: np.ndarray,
    row_start: int,
    row_end: int,
    block_size: tuple,
    threshold: float | None = None,
    row_origin: int = 0,
) -> np.ndarray:
    """Pixelate rows ``row_start..row_end`` (inclusive) of ``data`` on the global block grid.

    ``row_origin`` is the global row of ``data[0]``; columns are global from 0. Rows are padded out to
    whole blocks so edge blocks see the same pixels as a pixelation of the whole dataset.
    """
    first, last = block_aligned_range(row_start, row_end, block_size[0], row_origin, data.shape[0])
    pixelated = pixelate(data[first : last + 1], block_size, threshold=threshold, offset=(row_origin + first, 0))
    return pixelated[row_start - first : row_end - first + 1]


def pixelate(
    data: np.ndarray,
    block_size: tuple,
    func: callable = np.max,
    threshold: float | None = None,
    offset: tuple[int, int] = (0, 0),
):
    """
    Pixelate a 2D array by applying a block-wise reduction over blocks of a given size.

    Parameters
    ----------
    data : np.ndarray
        The input 2D array to pixelate.
    block_size : tuple
        The size of the blocks for the block-wise operation.
    func : callable
        Reduction function for each block. The optimized path supports ``np.max``.
    threshold : float | None
        Optional threshold shortcut. When provided, returns a boolean array where each
        block is marked True if any value in the block exceeds the threshold.
    offset : tuple[int, int]
        Global (row, column) index of ``data[0, 0]``. Block boundaries fall at global multiples of
        ``block_size``, so partial blocks appear at the edges when the offset is not aligned.

    Returns
    -------
    np.ndarray
        The pixelated 2D array.
    """
    if data.ndim != 2:  # noqa: PLR2004
        raise ValueError("Input array must be 2D.")

    rows, cols = data.shape
    block_rows, block_cols = block_size

    if block_rows <= 0 or block_cols <= 0:
        raise ValueError("Block size must be positive integers.")

    row_starts = _block_starts(rows, block_rows, offset[0])
    col_starts = _block_starts(cols, block_cols, offset[1])

    if threshold is not None:
        # For max+threshold usage, block max >= T is equivalent to any(value >= T) in block.
        above_threshold = data >= threshold
        if not np.any(above_threshold):
            return np.zeros(data.shape, dtype=bool)

        row_reduced = np.logical_or.reduceat(above_threshold, row_starts, axis=0)
        block_reduced = np.logical_or.reduceat(row_reduced, col_starts, axis=1)

        row_sizes = np.diff(np.r_[row_starts, rows])
        col_sizes = np.diff(np.r_[col_starts, cols])

        expanded_rows = np.repeat(block_reduced, row_sizes, axis=0)
        return np.repeat(expanded_rows, col_sizes, axis=1)

    if func is np.max:
        row_reduced = np.maximum.reduceat(data, row_starts, axis=0)
        block_reduced = np.maximum.reduceat(row_reduced, col_starts, axis=1)

        row_sizes = np.diff(np.r_[row_starts, rows])
        col_sizes = np.diff(np.r_[col_starts, cols])

        expanded_rows = np.repeat(block_reduced, row_sizes, axis=0)
        return np.repeat(expanded_rows, col_sizes, axis=1)

    output_array = np.empty_like(data)
    row_ends = np.r_[row_starts[1:], rows]
    col_ends = np.r_[col_starts[1:], cols]
    for i, i_end in zip(row_starts, row_ends, strict=True):
        for j, j_end in zip(col_starts, col_ends, strict=True):
            block = data[i:i_end, j:j_end]
            output_array[i:i_end, j:j_end] = func(block)

    return output_array


def density(array: np.ndarray) -> float:
    """
    Calculate the density of a 2D array.

    Parameters
    ----------
    array : np.ndarray
        The input 2D array.

    Returns
    -------
    float
        The density of the array.
    """
    full_count = np.count_nonzero(array)
    total = array.size
    return full_count / total if total > 0 else 0.0


def calculate_s3(array: np.ndarray, weighting: float = 1.5) -> float:
    """
    Calculate the s3 value of a 2D array.

    Parameters
    ----------
    array : np.ndarray
        The input 2D array.
    weighting : float, optional
        Weighting factor for full spaces. Higher means it's less likely to remove full spaces.
        Default is 1.5. 1.3 Works well and was default in the past.

    Returns
    -------
    float
        The S3 value of the array.
    """
    full_count = np.count_nonzero(array)
    empty_count = array.size - full_count
    return empty_count - weighting * full_count


def find_best_split(
    array: np.ndarray,
    axis: int,
    step: int = 1,
    mode: str = "max_improvement",
    min_split_size: int = 2,
) -> tuple[int, float]:
    """
    Determine the best split location along a specified axis for a 2D array.

    Parameters
    ----------
    array
        The input 2D array to split.
    axis
        The axis along which to split (0 for rows, 1 for columns).
    step
        The step size for the split. Default is 1.
    mode : str, optional
        How to compare splits. Options:
        - "max_improvement": (default) Keep the split if max(part1, part2) > original
        - "density_separation": Keep the split if abs(density1 - density2) is maximized
    min_split_size : int, optional
        Minimum size required for both resulting parts. Ensures neither part has fewer than
        this many elements along the split axis. Default is 2 to prevent degenerate splits.

    Returns
    -------
    index
        The index along the specified axis where the best split occurs.
        Returns -1 if no split improves the test function value.
    value
        The value of the test function at the best split location.
    """
    if axis not in (0, 1):
        raise ValueError("Axis must be 0 (rows) or 1 (columns).")

    if step <= 0:
        raise ValueError("Step size must be a positive integer.")

    if min_split_size < 1:
        raise ValueError("min_split_size must be at least 1.")

    if mode not in ("max_improvement", "density_separation"):
        raise ValueError(f"mode must be 'max_improvement' or 'density_separation', got {mode}")

    score_func = density if mode == "density_separation" else calculate_s3

    # Get the original test value for the entire array
    original_value = score_func(array)

    # Initialize variables to track the best split
    best_split = -1
    best_value = original_value

    # Iterate over all possible split locations along the axis.
    # Ensure both parts have at least min_split_size elements.
    min_idx = min_split_size
    max_idx = array.shape[axis] - min_split_size
    for split_idx in range(min_idx, max_idx, step):
        if axis == 0:
            # Split along rows
            part1, part2 = array[:split_idx, :], array[split_idx:, :]
        else:
            # Split along columns
            part1, part2 = array[:, :split_idx], array[:, split_idx:]

        # Calculate the split evaluation value based on comparison mode
        if mode == "density_separation":
            # For density separation, maximize the difference between part densities
            value1 = score_func(part1)
            value2 = score_func(part2)
            split_value = abs(value1 - value2)
        else:  # max_improvement
            # For max improvement, keep split if either part improves the score
            split_value = max(score_func(part1), score_func(part2))

        # Update the best split if this split is better
        if split_value > best_value:
            best_value = split_value
            best_split = split_idx

    return best_split, best_value


def consolidate_mappings(mappings: list) -> dict:
    """
    Consolidate mappings using union-find.

    Parameters
    ----------
    mappings : list
        A list of tuples representing the mappings to consolidate.

    Returns
    -------
    dict
        A dictionary mapping old labels to new labels.
    """
    # Consolidate the mappings using union-find
    parent = {}

    def find(x):
        if parent[x] != x:
            parent[x] = find(parent[x])  # Path compression
        return parent[x]

    def union(x, y):
        root_x = find(x)
        root_y = find(y)
        if root_x != root_y:
            parent[root_y] = root_x

    # Initialize the union-find structure
    unique_labels = {label for pair in mappings for label in pair}
    parent = {label: label for label in unique_labels}

    # Apply union operations for each mapping
    for a, b in mappings:
        union(a, b)

    # Consolidate the labels
    consolidated_map = {label: find(label) for label in unique_labels}

    return consolidated_map


def label_with_wraparound(binary_array: np.ndarray, axis: int = 0) -> tuple[np.ndarray, int]:  # noqa: C901
    """
    Label a 2D binary array with wrap-around connectivity along the supplied axis.

    Parameters
    ----------
    binary_array :
        A 2D binary array where the beginning and end of the specified axis are considered connected.
    axis : optional
        The axis along which to consider wrap-around connectivity (0 for rows, 1 for columns).
        Default is 0 (rows).

    Returns
    -------
    np.ndarray
        A labeled array where connected components are labeled with unique integers.
    int
        The number of unique labels assigned to the connected components.
    """
    if axis not in (0, 1):
        raise ValueError("Axis must be 0 (rows) or 1 (columns).")

    if binary_array.ndim != 2:  # noqa: PLR2004
        raise ValueError("Input array must be 2D. Dimensions are {binary_array.ndim}")

    if np.min(binary_array.shape) == 0:
        raise ValueError(f"Input array must have non-zero size along the specified axis. Shape is {binary_array.shape}")

    if binary_array.shape[axis] < 3:  # noqa: PLR2004
        # We don't need to check for wrap around if the size along the axis is less than 3
        # Since the top and bottom are already connected
        return ndimage.label(binary_array)

    # Create a padded array to emulate wrap-around
    # Wrap rows: Add the first row to the bottom and the last row to the top
    wrapped_array = np.vstack([binary_array[-1:, :], binary_array, binary_array[:1, :]])
    if axis == 1:
        # Wrap columns: Add the first column to the right and the last column to the left
        wrapped_array = np.hstack([binary_array[:, -1:], binary_array, binary_array[:, :1]])

    # Label the extended array
    labeled_wrapped, _ = ndimage.label(wrapped_array)

    # Extract the labels corresponding to the original array
    if axis == 1:
        labeled_original = labeled_wrapped[:, 1:-1]
        first_boundary = labeled_wrapped[:, 0]
        second_boundary = labeled_original[:, -1]
    else:  # Default axis=0
        labeled_original = labeled_wrapped[1:-1, :]
        first_boundary = labeled_wrapped[0, :]
        second_boundary = labeled_original[-1, :]

    mappings = []

    # Find the connected components across the boundaries
    for first_label, second_label in zip(first_boundary, second_boundary, strict=True):
        if first_label != 0 and second_label != 0:
            # Merge the labels of the first and second boundary
            mappings.append((first_label, second_label))

    consolidated_map = consolidate_mappings(mappings)

    # Apply the consolidated map to the labeled_original array
    for old_label, new_label in consolidated_map.items():
        labeled_original[labeled_original == old_label] = new_label

    # Reassign unique labels to ensure sequential numbering
    unique_labels = np.unique(labeled_original)
    label_reassignment = {label: idx for idx, label in enumerate(unique_labels) if label != 0}
    for old_label, new_label in label_reassignment.items():
        labeled_original[labeled_original == old_label] = new_label

    return labeled_original, len(label_reassignment)
