"""Unit tests for image manipulation utilities."""

import numpy as np
import pytest

from boxing_artemis.utils.image_manipulation import (
    calculate_s3,
    density,
    find_best_split,
    label_with_wraparound,
    pixelate,
    pixelate_rows_aligned,
)


def test_pixelate():
    """Test the pixelate function with a simple case."""
    data = np.array([[1, 2], [3, 4]])
    result = pixelate(data, (2, 2), func=np.mean)
    expected = np.array([[2, 2], [2, 2]])
    np.testing.assert_array_equal(result, expected)


def test_pixelate_offset_puts_block_boundaries_on_global_multiples():
    """An offset of 1 with block 3 gives a 2-row partial block, then full blocks."""
    data = np.zeros((6, 1))
    data[2, 0] = 20.0
    result = pixelate(data, (3, 1), threshold=10.0, offset=(1, 0))
    np.testing.assert_array_equal(result[:, 0], [False, False, True, True, True, False])


@pytest.mark.parametrize(("chunk_start", "row_start", "row_end"), [(0, 4, 9), (3, 1, 6), (7, 1, 6), (2, 9, 12)])
def test_pixelate_rows_aligned_matches_whole_dataset(chunk_start, row_start, row_end):
    """Any window of any chunk gives the same contour as pixelating the whole dataset."""
    rng = np.random.default_rng(0)
    dataset = rng.uniform(0, 20, size=(30, 8))
    block_size = (4, 3)
    expected = pixelate(dataset, block_size, threshold=15.0)

    chunk = dataset[chunk_start:]
    result = pixelate_rows_aligned(chunk, row_start, row_end, block_size, threshold=15.0, row_origin=chunk_start)

    np.testing.assert_array_equal(result, expected[chunk_start + row_start : chunk_start + row_end + 1])


def test_density():
    """Test the density function with a simple case."""
    data = np.array([[1, 0], [1, 1]])
    result = density(data)
    assert result == 0.75


def test_calculate_s3():
    """Test the S3 function with a simple case."""
    data = np.array([[1, 0], [0, 1]])
    result = calculate_s3(data, weighting=1.3)
    assert result == pytest.approx(-0.6, rel=0.1)


def test_find_best_split():
    """Test that the best split is found correctly."""
    data = np.full((100, 100), 1)
    data[50:, :] = 0
    split_idx, best_value = find_best_split(data, axis=0, mode="max_improvement")
    assert split_idx == 50
    assert best_value == pytest.approx(5000, rel=0.1)


def test_label_with_wraparound():
    """Test that the labels at the top and bottom of the array are aligned."""
    test_arr = np.array(
        [
            [1, 0, 1, 0, 1, 0, 1],
            [1, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, 1, 0],
            [0, 0, 0, 0, 1, 1, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 1],
            [1, 0, 1, 1, 1, 1, 1],
            [1, 1, 1, 0, 1, 0, 1],
        ]
    )

    labeled_axis_0, _ = label_with_wraparound(test_arr, axis=0)
    labeled_axis_1, _ = label_with_wraparound(test_arr, axis=1)

    axis_0_top = labeled_axis_0[0, :]
    axis_0_bottom = labeled_axis_0[-1, :]
    aligned_top_0 = axis_0_top[np.where((axis_0_top != 0) & (axis_0_bottom != 0))]
    aligned_bottom_0 = axis_0_bottom[np.where((axis_0_top != 0) & (axis_0_bottom != 0))]

    np.testing.assert_array_equal(aligned_top_0, aligned_bottom_0)

    axis_1_top = labeled_axis_1[:, 0]
    axis_1_bottom = labeled_axis_1[:, -1]
    aligned_top_1 = axis_1_top[np.where((axis_1_top != 0) & (axis_1_bottom != 0))]
    aligned_bottom_1 = axis_1_bottom[np.where((axis_1_top != 0) & (axis_1_bottom != 0))]

    np.testing.assert_array_equal(aligned_top_1, aligned_bottom_1)


def test_label_with_wraparound_bad_input():
    """Test that we raise errors when we give appropriate bad input."""
    test_array = np.ones((0, 5))
    with pytest.raises(ValueError):
        label_with_wraparound(test_array, axis=0)
    with pytest.raises(ValueError):
        label_with_wraparound(test_array, axis=1)

    test_array = np.random.rand(5)
    with pytest.raises(ValueError):
        label_with_wraparound(test_array, axis=0)

    test_array = np.random.rand(2, 5)
    _, num = label_with_wraparound(test_array, axis=0)
    assert num == 1

    test_array = np.random.rand(5, 2)
    _, num = label_with_wraparound(test_array, axis=1)
    assert num == 1


if __name__ == "__main__":
    pytest.main[__file__]
