"""Tests for box operations utils."""

import pytest

from boxing_artemis.utils.box_operations import (
    combine_boxes,
    convert_to_coords_box,
    get_box_indices,
    merge_overlapping_boxes,
    overlap,
)
from boxing_artemis.utils.coordinates import PipeCoordinates, ToolCoordinates


def to_tuple(pipe_coordinates: PipeCoordinates) -> tuple:
    """Convert the coordinates to a tuple."""
    return (pipe_coordinates.x_min, pipe_coordinates.angle_min, pipe_coordinates.x_max, pipe_coordinates.angle_max)


@pytest.fixture()
def pipe_box_1() -> PipeCoordinates:
    """Fixture to create a PipeCoordinates box."""
    return PipeCoordinates(
        x_min=93753.04571351035,
        angle_min=249.47659301757812,
        x_max=93753.68786833335,
        angle_max=256.45750427246094,
        tool_top=148.26885986328125,
    )


@pytest.fixture()
def pipe_box_2() -> PipeCoordinates:
    """Fixture to create another PipeCoordinates box."""
    return PipeCoordinates(
        x_min=93753.30543795686,
        angle_min=250.45352172851562,
        x_max=93753.44658345007,
        angle_max=257.75209045410156,
        tool_top=148.26596069335938,
    )


@pytest.fixture()
def pipe_box_3() -> PipeCoordinates:
    """Fixture to create a third PipeCoordinates box."""
    return PipeCoordinates(
        x_min=93753.68786833335,
        angle_min=250.5507049560547,
        x_max=93753.71661848995,
        angle_max=251.94688415527344,
        tool_top=148.268798828125,
    )


@pytest.fixture()
def pipe_box_4() -> PipeCoordinates:
    """Fixture to create a fourth PipeCoordinates box."""
    return PipeCoordinates(
        x_min=93753.69505513144,
        angle_min=249.59226989746094,
        x_max=93754.57725428583,
        angle_max=262.802734375,
        tool_top=148.2647247314453,
    )


@pytest.fixture()
def pipe_box_5() -> PipeCoordinates:
    """Fixture to create a fifth PipeCoordinates box."""
    return PipeCoordinates(
        x_min=93754.03692062387,
        angle_min=249.91061401367188,
        x_max=93754.18515131717,
        angle_max=251.19561767578125,
        tool_top=148.2666473388672,
    )


@pytest.fixture()
def pipe_boxes(pipe_box_1, pipe_box_2, pipe_box_3, pipe_box_4, pipe_box_5) -> list[PipeCoordinates]:
    """Fixture to load pipe boxes from a pickle file."""
    return [pipe_box_1, pipe_box_2, pipe_box_3, pipe_box_4, pipe_box_5]


def test_combine_boxes(pipe_boxes: list[PipeCoordinates]):
    """Test the combine_boxes function."""
    # Combine the input boxes
    combined_box = combine_boxes(pipe_boxes)

    # Assert that the combined box encompasses all input boxes
    for box in pipe_boxes:
        assert combined_box.in_distance(box.x_min, closed=True) and combined_box.in_distance(box.x_max, closed=True), (
            f"Combined box does not encompass box: {to_tuple(box)} and combined box: {to_tuple(combined_box)}"
        )
        assert combined_box.in_arc(box.angle_min, closed=True) and combined_box.in_arc(box.angle_max, closed=True), (
            f"Combined box does not encompass box: {to_tuple(box)} and combined box: {to_tuple(combined_box)}"
        )

    # Assert that the combined box has valid properties
    assert combined_box.x_max >= combined_box.x_min, "Invalid x-coordinates in combined box."
    assert combined_box.angle_max % 360 >= combined_box.angle_min % 360, "Invalid angles in combined box."


def test_combine_boxes_pairs(pipe_boxes: list[PipeCoordinates]):
    """Test the combine_boxes function with pairs of boxes."""
    for box in pipe_boxes:
        # Combine all boxes in pairs
        for box2 in pipe_boxes:
            if box != box2:
                combined_box_pair = combine_boxes([box, box2])
                # Assert that the combined box is the same as the input box
                assert combined_box_pair.in_distance(box2.x_min, closed=True) and combined_box_pair.in_distance(
                    box2.x_max, closed=True
                ), f"Combined box does not encompass box: {box}"
                assert combined_box_pair.in_arc(box2.angle_min, closed=True) and combined_box_pair.in_arc(
                    box2.angle_max, closed=True
                ), f"Combined box does not encompass box: {box}"


def test_combine_boxes_single(pipe_boxes: list[PipeCoordinates]):
    """Test combine_boxes with a single input box."""
    single_box = [pipe_boxes[0]]
    combined_box = combine_boxes(single_box)

    # Assert that the combined box is the same as the input box
    assert combined_box == single_box[0], "Combined box does not match the single input box."


def test_combine_boxes_empty():
    """Test combine_boxes with an empty list."""
    with pytest.raises(ValueError):
        combine_boxes([])


def test_combine_boxes_combines_affected_surface(pipe_boxes: list[PipeCoordinates]):
    """combine_boxes must join unique, non-None affected_surface values with a semicolon, like type_name."""
    pipe_boxes[0].affected_surface = 1
    pipe_boxes[1].affected_surface = 2
    pipe_boxes[2].affected_surface = 1  # duplicate, must be deduplicated

    combined_box = combine_boxes(pipe_boxes)

    assert combined_box.affected_surface == "1;2"


def test_combine_boxes_affected_surface_is_none_when_all_boxes_have_none(pipe_boxes: list[PipeCoordinates]):
    """combine_boxes must leave affected_surface as None when no box in the input carries a value."""
    combined_box = combine_boxes(pipe_boxes)

    assert combined_box.affected_surface is None


def test_get_box_indices(log_distance, angles):
    """Test the get_box_indices function."""
    # Define a ToolCoordinates box
    box = ToolCoordinates(
        x_min=log_distance[2], angle_min=angles[3], x_max=log_distance[5], angle_max=angles[6], tool_top=0
    )
    # Define the expected indices
    expected_indices = (2, 3, 5, 6)

    # Call the function
    indices = get_box_indices(box, log_distance, angles)

    # Assert that the indices match the expected result
    assert indices == expected_indices, "Box indices do not match the expected result."


def test_convert_to_coords_box(log_distance, angles):
    """Test the convert_to_coords_box function."""
    # Define indices for a box
    indices_box = (2, 3, 5, 6)
    # Define the expected coordinates
    expected_coords_box = (
        log_distance[2],
        angles[3],
        log_distance[5],
        angles[6],
    )

    # Call the function
    coords_box = convert_to_coords_box(indices_box, log_distance, angles)

    # Assert that the coordinates match the expected result
    assert coords_box == expected_coords_box, "Converted coordinates do not match the expected result."


@pytest.fixture()
def box1() -> PipeCoordinates:
    """Fixture to create a PipeCoordinates box."""
    return PipeCoordinates(x_min=0, angle_min=0, x_max=10, angle_max=90)


@pytest.fixture()
def box2() -> PipeCoordinates:
    """Fixture to create a second PipeCoordinates box."""
    return PipeCoordinates(x_min=4, angle_min=80, x_max=10, angle_max=180)


@pytest.fixture()
def box3() -> PipeCoordinates:
    """Fixture to create a third PipeCoordinates box."""
    return PipeCoordinates(x_min=15, angle_min=200, x_max=20, angle_max=270)


@pytest.fixture()
def box4() -> PipeCoordinates:
    """Fixture to create a fourth PipeCoordinates box."""
    return PipeCoordinates(x_min=25, angle_min=300, x_max=30, angle_max=350)


@pytest.fixture()
def box5() -> PipeCoordinates:
    """Fixture to create a fifth PipeCoordinates box."""
    return PipeCoordinates(x_min=0, angle_min=0, x_max=20, angle_max=270)


@pytest.fixture()
def box6() -> PipeCoordinates:
    """Fixture to create a sixth PipeCoordinates box."""
    return PipeCoordinates(x_min=10, angle_min=180, x_max=15, angle_max=200)


@pytest.fixture()
def synthetic_boxes(box1, box2, box3, box4, box5, box6) -> list[PipeCoordinates]:  # noqa: PLR0913
    """Fixture to create a list of synthetic PipeCoordinates boxes."""
    return [box1, box2, box3, box4, box5, box6]


@pytest.mark.parametrize(
    "input_boxes, expected_merged_boxes",
    [
        (
            [0, 1, 2],
            [
                PipeCoordinates(x_min=15, angle_min=200, x_max=20, angle_max=270),
                PipeCoordinates(x_min=0, angle_min=0, x_max=10, angle_max=180),
            ],
        ),
        (
            [0, 1, 2, 3],
            [
                PipeCoordinates(x_min=0, angle_min=0, x_max=10, angle_max=180),
                PipeCoordinates(x_min=15, angle_min=200, x_max=20, angle_max=270),
                PipeCoordinates(x_min=25, angle_min=300, x_max=30, angle_max=350),
            ],
        ),
        (
            [0, 1, 2, 4],
            [
                PipeCoordinates(x_min=0, angle_min=0, x_max=20, angle_max=270),
            ],
        ),
        (
            [0],
            [
                PipeCoordinates(x_min=0, angle_min=0, x_max=10, angle_max=90),
            ],
        ),
        (
            [0, 1, 2, 5],
            [
                PipeCoordinates(x_min=0, angle_min=0, x_max=10, angle_max=180),
                PipeCoordinates(x_min=10, angle_min=180, x_max=15, angle_max=200),
                PipeCoordinates(x_min=15, angle_min=200, x_max=20, angle_max=270),
            ],
        ),
    ],
    ids=[
        "Overlapping boxes",
        "Non-overlapping boxes",
        "Fully overlapping boxes",
        "Single box",
        "Edge case with touching boxes",
    ],
)
def test_merge_overlapping_boxes(
    synthetic_boxes: list[PipeCoordinates], input_boxes: list[int], expected_merged_boxes: list[PipeCoordinates]
):
    """Test the merge_overlapping_boxes function with various scenarios."""
    merged_boxes = merge_overlapping_boxes([synthetic_boxes[i] for i in input_boxes])
    merged_boxes = sorted(merged_boxes, key=lambda x: (x.x_min, x.angle_min))
    expected_merged_boxes = sorted(expected_merged_boxes, key=lambda x: (x.x_min, x.angle_min))

    assert len(merged_boxes) == len(expected_merged_boxes), "Number of merged boxes does not match."
    for merged, expected in zip(merged_boxes, expected_merged_boxes, strict=False):
        assert merged == expected, f"Merged box {to_tuple(merged)} does not match expected box {to_tuple(expected)}."


def test_merge_overlapping_boxes_empty():
    """Test merge_overlapping_boxes with an empty list."""
    merged_boxes = merge_overlapping_boxes([])
    assert len(merged_boxes) == 0, "Merged boxes should be empty for an empty input list."


def test_merge_multiple_overlapping_boxes(box1: PipeCoordinates):
    """Test merge_overlapping_boxes with multiple overlapping boxes."""
    # Define multiple overlapping boxes
    box2 = PipeCoordinates(x_min=9, angle_min=80, x_max=12, angle_max=180)
    box3 = PipeCoordinates(x_min=11, angle_min=170, x_max=15, angle_max=270)
    box4 = PipeCoordinates(x_min=14, angle_min=260, x_max=20, angle_max=360)
    box5 = PipeCoordinates(x_min=270, angle_min=280, x_max=20, angle_max=360)
    # Define the expected merged box
    expected_merged_boxes = [
        box5,
        PipeCoordinates(x_min=0, angle_min=0, x_max=20, angle_max=360),
    ]

    # Call the function
    merged_boxes = merge_overlapping_boxes([box5, box1, box2, box3, box4])

    # Assert that the merged boxes match the expected result
    assert len(merged_boxes) == len(expected_merged_boxes), "Number of merged boxes does not match."
    for merged, expected in zip(merged_boxes, expected_merged_boxes, strict=False):
        assert merged == expected, f"Merged box {to_tuple(merged)} does not match expected box {to_tuple(expected)}."


@pytest.mark.parametrize(
    "test_box, case",
    [
        (PipeCoordinates(x_min=5, angle_min=45, x_max=15, angle_max=135), "Full overlap"),
        (PipeCoordinates(x_min=8, angle_min=80, x_max=12, angle_max=100), "Partial overlap"),
        (PipeCoordinates(x_min=0, angle_min=0, x_max=10, angle_max=90), "Identical boxes"),
    ],
)
def test_overlap(box1: PipeCoordinates, test_box: PipeCoordinates, case: str):
    """Test the overlap function with various cases."""
    assert overlap(box1, test_box), f"Box1 and Box2 should overlap: {case}."
    assert overlap(test_box, box1), f"Box2 and Box1 should overlap: {case}."


@pytest.mark.parametrize(
    "test_box, case",
    [
        (PipeCoordinates(x_min=20, angle_min=200, x_max=30, angle_max=250), "No overlap"),
        (PipeCoordinates(x_min=10, angle_min=90, x_max=15, angle_max=135), "Edge touching"),
        (PipeCoordinates(x_min=5, angle_min=100, x_max=15, angle_max=150), "Distance overlap but no arc overlap"),
        (PipeCoordinates(x_min=20, angle_min=-45, x_max=25, angle_max=135), "Arc overlap but no distance overlap"),
    ],
)
def test_overlap_no_overlap(box1: PipeCoordinates, test_box: PipeCoordinates, case: str):
    """Test the overlap function with no overlap."""
    assert not overlap(box1, test_box), f"Box1 and Box2 should not overlap: {case}."
    assert not overlap(test_box, box1), f"Box2 and Box1 should not overlap: {case}."


@pytest.mark.parametrize(
    "box_a, box_b, case",
    [
        (
            PipeCoordinates(x_min=0, angle_min=0, x_max=10, angle_max=90),
            PipeCoordinates(x_min=2, angle_min=20, x_max=8, angle_max=60),
            "Box fully contained in another",
        ),
        (
            PipeCoordinates(x_min=0, angle_min=40, x_max=10, angle_max=50),
            PipeCoordinates(x_min=4, angle_min=0, x_max=6, angle_max=90),
            "Cross shape with no corner inside the other box",
        ),
    ],
)
def test_overlap_is_commutative_and_detects_overlap(box_a: PipeCoordinates, box_b: PipeCoordinates, case: str):
    """Overlapping boxes must be reported as overlapping regardless of argument order."""
    assert overlap(box_a, box_b) == overlap(box_b, box_a), f"overlap is not commutative: {case}."
    assert overlap(box_a, box_b), f"Boxes should overlap: {case}."


@pytest.mark.parametrize(
    "box_a, box_b, case",
    [
        (
            PipeCoordinates(x_min=0, angle_min=350, x_max=10, angle_max=10),
            PipeCoordinates(x_min=5, angle_min=5, x_max=15, angle_max=20),
            "Arc wrapping past 360 overlaps arc after 0",
        ),
        (
            PipeCoordinates(x_min=0, angle_min=350, x_max=10, angle_max=10),
            PipeCoordinates(x_min=5, angle_min=355, x_max=15, angle_max=358),
            "Arc wrapping past 360 contains arc before 360",
        ),
        (
            PipeCoordinates(x_min=0, angle_min=0, x_max=10, angle_max=90),
            PipeCoordinates(x_min=5, angle_min=0, x_max=15, angle_max=60),
            "Arcs share the same start",
        ),
        (
            PipeCoordinates(x_min=0, angle_min=0, x_max=10, angle_max=90),
            PipeCoordinates(x_min=5, angle_min=30, x_max=15, angle_max=90),
            "Arcs share the same end",
        ),
        (
            PipeCoordinates(x_min=0, angle_min=0, x_max=10, angle_max=360),
            PipeCoordinates(x_min=5, angle_min=200, x_max=15, angle_max=210),
            "Full circle box overlaps any arc",
        ),
        (
            PipeCoordinates(x_min=0, angle_min=0, x_max=10, angle_max=90),
            PipeCoordinates(x_min=0, angle_min=30, x_max=10, angle_max=60),
            "Same distance range, arc contained",
        ),
    ],
)
def test_overlap_arc_edge_cases(box_a: PipeCoordinates, box_b: PipeCoordinates, case: str):
    """Arc handling: wrap-around, shared endpoints and full-circle boxes must overlap in both directions."""
    assert overlap(box_a, box_b), f"Should overlap: {case}."
    assert overlap(box_b, box_a), f"Should overlap (reversed): {case}."


@pytest.mark.parametrize(
    "box_a, box_b, case",
    [
        (
            PipeCoordinates(x_min=0, angle_min=350, x_max=10, angle_max=10),
            PipeCoordinates(x_min=5, angle_min=10, x_max=15, angle_max=30),
            "Arcs touch at the end of a wrapped arc",
        ),
        (
            PipeCoordinates(x_min=0, angle_min=350, x_max=10, angle_max=10),
            PipeCoordinates(x_min=5, angle_min=20, x_max=15, angle_max=40),
            "Arc wrapping past 360 does not reach the other arc",
        ),
        (
            PipeCoordinates(x_min=0, angle_min=0, x_max=10, angle_max=90),
            PipeCoordinates(x_min=10, angle_min=0, x_max=20, angle_max=90),
            "Distance ranges only touch",
        ),
        (
            PipeCoordinates(x_min=0, angle_min=0, x_max=10, angle_max=90),
            PipeCoordinates(x_min=5, angle_min=90, x_max=15, angle_max=180),
            "Arcs only touch",
        ),
    ],
)
def test_overlap_arc_edge_cases_no_overlap(box_a: PipeCoordinates, box_b: PipeCoordinates, case: str):
    """Touching or separate boxes must not overlap in either direction."""
    assert not overlap(box_a, box_b), f"Should not overlap: {case}."
    assert not overlap(box_b, box_a), f"Should not overlap (reversed): {case}."


if __name__ == "__main__":
    pytest.main([__file__])
