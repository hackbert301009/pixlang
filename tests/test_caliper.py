"""CALIPER: sub-pixel edge positions on synthetic edges with known ground truth."""
import math

import numpy as np
import pytest

from pixlang.commands import registry
from pixlang.executor import Executor
from pixlang.parser import parse

DARK, BRIGHT = 40, 200
SUBPIXEL_OFFSETS = np.linspace(0.0, 1.0, 11)


def edge_row(width, *edges, dark=DARK, bright=BRIGHT):
    """One row with step edges at the given centre coordinates (pixel i is centred on i).

    Each pixel holds the area-weighted mix of the two levels, i.e. what a
    sensor with 100 % fill factor records, so the true edge position is exact.
    """
    centres = np.arange(width)
    level = np.zeros(width)
    for k, e in enumerate(edges):
        coverage = np.clip(centres + 0.5 - e, 0.0, 1.0)
        level = coverage if k == 0 else level + (-1) ** k * coverage
    return dark + (bright - dark) * level


def image_from_row(row, height=20, noise=0.0, seed=0):
    img = np.tile(row, (height, 1))
    if noise:
        img = img + np.random.default_rng(seed).normal(0.0, noise, img.shape)
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def caliper(img, *args):
    ctx = {"vars": {}, "checkpoints": {}}
    out = registry.invoke("CALIPER", img, list(args), ctx)
    return ctx, out


def full_region(img, *rest):
    h, w = img.shape[:2]
    return (0, 0, w, h) + rest


@pytest.mark.parametrize("sigma", [0.0, 1.0, 1.5])
def test_clean_edge_is_located_exactly_for_any_subpixel_offset(sigma):
    for offset in SUBPIXEL_OFFSETS:
        truth = 30.0 + offset
        img = image_from_row(edge_row(80, truth))
        ctx, _ = caliper(img, *full_region(img, "h", "any", 20, sigma))
        assert ctx["vars"]["cal_pos1"] == pytest.approx(truth, abs=0.1), offset


@pytest.mark.parametrize("noise,tolerance", [(2.0, 0.05), (5.0, 0.1)])
def test_noisy_edge_accuracy(noise, tolerance):
    errors = []
    for k, offset in enumerate(SUBPIXEL_OFFSETS):
        truth = 30.0 + offset
        img = image_from_row(edge_row(80, truth), noise=noise, seed=k)
        ctx, _ = caliper(img, *full_region(img))
        errors.append(ctx["vars"]["cal_pos1"] - truth)
    assert max(abs(e) for e in errors) < tolerance


def test_blurred_edge_accuracy():
    # an optical edge: error-function profile 2 px wide instead of a 1 px ramp
    centres = np.arange(80)
    for truth in (30.0, 30.4, 30.9):
        profile = np.array([0.5 * (1 + math.erf((c - truth) / (2.0 * math.sqrt(2)))) for c in centres])
        img = image_from_row(DARK + (BRIGHT - DARK) * profile)
        ctx, _ = caliper(img, *full_region(img, "h", "any", 5, 2.0))
        assert ctx["vars"]["cal_pos1"] == pytest.approx(truth, abs=0.05)


def test_edge_pair_distance_and_order():
    img = image_from_row(edge_row(120, 30.25, 90.75))
    ctx, _ = caliper(img, *full_region(img))
    v = ctx["vars"]
    assert v["cal_n"] == 2
    assert v["cal_pos1"] == pytest.approx(30.25, abs=0.05)
    assert v["cal_pos2"] == pytest.approx(90.75, abs=0.05)
    assert v["cal_dist"] == pytest.approx(60.5, abs=0.1)
    assert v["cal_score1"] > 0 and v["cal_score2"] > 0


def test_region_offset_is_added_to_positions():
    img = image_from_row(edge_row(120, 70.5))
    ctx, _ = caliper(img, 50, 5, 40, 10, "h", "any", 20, 1.0)
    assert ctx["vars"]["cal_pos1"] == pytest.approx(70.5, abs=0.05)


def test_vertical_scan():
    img = image_from_row(edge_row(100, 40.3)).T.copy()
    ctx, _ = caliper(img, *full_region(img, "v"))
    assert ctx["vars"]["cal_pos1"] == pytest.approx(40.3, abs=0.05)


def test_polarity_filters_edges():
    img = image_from_row(edge_row(120, 30.0, 90.0))
    rising, _ = caliper(img, *full_region(img, "h", "dark_to_bright"))
    falling, _ = caliper(img, *full_region(img, "h", "bright_to_dark"))
    assert rising["vars"]["cal_n"] == 1 and rising["vars"]["cal_pos1"] == pytest.approx(30.0, abs=0.05)
    assert falling["vars"]["cal_n"] == 1 and falling["vars"]["cal_pos1"] == pytest.approx(90.0, abs=0.05)


def test_edges_buffer_holds_position_strength_polarity():
    img = image_from_row(edge_row(120, 30.0, 90.0))
    ctx, _ = caliper(img, *full_region(img))
    edges, _meta = ctx["checkpoints"]["cal_edges"]
    assert edges.shape == (2, 3)
    assert edges[:, 0] == pytest.approx([30.0, 90.0], abs=0.05)
    assert edges[:, 2].tolist() == [1.0, -1.0]
    assert (edges[:, 1] > 0).all()


def test_only_the_two_strongest_edges_become_pos1_and_pos2():
    x = np.arange(160)
    row = np.select([x < 20, x < 60, x < 100], [100.0, 130.0, 230.0], default=130.0)
    img = image_from_row(row)
    ctx, _ = caliper(img, *full_region(img, "h", "any", 5))
    v = ctx["vars"]
    assert v["cal_n"] == 3
    assert v["cal_pos1"] == pytest.approx(59.5, abs=0.1)
    assert v["cal_pos2"] == pytest.approx(99.5, abs=0.1)


def test_threshold_rejects_weak_edges():
    img = image_from_row(edge_row(80, 30.0, bright=DARK + 15))
    ctx, _ = caliper(img, *full_region(img, "h", "any", 20, 1.0, 0))
    assert ctx["vars"]["cal_n"] == 0


def test_distance_in_mm_needs_a_calibration():
    img = image_from_row(edge_row(120, 30.0, 90.0))
    ctx = {"vars": {}, "checkpoints": {}}
    registry.invoke("CALIPER", img, list(full_region(img)), ctx)
    assert "cal_dist_mm" not in ctx["vars"]
    registry.invoke("CALIBRATE", img, [0.05], ctx)
    registry.invoke("CALIPER", img, list(full_region(img)), ctx)
    assert ctx["vars"]["cal_dist_mm"] == pytest.approx(3.0, abs=0.01)
    ctx["vars"].pop("mm_per_px")
    registry.invoke("CALIPER", img, list(full_region(img)), ctx)
    assert "cal_dist_mm" not in ctx["vars"]


def test_image_is_returned_unchanged_with_its_metadata():
    img = image_from_row(edge_row(80, 30.0))
    wrapped = {"_image": img, "contours": ["kept"]}
    _ctx, out = caliper(wrapped, *full_region(img))
    assert out["contours"] == ["kept"] and out["_image"] is img


@pytest.mark.parametrize("convert", [
    lambda g: np.dstack([g] * 3),
    lambda g: np.dstack([g] * 4),
    lambda g: g.astype(np.uint16) * 257,
    lambda g: g.astype(np.float32) / 255.0,
    lambda g: g.astype(np.float64),
], ids=["bgr", "bgra", "u16", "f32-unit", "f64-255"])
def test_every_pixel_format_gives_the_same_edge(convert):
    gray = image_from_row(edge_row(80, 30.4))
    ctx, _ = caliper(convert(gray), *full_region(gray))
    assert ctx["vars"]["cal_pos1"] == pytest.approx(30.4, abs=0.05)


@pytest.mark.parametrize("region", [
    (-1, 0, 20, 10), (0, -1, 20, 10), (70, 0, 20, 10), (0, 15, 20, 10),
], ids=["left", "top", "right", "bottom"])
def test_region_partly_outside_the_image_is_an_error(region):
    img = image_from_row(edge_row(80, 30.0), height=20)
    with pytest.raises(ValueError, match=r"\[CALIPER\].*not inside the 80x20 image"):
        caliper(img, *region)


@pytest.mark.parametrize("size", [(0, 10), (10, 0), (-5, 10)])
def test_zero_size_region_is_an_error(size):
    img = image_from_row(edge_row(80, 30.0))
    with pytest.raises(ValueError, match=r"\[CALIPER\] width and height must be > 0"):
        caliper(img, 0, 0, *size)


def test_region_too_short_along_the_scan_direction():
    img = image_from_row(edge_row(80, 30.0))
    with pytest.raises(ValueError, match="need 3"):
        caliper(img, 10, 0, 2, 10)


def test_no_edge_is_an_error_by_default_and_reported_with_min_edges_zero():
    img = image_from_row(np.full(80, 100.0))
    with pytest.raises(ValueError, match=r"\[CALIPER\] found 0 edge"):
        caliper(img, *full_region(img))
    ctx, _ = caliper(img, *full_region(img, "h", "any", 20, 1.0, 0))
    v = ctx["vars"]
    assert v["cal_n"] == 0
    assert all(math.isnan(v[k]) for k in ("cal_pos1", "cal_pos2", "cal_dist", "cal_score1", "cal_score2"))
    assert "cal_edges" not in ctx["checkpoints"]


def test_a_stale_edge_buffer_is_removed_when_nothing_is_found():
    img = image_from_row(edge_row(80, 30.0))
    ctx = {"vars": {}, "checkpoints": {}}
    registry.invoke("CALIPER", img, list(full_region(img)), ctx)
    assert "cal_edges" in ctx["checkpoints"]
    flat = image_from_row(np.full(80, 90.0))
    registry.invoke("CALIPER", flat, list(full_region(flat, "h", "any", 20, 1.0, 0)), ctx)
    assert "cal_edges" not in ctx["checkpoints"]


def test_min_edges_two_rejects_a_single_edge():
    img = image_from_row(edge_row(80, 30.0))
    with pytest.raises(ValueError, match="found 1 edge.*at least 2"):
        caliper(img, *full_region(img, "h", "any", 20, 1.0, 2))


@pytest.mark.parametrize("args,match", [
    (("x", "any"), "direction must be one of h, v"),
    (("h", "rising"), "polarity must be one of any, dark_to_bright, bright_to_dark"),
    (("h", "any", 0), "threshold must be > 0"),
    (("h", "any", 20, -1), "sigma >= 0"),
])
def test_bad_options_name_the_valid_choices(args, match):
    img = image_from_row(edge_row(80, 30.0))
    with pytest.raises(ValueError, match=match):
        caliper(img, *full_region(img, *args))


def test_missing_measurement_fails_an_assert_in_a_pipeline():
    source = """
ALLOC part 80 20 1 u8 100
USE part
CALIPER 0 0 80 20 h any 20 1.0 0
ASSERT $cal_dist > 10 "width not measured"
"""
    with pytest.raises(Exception, match="width not measured"):
        Executor(registry=registry).run(parse(source))


def test_pipeline_measures_a_calibrated_width():
    source = """
ALLOC part 120 20 1 u8 40
SET part[:, 30:90] 200
USE part
CALIBRATE 0.1
CALIPER 0 0 120 20 h any 20 1.0 2
ASSERT $cal_dist_mm > 5.9 and $cal_dist_mm < 6.1
"""
    ex = Executor(registry=registry)
    ex.run(parse(source))
    assert ex.context["vars"]["cal_dist_mm"] == pytest.approx(6.0, abs=0.1)
    assert ex.results == ()   # the ASSERT passed, so nothing is recorded


def part_with_hole(part, hole, width=160):
    """A bright part on a dark ground with a deeper hole inside it, so the hole edges are the strongest."""
    body = edge_row(width, *part, dark=0.0, bright=1.0)
    gap = edge_row(width, *hole, dark=0.0, bright=1.0)
    return 100.0 + 60.0 * body - 90.0 * gap


HOLE_TRUTH = (30.3, 110.7)
INNER_TRUTH = (55.2, 70.8)


@pytest.mark.parametrize("noise", [0.0, 2.0])
def test_outer_edges_measure_the_part_width_despite_inner_structure(noise):
    img = image_from_row(part_with_hole(HOLE_TRUTH, INNER_TRUTH), noise=noise, seed=3)
    ctx, _ = caliper(img, *full_region(img, "h", "any", 5, 1.0, 1, "outer"))
    v = ctx["vars"]
    assert v["cal_n"] == 4
    assert v["cal_pos1"] == pytest.approx(HOLE_TRUTH[0], abs=0.05)
    assert v["cal_pos2"] == pytest.approx(HOLE_TRUTH[1], abs=0.05)
    assert v["cal_dist"] == pytest.approx(HOLE_TRUTH[1] - HOLE_TRUTH[0], abs=0.1)


def test_strongest_is_the_default_and_picks_the_hole_edges():
    img = image_from_row(part_with_hole(HOLE_TRUTH, INNER_TRUTH))
    default, _ = caliper(img, *full_region(img, "h", "any", 5))
    named, _ = caliper(img, *full_region(img, "h", "any", 5, 1.0, 1, "strongest"))
    assert default["vars"] == named["vars"]
    assert default["vars"]["cal_pos1"] == pytest.approx(INNER_TRUTH[0], abs=0.05)
    assert default["vars"]["cal_pos2"] == pytest.approx(INNER_TRUTH[1], abs=0.05)


def test_first_and_last_take_the_two_edges_at_either_end():
    img = image_from_row(part_with_hole(HOLE_TRUTH, INNER_TRUTH))
    first, _ = caliper(img, *full_region(img, "h", "any", 5, 1.0, 1, "first"))
    last, _ = caliper(img, *full_region(img, "h", "any", 5, 1.0, 1, "last"))
    assert [first["vars"]["cal_pos1"], first["vars"]["cal_pos2"]] == pytest.approx(
        [HOLE_TRUTH[0], INNER_TRUTH[0]], abs=0.05)
    assert [last["vars"]["cal_pos1"], last["vars"]["cal_pos2"]] == pytest.approx(
        [INNER_TRUTH[1], HOLE_TRUTH[1]], abs=0.05)


@pytest.mark.parametrize("offset", SUBPIXEL_OFFSETS)
def test_outer_width_is_accurate_for_any_subpixel_position(offset):
    truth = (30.0 + offset, 100.0 + 0.5 * offset)
    img = image_from_row(part_with_hole(truth, INNER_TRUTH), noise=2.0, seed=int(offset * 10))
    ctx, _ = caliper(img, *full_region(img, "h", "any", 5, 1.0, 1, "outer"))
    assert ctx["vars"]["cal_dist"] == pytest.approx(truth[1] - truth[0], abs=0.05)


def test_vertical_outer_scan():
    img = image_from_row(part_with_hole(HOLE_TRUTH, INNER_TRUTH)).T.copy()
    ctx, _ = caliper(img, *full_region(img, "v", "any", 5, 1.0, 1, "outer"))
    assert ctx["vars"]["cal_dist"] == pytest.approx(HOLE_TRUTH[1] - HOLE_TRUTH[0], abs=0.1)


@pytest.mark.parametrize("edges", ["outer", "first", "last", "strongest"])
def test_fewer_than_two_edges_leave_the_distance_nan(edges):
    img = image_from_row(edge_row(80, 30.0))
    ctx, _ = caliper(img, *full_region(img, "h", "any", 20, 1.0, 1, edges))
    v = ctx["vars"]
    assert v["cal_pos1"] == pytest.approx(30.0, abs=0.05)
    assert math.isnan(v["cal_pos2"]) and math.isnan(v["cal_dist"])
    flat = image_from_row(np.full(80, 100.0))
    ctx, _ = caliper(flat, *full_region(flat, "h", "any", 20, 1.0, 0, edges))
    assert math.isnan(ctx["vars"]["cal_pos1"]) and math.isnan(ctx["vars"]["cal_dist"])


def test_the_edges_buffer_keeps_every_edge_whatever_the_selection():
    img = image_from_row(part_with_hole(HOLE_TRUTH, INNER_TRUTH))
    ctx, _ = caliper(img, *full_region(img, "h", "any", 5, 1.0, 1, "outer"))
    assert ctx["checkpoints"]["cal_edges"][0].shape == (4, 3)


def test_unknown_edge_selection_names_the_choices():
    img = image_from_row(edge_row(80, 30.0))
    with pytest.raises(ValueError, match="edges must be one of strongest, outer, first, last"):
        caliper(img, *full_region(img, "h", "any", 20, 1.0, 1, "widest"))


def test_edges_can_be_given_by_name_in_a_pipeline():
    source = """
ALLOC part 160 20 1 u8 100
SET part[:, 30:110] 160
SET part[:, 55:71] 70
USE part
CALIPER 0 0 160 20 edges=outer threshold=5
ASSERT $cal_dist > 79 and $cal_dist < 81
"""
    ex = Executor(registry=registry)
    ex.run(parse(source))
    assert ex.context["vars"]["cal_dist"] == pytest.approx(80.0, abs=0.1)
