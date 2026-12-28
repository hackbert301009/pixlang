"""BLOBS, SORT_BLOBS and DRAW_BLOBS: connected-component analysis with a size filter."""
import math
import textwrap
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from helpers import pxl_path

from pixlang.commands import registry
from pixlang.commands.limits import ArrayLimits, enforce
from pixlang.executor import Executor
from pixlang.parser import parse

X, Y, W, H, CX, CY, AREA, PERIMETER, ANGLE, CIRCULARITY, ASPECT = range(11)
COLUMNS = 11
AXIS_TOLERANCE_DEG = 1.0
SPEED_BUDGET_S = 1.0
EDITOR_TOKEN = "blobs-token"


def mask_of(*rects, shape=(100, 100), value=255, dtype=np.uint8):
    """rects are (x, y, w, h) filled boxes."""
    mask = np.zeros(shape, dtype)
    for x, y, w, h in rects:
        mask[y:y + h, x:x + w] = value
    return mask


def new_ctx(**variables):
    return {"vars": dict(variables), "checkpoints": {}}


def blobs(image, *args, **variables):
    ctx = new_ctx(**variables)
    out = registry.invoke("BLOBS", image, list(args), ctx)
    return out, ctx


def table(ctx):
    return ctx["checkpoints"]["blobs"][0]


def run(src, **kw):
    ex = Executor(registry=registry, **kw)
    ex.run(parse(textwrap.dedent(src)))
    return ex


def rotated_rect_mask(length, width, degrees, shape=(200, 200)):
    """A filled rectangle whose long side points at *degrees* (image coordinates, y down)."""
    theta = math.radians(degrees)
    along = np.array([math.cos(theta), math.sin(theta)])
    across = np.array([-along[1], along[0]])
    centre = np.array([shape[1] / 2, shape[0] / 2])
    corners = [centre + sx * length / 2 * along + sy * width / 2 * across
               for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.round(np.array(corners)).astype(np.int32)], 255)
    return mask


class TestMeasurements:
    def test_two_boxes_are_counted_and_sorted_by_area_descending(self):
        mask = mask_of((5, 5, 10, 20), (50, 60, 4, 3))
        out, ctx = blobs(mask)
        assert ctx["vars"]["blobs_n"] == 2
        assert ctx["vars"]["blobs_total_area"] == 212
        assert table(ctx)[:, AREA].tolist() == [200, 12]

    def test_every_column_of_a_box(self):
        _, ctx = blobs(mask_of((5, 7, 10, 20)))
        row = table(ctx)[0]
        assert row[[X, Y, W, H]].tolist() == [5, 7, 10, 20]
        assert row[[CX, CY]].tolist() == [9.5, 16.5]
        assert row[AREA] == 200
        assert row[PERIMETER] == 2 * (9 + 19)
        assert row[ANGLE] == pytest.approx(90.0, abs=AXIS_TOLERANCE_DEG)
        assert row[CIRCULARITY] == pytest.approx(4 * math.pi * 200 / 56 ** 2)
        assert row[ASPECT] == pytest.approx(2.0)

    def test_table_is_float64_with_one_row_per_blob(self):
        _, ctx = blobs(mask_of((0, 0, 3, 3), (10, 10, 3, 3), (20, 20, 3, 3)))
        assert table(ctx).dtype == np.float64 and table(ctx).shape == (3, COLUMNS)

    @pytest.mark.parametrize("degrees", [0, 20, 45, 70, 100, 135, 170])
    def test_angle_of_a_rotated_rectangle(self, degrees):
        _, ctx = blobs(rotated_rect_mask(80, 20, degrees))
        got = table(ctx)[0, ANGLE]
        assert 0 <= got < 180
        assert abs((got - degrees + 90) % 180 - 90) < AXIS_TOLERANCE_DEG

    def test_a_square_has_an_angle_below_ninety_and_aspect_one(self):
        _, ctx = blobs(mask_of((10, 10, 12, 12)))
        assert 0 <= table(ctx)[0, ANGLE] < 90
        assert table(ctx)[0, ASPECT] == pytest.approx(1.0)

    def test_a_filled_disc_is_nearly_circular(self):
        disc = np.zeros((100, 100), np.uint8)
        cv2.circle(disc, (50, 50), 30, 255, -1)
        _, ctx = blobs(disc)
        assert 0.85 < table(ctx)[0, CIRCULARITY] <= 1.0
        assert table(ctx)[0, ASPECT] == pytest.approx(1.0, abs=0.05)

    def test_a_single_pixel_is_degenerate_but_finite(self):
        _, ctx = blobs(mask_of((4, 4, 1, 1)))
        row = table(ctx)[0]
        assert row[AREA] == 1 and row[PERIMETER] == 0
        assert row[CIRCULARITY] == 0 and row[ASPECT] == 1
        assert np.isfinite(row).all()

    def test_a_one_pixel_wide_line_has_a_finite_aspect_ratio(self):
        _, ctx = blobs(mask_of((10, 10, 30, 1)))
        assert table(ctx)[0, ASPECT] == pytest.approx(30.0)


class TestTopology:
    def test_blobs_sharing_an_edge_are_one_blob(self):
        _, ctx = blobs(mask_of((10, 10, 10, 10), (20, 10, 10, 10)))
        assert ctx["vars"]["blobs_n"] == 1

    def test_diagonal_neighbours_depend_on_connectivity(self):
        mask = mask_of((10, 10, 5, 5), (15, 15, 5, 5))
        assert blobs(mask)[1]["vars"]["blobs_n"] == 1
        assert blobs(mask, 0, 0, "bright", 8)[1]["vars"]["blobs_n"] == 1
        assert blobs(mask, 0, 0, "bright", 4)[1]["vars"]["blobs_n"] == 2

    def test_holes_are_not_part_of_the_area(self):
        ring = mask_of((10, 10, 30, 30))
        ring[20:30, 20:30] = 0
        _, ctx = blobs(ring)
        assert table(ctx)[0, AREA] == 900 - 100
        assert table(ctx)[0, PERIMETER] == 4 * 29

    def test_an_island_inside_a_hole_is_its_own_blob(self):
        ring = mask_of((10, 10, 40, 40))
        ring[15:45, 15:45] = 0
        ring[28:32, 28:32] = 255
        _, ctx = blobs(ring)
        assert sorted(table(ctx)[:, AREA].tolist()) == [16, 1600 - 900]

    def test_a_blob_touching_the_border_keeps_its_exact_area(self):
        _, ctx = blobs(mask_of((0, 0, 6, 4), (94, 96, 6, 4)))
        assert table(ctx)[:, AREA].tolist() == [24, 24]
        assert sorted(table(ctx)[:, X].tolist()) == [0, 94]

    def test_equal_areas_keep_reading_order(self):
        _, ctx = blobs(mask_of((60, 10, 5, 5), (10, 10, 5, 5), (10, 50, 5, 5)))
        assert table(ctx)[:, [X, Y]].tolist() == [[10, 10], [60, 10], [10, 50]]


class TestFiltering:
    MASK = mask_of((5, 5, 2, 2), (20, 5, 5, 5), (40, 5, 10, 10))

    def test_min_area_drops_small_blobs(self):
        _, ctx = blobs(self.MASK, 10)
        assert table(ctx)[:, AREA].tolist() == [100, 25]
        assert ctx["vars"]["blobs_n"] == 2 and ctx["vars"]["blobs_total_area"] == 125

    def test_max_area_drops_large_blobs_and_zero_means_unlimited(self):
        assert table(blobs(self.MASK, 0, 30)[1])[:, AREA].tolist() == [25, 4]
        assert blobs(self.MASK, 0, 0)[1]["vars"]["blobs_n"] == 3

    def test_limits_are_inclusive(self):
        assert table(blobs(self.MASK, 25, 25)[1])[:, AREA].tolist() == [25]

    def test_a_window_that_excludes_everything_gives_an_empty_table(self):
        out, ctx = blobs(self.MASK, 1000)
        assert ctx["vars"]["blobs_n"] == 0 and ctx["vars"]["blobs_total_area"] == 0
        assert table(ctx).shape == (0, COLUMNS) and out["contours"] == []

    def test_inverted_window_is_rejected(self):
        with pytest.raises(ValueError, match=r"\[BLOBS\] max_area 5 is smaller than min_area 10"):
            blobs(self.MASK, 10, 5)

    def test_negative_area_is_rejected(self):
        with pytest.raises(ValueError, match=r"\[BLOBS\] min_area must be >= 0"):
            blobs(self.MASK, -1)

    def test_unknown_polarity_names_the_choices(self):
        with pytest.raises(ValueError, match=r"polarity 'blue'.*bright, dark"):
            blobs(self.MASK, 0, 0, "blue")

    def test_unsupported_connectivity_is_rejected(self):
        with pytest.raises(ValueError, match=r"connectivity must be 4 or 8, got 6"):
            blobs(self.MASK, 0, 0, "bright", 6)


class TestPolarityAndInput:
    def test_dark_blobs_are_the_zero_pixels(self):
        mask = np.full((50, 50), 255, np.uint8)
        mask[10:20, 10:30] = 0
        _, ctx = blobs(mask, 0, 0, "dark")
        assert table(ctx)[:, AREA].tolist() == [200]

    def test_empty_mask_has_no_blobs_and_an_empty_table(self):
        out, ctx = blobs(np.zeros((30, 30), np.uint8))
        assert ctx["vars"]["blobs_n"] == 0
        assert table(ctx).shape == (0, COLUMNS)
        assert out["contours"] == []

    def test_a_non_binary_image_is_rejected_with_the_fix(self):
        gradient = np.tile(np.arange(50, dtype=np.uint8), (50, 1))
        with pytest.raises(ValueError, match=r"\[BLOBS\] .*not a binary mask.*THRESHOLD"):
            blobs(gradient)

    @pytest.mark.parametrize("dtype, on", [
        (np.uint8, 255), (np.uint8, 1), (np.uint16, 65535), (np.float32, 1.0), (np.float64, 1.0),
    ])
    def test_depths(self, dtype, on):
        _, ctx = blobs(mask_of((5, 5, 8, 8), value=on, dtype=dtype))
        assert table(ctx)[:, AREA].tolist() == [64]

    def test_colour_and_alpha_masks(self):
        gray = mask_of((5, 5, 8, 8), (30, 30, 3, 3))
        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        bgra = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGRA)
        for image in (bgr, bgra):
            assert table(blobs(image)[1])[:, AREA].tolist() == [64, 9]

    def test_the_image_itself_is_left_alone(self):
        mask = mask_of((5, 5, 8, 8))
        out, _ = blobs(mask)
        assert np.array_equal(out["_image"], mask)

    def test_scale_variable_adds_millimetre_columns(self):
        _, ctx = blobs(mask_of((5, 5, 10, 20)), mm_per_px=0.5)
        row = table(ctx)[0]
        assert row.shape == (COLUMNS + 2,)
        assert row[COLUMNS] == pytest.approx(200 * 0.25)
        assert row[COLUMNS + 1] == pytest.approx(row[PERIMETER] * 0.5)
        assert ctx["vars"]["blobs_total_area_mm2"] == pytest.approx(50.0)

    def test_without_a_scale_there_are_no_millimetre_names(self):
        _, ctx = blobs(mask_of((5, 5, 10, 20)))
        assert table(ctx).shape == (1, COLUMNS)
        assert "blobs_total_area_mm2" not in ctx["vars"]

    @pytest.mark.parametrize("scale", [0, -1.0, "wide"])
    def test_a_bad_scale_is_rejected(self, scale):
        with pytest.raises(ValueError, match=r"\[BLOBS\] mm_per_px must be a positive number"):
            blobs(mask_of((5, 5, 10, 20)), mm_per_px=scale)

    def test_array_size_limits_apply_to_the_label_image(self):
        mask = mask_of((5, 5, 10, 20))
        with enforce(ArrayLimits(max_pixels=10_000, max_bytes=30_000)):
            with pytest.raises(ValueError, match=r"\[BLOBS\] a 100x100 image"):
                blobs(mask)


class TestPerformance:
    def test_five_thousand_blobs_in_a_two_megapixel_mask(self):
        mask = np.zeros((2000, 2000), np.uint8)
        for row in range(50):
            for col in range(100):
                mask[row * 40 + 5:row * 40 + 10, col * 20 + 5:col * 20 + 10] = 255
        start = time.perf_counter()
        _, ctx = blobs(mask)
        elapsed = time.perf_counter() - start
        assert ctx["vars"]["blobs_n"] == 5000
        assert elapsed < SPEED_BUDGET_S


class TestPipeline:
    def test_contours_of_the_kept_blobs_feed_the_existing_commands(self):
        ex = run("""
            ALLOC m 120 80 1 u8 0
            SET m[10:30, 10:30] 255
            SET m[50:54, 60:64] 255
            USE m
            BLOBS 100
            SET n _.contour_count
            DRAW_BOUNDING_BOXES
        """)
        assert ex.context["vars"]["n"] == 1
        assert ex.image["_image"].shape == (80, 120, 3)

    def test_a_new_search_replaces_the_previous_blobs(self):
        ex = run("""
            ALLOC m 60 60 1 u8 0
            SET m[10:20, 10:20] 255
            USE m
            FIND_CONTOURS
            BLOBS 1000
            SET n _.contour_count
        """)
        assert ex.context["vars"]["n"] == 0

    def test_contours_do_not_survive_a_geometry_change(self):
        ex = run("""
            ALLOC m 60 60 1 u8 0
            SET m[10:20, 10:20] 255
            USE m
            BLOBS
            RESIZE 30 30
            SET n _.contour_count
        """)
        assert ex.context["vars"]["n"] == 0

    def test_the_table_is_indexed_like_any_buffer(self):
        ex = run("""
            ALLOC m 100 100 1 u8 0
            SET m[5:25, 5:15] 255
            SET m[60:63, 60:62] 255
            USE m
            BLOBS
            SET first_area blobs[0, 6]
            SET rows blobs.height
            SET cols blobs.width
            ASSERT blobs[1, 6] == 6
        """)
        assert ex.context["vars"]["first_area"] == 200
        assert (ex.context["vars"]["rows"], ex.context["vars"]["cols"]) == (2, COLUMNS)

    def test_an_empty_table_has_zero_rows(self):
        ex = run("""
            ALLOC m 20 20 1 u8 0
            USE m
            BLOBS
            SET rows blobs.height
        """)
        assert ex.context["vars"]["rows"] == 0

    def test_a_loop_can_walk_the_table(self):
        ex = run("""
            ALLOC m 100 40 1 u8 0
            SET m[5:15, 5:15] 255
            SET m[5:12, 40:50] 255
            SET m[5:9, 70:80] 255
            USE m
            BLOBS
            SET total 0
            FOR i = 0 TO blobs.height - 1
                SET total $total + blobs[$i, 6]
            END
        """)
        assert ex.context["vars"]["total"] == 100 + 70 + 40

    def test_a_function_counts_the_blobs_of_a_region(self):
        ex = run("""
            ALLOC m 100 60 1 u8 0
            SET m[5:15, 5:15] 255
            SET m[5:15, 30:40] 255
            SET m[5:15, 70:80] 255
            USE m

            FUNC COUNT_IN(x, y, w, h)
                ROI $x $y $w $h
                    BLOBS
                ROI_RESET
            ENDFUNC

            COUNT_IN 0 0 50 60
            SET left $blobs_n
            COUNT_IN 50 0 50 60
            SET right $blobs_n
        """)
        assert (ex.context["vars"]["left"], ex.context["vars"]["right"]) == (2, 1)

    def test_a_scale_set_by_the_pipeline_is_honoured(self):
        ex = run("""
            ALLOC m 40 40 1 u8 0
            SET m[10:20, 10:20] 255
            USE m
            SET mm_per_px 0.1
            BLOBS
        """)
        assert ex.context["vars"]["blobs_total_area_mm2"] == pytest.approx(1.0)

    def test_rerunning_blobs_invalidates_pointers_into_the_old_table(self):
        with pytest.raises(Exception, match="dangling pointer"):
            run("""
                ALLOC m 40 40 1 u8 0
                SET m[10:20, 10:20] 255
                USE m
                BLOBS
                SET p &blobs[0, 0:4]
                BLOBS
                SET v *p
            """)


class TestSortBlobs:
    MASK = mask_of((60, 10, 5, 5), (10, 40, 10, 10), (30, 20, 8, 8))

    def sorted_by(self, *args):
        out, ctx = blobs(self.MASK)
        out = registry.invoke("SORT_BLOBS", out, list(args), ctx)
        return out, table(ctx)

    def test_left_to_right(self):
        _, rows = self.sorted_by("x")
        assert rows[:, X].tolist() == [10, 30, 60]

    def test_descending_and_by_other_columns(self):
        assert self.sorted_by("y", "desc")[1][:, Y].tolist() == [40, 20, 10]
        assert self.sorted_by("area", "asc")[1][:, AREA].tolist() == [25, 64, 100]

    def test_contours_follow_the_rows(self):
        out, rows = self.sorted_by("x")
        starts = [cv2.boundingRect(c)[0] for c in out["contours"]]
        assert starts == rows[:, X].tolist()

    def test_equal_keys_keep_their_relative_order(self):
        mask = mask_of((50, 10, 5, 5), (10, 10, 5, 5), (30, 10, 5, 5))
        out, ctx = blobs(mask)
        registry.invoke("SORT_BLOBS", out, ["y"], ctx)
        assert table(ctx)[:, X].tolist() == [10, 30, 50]

    def test_unknown_column_lists_the_valid_ones(self):
        with pytest.raises(ValueError, match=r"\[SORT_BLOBS\] unknown column 'size'.*x, y, w, h, cx"):
            self.sorted_by("size")

    def test_unknown_order_is_rejected(self):
        with pytest.raises(ValueError, match=r"order 'up'.*asc, desc"):
            self.sorted_by("x", "up")

    def test_needs_blobs_first(self):
        with pytest.raises(ValueError, match=r"\[SORT_BLOBS\] .*run BLOBS first"):
            registry.invoke("SORT_BLOBS", mask_of(), ["x"], new_ctx())

    def test_refuses_contours_that_are_not_the_tables(self):
        out, ctx = blobs(self.MASK)
        out = dict(out, contours=out["contours"][:1])
        with pytest.raises(ValueError, match=r"\[SORT_BLOBS\] .*run BLOBS again"):
            registry.invoke("SORT_BLOBS", out, ["x"], ctx)

    def test_in_a_pipeline_slot_order_is_left_to_right(self):
        ex = run("""
            ALLOC m 100 40 1 u8 0
            SET m[5:25, 70:90] 255
            SET m[5:15, 10:20] 255
            SET m[5:10, 40:50] 255
            USE m
            BLOBS
            SORT_BLOBS x
            ASSERT blobs[0, 0] == 10 and blobs[1, 0] == 40 and blobs[2, 0] == 70
        """)
        assert ex.image["contours"][0] is not None


class TestDrawBlobs:
    MASK = mask_of((10, 10, 20, 20), (50, 50, 20, 20))

    def drawn(self, image=None, *args):
        out, ctx = blobs(self.MASK)
        if image is not None:
            out = dict(out, _image=image)
        return registry.invoke("DRAW_BLOBS", out, list(args), ctx)

    def test_gray_input_becomes_a_colour_canvas_with_outlines(self):
        out = self.drawn()["_image"]
        assert out.shape == (100, 100, 3)
        assert out[10, 20].tolist() == [0, 200, 255]

    def test_each_blob_has_its_own_stable_colour(self):
        out = self.drawn(None, 2, 0)["_image"]
        assert out[10, 20].tolist() == [0, 200, 255]
        assert out[50, 60].tolist() == [0, 255, 80]
        assert np.array_equal(out, self.drawn(None, 2, 0)["_image"])

    def test_numbers_add_the_index(self):
        with_numbers = self.drawn(None, 1, 1)["_image"]
        without = self.drawn(None, 1, 0)["_image"]
        assert (with_numbers != without).any()
        assert (with_numbers != without).sum() < 400

    def test_thickness_widens_the_outline(self):
        thin = self.drawn(None, 1, 0)["_image"]
        thick = self.drawn(None, 5, 0)["_image"]
        assert (thick.any(axis=2) & (thick[..., 0] != thick[..., 1])).sum() > \
               (thin.any(axis=2) & (thin[..., 0] != thin[..., 1])).sum()

    def test_bgra_keeps_alpha_and_draws_opaque(self):
        bgra = cv2.cvtColor(self.MASK, cv2.COLOR_GRAY2BGRA)
        out = self.drawn(bgra, 2, 0)["_image"]
        assert out.shape == (100, 100, 4) and (out[..., 3] == 255).all()
        assert (out[..., :3] != bgra[..., :3]).any()

    def test_sixteen_bit_colours_use_the_full_range(self):
        wide = self.MASK.astype(np.uint16) * 257
        out = self.drawn(wide, 2, 0)["_image"]
        assert out.dtype == np.uint16 and out.max() == 65535
        assert out.shape == (100, 100, 3)

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_float_images(self, dtype):
        out = self.drawn(self.MASK.astype(dtype) / 255, 2, 1)["_image"]
        assert out.dtype == dtype and out.shape == (100, 100, 3)

    def test_without_blobs_the_picture_is_unchanged(self):
        out, ctx = blobs(np.zeros((20, 20), np.uint8))
        drawn = registry.invoke("DRAW_BLOBS", out, [], ctx)["_image"]
        assert drawn.shape == (20, 20, 3) and not drawn.any()

    def test_metadata_survives_drawing(self):
        assert len(self.drawn()["contours"]) == 2

    def test_nonpositive_thickness_is_rejected(self):
        with pytest.raises(ValueError, match=r"\[DRAW_BLOBS\] thickness must be >= 1"):
            self.drawn(None, 0)

    def test_numbers_accept_zero_and_one(self):
        assert (self.drawn(None, 2, True)["_image"] != self.drawn(None, 2, False)["_image"]).any()


class TestEditorListing:
    @pytest.fixture
    def commands(self, tmp_path):
        pytest.importorskip("flask")
        from pixlang.editor.server import create_app
        app = create_app(tmp_path, token=EDITOR_TOKEN)
        with app.test_client() as client:
            client.environ_base["HTTP_X_PIXLANG_TOKEN"] = EDITOR_TOKEN
            served = client.get("/api/language").get_json()["commands"]
        return {c["name"]: c for c in served}

    def test_new_commands_are_listed_with_their_categories(self, commands):
        assert commands["BLOBS"]["category"] == "Analysis"
        assert commands["SORT_BLOBS"]["category"] == "Analysis"
        assert commands["DRAW_BLOBS"]["category"] == "Annotation"

    def test_blobs_parameters_are_all_optional_with_defaults(self, commands):
        params = commands["BLOBS"]["params"]
        assert [p["name"] for p in params] == ["min_area", "max_area", "polarity", "connectivity"]
        assert all(p["optional"] for p in params)

    def test_sort_blobs_requires_only_the_column(self, commands):
        optional = {p["name"]: p["optional"] for p in commands["SORT_BLOBS"]["params"]}
        assert optional == {"column": False, "order": True}

    def test_summaries_come_from_the_docstrings(self, commands):
        for name in ("BLOBS", "SORT_BLOBS", "DRAW_BLOBS"):
            assert commands[name]["summary"]


def test_count_parts_example_reports_five_parts(tmp_path):
    path = Path(__file__).resolve().parent.parent / "examples" / "v05" / "count_parts.pxl"
    source = path.read_text(encoding="utf-8").replace("examples/v05/out/count_parts.png",
                                      pxl_path(tmp_path / "count_parts.png"))
    ex = run(source, pipeline_path=path)
    assert ex.context["vars"]["blobs_n"] == 5
