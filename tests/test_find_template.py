"""FIND_TEMPLATE: normalised cross-correlation with sub-pixel refinement."""
import math

import cv2
import numpy as np
import pytest

from pixlang.commands import registry
from pixlang.commands.confine import PathGuard
from pixlang.executor import Executor
from pixlang.parser import parse

SCENE_SIZE = (160, 200)                 # height, width
PATCH_SIZE = 20
NOISE_SEED = 7


def textured_scene():
    rng = np.random.default_rng(NOISE_SEED)
    base = rng.integers(0, 256, SCENE_SIZE, dtype=np.uint8)
    return cv2.GaussianBlur(base, (0, 0), 1.5)


def patch_at(scene, x, y):
    return scene[y:y + PATCH_SIZE, x:x + PATCH_SIZE].copy()


@pytest.fixture
def scene():
    return textured_scene()


def find(scene, template, tmp_path, *args):
    path = tmp_path / "tpl.png"
    cv2.imwrite(str(path), template)
    ctx = {"vars": {}, "checkpoints": {}}
    out = registry.invoke("FIND_TEMPLATE", scene, [str(path), *args], ctx)
    return ctx["vars"], out


def test_integer_position_is_found_exactly(scene, tmp_path):
    v, _ = find(scene, patch_at(scene, 73, 41), tmp_path)
    assert v["tpl_found"] == 1
    assert (v["tpl_x"], v["tpl_y"]) == pytest.approx((73.0, 41.0), abs=0.05)
    assert (v["tpl_cx"], v["tpl_cy"]) == pytest.approx((73 + 9.5, 41 + 9.5), abs=0.05)
    assert v["tpl_score"] == pytest.approx(1.0, abs=1e-3)


def test_subpixel_shift_is_recovered(scene, tmp_path):
    big = scene
    # the scene is the same texture shifted right by 0.4 px (bilinear), so the true match is 73.4
    shift = np.float32([[1, 0, 0.4], [0, 1, 0]])
    shifted = cv2.warpAffine(big, shift, (200, 160), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    v, _ = find(shifted, patch_at(big, 73, 41), tmp_path)
    assert v["tpl_x"] == pytest.approx(73.4, abs=0.1)
    assert v["tpl_y"] == pytest.approx(41.0, abs=0.1)


def test_noise_does_not_move_the_match_far(scene, tmp_path):
    noisy = np.clip(scene + np.random.default_rng(1).normal(0, 3, scene.shape), 0, 255).astype(np.uint8)
    v, _ = find(noisy, patch_at(scene, 100, 90), tmp_path)
    assert v["tpl_found"] == 1
    assert (v["tpl_x"], v["tpl_y"]) == pytest.approx((100.0, 90.0), abs=0.2)


def test_brightness_and_contrast_changes_do_not_matter(scene, tmp_path):
    v, _ = find((scene * 0.5 + 30).astype(np.uint8), patch_at(scene, 60, 60), tmp_path)
    assert v["tpl_found"] == 1
    assert (v["tpl_x"], v["tpl_y"]) == pytest.approx((60.0, 60.0), abs=0.2)


def test_search_rectangle_restricts_and_offsets_the_result(scene, tmp_path):
    v, _ = find(scene, patch_at(scene, 100, 90), tmp_path, 0.8, 90, 80, 50, 40)
    assert (v["tpl_x"], v["tpl_y"]) == pytest.approx((100.0, 90.0), abs=0.05)
    v, _ = find(scene, patch_at(scene, 100, 90), tmp_path, 0.8, 0, 0, 60, 60)
    assert v["tpl_found"] == 0


def test_not_found_is_no_error_and_reports_the_best_score(scene, tmp_path):
    other = np.random.default_rng(99).integers(0, 256, (PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
    v, out = find(scene, other, tmp_path)
    assert v["tpl_found"] == 0
    assert all(math.isnan(v[k]) for k in ("tpl_x", "tpl_y", "tpl_cx", "tpl_cy"))
    assert -1.0 <= v["tpl_score"] < 0.8
    assert out is scene


def test_min_score_decides_found(scene, tmp_path):
    noisy = np.clip(scene + np.random.default_rng(2).normal(0, 40, scene.shape), 0, 255).astype(np.uint8)
    strict, _ = find(noisy, patch_at(scene, 70, 70), tmp_path, 0.99)
    lenient, _ = find(noisy, patch_at(scene, 70, 70), tmp_path, 0.3)
    assert strict["tpl_found"] == 0 and lenient["tpl_found"] == 1
    assert strict["tpl_score"] == lenient["tpl_score"]


def test_colour_scene_and_template(scene, tmp_path):
    bgr = np.dstack([scene] * 3)
    v, _ = find(bgr, np.dstack([patch_at(scene, 33, 22)] * 3), tmp_path)
    assert (v["tpl_x"], v["tpl_y"]) == pytest.approx((33.0, 22.0), abs=0.05)


def test_missing_template_names_the_command(scene, tmp_path):
    with pytest.raises(FileNotFoundError, match=r"\[FIND_TEMPLATE\] Could not read template.*does not exist"):
        registry.invoke("FIND_TEMPLATE", scene, [str(tmp_path / "nope.png")], {"vars": {}})


def test_unreadable_template_is_an_error(scene, tmp_path):
    junk = tmp_path / "junk.png"
    junk.write_bytes(b"not an image")
    with pytest.raises(FileNotFoundError, match=r"\[FIND_TEMPLATE\] Could not read template"):
        registry.invoke("FIND_TEMPLATE", scene, [str(junk)], {"vars": {}})


def test_flat_template_is_an_error(scene, tmp_path):
    with pytest.raises(ValueError, match="flat"):
        find(scene, np.full((10, 10), 128, np.uint8), tmp_path)


@pytest.mark.parametrize("args,match", [
    ((0.8, 10, 10), "all four"),
    ((0.8, 10, 10, 300, 20), "not inside"),
    ((0.8, 10, 10, 10, 10), "larger than the search region"),
])
def test_bad_search_rectangles(scene, tmp_path, args, match):
    with pytest.raises(ValueError, match=match):
        find(scene, patch_at(scene, 50, 50), tmp_path, *args)


def test_template_path_is_declared_for_confinement():
    info = registry.get_info("FIND_TEMPLATE")
    assert info.paths == {"path": "read"}
    assert not info.undeclared_paths


def test_editor_guard_refuses_a_template_outside_the_workspace(scene, tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    outside = tmp_path / "secret.png"
    cv2.imwrite(str(outside), patch_at(scene, 10, 10))
    source = f'LOAD "inside.png"\nFIND_TEMPLATE "{outside.as_posix()}"\n'
    cv2.imwrite(str(workspace / "inside.png"), scene)
    ex = Executor(registry=registry, path_guard=PathGuard(workspace, [workspace], [workspace]))
    with pytest.raises(Exception, match="outside"):
        ex.run(parse(source))


def test_pipeline_places_a_roi_from_the_result(scene, tmp_path):
    cv2.imwrite(str(tmp_path / "scene.png"), scene)
    cv2.imwrite(str(tmp_path / "tpl.png"), patch_at(scene, 100, 90))
    source = f"""
LOAD "{(tmp_path / 'scene.png').as_posix()}"
FIND_TEMPLATE "{(tmp_path / 'tpl.png').as_posix()}"
ASSERT $tpl_found == 1
ROI (round($tpl_x)) (round($tpl_y)) 10 10
    STATS roi
ROI_RESET
"""
    ex = Executor(registry=registry)
    ex.run(parse(source))
    assert ex.context["vars"]["roi_width"] == 10
    assert ex.context["vars"]["roi_mean"] == pytest.approx(float(scene[90:100, 100:110].mean()), abs=0.01)


@pytest.mark.parametrize("min_score", ["1.5", "-1.01"])
def test_min_score_must_lie_in_the_correlation_range(scene, tmp_path, min_score):
    with pytest.raises(ValueError, match="min_score must be between -1 and 1"):
        find(scene, patch_at(scene, 10, 10), tmp_path, min_score)


def test_min_score_nan_is_refused_as_a_non_finite_number(scene, tmp_path):
    with pytest.raises(TypeError, match="min_score.*finite"):
        find(scene, patch_at(scene, 10, 10), tmp_path, "nan")
