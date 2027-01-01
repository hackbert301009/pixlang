"""LOAD_GLOB patterns expand in bounded work: no symlink loops, no multiplied `**`, and the same order as before."""
import glob
import random
import threading
import time
from pathlib import Path

import pytest
from helpers import symlink

from pixlang.commands import batchio
from pixlang.commands.batchio import MAX_GLOB_DIRECTORIES, MAX_RECURSIVE_SEGMENTS, expand_pattern
from pixlang.commands.cancel import CANCEL_KEY, RunCancelled
from pixlang.commands.confine import is_utf8_path
from pixlang.commands.errors import CommandError

TIME_BOUND_S = 5.0


def glob_oracle(pattern, base_dir="."):
    """The expansion before it walked the tree itself: the standard library's recursive glob."""
    p = Path(str(pattern)).expanduser()
    resolved = p if p.is_absolute() else Path(base_dir) / p
    found = sorted(Path(m) for m in glob.glob(str(resolved), recursive=True)
                   if Path(m).is_file())
    for match in found:
        assert is_utf8_path(match)
    return found


def touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")


@pytest.fixture
def loop_tree(tmp_path):
    img = tmp_path / "img"
    img.mkdir()
    touch(img / "a.png")
    touch(tmp_path / "b.png")
    symlink(".", img / "l1", directory=True)
    symlink(".", img / "l2", directory=True)
    symlink("..", img / "l3", directory=True)
    return tmp_path


def test_a_symlink_loop_ends_and_does_not_enter_linked_folders(loop_tree):
    start = time.perf_counter()
    found = expand_pattern("img/**/*.png", loop_tree)
    assert time.perf_counter() - start < TIME_BOUND_S
    assert found == [loop_tree / "img" / "a.png"]


def test_following_links_breaks_the_loop_by_folder_identity(loop_tree):
    start = time.perf_counter()
    found = expand_pattern("img/**/*.png", loop_tree, follow_symlinks=True)
    assert time.perf_counter() - start < TIME_BOUND_S
    assert loop_tree / "img" / "a.png" in found
    assert loop_tree / "img" / "l3" / "b.png" in found
    assert len(found) == len(set(found)) <= 4


def test_a_link_to_a_file_is_still_matched(tmp_path):
    touch(tmp_path / "real" / "a.png")
    symlink(tmp_path / "real" / "a.png", tmp_path / "real" / "link.png")
    symlink(tmp_path / "real", tmp_path / "dirlink", directory=True)
    assert expand_pattern("**/*.png", tmp_path) == [
        tmp_path / "real" / "a.png", tmp_path / "real" / "link.png"]
    assert expand_pattern("dirlink/*.png", tmp_path) == [
        tmp_path / "dirlink" / "a.png", tmp_path / "dirlink" / "link.png"]


def make_ternary_tree(root, depth):
    level = [root]
    for _ in range(depth):
        level = [d for parent in level for d in (parent / n for n in "abc")]
        for d in level:
            d.mkdir()
    touch(level[0] / "x.png")


def test_a_pattern_with_more_recursive_segments_than_the_limit_is_refused_at_once(tmp_path):
    make_ternary_tree(tmp_path, 6)
    pattern = "**/a/**/b/**/*.png"
    start = time.perf_counter()
    with pytest.raises(CommandError, match=rf"\*\*.*at most {MAX_RECURSIVE_SEGMENTS}"):
        expand_pattern(pattern, tmp_path)
    assert time.perf_counter() - start < TIME_BOUND_S


def test_consecutive_recursive_segments_count_once(tmp_path):
    make_ternary_tree(tmp_path, 6)
    start = time.perf_counter()
    found = expand_pattern("/".join(["**"] * 9) + "/*.png", tmp_path)
    assert time.perf_counter() - start < TIME_BOUND_S
    assert found == [tmp_path.joinpath(*"aaaaaa") / "x.png"]


def test_two_separated_recursive_segments_stay_cheap(tmp_path):
    make_ternary_tree(tmp_path, 6)
    start = time.perf_counter()
    found = expand_pattern("**/a/**/*.png", tmp_path)
    assert time.perf_counter() - start < TIME_BOUND_S
    assert found == [tmp_path.joinpath(*"aaaaaa") / "x.png"]


def test_a_tree_with_more_folders_than_the_limit_is_refused(tmp_path, monkeypatch):
    make_ternary_tree(tmp_path, 3)
    monkeypatch.setattr(batchio, "MAX_GLOB_DIRECTORIES", 10)
    with pytest.raises(CommandError, match="10 folders"):
        expand_pattern("**/*.png", tmp_path)
    assert MAX_GLOB_DIRECTORIES >= 10_000


def test_a_cancelled_run_stops_the_expansion(tmp_path):
    make_ternary_tree(tmp_path, 3)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(RunCancelled):
        expand_pattern("**/*.png", tmp_path, ctx={CANCEL_KEY: cancel})


def test_a_trailing_separator_names_folders_and_matches_no_file(tmp_path):
    touch(tmp_path / "a" / "x.png")
    assert expand_pattern("*/", tmp_path) == []


NAMES = ["a", "b", "A", "ab", "b1", "x[1]", ".hid", "img", "Img"]
FILES = ["a.png", "B.PNG", "c.jpg", "d.txt", ".h.png", "ab.png", "x1.png", "note"]
PIECES = ["*", "**", "?", "a*", "[ab]*", "[!a]*", "*1", "[a-c]?", ".*", "img", "Img", "a", "b",
          ".hid", "x[[]1]", "*.png", "*.[pj]*", "?.png", "[A-B]*", "a*b*"]


def random_tree(root, rng):
    dirs = [root]
    for _ in range(rng.randint(3, 14)):
        parent = rng.choice(dirs)
        d = parent / rng.choice(NAMES)
        if not d.exists() and len(d.relative_to(root).parts) <= 4:
            d.mkdir()
            dirs.append(d)
    for d in dirs:
        for f in rng.sample(FILES, rng.randint(0, 4)):
            touch(d / f)


def random_pattern(rng):
    parts = [rng.choice(PIECES) for _ in range(rng.randint(1, 4))]
    if rng.random() < 0.7:
        parts.append(rng.choice(["*.png", "*", "?.png", "*.[pj]*", "a*", ".*", "[A-B]*", "c.jpg", "a.png"]))
    return "/".join(parts)


def recursive_segments(pattern):
    parts = pattern.split("/")
    return sum(1 for i, p in enumerate(parts) if p == "**" and (i == 0 or parts[i - 1] != "**"))


def test_the_result_is_the_one_the_standard_library_glob_gave(tmp_path):
    rng = random.Random(20240607)
    checked = nonempty = 0
    for n in range(80):
        root = tmp_path / f"t{n}"
        root.mkdir()
        random_tree(root, rng)
        for _ in range(80):
            pattern = random_pattern(rng)
            if recursive_segments(pattern) > MAX_RECURSIVE_SEGMENTS:
                continue
            expected = sorted(set(glob_oracle(pattern, root)))
            assert expand_pattern(pattern, root) == expected, (pattern, n)
            checked += 1
            nonempty += bool(expected)
    assert checked > 4000 and nonempty > 350


def test_ordinary_patterns_match_the_standard_library_on_a_fixed_tree(tmp_path):
    for rel in ["a.png", "b.jpg", "B.PNG", ".hidden.png", "s/c.png", "s/t/d.png", "s/.h/e.png",
                ".dot/f.png", "s/x[1]/g.png", "u/v.png"]:
        touch(tmp_path / rel)
    for pattern in ["*.png", "*", "**/*.png", "**", "s/**", "s/**/*.png", "s/*/*.png", ".*/*.png",
                    ".dot/*.png", "[ab].*", "?.png", "s/x[[]1]/*.png", "[!a]*.png", "**/d.png",
                    "*/*/*.png", "nothing/*.png", "a.png", "s/t/d.png", "./*.png", "s/../a.png",
                    "**/**/*.png", "s//t/*.png"]:
        assert expand_pattern(pattern, tmp_path) == sorted(set(glob_oracle(pattern, tmp_path))), pattern


def test_absolute_patterns_and_the_current_folder_base_work(tmp_path, monkeypatch):
    touch(tmp_path / "a" / "x.png")
    assert expand_pattern(str(tmp_path / "**" / "*.png")) == [tmp_path / "a" / "x.png"]
    monkeypatch.chdir(tmp_path)
    assert expand_pattern("a/*.png") == [Path("a/x.png")]
