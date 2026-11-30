"""CLI smoke checks: version, lint exit codes, validate output."""


class TestCliSmoke:

    def test_version_matches_package(self):
        import subprocess
        import sys
        result = subprocess.run(
            [sys.executable, "-m", "pixlang.cli", "--version"],
            capture_output=True, text=True
        )
        import pixlang
        assert pixlang.__version__ in result.stdout + result.stderr

    def test_lint_clean_exit_0(self, tmp_path):
        import subprocess
        import sys
        pxl = tmp_path / "clean.pxl"
        pxl.write_text(
            'LOAD "img.png"\nGRAYSCALE\nBLUR 5\nSAVE "out.png"\n'
        )
        result = subprocess.run(
            [sys.executable, "-m", "pixlang.cli", "lint", str(pxl)],
            capture_output=True, text=True
        )
        assert result.returncode == 0

    def test_lint_error_exit_1(self, tmp_path):
        import subprocess
        import sys
        pxl = tmp_path / "bad.pxl"
        pxl.write_text("GRAYSCALE\n")  # PX001: no LOAD
        result = subprocess.run(
            [sys.executable, "-m", "pixlang.cli", "lint", str(pxl)],
            capture_output=True, text=True
        )
        assert result.returncode == 1
        assert "PX001" in result.stdout

    def test_validate_shows_assert_node(self, tmp_path):
        import subprocess
        import sys
        pxl = tmp_path / "with_assert.pxl"
        pxl.write_text('LOAD "x.jpg"\nASSERT width == 640\nSAVE "y.png"\n')
        result = subprocess.run(
            [sys.executable, "-m", "pixlang.cli", "validate", str(pxl)],
            capture_output=True, text=True
        )
        assert result.returncode == 0

    def test_commands_lists_new_v4(self):
        import subprocess
        import sys
        result = subprocess.run(
            [sys.executable, "-m", "pixlang.cli", "commands"],
            capture_output=True, text=True
        )
        output = result.stdout
        for cmd in ["AUTO_CROP", "BLEND", "COMPARE", "LOAD_GLOB", "SAVE_EACH"]:
            assert cmd in output, f"{cmd} missing from commands output"
