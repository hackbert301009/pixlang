"""Browser tests skip on a developer machine without Chromium and fail where CI says it must run."""
import pytest
from conftest import launch_chromium


class _Error(Exception):
    pass


class _Api:
    Error = _Error


class _NoChromium:
    class chromium:
        @staticmethod
        def launch(executable_path=None):
            raise _Error("Executable doesn't exist at /nowhere\nrun playwright install")


def test_a_missing_browser_skips_by_default(monkeypatch):
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("PIXLANG_REQUIRE_BROWSER", raising=False)
    with pytest.raises(pytest.skip.Exception):
        launch_chromium(_NoChromium, _Api)


@pytest.mark.parametrize("variable", ["CI", "PIXLANG_REQUIRE_BROWSER"])
def test_a_missing_browser_fails_when_the_run_requires_one(monkeypatch, variable):
    monkeypatch.setenv(variable, "true")
    with pytest.raises(pytest.fail.Exception, match="Chromium is not available"):
        launch_chromium(_NoChromium, _Api)


def test_a_job_without_a_browser_can_opt_out_of_the_ci_default(monkeypatch):
    monkeypatch.setenv("CI", "true")
    monkeypatch.setenv("PIXLANG_REQUIRE_BROWSER", "0")
    with pytest.raises(pytest.skip.Exception):
        launch_chromium(_NoChromium, _Api)
