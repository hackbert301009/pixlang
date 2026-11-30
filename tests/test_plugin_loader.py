"""Plugin loading from files and directories, and the denoise example plugin."""
import textwrap
from pathlib import Path

import pytest
from helpers import bgr, gray

from pixlang.commands.builtin import register_all
from pixlang.commands.image import unwrap
from pixlang.commands.registry import CommandRegistry
from pixlang.plugins.loader import PluginLoader


@pytest.fixture
def fresh_registry():
    """A fresh registry with all builtins loaded."""
    r = CommandRegistry()
    register_all(r)
    return r


class TestPluginLoader:

    def _make_plugin_source(self, cmd_name="TEST_CMD_PLUGIN"):
        return textwrap.dedent(f"""\
            def register(registry):
                @registry.register("{cmd_name}", source="test-plugin")
                def _cmd(image):
                    "Test plugin command."
                    return image
        """)

    def test_load_local_plugin_file(self, tmp_path, fresh_registry):
        # Create a fake pipeline path and a sibling .plugins.py
        pipeline_file = tmp_path / "my_pipe.pxl"
        pipeline_file.write_text("GRAYSCALE\n")
        plugin_file = tmp_path / "my_pipe.plugins.py"
        plugin_file.write_text(self._make_plugin_source("LOCAL_CMD"))

        loader = PluginLoader(fresh_registry, trust_local=True)
        manifest = loader.load_local(pipeline_file)

        assert manifest is not None
        assert manifest.ok
        assert "LOCAL_CMD" in manifest.commands
        assert "LOCAL_CMD" in fresh_registry

    def test_load_directory_plugins(self, tmp_path, fresh_registry):
        plugin_file = tmp_path / "my_plugin.py"
        plugin_file.write_text(self._make_plugin_source("DIR_CMD"))

        loader = PluginLoader(fresh_registry)
        manifests = loader.load_directory(tmp_path)

        assert len(manifests) == 1
        assert manifests[0].ok
        assert "DIR_CMD" in fresh_registry

    def test_directory_skips_underscore_files(self, tmp_path, fresh_registry):
        (tmp_path / "_internal.py").write_text(self._make_plugin_source("SKIP_CMD"))
        loader = PluginLoader(fresh_registry)
        manifests = loader.load_directory(tmp_path)
        assert len(manifests) == 0

    def test_broken_plugin_records_error(self, tmp_path, fresh_registry):
        broken = tmp_path / "broken.py"
        broken.write_text("def register(registry):\n    raise RuntimeError('oops')\n")

        loader = PluginLoader(fresh_registry)
        manifests = loader.load_directory(tmp_path)

        assert len(manifests) == 1
        assert not manifests[0].ok
        assert "oops" in manifests[0].error

    def test_plugin_without_register_fn_errors(self, tmp_path, fresh_registry):
        no_register = tmp_path / "no_fn.py"
        no_register.write_text("x = 42\n")

        loader = PluginLoader(fresh_registry)
        manifests = loader.load_directory(tmp_path)

        assert not manifests[0].ok

    def test_conflict_detection_in_plugin(self, tmp_path, fresh_registry):
        """A plugin registering an existing builtin name should be caught."""
        conflict_plugin = tmp_path / "conflict.py"
        conflict_plugin.write_text(textwrap.dedent("""\
            def register(registry):
                @registry.register("GRAYSCALE")   # already a builtin!
                def _cmd(image): return image
        """))

        loader = PluginLoader(fresh_registry)
        manifests = loader.load_directory(tmp_path)

        assert not manifests[0].ok
        assert "GRAYSCALE" in manifests[0].error

    def test_plugin_with_allow_override(self, tmp_path, fresh_registry):
        """A plugin using allow_override=True should succeed."""
        override_plugin = tmp_path / "override.py"
        override_plugin.write_text(textwrap.dedent("""\
            def register(registry):
                @registry.register("GRAYSCALE", allow_override=True, source="test-override")
                def _cmd(image): return image
        """))

        loader = PluginLoader(fresh_registry)
        manifests = loader.load_directory(tmp_path)
        # override replaces existing — diff is empty (no net new command)
        assert manifests[0].ok

    def test_load_entrypoints_no_crash(self, fresh_registry):
        """Entry-point discovery should run without crashing even with no plugins."""
        loader = PluginLoader(fresh_registry)
        result = loader.load_entrypoints()
        assert isinstance(result, list)

    def test_loader_summary_format(self, tmp_path, fresh_registry):
        plugin_file = tmp_path / "summary_test.py"
        plugin_file.write_text(self._make_plugin_source("SUMMARY_CMD"))
        loader = PluginLoader(fresh_registry)
        loader.load_directory(tmp_path)
        summary = loader.summary()
        assert "summary_test" in summary
        assert "SUMMARY_CMD" in summary

    def test_nonexistent_directory_returns_empty(self, fresh_registry):
        loader = PluginLoader(fresh_registry)
        result = loader.load_directory(Path("/nonexistent/dir/xyz"))
        assert result == []


class TestDenoisePlugin:

    @pytest.fixture
    def denoise_registry(self):
        r = CommandRegistry()
        register_all(r)
        import sys
        sys.path.insert(0, str(Path(__file__).parent.parent / "plugins_example"))
        from pixlang_denoise.plugin import register
        register(r)
        return r

    def test_bilateral_registered(self, denoise_registry):
        assert "BILATERAL" in denoise_registry
        info = denoise_registry.get_info("BILATERAL")
        assert info.source == "pixlang-denoise"

    def test_nlm_denoise_registered(self, denoise_registry):
        assert "NLM_DENOISE" in denoise_registry

    def test_bilateral_preserves_shape(self, denoise_registry):
        fn = denoise_registry.get("BILATERAL")
        img = bgr(80, 80)
        result = fn(img, 9, 75, 75)
        out, _ = unwrap(result)
        assert out.shape == img.shape

    def test_nlm_denoise_on_gray(self, denoise_registry):
        fn = denoise_registry.get("NLM_DENOISE")
        img = gray(60, 60)
        result = fn(img, 10.0, 7, 21)
        out, _ = unwrap(result)
        assert len(out.shape) == 2

    def test_plugin_source_isolated_from_builtins(self, denoise_registry):
        by_src = denoise_registry.commands_by_source()
        assert "pixlang-denoise" in by_src
        assert "builtin" in by_src
        plugin_names = [i.name for i in by_src["pixlang-denoise"]]
        assert "BILATERAL" in plugin_names
        assert "GRAYSCALE" not in plugin_names
