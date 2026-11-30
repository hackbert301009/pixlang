"""Command registry: CommandInfo, conflicts, sources, suggestions."""
import pytest
from helpers import bgr

from pixlang.commands.builtin import register_all
from pixlang.commands.registry import CommandInfo, CommandRegistry, ConflictError


@pytest.fixture
def fresh_registry():
    """A fresh registry with all builtins loaded."""
    r = CommandRegistry()
    register_all(r)
    return r


class TestRegistrySources:

    def test_command_info_has_source(self, fresh_registry):
        info = fresh_registry.get_info("GRAYSCALE")
        assert isinstance(info, CommandInfo)
        assert info.source == "builtin"
        assert info.name == "GRAYSCALE"

    def test_command_info_has_doc(self, fresh_registry):
        info = fresh_registry.get_info("RESIZE")
        assert info.doc  # non-empty first line of docstring

    def test_commands_by_source_groups(self, fresh_registry):
        by_src = fresh_registry.commands_by_source()
        assert "builtin" in by_src
        assert len(by_src["builtin"]) == len(fresh_registry)

    def test_conflict_error_on_duplicate(self, fresh_registry):
        """Registering an existing name without allow_override raises ConflictError."""
        with pytest.raises(ConflictError, match="GRAYSCALE"):
            @fresh_registry.register("GRAYSCALE")
            def _duplicate(image): pass

    def test_allow_override_succeeds(self, fresh_registry):
        called = []

        @fresh_registry.register("GRAYSCALE", allow_override=True, source="test")
        def _override(image):
            called.append(True)
            return image

        fn = fresh_registry.get("GRAYSCALE")
        fn(bgr(120, 160))
        assert called

    def test_plugin_source_label(self, fresh_registry):
        @fresh_registry.register("MY_PLUGIN_CMD", source="my-plugin")
        def _cmd(image): return image

        info = fresh_registry.get_info("MY_PLUGIN_CMD")
        assert info.source == "my-plugin"

    def test_suggestions_on_typo(self, fresh_registry):
        """NameError message should include a 'Did you mean' hint for close typos."""
        with pytest.raises(NameError, match="GRAYSCAL"):
            fresh_registry.get("GRAYSCAL")

    def test_len(self, fresh_registry):
        assert len(fresh_registry) == 27  # update when a builtin is added

    def test_contains(self, fresh_registry):
        assert "HEATMAP" in fresh_registry
        assert "NONEXISTENT" not in fresh_registry
