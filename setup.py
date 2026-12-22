"""Build hook only; the metadata lives in pyproject.toml."""
import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

HERE = Path(__file__).resolve().parent


class BuildPyWithExamples(build_py):
    """Ship ``examples/`` inside the package.

    The repository keeps its examples at the top level, where the README and the docs name
    them. The editor lists them and `new` templates point at the sample image, so an installed
    package needs them next to its code; copying at build time avoids keeping two copies.
    """

    def run(self):
        super().run()
        if self.editable_mode:
            return                      # the editor falls back to the checkout's examples/
        target = Path(self.build_lib) / "pixlang" / "examples"
        target.mkdir(parents=True, exist_ok=True)
        # Top-level files only: the editor lists those, and the subfolders hold generated output.
        for source in sorted((HERE / "examples").iterdir()):
            if source.is_file() and source.suffix != ".png":
                shutil.copy2(source, target / source.name)


setup(cmdclass={"build_py": BuildPyWithExamples})
