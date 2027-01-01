"""Build hook only; the metadata lives in pyproject.toml."""
import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py
from setuptools.command.sdist import sdist

HERE = Path(__file__).resolve().parent


def example_files(examples: Path):
    """The top-level files of *examples* a distribution ships; a link or a stray file stops the build.

    Copying follows symbolic links, so ``examples/leak.pxl -> ../../secret.txt`` would put the
    target's content into a wheel that is then published. Anything that is not a plain file
    whose real path lies inside *examples* is refused instead of skipped, so the mistake is seen.
    """
    root = examples.resolve()
    files = []
    for source in sorted(examples.iterdir()):
        if source.is_symlink() or not source.resolve().is_relative_to(root):
            raise RuntimeError(f"{source} is a symbolic link or leaves {examples}; "
                               "examples must be plain files, so the build would copy something else "
                               "into the package. Replace it with a copy or remove it")
        # Top-level files only: the editor lists those, and the subfolders hold generated output.
        if source.is_file() and source.suffix != ".png":
            files.append(source)
    return files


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
        files = example_files(HERE / "examples")
        target.mkdir(parents=True, exist_ok=True)
        for source in files:
            shutil.copy2(source, target / source.name)


class SdistWithCheckedExamples(sdist):
    """MANIFEST.in globs also match links, and an sdist stores what a link points to."""

    def run(self):
        example_files(HERE / "examples")
        super().run()


setup(cmdclass={"build_py": BuildPyWithExamples, "sdist": SdistWithCheckedExamples})
