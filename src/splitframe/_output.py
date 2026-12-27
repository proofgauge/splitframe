"""Keep the previous export readable until its replacement is ready."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


def check_destination(destination: Path, inputs: tuple[Path, ...] = ()) -> Path:
    # Resolve directory links and missing/.. before testing for hard links.
    # The output filename itself must still be checked for a symlink.
    target = destination.parent.resolve() / destination.name
    if target.is_file():
        for source in inputs:
            if source.is_file() and source.samefile(target):
                raise ValueError(f"Choose an output different from every panel input: {source}")
    if target.is_symlink() or (target.exists() and not target.is_file()):
        raise ValueError(f"Choose a regular output file: {destination}")
    return target


@contextmanager
def staged_output(destination: Path, inputs: tuple[Path, ...] = ()) -> Iterator[Path]:
    """Preserve the extension for encoders and keep rename on one filesystem."""
    destination.parent.mkdir(exist_ok=True, parents=True)
    target = check_destination(destination, inputs)
    with TemporaryDirectory(prefix=".splitframe-", dir=target.parent) as directory:
        staged = Path(directory) / destination.name
        yield staged
        if not staged.is_file() or not staged.stat().st_size:
            raise RuntimeError(f"No data produced for {destination.name}")
        if check_destination(destination, inputs) != target:
            raise ValueError("Output directory changed during export")
        if target.is_file():
            staged.chmod(target.stat().st_mode & 0o777)
        staged.replace(target)
