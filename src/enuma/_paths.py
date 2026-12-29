"""Where enuma reads its data, caches its downloads and writes its outputs."""

import os
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

#: Environment variable that sets the data directory.
DATA_ENV_VAR = "ENUMA_DATA_DIR"
#: Environment variable that sets the cache directory.
CACHE_ENV_VAR = "ENUMA_CACHE"


def data_root() -> Path:
    """The ``data/`` directory: ``$ENUMA_DATA_DIR`` if set, else the repository's ``data/``."""
    env = os.environ.get(DATA_ENV_VAR)
    if env:
        return Path(env).expanduser()
    return Path(__file__).resolve().parents[2] / "data"


def cache_root(subdir: str, *, cache_dir: str | os.PathLike | None = None) -> Path:
    """The writable cache directory ``subdir`` (e.g. ``"gdas"``), created if absent, in
    ``cache_dir`` when given, else in ``$ENUMA_CACHE``, else in ``~/.cache/enuma``."""
    root = cache_dir or os.environ.get(CACHE_ENV_VAR) or "~/.cache/enuma"
    path = Path(root).expanduser() / subdir
    path.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def written_whole(path: Path) -> Iterator[Path]:
    """A new name next to ``path`` to write its file under. The file becomes ``path`` when the
    block ends, and is deleted when the block raises, so that ``path`` never holds part of a
    file, whatever stops this process or runs beside it."""
    part = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.part")
    try:
        yield part
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


def add_suffix(path: str | os.PathLike, suffix: str) -> str:
    """``path`` with ``_<suffix>`` before its extension (``best_fit.npz`` becomes
    ``best_fit_<suffix>.npz``), or ``path`` itself when ``suffix`` is empty."""
    path = str(path)
    if not suffix:
        return path
    stem, ext = os.path.splitext(path)
    return f"{stem}_{suffix}{ext}"


def output_paths(output_dir: str | os.PathLike, suffix: str) -> Callable[[str], str]:
    """A function ``path(name)`` that gives the file ``name`` in ``output_dir`` (created if
    needed), with ``_<suffix>`` before its extension (:func:`add_suffix`)."""
    out = Path(output_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    return lambda name: add_suffix(out / name, suffix)
