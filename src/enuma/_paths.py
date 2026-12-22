"""Where enuma reads its data, caches its downloads and writes its outputs."""

import os
from collections.abc import Callable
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
    if cache_dir:
        root = Path(cache_dir)
    else:
        env = os.environ.get(CACHE_ENV_VAR)
        root = Path(env).expanduser() if env else Path.home() / ".cache" / "enuma"
    path = root / subdir
    path.mkdir(parents=True, exist_ok=True)
    return path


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
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    return lambda name: add_suffix(out / name, suffix)
