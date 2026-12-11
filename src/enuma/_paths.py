import os
from pathlib import Path
from typing import Callable, Union

ENV_VAR = "ENUMA_DATA_DIR"


def data_root() -> Path:
    """The ``data/`` directory: ``$ENUMA_DATA_DIR`` if set, else repo-root ``data/``."""
    env = os.environ.get(ENV_VAR)
    if env:
        return Path(env).expanduser()
    return Path(__file__).resolve().parents[2] / "data"


def add_suffix(path: Union[str, os.PathLike], suffix: str) -> str:
    """``path`` with ``_<suffix>`` before its extension (``best_fit.npz`` becomes
    ``best_fit_<suffix>.npz``), or ``path`` itself when ``suffix`` is empty."""
    path = str(path)
    if not suffix:
        return path
    stem, ext = os.path.splitext(path)
    return f"{stem}_{suffix}{ext}"


def output_paths(output_dir: Union[str, os.PathLike], suffix: str = "") -> Callable[[str], str]:
    """``path(name)``: the file ``name`` in ``output_dir``, with ``_<suffix>`` before its
    extension (:func:`add_suffix`); ``output_dir`` is created if needed."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    return lambda name: add_suffix(out / name, suffix)


CACHE_ENV_VAR = "ENUMA_CACHE"


def cache_root(cache_dir: str = None, subdir: str = None) -> Path:
    """Writable cache for fetched reanalysis / stellar data (created if absent).

    ``cache_dir`` wins; else ``$ENUMA_CACHE``; else ``~/.cache/enuma``. ``subdir``
    (e.g. ``"phoenix-newera"``) is appended.
    """
    if cache_dir:
        root = Path(cache_dir)
    else:
        env = os.environ.get(CACHE_ENV_VAR)
        root = Path(env).expanduser() if env else Path.home() / ".cache" / "enuma"
    if subdir:
        root = root / subdir
    root.mkdir(parents=True, exist_ok=True)
    return root
