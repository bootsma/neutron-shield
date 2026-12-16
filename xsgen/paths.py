"""Path handling for configuration files (data locations may live on a share)."""

from __future__ import annotations

import os
import re
from pathlib import Path

_VAR = re.compile(r"\$\{(\w+)(?::-([^}]*))?\}|\$(\w+)")


class PathConfigError(ValueError):
    """A configured path refers to an unset environment variable."""


def expand_path(value: str | Path, base_dir: str | Path | None = None) -> Path:
    """Expand ``${VAR}``, ``${VAR:-default}``, ``$VAR`` and ``~``; resolve relative paths against ``base_dir``.

    An unset variable without a default is an error (a silent empty string would point elsewhere).
    """
    text = str(value)

    def substitute(m: re.Match) -> str:
        name = m.group(1) or m.group(3)
        default = m.group(2)
        env = os.environ.get(name)
        if env:
            return env
        if default is not None:
            return default
        raise PathConfigError(f"environment variable ${name} is not set (used in '{text}')")

    path = Path(os.path.expanduser(_VAR.sub(substitute, text)))
    if not path.is_absolute() and base_dir is not None:
        path = Path(base_dir) / path
    return path.resolve()


def is_path_param(key: str) -> bool:
    """Provider params treated as paths: names ending in 'path', '_dir', '_xml' or '_file'."""
    return key.endswith(("path", "_dir", "_xml", "_file"))
