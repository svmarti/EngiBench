"""Where flexure_to comes from, the simulator and optimiser behind this problem.

The container image has Firedrake but not flexure_to. Its Python package is mounted
into the container for the solves, and a few of its functions that need only numpy and
scipy run on the host: the ones that turn a density into a printable 0/1 design
(`discrete.py`).

`source_dir` is the only place that decides where the package is: the copy in this
package, or the folder that the environment variable names, for work on flexure_to itself.
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path
import sys
from typing import Any

COPY = Path(__file__).resolve().parents[1] / "vendor"
"""The folder with the unchanged copy of flexure_to; its SOURCE.md says where it is from."""

SOURCE_VARIABLE = "FLEXURE_TO_FIXTURES_DIR"
"""Environment variable with the path of a TO_fixtures clone, to use instead of the copy."""


def source_dir() -> Path:
    """The folder that contains the Python package `flexure_to`."""
    value = os.environ.get(SOURCE_VARIABLE)
    if not value:
        return COPY
    path = Path(value).expanduser().resolve()
    if not (path / "flexure_to" / "cli.py").is_file():
        raise FileNotFoundError(f"{SOURCE_VARIABLE} is {path}, but there is no flexure_to/cli.py in it.")
    return path


def host_module(name: str = "") -> Any:
    """Import `flexure_to`, or its module `name`, into this process. Firedrake is not needed."""
    path = source_dir()
    loaded: Any = sys.modules.get("flexure_to")
    if loaded is not None and Path(loaded.__file__).resolve().parents[1] != path:
        raise ImportError(f"flexure_to is already imported from {loaded.__file__}, not from {path}.")
    # Leave no compiled files in the source folder.
    write_bytecode, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    sys.path.insert(0, str(path))
    try:
        return importlib.import_module("flexure_to" + (f".{name}" if name else ""))
    finally:
        sys.path.remove(str(path))
        sys.dont_write_bytecode = write_bytecode


def version() -> str:
    """The version of flexure_to."""
    return str(host_module().__version__)


def description() -> str:
    """The version of flexure_to and where it comes from, for the results."""
    origin = "the copy in EngiBench" if source_dir() == COPY else SOURCE_VARIABLE
    return f"{version()} ({origin})"
