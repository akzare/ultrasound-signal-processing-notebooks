"""Run folders: how a data command stores its results and how an analysis tool reads them.

A run folder holds ``results.json`` (numbers), ``arrays.npz`` (images, if there are any) and
``manifest.json`` (settings, code version and a checksum of every file).
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import scipy

DATA_FOLDER = Path("data/ml_beamforming")  # default place for results, from the repository root


def code_version() -> str | None:
    """Git commit of this code, ending in -dirty if files were changed since; None without git."""
    command = ["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"]
    try:
        folder = Path(__file__).parent
        run = subprocess.run(command, cwd=folder, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None  # git is missing, or the code is not in a repository
    return run.stdout.strip()


def software_versions() -> dict[str, str]:
    """Versions of Python and of the two libraries that every measurement uses."""
    return {"python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__}


def file_sha256(path: Path) -> str:
    """SHA-256 checksum of a file, read in pieces of 1 MB."""
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        while piece := stream.read(1 << 20):
            checksum.update(piece)
    return checksum.hexdigest()


def in_parallel(function: Callable, jobs: list[tuple], workers: int) -> Iterator:
    """Yield ``function(*job)`` for every job, in order, computed by ``workers`` processes."""
    if workers == 1:
        # In this process: simplest to debug, and quick for small jobs
        for job in jobs:
            yield function(*job)
        return
    with ProcessPoolExecutor(workers) as pool:
        # zip turns the list of jobs into one list per argument, as map expects them
        yield from pool.map(function, *zip(*jobs))


@contextmanager
def shared_workers(workers: int) -> Iterator[Callable]:
    """A ``map`` whose calls all use the same processes, for many short rounds of jobs.

    Starting new processes for every round would take longer than the jobs themselves.
    """
    if workers == 1:
        yield map  # in this process
        return
    with ProcessPoolExecutor(workers) as pool:
        yield pool.map


def write_run(
    output: Path, manifest: dict, results: dict, arrays: dict[str, np.ndarray] | None = None,
    texts: dict[str, str] | None = None,
) -> None:
    """Write the results and the manifest of a run into the new folder ``output``.

    ``texts`` are further files, by name.
    """
    output.mkdir(parents=True)  # fails if it exists: never overwrite results
    (output / "results.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    if arrays:
        np.savez_compressed(output / "arrays.npz", **arrays)
    for name, text in (texts or {}).items():
        (output / name).write_text(text, encoding="utf-8")
    # The checksums show later whether a file was changed or cut off
    checksums = {path.name: file_sha256(path) for path in sorted(output.iterdir())}
    text = json.dumps({**manifest, "sha256": checksums}, indent=2)
    (output / "manifest.json").write_text(text + "\n", encoding="utf-8")


def read_run(folder: Path, run_version: str) -> tuple[dict, dict, dict[str, np.ndarray]]:
    """Manifest, results and arrays of a run. Refuses another kind of run and a changed file."""
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest["run_version"] != run_version:
        raise ValueError(f"{folder} is a run of {manifest['run_version']}, not of {run_version}")
    for name, checksum in manifest["sha256"].items():
        # A cut-off or edited file would give wrong numbers without any other sign
        if file_sha256(folder / name) != checksum:
            raise ValueError(f"{folder}: {name} has changed since the run, measure again")
    results = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    arrays = {}
    if "arrays.npz" in manifest["sha256"]:
        with np.load(folder / "arrays.npz") as stored:
            arrays = {name: stored[name] for name in stored.files}
    return manifest, results, arrays


def write_analysis(output: Path, report: str, numbers: dict) -> None:
    """Write ``analysis.md`` and ``analysis.json``. Earlier analysis files are replaced."""
    output.mkdir(parents=True, exist_ok=True)
    (output / "analysis.md").write_text(report, encoding="utf-8")
    (output / "analysis.json").write_text(json.dumps(numbers, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output / 'analysis.md'} and {output / 'analysis.json'}")
