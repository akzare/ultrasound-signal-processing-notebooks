"""Checkpoints for long runs: every finished task is kept on disk, so a stopped run can resume.

A data command writes its results only at the end. If a long run stops (a crash, Ctrl+C, a
restart of the computer), everything measured so far would be lost. This module keeps one small
file per finished task in a folder next to the output folder:

    <output>.checkpoint/
        fingerprint.json      the settings of the run these tasks belong to
        <task key>.pkl        the result of one finished task

``run_tasks`` does all of it for a command with a fixed list of tasks. ``Steps`` is for a command
whose next task depends on the results so far. A new run refuses an earlier checkpoint folder, so
finished work is never thrown away by mistake. With ``resume`` the settings must be the same as
before, so tasks of different settings are never mixed. The folder is deleted after the results
are written.

The task files are Python pickles, made by the same command on the same machine. Only use
checkpoint folders that you made yourself.
"""

from __future__ import annotations

import json
import os
import pickle
import re
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

SUFFIX = ".checkpoint"  # added to the name of the output folder
FINGERPRINT_FILE = "fingerprint.json"  # the settings that the tasks belong to
TASK_SUFFIX = ".pkl"  # one file per finished task
KEY_PATTERN = re.compile(r"[A-Za-z0-9._-]+")  # task keys are file names, so keep them simple


def checkpoint_folder(output: Path) -> Path:
    """Checkpoint folder of an output folder: the same path with ``.checkpoint`` added."""
    return output.with_name(output.name + SUFFIX)


def _as_text(fingerprint: dict) -> str:
    """The settings as JSON with sorted keys, so equal settings always give equal text."""
    return json.dumps(fingerprint, sort_keys=True, allow_nan=False)


@dataclass(frozen=True)
class Checkpoint:
    """The checkpoint folder of one run. Create it with ``Checkpoint.open``."""

    folder: Path

    @classmethod
    def open(cls, output: Path, fingerprint: dict, resume: bool) -> Checkpoint:
        """Create the checkpoint folder of a new run, or reopen the folder of a stopped run.

        ``fingerprint`` holds the settings of the run as JSON values. An old folder is refused
        without ``resume`` (FileExistsError), or if its settings differ (ValueError).
        """
        folder = checkpoint_folder(output)
        text = _as_text(fingerprint)
        if not folder.exists():
            # A new run. With resume but without a folder there is nothing to continue: start.
            folder.mkdir(parents=True)
            # The settings come first, so every task file in the folder belongs to them
            (folder / FINGERPRINT_FILE).write_text(text + "\n", encoding="utf-8")
            return cls(folder)
        if not resume:
            raise FileExistsError(
                f"{folder} holds the finished tasks of a stopped run: add --resume to continue "
                "that run, or delete the folder to start again")
        saved = folder / FINGERPRINT_FILE
        if not saved.exists():
            raise ValueError(f"{folder} has no {FINGERPRINT_FILE}: it is not a checkpoint folder")
        # Never mix tasks of different settings
        if _as_text(json.loads(saved.read_text(encoding="utf-8"))) != text:
            raise ValueError(
                f"{folder} was made with other settings, code or software versions: repeat the "
                "same command in the same environment, or delete the folder to start again")
        return cls(folder)

    def save(self, key: str, value: object) -> None:
        """Keep the result of one finished task on disk."""
        if not KEY_PATTERN.fullmatch(key):
            raise ValueError(f"a task key may hold only letters, digits, '.', '-' and '_': {key!r}")
        path = self.folder / (key + TASK_SUFFIX)
        # Write under another name first. Renaming takes effect at once, so a run that stops
        # while it writes never leaves half a file under the real name.
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("wb") as stream:
            pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
            stream.flush()
            os.fsync(stream.fileno())  # onto the disk itself, to survive a power loss
        os.replace(temporary, path)

    def load(self) -> dict[str, object]:
        """The results of all finished tasks, by key. Half-written files are ignored."""
        finished = {}
        for path in sorted(self.folder.glob("*" + TASK_SUFFIX)):
            with path.open("rb") as stream:
                finished[path.name[: -len(TASK_SUFFIX)]] = pickle.load(stream)
        return finished

    def remove(self) -> None:
        """Delete the folder, once the results of the run are written."""
        shutil.rmtree(self.folder)


class Steps:
    """Runs tasks one after the other and keeps every result on disk.

    After a stop, the same code asks for the same tasks again and gets the finished results back.
    """

    def __init__(self, output: Path, fingerprint: dict, resume: bool) -> None:
        if output.exists():  # never overwrite or mix results
            raise FileExistsError(
                f"{output} already exists: choose a new folder, or delete it first")
        self.checkpoint = Checkpoint.open(output, fingerprint, resume)
        self.results = self.checkpoint.load()
        self.start = time.perf_counter()
        if self.results:
            print(f"resuming: {len(self.results)} tasks were finished earlier", flush=True)

    def run(self, key: str, task: Callable[[], object], note: str = "") -> object:
        """Result of the task ``key``: from the disk if it is finished, else from ``task()``."""
        if key not in self.results:
            self.results[key] = task()
            self.checkpoint.save(key, self.results[key])  # at once, so a stopped run keeps it
            minutes = (time.perf_counter() - self.start) / 60.0
            print(f"{note}{key} done ({minutes:.1f} min)", flush=True)
        return self.results[key]


def run_tasks(
    output: Path,
    fingerprint: dict,
    tasks: dict[str, Callable[[], object]],
    resume: bool,
    write: Callable[[dict[str, object]], None],
) -> None:
    """Run every task that is not finished yet, then pass all results to ``write``.

    ``tasks`` maps the key of each task to a function without arguments that returns its result.
    ``write`` gets the results by key, in the order of ``tasks``, and writes the output folder.
    """
    steps = Steps(output, fingerprint, resume)
    write({key: steps.run(key, task, f"[{number}/{len(tasks)}] ")
           for number, (key, task) in enumerate(tasks.items(), start=1)})
    steps.checkpoint.remove()  # the results are complete, so the tasks are no longer needed
