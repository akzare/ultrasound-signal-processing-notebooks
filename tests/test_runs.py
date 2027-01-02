"""Tests of run folders and checkpoints: nothing is overwritten, mixed or lost."""

import json

import numpy as np
import pytest

from us_sim import runs
from us_sim.checkpoint import Checkpoint, checkpoint_folder, run_tasks

SETTINGS = {"run_version": "test-v1", "levels": [0, 10], "commit": "abc"}


def test_a_stopped_run_resumes_with_the_same_results(tmp_path):
    calls = []  # the tasks that really ran

    def task(key, value, stop=False):
        def run():
            if stop:
                raise KeyboardInterrupt  # stands for Ctrl+C, a crash or a restart
            calls.append(key)
            return value
        return run

    output, written = tmp_path / "run", []
    tasks = {"a": task("a", 1), "b": task("b", 2, stop=True), "c": task("c", 3)}
    with pytest.raises(KeyboardInterrupt):
        run_tasks(output, SETTINGS, tasks, False, written.append)
    # Nothing was written, but the finished task is kept
    assert not written and Checkpoint(checkpoint_folder(output)).load() == {"a": 1}

    tasks["b"] = task("b", 2)
    # A new run must not throw the finished task away
    with pytest.raises(FileExistsError, match="--resume"):
        run_tasks(output, SETTINGS, tasks, False, written.append)
    # Other settings must not be mixed with it
    with pytest.raises(ValueError, match="other settings"):
        run_tasks(output, {**SETTINGS, "levels": [0]}, tasks, True, written.append)
    # With the same settings (in any order), only the missing tasks run
    same = dict(reversed(SETTINGS.items()))
    run_tasks(output, same, tasks, True, written.append)
    assert calls == ["a", "b", "c"]
    assert written == [{"a": 1, "b": 2, "c": 3}]
    assert not checkpoint_folder(output).exists()  # no longer needed

    # A finished run is never overwritten, not even with resume
    output.mkdir()
    with pytest.raises(FileExistsError, match="already exists"):
        run_tasks(output, SETTINGS, tasks, True, written.append)


def test_a_checkpoint_ignores_half_written_files_and_refuses_strange_ones(tmp_path):
    # Resuming a run that never started simply starts it
    checkpoint = Checkpoint.open(tmp_path / "run", SETTINGS, resume=True)
    checkpoint.save("done", np.arange(3))
    (checkpoint.folder / "half.pkl.tmp").write_bytes(b"cut off")  # stopped while writing
    assert list(checkpoint.load()) == ["done"]
    # A key is a file name, so it must not lead to another folder
    for key in ("", "a/b", "..\\x", "a b"):
        with pytest.raises(ValueError, match="task key"):
            checkpoint.save(key, 1)
    # A folder of that name without settings is not ours
    (tmp_path / "other.checkpoint").mkdir()
    with pytest.raises(ValueError, match="not a checkpoint folder"):
        Checkpoint.open(tmp_path / "other", SETTINGS, resume=True)


def test_a_run_folder_returns_what_was_written_and_refuses_changes(tmp_path):
    # Write a small run and read it back
    folder = tmp_path / "run"
    image = np.arange(6.0).reshape(2, 3)
    runs.write_run(folder, SETTINGS, {"snr": 1.5}, {"image": image})
    manifest, results, arrays = runs.read_run(folder, "test-v1")
    assert manifest["levels"] == [0, 10] and results == {"snr": 1.5}
    np.testing.assert_array_equal(arrays["image"], image)
    # Another kind of run, an existing folder and an edited file are refused
    with pytest.raises(ValueError, match="not of other-v1"):
        runs.read_run(folder, "other-v1")
    with pytest.raises(FileExistsError):
        runs.write_run(folder, SETTINGS, {})
    (folder / "results.json").write_text(json.dumps({"snr": 2.5}), encoding="utf-8")
    with pytest.raises(ValueError, match="has changed"):
        runs.read_run(folder, "test-v1")


def test_a_run_folder_also_keeps_text_files(tmp_path):
    folder = tmp_path / "run"
    runs.write_run(folder, SETTINGS, {}, texts={"format.json": "bits: 12\n"})
    assert (folder / "format.json").read_text(encoding="utf-8") == "bits: 12\n"
    # They have a checksum too, so a changed one is refused
    runs.read_run(folder, "test-v1")
    (folder / "format.json").write_text("bits: 13\n", encoding="utf-8")
    with pytest.raises(ValueError, match="has changed"):
        runs.read_run(folder, "test-v1")


@pytest.mark.parametrize("workers", [1, 2])
def test_parallel_jobs_keep_their_order(workers):
    assert list(runs.in_parallel(pow, [(2, 3), (3, 2), (5, 1)], workers)) == [8, 9, 5]
    # The same processes for several rounds
    with runs.shared_workers(workers) as parallel:
        assert list(parallel(pow, [2, 3, 5], [3, 2, 1])) == [8, 9, 5]
        assert list(parallel(abs, [-1, 2])) == [1, 2]
