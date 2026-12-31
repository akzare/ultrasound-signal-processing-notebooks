"""Download the four PICMUS files that this project uses (323 MB) and verify their checksums.

    python -m us_sim.fetch_picmus                  # into data/picmus
    python -m us_sim.fetch_picmus --output FOLDER

An interrupted download continues where it stopped: run the same command again. Each file is
downloaded under the name <file>.part and gets its real name only if its SHA-256 checksum is
right. Files that are already complete are checked again and not downloaded.

PICMUS is free to use. Please cite: H. Liebgott, A. Rodriguez-Molares, F. Cervenansky,
J. A. Jensen and O. Bernard, "Plane-Wave Imaging Challenge in Medical Ultrasound", IEEE IUS 2016.
"""

from __future__ import annotations

import argparse
import http.client
import time
import urllib.error
import urllib.request
from pathlib import Path

from .picmus import DATA_FOLDER, FILES, SOURCE, DataFile
from .runs import file_sha256

ATTEMPTS = 5  # connections in a row without any new data before the download gives up
TIMEOUT = 30.0  # seconds without data before a connection counts as lost


def receive(url: str, part: Path, size: int) -> None:
    """Append the missing bytes of a file to ``part``. Raises OSError if the connection breaks."""
    have = part.stat().st_size if part.exists() else 0
    request = urllib.request.Request(url)
    if have:
        request.add_header("Range", f"bytes={have}-")  # only what is missing
    with urllib.request.urlopen(request, timeout=TIMEOUT) as answer:
        # 206 means the rest of the file follows. Any other answer sends it from the start.
        continues = answer.status == 206
        have = have if continues else 0
        with part.open("ab" if continues else "wb") as stream:
            while piece := answer.read(1 << 20):  # 1 MB at a time
                stream.write(piece)
                have += len(piece)
                print(f"\r  {have / 1e6:.0f} of {size / 1e6:.0f} MB", end="", flush=True)
    if have < size:  # the server closed the connection too early
        raise ConnectionError(f"the connection ended after {have} of {size} bytes")


def fetch(file: DataFile, folder: Path, source: str = SOURCE, pause: float = 5.0) -> None:
    """Download one file into ``folder``, or continue its download, and verify its checksum."""
    target = folder / file.name
    if target.exists():
        # Only a verified file has this name, but it may have been changed since
        if file_sha256(target) != file.sha256:
            raise ValueError(f"{target} has a wrong checksum: delete it and run the command again")
        print(f"{file.name}: complete, checksum is right")
        return
    folder.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")  # holds what has arrived so far
    print(f"{file.name}:")
    failures = 0  # connections in a row without new data
    while not part.exists() or part.stat().st_size < file.size:
        before = part.stat().st_size if part.exists() else 0
        try:
            receive(f"{source}/{file.path}", part, file.size)
        except (OSError, http.client.HTTPException) as error:
            if isinstance(error, urllib.error.HTTPError) and error.code in (401, 403, 404):
                raise  # the server refuses the file, so another attempt would not help
            # A lost connection: try again as long as every attempt brings new data
            after = part.stat().st_size if part.exists() else 0
            failures = 0 if after > before else failures + 1
            if failures == ATTEMPTS:
                raise ConnectionError(
                    f"{file.name}: no connection ({error}). The {after} bytes so far are kept: "
                    "run the same command again to continue") from error
            print(f"\n  connection lost ({error}), trying again", flush=True)
            time.sleep(pause)
    if file_sha256(part) != file.sha256:
        part.unlink()  # damaged data must not be continued
        raise ValueError(f"{file.name}: wrong checksum, download deleted: run the command again")
    part.replace(target)  # only a verified file gets the real name
    print("\n  checksum is right")


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Download the PICMUS files (323 MB)")
    parser.add_argument("--output", type=Path, default=DATA_FOLDER,
                        help=f"folder for the files (default: {DATA_FOLDER.as_posix()})")
    args = parser.parse_args(argv)
    # One file after the other. Those that are complete are only verified.
    for file in FILES.values():
        fetch(file, args.output)
    print(f"All {len(FILES)} files are complete in {args.output}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
