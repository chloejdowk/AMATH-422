"""Read the connectivity and assembly membership supplied by the authors."""

from pathlib import Path

import h5py


AUTHOR = Path(__file__).resolve().parent.parent / "trained.h5"


def read_author_snapshot(path=AUTHOR):
    with h5py.File(path, "r") as archive:
        return archive["data/weights"][...], archive["data/popmembers"][...]
