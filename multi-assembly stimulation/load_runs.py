"""Load the trained networks written by train_all.m. Results are read from ./results (or $RESULTS_DIR)."""
import os
from pathlib import Path

import h5py
import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / os.environ.get("RESULTS_DIR", "results")
DERIVED = RESULTS / "derived"
FIGURES = ROOT / "figures"


def _sparse(group):
    """MATLAB v7.3 sparse matrix -> dense array, indexed [presynaptic, postsynaptic]."""
    jc = group["jc"][()].astype(np.int64)
    n = len(jc) - 1
    return sp.csc_matrix((group["data"][()], group["ir"][()].astype(np.int64), jc), shape=(n, n)).toarray()


def _params(group):
    p = {k: int(np.squeeze(group[k][()])) for k in ("Ne", "Ni", "Npop", "quirk_julia")}
    p["last_e"] = p["Ne"] - int(p["quirk_julia"] != 0)   # as in the original code, neuron Ne is not treated as E
    return p


def load_final(run):
    """Trained weights, assemblies, stimulus combinations and spikes of one run (neuron numbers are 1-based)."""
    with h5py.File(RESULTS / run / "final.mat", "r") as f:
        combos = f["combos"][()]
        return {"W": _sparse(f["W_trained"]),
                "P": _params(f["P"]),
                "pop": f["pop"][()].T.astype(int),                   # assembly x slot, padded with -1
                "combos": combos.T.astype(int) if combos.ndim == 2 else None,
                "raster0": f["acc/raster"][()].T,                    # before training; rows: neuron, time (ms)
                "raster1": f["post/R/raster"][()].T,                 # after training
                "t0": float(f["post/t0"][()].squeeze())}


def load_initial(run):
    """Untrained weights of one run."""
    with h5py.File(RESULTS / run / "init.mat", "r") as f:
        return _sparse(f["W0"]), _params(f["P"])


def assemblies(d):
    """Member neuron numbers (1-based, sorted) of each assembly."""
    return [np.sort(row[(row > 0) & (row <= d["P"]["last_e"])]) for row in d["pop"]]


def costimulated(combos, n=20):
    """n x n boolean matrix: True where two different assemblies share a stimulus."""
    co = np.zeros((n, n), bool)
    for c in combos:
        g = c[c > 0] - 1
        co[np.ix_(g, g)] = True
    np.fill_diagonal(co, False)
    return co
