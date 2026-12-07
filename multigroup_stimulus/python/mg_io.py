"""Folders and data loading shared by the Python code. Every script takes --experiment NAME (default: default),
matching the experiment name used in MATLAB. Model parameters are read from the saved runs, never re-typed here."""
import argparse
import os
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import numpy as np
import scipy.io
import scipy.sparse as sp
from matplotlib.colors import ListedColormap

ROOT = Path(__file__).resolve().parent.parent
AUTHORS = ROOT / "results" / "authors"


class Experiment:
    def __init__(self, name="default"):
        self.name = name
        self.results = ROOT / "results" / name
        self.derived = self.results / "derived"
        self.fig = ROOT / "figures" / name / "python"

    def has(self, run):
        return (self.results / run / "final.mat").exists()

    def save(self, fig, filename, dpi=150):
        self.fig.mkdir(parents=True, exist_ok=True)
        fig.savefig(self.fig / filename, dpi=dpi)
        matplotlib.pyplot.close(fig)


def command_line(description=""):
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", default="default")
    return parser


def trained_h5():
    """Path of the authors' trained.h5 (optional): environment variable LKD_TRAINED_H5, else the repository folder."""
    path = Path(os.environ.get("LKD_TRAINED_H5") or ROOT / "trained.h5")
    return path if path.is_file() else None


def _sparse(group):
    """MATLAB v7.3 sparse matrix -> dense array, indexed [pre, post]."""
    jc = group["jc"][()].astype(np.int64)
    n = len(jc) - 1
    return sp.csc_matrix((group["data"][()], group["ir"][()].astype(np.int64), jc), shape=(n, n)).toarray()


def _params(group):
    p = {k: group[k][()] for k in ("Ne", "Ni", "Npop", "jee0", "jei0", "jeemax", "quirk_julia")}
    p = {k: float(np.squeeze(v)) for k, v in p.items()}
    for k in ("Ne", "Ni", "Npop"):
        p[k] = int(p[k])
    p["last_e"] = p["Ne"] - int(p["quirk_julia"] != 0)         # neuron Ne is excluded when the quirk is on
    return p


def load_final(exp, run):
    """Trained weights, assemblies, stimulus combinations and recordings of one run (neuron numbers are 1-based)."""
    with h5py.File(exp.results / run / "final.mat", "r") as f:
        combos = f["combos"][()]
        return {"W": _sparse(f["W_trained"]),
                "P": _params(f["P"]),
                "pop": f["pop"][()].T.astype(int),                    # assembly x slot, padded -1
                "combos": combos.T.astype(int) if combos.ndim == 2 else None,
                "Wrec": f["acc/Wrec"][()],                            # [Win|Wout, assembly, second]
                "raster0": f["acc/raster"][()].T,                     # 2 x spikes: neuron, time (ms)
                "raster1": f["post/R/raster"][()].T,
                "t0": float(f["post/t0"][()].squeeze())}


def load_initial(exp, run):
    with h5py.File(exp.results / run / "init.mat", "r") as f:
        return _sparse(f["W0"]), _params(f["P"])


def load_authors_weights():
    path = trained_h5()
    if path is None:
        raise FileNotFoundError("set LKD_TRAINED_H5 to the authors' trained.h5 (see README)")
    with h5py.File(path, "r") as f:
        return f["data/weights"][()].T.astype(float), f["data/popmembers"][()].T.astype(int)


def load_authors():
    """The authors' trained network, its rebuilt untrained counterpart, and the spikes from simulate_authors.m."""
    W1, pop = load_authors_weights()
    P = {"Ne": 4000, "Ni": 1000, "Npop": 20, "jee0": 2.86, "jei0": 48.7, "jeemax": 21.4, "last_e": 3999}   # paper's code
    ne = P["Ne"]
    W0 = W1.copy()                                                    # same connections, initial values
    W0[:ne, :ne] = P["jee0"] * (W1[:ne, :ne] != 0)
    W0[ne:, :ne] = P["jei0"] * (W1[ne:, :ne] != 0)
    spikes = scipy.io.loadmat(AUTHORS / "spontaneous.mat")
    return {"W": W1, "W0": W0, "P": P, "pop": pop, "Wrec": None,
            "raster0": spikes["raster0"], "raster1": spikes["raster1"], "t0": 0.0}


def parula(exp):
    return ListedColormap(np.loadtxt(exp.derived / "parula.csv", delimiter=","))
