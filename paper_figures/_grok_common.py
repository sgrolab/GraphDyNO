"""Per-epoch embedding snapshots of the H = 512 oscillation runs, shared by
figure3.py (row 2), figure3_supp.py and grok_recovery_table.py. figure3.py scores
every run (score_runs) to draw the median one (median_index);
figure3_supp.py draws the same run.

The runs come from `run_training.sh grok-h64`, which saves the parameter
embedding every 2 epochs. Each figure and table reads two snapshots of the same
run, the early one (epoch 40, where the embedding is organised along
alpha*omega) and the late one (epoch 200, where alpha and omega have split),
instead of a best or last checkpoint. The experiment, filters and epochs come
from `grok_h64` in experiments.yaml.

Snapshots are read from `embedding_snapshots.pt` (written when
`training.embedding_snapshot_every` is set), falling back to the
`param_embedding_epoch_<N>.pt` files train.py saves every 20 epochs.
"""
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import torch

from _ckpt_store import CkptRun, ckpt_path
from _run_lookup import find_runs_in_experiment, load_experiments_yaml

GROK_CFG = load_experiments_yaml().get("grok_h64", {})
EARLY = GROK_CFG.get("early_epoch", 40)
LATE = GROK_CFG.get("late_epoch", 200)
TARGETS = ("alpha", "omega", "alpha_omega")


def _dirs(run):
    """Where a run's files can live: its artifact dir and its hydra dir."""
    out = [Path(urlparse(run.info.artifact_uri).path)]
    hdir = run.data.tags.get("hydra_output_dir") or run.data.params.get("hydra_output_dir")
    if hdir:
        out.append(Path(hdir))
    return out


class Snapshots:
    """epoch -> parameter_embedding for one run, plus its alpha/omega targets."""

    def __init__(self, run):
        self.run = run
        self.dirs = [] if isinstance(run, CkptRun) else _dirs(run)
        self._dict = None
        if isinstance(run, CkptRun) and ckpt_path(run, "snapshots") is not None:
            self._dict = torch.load(ckpt_path(run, "snapshots"), map_location="cpu")
        for d in self.dirs:
            if (d / "embedding_snapshots.pt").exists():
                self._dict = torch.load(d / "embedding_snapshots.pt", map_location="cpu")
                break
        state = None
        if isinstance(run, CkptRun):
            state = torch.load(ckpt_path(run, "final") or ckpt_path(run, "best"),
                               map_location="cpu", weights_only=False)
        for d in self.dirs:
            for name in ("graph_decoder_model.pth", "graph_decoder_model_best.pth"):
                if (d / name).exists():
                    state = torch.load(d / name, map_location="cpu", weights_only=False)
                    break
            if state is not None:
                break
        if state is None:
            raise FileNotFoundError(f"{run.info.run_name}: no checkpoint in {self.dirs}")
        alpha = state["_meta_area_fluct_amps"].numpy().ravel()
        omega = 2 * np.pi / state["_meta_area_fluct_periods"].numpy().ravel()
        self.targets = {"alpha": alpha, "omega": omega, "alpha_omega": alpha * omega}

    def epochs(self):
        if self._dict is not None:
            return sorted(self._dict)
        found = set()
        for d in self.dirs:
            for p in d.glob("param_embedding_epoch_*.pt"):
                found.add(int(p.stem.rsplit("_", 1)[1]))
        return sorted(found)

    def __getitem__(self, epoch):
        if self._dict is not None:
            return self._dict[epoch].numpy().astype(np.float64)
        for d in self.dirs:
            p = d / f"param_embedding_epoch_{epoch}.pt"
            if p.exists():
                sd = torch.load(p, map_location="cpu")
                return sd["parameter_embedding"].numpy().astype(np.float64)
        raise KeyError(f"{self.run.info.run_name}: no snapshot at epoch {epoch}")


def find_runs(experiment=None, param_filters=None):
    """The matching FINISHED runs, lowest model.seed first."""
    experiment = experiment or GROK_CFG.get("experiment")
    if param_filters is None:
        param_filters = GROK_CFG.get("param_filters")
    runs = find_runs_in_experiment(experiment, param_filters=param_filters)
    runs.sort(key=lambda r: int(r.data.params.get("model.seed", 0)))
    print(f"[{experiment}] {len(runs)} runs matching {param_filters}: "
          + ", ".join(f"{r.info.run_name} (seed {r.data.params.get('model.seed')})" for r in runs))
    if not runs:
        raise SystemExit("no runs to score")
    return runs


def score_runs(runs, cells, r2_fn):
    """Load every run's snapshots and score them on `cells` = [(target, epoch), ...].

    `r2_fn(embedding, target) -> (R^2_lin, R^2_nl)` is figure3._compute_lin_nl_r2, the function
    grok_recovery_table.py tabulates, so these are that table's per-run numbers.
    Returns (snaps, scores): snaps[i] is runs[i]'s Snapshots, scores[cell] an (n_runs, 2) array.
    """
    snaps = [Snapshots(r) for r in runs]
    scores = {(t, e): np.array([r2_fn(s[e], s.targets[t]) for s in snaps]) for t, e in cells}
    return snaps, scores


def median_index(scores):
    """Index of the run nearest the median on every cell's R^2_nl.

    Rank the runs on each cell; pick the smallest summed |rank - middle rank|. Ties go to the
    smallest summed |R^2_nl - median|, then to the first (lowest-seed) run.
    """
    n = len(next(iter(scores.values())))
    rank_dist, value_dist = np.zeros(n), np.zeros(n)
    for v in scores.values():
        nl = v[:, 1]
        rank_dist += np.abs(np.argsort(np.argsort(nl)) + 1 - (n + 1) / 2)
        value_dist += np.abs(nl - np.median(nl))
    return min(range(n), key=lambda i: (rank_dist[i], value_dist[i], i))
