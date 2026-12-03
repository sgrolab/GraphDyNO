"""Combined 2x3 embedding figure.

Row 1: linear-growth case -- parameter embedding + PC0 axis, gamma vs PC0 (a, b; best
       checkpoint); membrane-stiffness k_l embedding (c; final checkpoint).
       a-b: every run is scored on R^2_nl of gamma from lambda (the R^2 panel b prints)
       and the run at the median is drawn (_median_pick: for an even count the lower of
       the two middle runs; ties go to the lowest seed). c: the run figure 4's DINO
       membrane-stiffness panel draws (figure4.median_ari_run: median k-means ARI of k_l).
       --growth-run / --kl-run override.
Row 2: oscillatory case   -- one H = 512 run (`run_training.sh grok-h64`):
       its epoch-40 embedding snapshot coloured by alpha*omega, then its
       epoch-200 snapshot coloured by alpha and by omega (_grok_common).
       Every matching run is scored on those three cells (alpha*omega @ 40,
       alpha @ 200, omega @ 200) with the tab:grok_recovery function. The row
       draws the run nearest the median on all three (median_index; --grok-run
       overrides), and d-f print that run's own R^2 (full lambda: its row of the
       grok_recovery_table.py per-run CSV).
Every R^2 the figure prints (b, d, e, f), panel c's ARI and the drawn seeds also go to
figure3.values.tsv next to the output, so table_values.py can make \\pv keys of them:
  figure3.growth_seed, figure3.growth_{lin,nl}, figure3.kl_seed, figure3.kl_ari,
  figure3.grok_seed,
  figure3.alpha_omega.ep40_{lin,nl}, figure3.alpha.ep200_{lin,nl}, figure3.omega.ep200_{lin,nl}
"""
import argparse
import csv
import sys
from pathlib import Path
from urllib.parse import urlparse


import cmocean
import matplotlib
import matplotlib.colors
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_regression

from _ckpt_store import (CkptRun, StateDictView, add_source_args, apply_source_args,
                         ckpt_path)
from _grok_common import EARLY, LATE, find_runs, median_index, score_runs
from _run_lookup import (  # noqa: E402  (importing from sibling after sys.path tweak)
    find_runs_in_experiment,
    load_experiments_yaml,
    setup_mlflow_uri,
)

matplotlib.rcParams["svg.fonttype"] = "none"
matplotlib.rcParams["pdf.fonttype"] = 42  # embed TrueType, not Type 3
matplotlib.rcParams["font.family"] = "DejaVu Sans"

_CKPT_FILES = {"best": "graph_decoder_model_best.pth", "final": "graph_decoder_model.pth"}


def _load_ckpt(run, which):
    """StateDictView of a run's `which` ("best" / "final") checkpoint, else of its other one
    (plot.load_run's order), or None. MLflow runs: hydra dir first, as load_run reads
    it, then the artifact dir."""
    for w in (which, {"best": "final", "final": "best"}[which]):
        if isinstance(run, CkptRun):
            path = ckpt_path(run, w)
        else:
            path = next((Path(b) / _CKPT_FILES[w] for b in
                         (run.data.tags.get("hydra_output_dir"),
                          urlparse(run.info.artifact_uri).path)
                         if b and (Path(b) / _CKPT_FILES[w]).exists()), None)
        if path is not None:
            if w != which:
                print(f"  {run.info.run_name}: no {which} checkpoint, using {w}")
            return StateDictView(torch.load(path, map_location="cpu", weights_only=False))
    return None


def _median_pick(experiment, score_fn, what, *, tag_filters=None, which="final",
                 run_name=None):
    """(model, score, seed, note) of the drawn run of `experiment`.

    Scores every matching run's `which` checkpoint with `score_fn(model)`, a number or an
    (R^2_lin, R^2_nl) pair (ranked on R^2_nl). The drawn run is `run_name` if given, else
    the one at the median score: for an even count the lower of the two middle runs (so a
    panel never looks better than the median), with ties going to the lowest seed
    (figure4's rule, on seed-sorted runs, so MLflow and --ckpt-dir pick alike).
    """
    runs = find_runs_in_experiment(experiment, tag_filters=tag_filters)
    runs.sort(key=lambda r: int(r.data.params.get("model.seed", 0)))
    picked = []
    for r in runs:
        model = _load_ckpt(r, which)
        if model is None:
            print(f"  [{experiment}] {r.info.run_name}: no checkpoint, skipped")
            continue
        s = score_fn(model)
        key = s[1] if isinstance(s, tuple) else s
        if np.isfinite(key):
            picked.append((r, model, s, key))
    if not picked:
        raise SystemExit(f"[{experiment}] no run matching {tag_filters} to score")
    keys = np.array([p[3] for p in picked])
    names = [p[0].info.run_name for p in picked]
    if run_name is None:
        i = int(np.argsort(keys, kind="stable")[(len(keys) - 1) // 2])
        how = f"median {what} over {len(picked)} runs"
    elif run_name in names:
        i = names.index(run_name)
        how = "picked by name"
    else:
        raise SystemExit(f"run {run_name!r} is not among the {len(picked)} scored runs "
                         f"of {experiment}: {', '.join(names)}")
    r, model, s, key = picked[i]
    seed = str(r.data.params.get("model.seed"))
    rank = int(np.argsort(np.argsort(keys, kind="stable"), kind="stable")[i]) + 1
    note = f"run {r.info.run_name} ({how})"
    print(f"[{experiment}] {note}: {what} {key:.3f}, rank {rank}/{len(picked)} "
          f"(median {np.median(keys):.3f}, range {keys.min():.3f}-{keys.max():.3f})")
    print("  per run: " + ", ".join(
        f"s{p[0].data.params.get('model.seed')} {p[3]:.3f}" for p in picked))
    return model, s, seed, note


def _pca_axis(embedding):
    """Unit PC0 direction and projection in 2D embedding space."""
    embedding = np.asarray(embedding)
    pca = PCA(n_components=1)
    projection = pca.fit_transform(embedding).flatten()
    axis = pca.components_[0]
    return axis, projection


def _compute_lin_nl_r2(embedding, hue_arr):
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import GridSearchCV, KFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    embedding = np.asarray(embedding)
    hue_arr = np.asarray(hue_arr)
    r2_lin = LinearRegression().fit(embedding, hue_arr).score(embedding, hue_arr)
    pipe = make_pipeline(StandardScaler(), KernelRidge(kernel="rbf"))
    param_grid = {
        "kernelridge__alpha": np.logspace(-3, 1, 5),
        "kernelridge__gamma": np.logspace(-2, 2, 5),
    }
    inner_cv = KFold(n_splits=3, shuffle=True, random_state=0)
    outer_cv = KFold(n_splits=5, shuffle=True, random_state=0)
    gs = GridSearchCV(pipe, param_grid, cv=inner_cv, scoring="r2")
    r2_nl = cross_val_score(gs, embedding, hue_arr,
                            cv=outer_cv, scoring="r2").mean()
    return r2_lin, r2_nl


def _pad_to_data(ax, bottom=0.05, top=0.05, side=0.05):
    """Fit the limits to the scatter points, with margins as fractions of the axes."""
    xy = np.vstack([np.asarray(c.get_offsets()) for c in ax.collections if len(c.get_offsets())])
    (x0, y0), (x1, y1) = xy.min(axis=0), xy.max(axis=0)
    w = (x1 - x0) / (1 - 2 * side)
    h = (y1 - y0) / (1 - bottom - top)
    ax.set_xlim(x0 - side * w, x1 + side * w)
    ax.set_ylim(y0 - bottom * h, y1 + top * h)


def _pick_grok(experiment, run_name, early, late, extra_cells=()):
    """(snapshots of the drawn run, {cell: its (R^2_lin, R^2_nl)}, a note naming it).

    Scores every matching run on the panel d/e/f cells (alpha*omega @ early, alpha @ late,
    omega @ late). The drawn run is `run_name` if given, else the one nearest the median on
    those three cells. `extra_cells` (figure3_supp's) are scored too, but never change
    which run is drawn.
    """
    pick_cells = [("alpha_omega", early), ("alpha", late), ("omega", late)]
    cells = pick_cells + [c for c in extra_cells if c not in pick_cells]
    runs = find_runs(experiment)
    snaps, scores = score_runs(runs, cells, _compute_lin_nl_r2)
    names = [r.info.run_name for r in runs]
    if run_name is None:
        i = median_index({c: scores[c] for c in pick_cells})
    elif run_name in names:
        i = names.index(run_name)
    else:
        raise SystemExit(f"--grok-run {run_name!r} is not among the matched runs")
    n = len(runs)
    how = (f"nearest the median R2_nl on Fig 3 d-f over {n} runs" if run_name is None
           else "--grok-run")
    note = f"run {names[i]} ({how})"
    print(f"oscillatory row: {note}")
    for cell, v in scores.items():
        rank = int(np.argsort(np.argsort(v[:, 1]))[i]) + 1
        print(f"  {cell[0]} @ {cell[1]}: run R2_lin {v[i, 0]:.3f} R2_nl {v[i, 1]:.3f} "
              f"(rank {rank}/{n}; median over runs {np.median(v[:, 0]):.3f} / "
              f"{np.median(v[:, 1]):.3f})")
    run_r2 = {cell: (float(v[i, 0]), float(v[i, 1])) for cell, v in scores.items()}
    return snaps[i], run_r2, note


def _pick_kl(run_name=None):
    """(model, ARI, seed, note) for panel c: the DINO membrane-stiffness run figure 4's
    scatter panel draws (figure4.median_ari_run, final checkpoint), or `run_name` among
    the runs figure 4 scores."""
    import figure4

    if run_name is None:
        run, ari, n = figure4.median_ari_run("mem", "dino")
        how = f"figure 4's DINO membrane-stiffness panel: median k-means ARI over {n} runs"
    else:
        spec = next(s for s in figure4.SPECS if s["slug"] == "mem")
        runs = figure4._fetch_full_runs(spec["experiment"], spec["filters"])["dino"]
        named = [r for r in runs if r.info.run_name == run_name]
        if not named:
            raise SystemExit(f"--kl-run {run_name!r} is not among figure 4's DINO "
                             f"{spec['experiment']} runs: "
                             + ", ".join(r.info.run_name for r in runs))
        run, ari, how = named[0], None, "--kl-run"
    model = _load_ckpt(run, "final")
    if ari is None:
        ari = figure4._recovery_ari(model.parameter_embedding.detach().cpu().numpy(),
                                    model.get_metadata("kls").detach().cpu().numpy())
    note = f"run {run.info.run_name} ({how})"
    print(f"panel c: {note}, k-means ARI of k_l {ari:.3f}")
    return model, ari, str(run.data.params.get("model.seed")), note


def r2_rows(prefix, r2, what):
    """values.tsv rows `<prefix>_lin`, `<prefix>_nl` for an (R^2_lin, R^2_nl) pair, printed
    with 2 decimals as the panels print them."""
    return [(f"{prefix}_lin", f"{r2[0]:.2f}", f"{what}, R2_lin (in-sample linear fit)"),
            (f"{prefix}_nl", f"{r2[1]:.2f}", f"{what}, R2_nl (5-fold CV kernel ridge)")]


def write_values_tsv(path, rows):
    """Write (key, val, note) rows as a *.values.tsv for paper_figures/table_values.py
    (columns key, val, lo, hi, sd, note; single-run numbers, so lo / hi / sd stay empty)."""
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["key", "val", "lo", "hi", "sd", "note"])
        for key, val, note in rows:
            w.writerow([key, val, "", "", "", note])
    print(f"Saved {path}")


def _truncate_cmap(name, start=0.25, stop=1.0, n=256):
    base = plt.get_cmap(name)
    return matplotlib.colors.LinearSegmentedColormap.from_list(
        f"{name}_trunc", base(np.linspace(start, stop, n))
    )


_R2_LOC_MAP = {
    "top left":     (0.02, 0.98, "top",    "left"),
    "top right":    (0.98, 0.98, "top",    "right"),
    "bottom left":  (0.02, 0.02, "bottom", "left"),
    "bottom right": (0.98, 0.02, "bottom", "right"),
}


def _embedding_scatter(ax, embedding, hue_np, hue_label,
                       pca_axis=None, projection=None, line_color="magenta",
                       log_norm=False, plot_mi=False, log_mi=False, add_colorbar=True,
                       show_r2=False, colorbar_loc="bottom right", cmap="viridis",
                       r2_loc="bottom left", fit_line=False, r2=None):
    """r2: (R^2_lin, R^2_nl) to print when show_r2; None computes them on `embedding`."""
    embedding_full = np.asarray(embedding)
    if embedding_full.shape[1] > 2:
        embedding_2d = PCA(n_components=2).fit_transform(embedding_full)
        if pca_axis is not None and projection is not None \
                and np.asarray(pca_axis).shape[0] != 2:
            pca_axis = np.array([1.0, 0.0])
            projection = embedding_2d[:, 0]
    else:
        embedding_2d = embedding_full

    if fit_line and pca_axis is None and projection is None:
        from sklearn.linear_model import LinearRegression
        w = LinearRegression().fit(embedding_2d, np.asarray(hue_np)).coef_
        pca_axis = w / np.linalg.norm(w)
        projection = embedding_2d @ pca_axis
    if log_norm:
        norm = matplotlib.colors.LogNorm(vmin=hue_np.min(), vmax=hue_np.max())
    else:
        norm = plt.Normalize(hue_np.min(), hue_np.max())

    sns.scatterplot(x=embedding_2d[:, 0], y=embedding_2d[:, 1],
                    hue=hue_np, palette=cmap, hue_norm=norm,
                    legend=False, ax=ax, s=9)
    if pca_axis is not None and projection is not None:
        # The line spans the points along the axis, through their centroid. Measured on
        # the points themselves: `projection` from _pca_axis is centered (PCA), so
        # `projection - centroid @ axis` shifted the line off the data by the centroid's
        # offset along the axis.
        centroid = embedding_2d.mean(axis=0)
        c_proj = centroid @ pca_axis
        along = embedding_2d @ pca_axis
        t_lo, t_hi = along.min() - c_proj, along.max() - c_proj
        p_lo = centroid + t_lo * pca_axis
        p_hi = centroid + t_hi * pca_axis
        ax.plot([p_lo[0], p_hi[0]], [p_lo[1], p_hi[1]],
                linewidth=2, color=line_color, zorder=3, alpha=0.4)

    if plot_mi:
        mi_target = np.log(np.asarray(hue_np)) if log_mi else np.asarray(hue_np)
        mi = mutual_info_regression(embedding_full, mi_target,
                                    n_neighbors=5, random_state=0).mean()
        ax.text(0.02, 0.95,
                f"$I(\\lambda;\\,{hue_label[1:-1]}) = {mi:.2f}$ nats",
                transform=ax.transAxes, fontsize=6, va="top")

    if embedding_full.shape[1] > 2:
        ax.set_xlabel(r"$PC_1$", labelpad=2)
        ax.set_ylabel(r"$PC_2$", labelpad=4)
    else:
        ax.set_xlabel(r"$\lambda_0$", labelpad=2)
        ax.set_ylabel(r"$\lambda_1$", rotation=0, labelpad=4)

    if show_r2:
        r2_lin, r2_nl = r2 if r2 is not None else _compute_lin_nl_r2(embedding_full, hue_np)
        tx, ty, va, ha = _R2_LOC_MAP.get(r2_loc, _R2_LOC_MAP["bottom left"])
        ax.text(tx, ty,
                f"$R^2_\\mathrm{{lin}} = {r2_lin:.2f}$\n$R^2_\\mathrm{{nl}} = {r2_nl:.2f}$",
                transform=ax.transAxes, ha=ha, va=va, fontsize=6)

    if add_colorbar:
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        if colorbar_loc == "top right":
            cax = ax.inset_axes([0.94, 0.69, 0.035, 0.28])
            cb_side = "left"
        elif colorbar_loc == "bottom left":
            cax = ax.inset_axes([0.03, 0.25, 0.035, 0.28])
            cb_side = "right"
        else:
            cax = ax.inset_axes([0.94, 0.03, 0.035, 0.28])
            cb_side = "left"
        cb = ax.figure.colorbar(sm, cax=cax, location=cb_side)
        cb.set_label(hue_label, fontsize=7, labelpad=2)
        cb.ax.tick_params(labelsize=5, pad=1)


def _projection_correlation(ax, projection, hue_np, hue_label,
                            axis_name=r"PC_1",
                            scatter_color="#1c9d88", line_color="black",
                            axis_label_color="magenta", log_scale=False,
                            text_loc="upper left", embedding=None, r2=None):
    """r2: (R^2_lin, R^2_nl) to print; None computes them on `embedding` (if given).
    Returns the printed (R^2_lin, R^2_nl), or None when only the 1-D fit R^2 is printed."""
    sns.scatterplot(x=projection, y=hue_np, ax=ax, color=scatter_color, s=9)
    ax.set_xlabel(f"${axis_name}$ of $\\lambda$", color=axis_label_color, labelpad=2)
    ax.set_ylabel(hue_label, labelpad=2)

    if log_scale:
        ax.set_yscale("log")
        log_y = np.log(hue_np)
        z = np.polyfit(projection, log_y, 1)
        p = np.poly1d(z)
        x_fit = [projection.min(), projection.max()]
        ax.plot(x_fit, np.exp(p(x_fit)), dashes=[5, 2], linewidth=2, color=line_color)
        y_pred = p(projection)
        r2_fit = 1 - np.sum((log_y - y_pred) ** 2) / np.sum((log_y - np.mean(log_y)) ** 2)
    else:
        z = np.polyfit(projection, hue_np, 1)
        p = np.poly1d(z)
        x_fit = [projection.min(), projection.max()]
        ax.plot(x_fit, p(x_fit), dashes=[5, 2], linewidth=2, color=line_color)
        y_pred = p(projection)
        r2_fit = 1 - np.sum((hue_np - y_pred) ** 2) / np.sum((hue_np - np.mean(hue_np)) ** 2)
        ax.set_ylim([hue_np.min() - 0.1, hue_np.max() + 0.1])

    loc_map = {
        "upper left":  (0.02, 0.90), "upper right": (0.98, 0.90),
        "lower left":  (0.02, 0.18), "lower right": (0.98, 0.18),
    }
    tx, ty = loc_map.get(text_loc, (0.02, 0.90))
    ha = "right" if "right" in text_loc else "left"
    if embedding is not None or r2 is not None:
        r2_lin, r2_nl = r2 if r2 is not None else _compute_lin_nl_r2(embedding, hue_np)
        ty_top = 0.98 if "upper" in text_loc else 0.02
        va = "top" if "upper" in text_loc else "bottom"
        ax.text(tx, ty_top,
                f"$R^2_\\mathrm{{lin}} = {r2_lin:.2f}$\n$R^2_\\mathrm{{nl}} = {r2_nl:.2f}$",
                transform=ax.transAxes, ha=ha, va=va, fontsize=6)
        return r2_lin, r2_nl
    ax.text(tx, ty, f"$R^2 = {r2_fit:.2f}$",
            transform=ax.transAxes, ha=ha, fontsize=6)
    return None


def _kl_rate_scatter(ax, model):
    embedding = model.parameter_embedding.detach().cpu().numpy()
    embedding_was_reduced = embedding.shape[1] > 2
    if embedding_was_reduced:
        print("REDUCED KL EMBEDDING TO 2D FOR SCATTER")
        pca = PCA(n_components=2)
        embedding = pca.fit_transform(embedding)
    elif embedding.shape[1] < 2:
        raise ValueError(
            f"Embedding has only {embedding.shape[1]} dim; need >= 2 for a 2D scatter."
        )

    kls = model.get_metadata("kls")
    if kls is None:
        raise ValueError("Model has no 'kls' metadata.")
    kls = kls.detach().cpu().numpy()[: embedding.shape[0]]

    hue_label = r"${k}_\ell$"
    cb_palette = sns.color_palette("colorblind")
    two_color_cmap = matplotlib.colors.ListedColormap(
        [cb_palette[0], cb_palette[1]], name="colorblind_pair"
    )
    lo, hi = kls.min(), kls.max()
    mid = 0.5 * (lo + hi)
    discrete_norm = matplotlib.colors.BoundaryNorm([lo, mid, hi], two_color_cmap.N)

    sns.scatterplot(
        x=embedding[:, 0], y=embedding[:, 1],
        hue=kls, palette=two_color_cmap, hue_norm=discrete_norm,
        legend=False, ax=ax, s=9,
    )
    if embedding_was_reduced:
        ax.set_xlabel(r"$PC_1$", labelpad=2)
        ax.set_ylabel(r"$PC_2$", labelpad=4)
    else:
        ax.set_xlabel(r"$\lambda_0$", labelpad=2)
        ax.set_ylabel(r"$\lambda_1$", rotation=0, labelpad=4)

    sm = plt.cm.ScalarMappable(cmap=two_color_cmap, norm=discrete_norm)
    sm.set_array([])
    cax = ax.inset_axes([0.94, 0.72, 0.03, 0.25])
    cb = ax.figure.colorbar(sm, cax=cax, location="left", ticks=[lo, hi])
    cb.set_ticklabels(["$10^3$", "$10^6$"])
    cb.set_label(hue_label, fontsize=7, labelpad=2)
    cb.ax.tick_params(labelsize=5, pad=1)


def make_figure(growth_run_name=None,
                grok_run_name=None,
                kl_run_name=None,
                growth_experiment=None,
                grok_experiment=None,
                output_path="./figures/combined_embedding_figure.png",
                dpi=300,
                early=EARLY,
                late=LATE):
    sns.set_context("paper")
    plt.rcParams["axes.labelsize"] = 9
    plt.rcParams["xtick.labelsize"] = 8
    plt.rcParams["ytick.labelsize"] = 8

    def _growth_r2(model):
        return _compute_lin_nl_r2(model.parameter_embedding.detach().cpu().numpy(),
                                  model.get_metadata("growth_rates").detach().cpu().numpy())

    model_growth, growth_r2, growth_seed, growth_note = _median_pick(
        growth_experiment, _growth_r2, "R2_nl of gamma", which="best",
        run_name=growth_run_name)
    model_kl, kl_ari, kl_seed, kl_note = _pick_kl(kl_run_name)
    snaps, grok_r2, grok_note = _pick_grok(grok_experiment, grok_run_name, early, late)
    print(f"oscillatory row epochs: {early} / {late}")

    # ---- Growth case ----
    growth_embedding = model_growth.parameter_embedding.detach().cpu().numpy()
    growth_rate = model_growth.get_metadata("growth_rates").detach().cpu().numpy()
    growth_pc_axis, growth_pc_proj = _pca_axis(growth_embedding)

    # ---- Oscillatory case: the early (epoch-40) snapshot ----
    osc_embedding = snaps[early]
    alpha_omega = snaps.targets["alpha_omega"]
    osc_pc_axis, osc_pc_proj = _pca_axis(osc_embedding)

    # ---- OSC grok case: the late (epoch-200) snapshot of the same run ----
    # the same as oscillatory case but i need a plot for alpha and a plot for omega separately
    osc_grok_embedding = snaps[late]
    amplitude_grok = snaps.targets["alpha"]
    omega_grok = snaps.targets["omega"]
    from sklearn.linear_model import LinearRegression

    def _best_linear_axis(emb, target):
        w = LinearRegression().fit(emb, target).coef_
        axis = w / np.linalg.norm(w)
        return axis, emb @ axis

    alpha_axis, alpha_proj = _best_linear_axis(osc_grok_embedding, amplitude_grok)
    omega_axis, omega_proj = _best_linear_axis(osc_grok_embedding, omega_grok)

    osc_grok_embedding_2d = osc_grok_embedding
    if osc_grok_embedding_2d.shape[1] > 2:
        osc_grok_embedding_2d = PCA(n_components=2).fit_transform(osc_grok_embedding_2d)
    osc_grok_embedding_2d = osc_grok_embedding_2d - osc_grok_embedding_2d.min(axis=0)


    # ---- Layout (5.5" wide total; square panels) ----
    fig_w = 5.5
    n_rows, n_cols = 2, 3
    left_m = 0.35
    right_m = 0.1
    col_gap = 0.55
    top_m = 0.15
    bottom_m = 0.3
    row_gap = 0.55
    panel_w = (fig_w - left_m - right_m - (n_cols - 1) * col_gap) / n_cols
    panel_h = panel_w
    fig_h = top_m + n_rows * panel_h + (n_rows - 1) * row_gap + bottom_m
    wspace = col_gap / panel_w
    hspace = row_gap / panel_h

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi)
    gs = fig.add_gridspec(
        n_rows, n_cols,
        wspace=wspace, hspace=hspace,
        left=left_m / fig_w, right=1 - right_m / fig_w,
        top=1 - top_m / fig_h, bottom=bottom_m / fig_h,
    )

    # ---- Row 0: growth case ----
    ax_a = fig.add_subplot(gs[0, 0])
    _embedding_scatter(ax_a, growth_embedding, growth_rate, r"$\gamma$",
                       pca_axis=growth_pc_axis, projection=growth_pc_proj)
    # No x-crop: every cell at its own position (until 2026-12-03 the x-range was cut at the
    # outer Tukey fences of λ0, with edge arrowheads for the few cells beyond them).
    x0 = growth_embedding[:, 0]
    print(f"panel a: λ0 in [{x0.min():.3f}, {x0.max():.3f}] (all {len(x0)} cells shown)")

    ax_b = fig.add_subplot(gs[0, 1])
    _projection_correlation(ax_b, growth_pc_proj, growth_rate, r"$\gamma$",
                            log_scale=False, text_loc="upper right", r2=growth_r2)

    ax_c = fig.add_subplot(gs[0, 2])
    _kl_rate_scatter(ax_c, model_kl)

    # ---- Row 1: oscillatory case ----
    ax_d = fig.add_subplot(gs[1, 0])
    _embedding_scatter(ax_d, osc_embedding, alpha_omega, r"$\alpha\omega$",
                       # pca_axis=osc_pc_axis, projection=osc_pc_proj,
                       log_norm=False, log_mi=True, show_r2=True,
                       r2_loc="bottom left", r2=grok_r2[("alpha_omega", early)])
    # Fit to the data, with white space under the embedding for the R^2 text and
    # colorbar (each ~0.3 of the panel height). A fixed y of ±0.2 fit the H = 64
    # run but clips ~2/3 of the cells of an H = 512 run (PC2 ~ [-0.5, 1.2]).
    ax_d.locator_params(axis="both", nbins=4)
    _pad_to_data(ax_d, bottom=0.32)
    ax_d.set_ylabel(r"$PC_2$", labelpad=-2)

    ax_e = fig.add_subplot(gs[1, 1])
    _embedding_scatter(ax_e, osc_grok_embedding_2d, amplitude_grok, r"$\alpha$",
                       log_norm=False, show_r2=True, colorbar_loc="bottom right",
                       cmap=_truncate_cmap("Blues", start=0.25),
                       r2=grok_r2[("alpha", late)])
    ax_e.set_xlabel(r"$PC_1$", labelpad=2)
    ax_e.set_ylabel(r"$PC_2$", labelpad=1, rotation="vertical")
    ax_e.locator_params(axis="both", nbins=3)

    # now scatter for omega separately
    ax_f = fig.add_subplot(gs[1, 2])
    _embedding_scatter(ax_f, osc_grok_embedding_2d, omega_grok, r"$\omega$",
                       log_norm=False, show_r2=True, colorbar_loc="bottom right",
                       cmap=_truncate_cmap("Greens", start=0.25),
                       r2=grok_r2[("omega", late)])
    ax_f.set_xlabel(r"$PC_1$", labelpad=2)
    ax_f.set_ylabel(r"$PC_2$", labelpad=1, rotation="vertical")
    ax_f.locator_params(axis="both", nbins=3)

    # ---- Panel labels (figure1b.py style) ----
    top_row = [ax_a, ax_b, ax_c]
    bot_row = [ax_d, ax_e, ax_f]
    for col in range(n_cols):
        top_bbox = top_row[col].get_position()
        bot_bbox = bot_row[col].get_position()
        x = min(top_bbox.x0, bot_bbox.x0) - 0.015
        fig.text(x, top_bbox.y1 + 0.005, "abc"[col],
                 fontweight="bold", va="bottom", ha="left")
        fig.text(x, bot_bbox.y1 + 0.005, "def"[col],
                 fontweight="bold", va="bottom", ha="left")

    fig.patch.set_alpha(0.0)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    svg_path = output_path.with_suffix(".svg")
    fig.savefig(svg_path, bbox_inches="tight", format="svg", transparent=True)
    pdf_path = output_path.with_name("figure3.pdf")
    fig.savefig(pdf_path, bbox_inches="tight", format="pdf", transparent=True)
    print(f"Saved {output_path}")
    print(f"Saved {svg_path}")
    print(f"Saved {pdf_path}")

    rows = [("figure3.growth_seed", growth_seed, f"Fig 3 a-b seed: {growth_note}")]
    rows += r2_rows("figure3.growth", growth_r2, f"Fig 3b gamma from lambda, {growth_note}")
    rows += [("figure3.kl_seed", kl_seed, f"Fig 3c seed: {kl_note}"),
             ("figure3.kl_ari", f"{kl_ari:.2f}",
              f"Fig 3c k-means ARI of k_l (figure4._recovery_ari), {kl_note}"),
             ("figure3.grok_seed", str(snaps.run.data.params.get("model.seed")),
              f"Fig 3 d-f seed: {grok_note}")]
    for target, epoch, panel in (("alpha_omega", early, "d"), ("alpha", late, "e"),
                                 ("omega", late, "f")):
        rows += r2_rows(f"figure3.{target}.ep{epoch}", grok_r2[(target, epoch)],
                        f"Fig 3{panel} {target} from lambda at epoch {epoch}, {grok_note}")
    write_values_tsv(output_path.with_name("figure3.values.tsv"), rows)
    return fig


def _parse_args():
    cfg = load_experiments_yaml().get("figure3", {})
    p = argparse.ArgumentParser(description="Combined 2x3 embedding figure")
    # Experiment-name selectors (preferred). Defaults come from
    # paper_figures/experiments.yaml.
    p.add_argument("--growth-experiment", default=cfg.get("growth"))
    p.add_argument("--grok-experiment", default=None,
                   help="H = 512 experiment for row 2 (default: grok_h64 in experiments.yaml)")
    # Explicit run-name overrides (MLflow run name, or seed_<N> with --ckpt-dir).
    p.add_argument("--growth-run", default=None,
                   help="run for panels a-b (default: the median R^2_nl of gamma)")
    p.add_argument("--grok-run", default=None,
                   help="H = 512 run for row 2 (default: the run nearest the median R^2_nl on panels d-f)")
    p.add_argument("--kl-run", default=None,
                   help="run for panel c (default: figure 4's DINO membrane-stiffness run, "
                        "the median k-means ARI of k_l)")
    p.add_argument("--early", type=int, default=EARLY, help="snapshot epoch for panel d")
    p.add_argument("--late", type=int, default=LATE, help="snapshot epoch for panels e, f")
    p.add_argument("--output", default="./figures/combined_embedding_figure.png")
    p.add_argument("--dpi", type=int, default=300)
    add_source_args(p)
    args = apply_source_args(p.parse_args())
    return args


if __name__ == "__main__":
    setup_mlflow_uri()
    args = _parse_args()
    make_figure(
        growth_run_name=args.growth_run,
        grok_run_name=args.grok_run,
        kl_run_name=args.kl_run,
        growth_experiment=args.growth_experiment,
        grok_experiment=args.grok_experiment,
        output_path=args.output,
        dpi=args.dpi,
        early=args.early,
        late=args.late,
    )
