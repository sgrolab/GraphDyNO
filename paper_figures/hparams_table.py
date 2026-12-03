"""Tables tab:hparams and tab:complex_params — GraphDyNO hyperparameters, from MLflow.

Every value is read from the params the training runs logged, for the runs that each paper
item scores (selection below). A parameter with one value across all columns of a table goes
into that table's caption; the rest become rows. tab:complex_params lists the rows of
tab:hparams plus anything that departs from tab:hparams' shared values; its caption points
back to tab:hparams for everything else.

Scope is the GraphDyNO dynamics model and its training. Upstream (simulation, shape encoder,
input scale normalization, augmentation, real-data track handling) and downstream (decoder
finetuning) parameters are left out; `EXCLUDED` lists them with the reason. A logged
parameter that is neither reported (`ITEMS`) nor excluded stops the script, so a new
parameter cannot drop out of the table unnoticed.

Columns, selected as the paper scripts select them:
  tab:hparams
    Linear growth / clusters      figure2.experiment             DINO
    Linear growth / continuous    figure3.growth                 DINO
    Osc. growth / clusters        sweeps.oscillation             DINO full_int, figure 4's filters
    Osc. growth / continuous      grok_h64.experiment            DINO, grok_h64.param_filters
    Stiffness                     sweeps.membrane_stiffness      DINO full_int
    Adhesion                      sweeps.adhesion                DINO full_int
  tab:complex_params
    Combined parameters / two     combined_params.two_params
    Combined parameters / three   combined_params.three_params
    Live-cell / CTC               ctc (tag_filters, param_filters)
All runs of a column must agree on every reported value (seeds aside), else the script stops.

Reads MLflow params, so it has no checkpoint-only mode; set MLFLOW_URI to the tracking store.

    python paper_figures/hparams_table.py [--save-dir figures/hparams_table]
"""
import argparse
import ast
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import yaml

import figure4
from _ckpt_store import add_source_args, apply_source_args, ckpt_root
from _run_lookup import find_runs_in_experiment, load_experiments_yaml, setup_mlflow_uri

REPO_ROOT = Path(__file__).resolve().parents[1]
#: The four model variants of Fig. ablation; the variant cell names the one whose wiring
#: a column's runs match.
VARIANT_DIR = REPO_ROOT / "configs" / "ablation" / "int"
NA = "---"
VARIES = object()   # shared_value(): the applicable columns disagree


# ------------------------------------------------------------------------------- formatting
def tex_num(v):
    """LaTeX (math-mode content) for a logged number: 512, 0.1, 10^{-3}, 5\\times10^{-4}."""
    x = float(v)
    if x == 0:
        return "0"
    if x.is_integer() and abs(x) >= 1:
        return str(int(x))
    if abs(x) < 1e-2:
        e = math.floor(math.log10(abs(x)))
        m = round(x / 10 ** e, 6)
        return f"10^{{{e}}}" if m == 1 else f"{m:g}\\times10^{{{e}}}"
    return f"{x:g}"


def coef(v):
    return f"${tex_num(v)}$"


def count(v):
    return tex_num(v)


def flag(v):
    return {"true": True, "false": False}[str(v).strip().lower()]


def words(n):
    return {1: "one", 2: "two", 3: "three", 4: "four"}.get(int(n), str(int(n)))


def and_join(parts):
    parts = [p for p in parts if p]
    if len(parts) <= 2:
        return " and ".join(parts)
    return ", ".join(parts[:-1]) + ", and " + parts[-1]


# ------------------------------------------------------------------------------- what to report
def rollout_on(p):
    return flag(p.get("training.rollout.enabled", "False"))


def schedule(p):
    """Rollout stages that training reaches (epochs run 0..n_epochs-1 in train.py)."""
    stages = ast.literal_eval(p.get("training.rollout.schedule", "[[0, 1]]"))
    return [s for s in stages if s[0] < int(p["training.n_epochs"])]


def has_transition(p):
    st = schedule(p)
    return rollout_on(p) and any(b[1] != a[1] for a, b in zip(st, st[1:]))


_VARIANT_KEYS = ("gnn_inputs", "position_inputs", "shape_mlps", "scale_mlps", "history_window")


def _variants():
    out = {}
    for f in sorted(VARIANT_DIR.glob("*.yaml")):
        m = (yaml.safe_load(f.read_text()) or {}).get("model", {})
        out[f.stem] = {k: m[k] for k in _VARIANT_KEYS if k in m}
    if not out:
        raise SystemExit(f"no model-variant configs in {VARIANT_DIR}")
    return out


VARIANTS = _variants()


def variant(p):
    """Name of the Fig. ablation variant whose wiring the run matches."""
    def same(k, v):
        return str(ast.literal_eval(p[f"model.{k}"])) == str(v)
    names = [n for n, wiring in VARIANTS.items() if all(same(k, v) for k, v in wiring.items())]
    name = names[0] if len(names) == 1 else "custom"
    feats = ast.literal_eval(p["model.indices_of_mlp_features"])
    return name if feats == [2, 3] else f"{name} (x features {feats})"


def ratios(p):
    tr, va = float(p["dataloader.train_ratio"]), float(p["dataloader.val_ratio"])
    te = float(p.get("dataloader.test_ratio", 0) or 0)
    s = f"{100 * tr:.0f}/{100 * va:.0f}"
    return s + (f"/{100 * te:.0f}" if te else "")


def split(p):
    mode = p.get("dataloader.val_split_mode", "temporal")
    return ratios(p) if mode == "temporal" else f"{ratios(p)} ({mode})"


LOSS_KEYS = [("w_x", "training.loss_terms.position_mse"),
             ("w_v", "training.loss_terms.velocity_mse"),
             ("w_L", "training.loss_terms.dino_mse"),
             ("w_s", "training.loss_terms.scale_mse")]


def loss_weights(p):
    vals = [tex_num(p[k]) for _, k in LOSS_KEYS]
    return f"${vals[0]}$" if len(set(vals)) == 1 else "$" + ", ".join(vals) + "$"


def loss_phrase(p):
    vals = [tex_num(p[k]) for _, k in LOSS_KEYS]
    if len(set(vals)) == 1:
        return "loss weights $" + " = ".join(n for n, _ in LOSS_KEYS) + f" = {vals[0]}$"
    return "loss weights " + ", ".join(f"${n} = {v}$" for (n, _), v in zip(LOSS_KEYS, vals))


@dataclass
class Item:
    section: str                       # Architecture | Regularization | Training
    label: str                         # row label (LaTeX)
    cell: Callable[[dict], object]     # params -> cell text, or list of lines (stacked)
    phrase: Callable[[dict], str]      # params -> caption phrase when the value is shared
    keys: tuple                        # logged params this item reports
    applies: Callable[[dict], bool] = field(default=lambda p: True)
    compare: str = ""                  # comparative caption phrase for tab:complex_params


ITEMS = [
    # ---- Architecture
    Item("Architecture", "Model variant", variant,
         lambda p: f"the \\emph{{{variant(p)}}} model variant (Fig.~\\ref{{fig:ablation}}a)",
         tuple(f"model.{k}" for k in _VARIANT_KEYS) + ("model.indices_of_mlp_features",)),
    Item("Architecture", "Hidden layers", lambda p: count(p["model.hidden_layers"]),
         lambda p: f"{words(p['model.hidden_layers'])} hidden layer"
                   f"{'s' if int(p['model.hidden_layers']) > 1 else ''} per MLP",
         ("model.hidden_layers",)),
    Item("Architecture", "Hidden width $H$", lambda p: count(p["model.hidden_dim"]),
         lambda p: f"hidden width $H = {tex_num(p['model.hidden_dim'])}$",
         ("model.hidden_dim",), compare="a wider hidden layer"),
    Item("Architecture", "Activation", lambda p: p["model.activation"],
         lambda p: f"{p['model.activation']} activations", ("model.activation",)),
    Item("Architecture", "Edge message dim $M$", lambda p: count(p["model.interaction_dim"]),
         lambda p: f"edge message dimension $M = {tex_num(p['model.interaction_dim'])}$",
         ("model.interaction_dim",), compare="a larger message passing dimension"),
    Item("Architecture", "Embedding dim $d_\\lambda$", lambda p: count(p["model.embedding_dim"]),
         lambda p: f"embedding dimension $d_\\lambda = {tex_num(p['model.embedding_dim'])}$",
         ("model.embedding_dim",), compare="a higher embedding dimension"),
    Item("Architecture", "Shape residual",
         lambda p: "yes" if flag(p.get("model.L_skip_connection", p["model.skip_connection"])) else "no",
         lambda p: ("residual" if flag(p.get("model.L_skip_connection", p["model.skip_connection"]))
                    else "non-residual") + " shape updates",
         ("model.L_skip_connection",)),
    # ---- Regularization
    Item("Regularization", "$\\sigma_\\lambda$ ($\\boldsymbol{\\lambda}$ noise)",
         lambda p: coef(p["model.embedding_noise_std"]),
         lambda p: f"$\\boldsymbol{{\\lambda}}$ noise $\\sigma_\\lambda = {tex_num(p['model.embedding_noise_std'])}$",
         ("model.embedding_noise_std",)),
    Item("Regularization", "$\\sigma_{\\mathrm{in}}$ (input noise)",
         lambda p: coef(p["model.input_noise_std"]),
         lambda p: f"input noise $\\sigma_{{\\mathrm{{in}}}} = {tex_num(p['model.input_noise_std'])}$",
         ("model.input_noise_std",)),
    Item("Regularization", "$p_L$ (shape-input dropout)", lambda p: coef(p["model.L_dropout_prob"]),
         lambda p: f"shape-input dropout $p_L = {tex_num(p['model.L_dropout_prob'])}$",
         ("model.L_dropout_prob",)),
    Item("Regularization", "$p_s$ (scale-input dropout)", lambda p: coef(p["model.scale_dropout_prob"]),
         lambda p: f"scale-input dropout $p_s = {tex_num(p['model.scale_dropout_prob'])}$",
         ("model.scale_dropout_prob",)),
    Item("Regularization", "$w_\\lambda$ ($\\boldsymbol{\\lambda}$ $\\ell_2$)",
         lambda p: coef(p["training.loss_terms.parameter_embedding_l2"]),
         lambda p: f"$\\boldsymbol{{\\lambda}}$ $\\ell_2$ weight "
                   f"$w_\\lambda = {tex_num(p['training.loss_terms.parameter_embedding_l2'])}$",
         ("training.loss_terms.parameter_embedding_l2",)),
    # ---- Training
    Item("Training", "Loss weights $w_x, w_v, w_L, w_s$", loss_weights, loss_phrase,
         tuple(k for _, k in LOSS_KEYS)),
    Item("Training", "Optimizer", lambda p: p["training.optimizer.type"],
         lambda p: f"the {p['training.optimizer.type']} optimizer", ("training.optimizer.type",)),
    Item("Training", "Learning rate", lambda p: coef(p["training.optimizer.lr"]),
         lambda p: f"learning rate ${tex_num(p['training.optimizer.lr'])}$",
         ("training.optimizer.lr",)),
    Item("Training", "Weight decay", lambda p: coef(p["training.optimizer.weight_decay"]),
         lambda p: f"weight decay ${tex_num(p['training.optimizer.weight_decay'])}$",
         ("training.optimizer.weight_decay",)),
    Item("Training", "Gradient-norm clip", lambda p: count(p["training.grad_clip_norm"]),
         lambda p: f"gradient-norm clipping at ${tex_num(p['training.grad_clip_norm'])}$",
         ("training.grad_clip_norm",)),
    Item("Training", "Batch size", lambda p: count(p["dataloader.batch_size"]),
         lambda p: f"batch size {tex_num(p['dataloader.batch_size'])}", ("dataloader.batch_size",)),
    Item("Training", "Train/val split", split,
         lambda p: f"a {p.get('dataloader.val_split_mode', 'temporal')} {ratios(p)} train/val split",
         ("dataloader.train_ratio", "dataloader.val_ratio", "dataloader.test_ratio",
          "dataloader.val_split_mode")),
    Item("Training", "Epochs", lambda p: count(p["training.n_epochs"]),
         lambda p: f"{tex_num(p['training.n_epochs'])} epochs", ("training.n_epochs",)),
    Item("Training", "Rollout schedule [epoch, $K$]",
         lambda p: [f"$[{e},{k}]$" for e, k in schedule(p)] if rollout_on(p) else NA,
         lambda p: (f"the rollout schedule [epoch, $K$] = "
                    + ", ".join(f"$[{e},{k}]$" for e, k in schedule(p))) if rollout_on(p)
                   else "single-step training (no rollout)",
         ("training.rollout.enabled", "training.rollout.schedule")),
    Item("Training", "\\begin{tabular}[t]{@{}l@{}}LR multiplier after\\\\ first transition\\end{tabular}",
         lambda p: coef(p.get("training.rollout.lr_decay_on_transition", 1.0)),
         lambda p: f"an LR multiplier of "
                   f"${tex_num(p.get('training.rollout.lr_decay_on_transition', 1.0))}$ "
                   "after the first rollout transition",
         ("training.rollout.lr_decay_on_transition",), applies=has_transition),
    Item("Training", "LR warm-up epochs",
         lambda p: count(p.get("training.rollout.lr_warmup_epochs", 0)),
         lambda p: ("no learning-rate warm-up after rollout transitions"
                    if int(p.get("training.rollout.lr_warmup_epochs", 0)) == 0 else
                    f"{tex_num(p['training.rollout.lr_warmup_epochs'])} learning-rate warm-up "
                    "epochs after each rollout transition"),
         ("training.rollout.lr_warmup_epochs",), applies=has_transition),
]
SECTIONS = ["Architecture", "Regularization", "Training"]

#: Logged params that are not GraphDyNO model/training settings: (prefix or key, reason).
EXCLUDED = [
    ("data.", "simulation / dataset generation (upstream)"),
    ("shape.", "shape encoder (upstream)"),
    ("pth.", "encoder checkpoint paths (upstream)"),
    ("augmentation.", "input augmentation (upstream)"),
    ("scale_norm.", "input scale normalization (upstream)"),
    ("dataloader.scale_norm", "input scale normalization (upstream)"),
    ("training.finetune_decoder.", "shape-decoder finetuning (downstream)"),
    ("training.loss_terms.shape_mse", "decoder loss, not in GraphDyNO's loss"),
    ("training.loss_terms.image_bce", "decoder loss, not in GraphDyNO's loss"),
    ("training.loss_terms.image_dice", "decoder loss, not in GraphDyNO's loss"),
    ("model.type", "real-data track handling (missing cells)"),
    ("model.loss_mask_mode", "real-data track handling (missing cells)"),
    ("model.zero_velocity_on_prev_invalid", "real-data track handling (missing cells)"),
    ("model.num_nodes", "set by the data"),
    ("model.feature_dim", "set by the data"),
    ("model.spatial_dim", "set by the data"),
    ("model.skip_connection", "velocity/scale skip connection (row removed from the tables)"),
    ("model.seed", "per-run seed"),
    ("dataloader.seed", "RNG seed"),
    ("dataloader.folder_path", "I/O"),
    ("dataloader.cpu_cache_size", "I/O"),
    ("dataloader.enable_gpu_cache", "I/O"),
    ("dataloader.gpu_cache_memory", "I/O"),
    ("dataloader.num_workers", "I/O"),
    ("dataloader.persistent_workers", "I/O"),
    ("dataloader.prefetch_factor", "I/O"),
    ("training.plot_every", "logging"),
    ("training.embedding_snapshot_every", "logging"),
    ("experiment_name", "bookkeeping"),
    ("tags.", "bookkeeping (run tags, also logged as params)"),
    ("mlflow_uri", "bookkeeping"),
]
REPORTED = {k for it in ITEMS for k in it.keys}


def excluded(key):
    return next((why for pre, why in EXCLUDED if key == pre or key.startswith(pre)), None)


# ------------------------------------------------------------------------------- columns
@dataclass
class Col:
    group: str
    sub: str
    experiment: str
    tags: dict
    params: dict
    cells: dict = field(default_factory=dict)   # item index -> cell (None = not applicable)
    rep: dict = field(default_factory=dict)     # one run's params, for caption phrases
    n: int = 0


def columns():
    cfg = load_experiments_yaml()
    sw = cfg.get("sweeps", {})
    dino, full = {"embedding": "dino"}, {"embedding": "dino", "ablation": "full_int"}
    grok, ctc = cfg.get("grok_h64", {}), cfg.get("ctc", {})
    combo = cfg.get("combined_params", {})
    simple = [
        Col("Linear growth", "clusters", cfg["figure2"]["experiment"], dino, {}),
        Col("Linear growth", "continuous", cfg["figure3"]["growth"], dino, {}),
        Col("Osc. growth", "clusters", sw.get("oscillation", "oscillation_paper"), full,
            figure4.SPECS[0]["filters"]),
        Col("Osc. growth", "continuous", grok.get("experiment", "osc_grok_param_count"), dino,
            grok.get("param_filters", {})),
        Col("Stiffness", "", sw.get("membrane_stiffness", "membrane_stiffness_clusters"), full, {}),
        Col("Adhesion", "", sw.get("adhesion", "diff_adhesion_ablations"), full, {}),
    ]
    complex_ = [
        Col("Combined parameters", "two", combo["two_params"]["experiment"], {}, {}),
        Col("Combined parameters", "three", combo["three_params"]["experiment"], {}, {}),
        Col("Live-cell", "CTC", ctc.get("experiment", "ctc_dic_psc_late"),
            ctc.get("tag_filters") or {}, ctc.get("param_filters") or {}),
    ]
    return simple, complex_


def load(col, unknown):
    runs = find_runs_in_experiment(col.experiment, tag_filters=col.tags or None,
                                   param_filters=col.params or None)
    if not runs:
        raise SystemExit(f"[{col.experiment}] no FINISHED runs for tags {col.tags} params {col.params}")
    seen = {}
    for r in runs:
        p = dict(r.data.params)
        for k in p:
            if k not in REPORTED and excluded(k) is None:
                unknown.setdefault(k, set()).add(col.experiment)
        for i, it in enumerate(ITEMS):
            try:
                c = it.cell(p) if it.applies(p) else None
            except KeyError as e:
                raise SystemExit(f"[{col.experiment}] {r.info.run_name}: {it.label} needs {e}")
            seen.setdefault(i, {}).setdefault(str(c), []).append(r.info.run_name)
            col.cells[i] = c
    bad = {ITEMS[i].label: {v: len(n) for v, n in d.items()} for i, d in seen.items() if len(d) > 1}
    if bad:
        raise SystemExit(f"[{col.experiment}] runs disagree (add a filter): {bad}")
    col.rep, col.n = dict(runs[0].data.params), len(runs)
    print(f"  {col.group} / {col.sub or '-'}: {col.experiment}, {col.n} runs "
          f"(tags {col.tags or '{}'}, params {col.params or '{}'})")


def shared_value(cols, i):
    """The one cell all applicable columns share, None if no column applies, else VARIES."""
    vals = {str(c.cells[i]) for c in cols if c.cells[i] is not None}
    if not vals:
        return None
    return vals.pop() if len(vals) == 1 else VARIES


# ------------------------------------------------------------------------------- LaTeX
def header(cols):
    ncol = len(cols)
    groups = []
    for c in cols:
        if groups and groups[-1][0] == c.group:
            groups[-1][1] += 1
        else:
            groups.append([c.group, 1])
    top, rules, pos = ["  "], [], 2
    for g, w in groups:
        top.append(f"\\multicolumn{{{w}}}{{c}}{{{g}}}" if w > 1 else g)
        if w > 1:
            rules.append(f"\\cmidrule(lr){{{pos}-{pos + w - 1}}}")
        pos += w
    lines = ["    \\toprule", "    " + " & ".join(top) + " \\\\"]
    if any(c.sub for c in cols):
        lines.append("    " + " ".join(rules))
        lines.append("      & " + " & ".join(c.sub for c in cols) + " \\\\")
    return lines, 1 + ncol


def body(cols, rows):
    out = []
    ncol = 1 + len(cols)
    for sec in SECTIONS:
        sec_rows = [i for i in rows if ITEMS[i].section == sec]
        if not sec_rows:
            continue
        out += ["    \\midrule", f"    \\multicolumn{{{ncol}}}{{l}}{{\\emph{{{sec}}}}} \\\\"]
        for i in sec_rows:
            cells = [c.cells[i] if c.cells[i] is not None else NA for c in cols]
            cells = [x if isinstance(x, list) else [x] for x in cells]
            height = max(len(x) for x in cells)
            for h in range(height):
                lab = ITEMS[i].label if h == 0 else ""
                vals = [x[h] if h < len(x) else "" for x in cells]
                out.append(f"    {lab:<32} & " + " & ".join(vals) + " \\\\")
    return out


def table(cols, rows, caption, label):
    head, ncol = header(cols)
    return "\n".join([
        "\\begin{table}[!ht]",
        "  \\centering",
        f"  \\caption{{{caption}}}",
        f"  \\label{{{label}}}",
        "  \\setlength{\\tabcolsep}{4pt}",
        "  \\begin{tabular}{l" + "c" * len(cols) + "}",
        *head, *body(cols, rows),
        "    \\bottomrule",
        "  \\end{tabular}",
        "\\end{table}",
    ])


def build(simple, complex_):
    n_items = range(len(ITEMS))
    # tab:hparams: shared -> caption, the rest -> rows
    shared = {i: shared_value(simple, i) for i in n_items}
    rows_s = [i for i in n_items if shared[i] is VARIES]
    phrases = []
    for i in n_items:
        if shared[i] is not None and shared[i] is not VARIES:
            rep = next(c.rep for c in simple if c.cells[i] is not None)
            phrases.append(ITEMS[i].phrase(rep))
    cap_s = ("Per-experiment hyperparameters of the GraphDyNO dynamics model. All experiments use "
             + and_join(phrases) + ".")

    # tab:complex_params: tab:hparams' rows (where they apply) + departures from its shared values
    rows_c = []
    for i in n_items:
        vals = {str(c.cells[i]) for c in complex_ if c.cells[i] is not None}
        if not vals:
            continue
        if shared[i] is VARIES or shared[i] is None or vals != {shared[i]}:
            rows_c.append(i)
    compare = []
    for i, it in enumerate(ITEMS):
        if not it.compare:
            continue
        lo = min(float(c.cells[i]) for c in complex_)
        hi = max(float(c.cells[i]) for c in simple)
        if lo > hi:
            compare.append(it.compare)
    cap_c = "Per-experiment hyperparameters for Section~\\ref{sec:complex}. "
    cap_c += (f"We use {and_join(compare)} for the more complex cases and keep the same shared "
              "parameters from Table~\\ref{tab:hparams}." if compare else
              "All parameters not listed take the shared values of Table~\\ref{tab:hparams}.")
    return (table(simple, rows_s, cap_s, "tab:hparams"),
            table(complex_, rows_c, cap_c, "tab:complex_params"))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--save-dir", default="figures/hparams_table")
    add_source_args(ap)
    args = apply_source_args(ap.parse_args())
    if ckpt_root() is not None:
        raise SystemExit("hparams_table.py needs MLflow params; the exported checkpoints have none.")
    print(f"tracking uri: {setup_mlflow_uri()}")

    simple, complex_ = columns()
    unknown = {}
    for col in simple + complex_:
        load(col, unknown)
    if unknown:
        raise SystemExit("logged params neither reported nor excluded (add them to ITEMS or "
                         "EXCLUDED):\n" + "\n".join(f"  {k}: {sorted(v)}" for k, v in sorted(unknown.items())))

    t_simple, t_complex = build(simple, complex_)
    out = Path(args.save_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = (f"% Generated by paper_figures/hparams_table.py from {setup_mlflow_uri()}\n"
             + "".join(f"%   {c.group} / {c.sub or '-'}: {c.experiment}, {c.n} runs\n"
                       for c in simple + complex_))
    for name, tex in (("hparams.tex", t_simple), ("complex_params.tex", t_complex)):
        (out / name).write_text(stamp + tex + "\n")
        print(f"\n{tex}\nsaved {out / name}")
    reasons = {}
    for pre, why in EXCLUDED:
        reasons.setdefault(why, []).append(pre)
    print("\nNot reported (outside the GraphDyNO model):")
    for why, keys in reasons.items():
        print(f"  {why}: {', '.join(keys)}")


if __name__ == "__main__":
    sys.exit(main())
