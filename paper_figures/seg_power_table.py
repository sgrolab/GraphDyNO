"""Table tab:seg_power: significance and power of each segmentation ablation.

Every level is scored like seg_ablation_tables.py (k-means ARI at known k on
`area_fluct_amps`, FINAL checkpoint; see _seg_common) and compared with the
matched control (`bank_none`, tagged `none`). The family is the 24 levels the
paper tables: five error kinds x four rates (tab:seg_single) plus the four
joint rates (tab:seg_joint). Per level:

  delta     mean(level) - mean(control), with its 95% Welch confidence interval
  p         two-sided Welch test against the control
  q         Benjamini-Hochberg over the 24 levels; for the joint rows the table
            shows Holm over the four joint rates instead, as in tab:seg_joint
  MDE80     smallest |delta| detectable with 80% power at two-sided alpha 0.05,
            given the observed SDs and seeds per arm
  n80       seeds per arm (equal in both arms) for 80% power at the observed delta

Power uses the noncentral t with Welch-Satterthwaite df. The csv also holds
median [IQR], SE, Hedges' g, the observed power and MDE80 at alpha 0.05/24 (a
conservative bound for the BH family). The log ends with MDE80 vs seeds per
arm at the median per-level SD.

The experiment and control tag come from `seg_ablation` in experiments.yaml.
Set MLFLOW_URI to the tracking store. Writes, into --save-dir:
  seg_power.tex   the full table environment (caption, label)
  seg_power.csv   one row per level

    python paper_figures/seg_power_table.py [--save-dir figures] [--ckpt-dir [DIR]]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

from _ckpt_store import add_source_args, apply_source_args
from _combo_common import benjamini_hochberg, holm
from _run_lookup import load_experiments_yaml, setup_mlflow_uri
from _seg_common import DOSES, JOINT_PCT, KIND_LABELS, RATE_KINDS, load_levels

PRIMARY = "area_fluct_amps"
ALPHA = 0.05
POWER = 0.8
LEVELS = [f"{k}_d{d}" for k in RATE_KINDS for d in DOSES] + JOINT_PCT
#: Column labels of tab:seg_single (cell-frames corrupted at d1..d4) and tab:seg_joint.
RATES = ["2\\%", "5\\%", "10\\%", "15\\%"]
JOINT_RATES = ["1\\%", "2\\%", "5\\%", "10\\%"]


# ------------------------------------------------------------------------------- power
def welch_df(va, na, vb, nb):
    """Welch-Satterthwaite degrees of freedom."""
    a, b = va / na, vb / nb
    return (a + b) ** 2 / (a ** 2 / (na - 1) + b ** 2 / (nb - 1))


def power(delta, se, df, alpha=ALPHA):
    """Power of a two-sided t test for a true difference `delta` with standard error `se`."""
    tc = stats.t.ppf(1 - alpha / 2, df)
    nc = abs(delta) / se
    up = stats.nct.sf(tc, df, nc)
    lo = stats.nct.cdf(-tc, df, nc)  # wrong-sign rejections; underflows to NaN for large nc
    up = (1.0 if nc > tc else 0.0) if not np.isfinite(up) else up
    return up + (0.0 if not np.isfinite(lo) else lo)


def mde(se, df, alpha=ALPHA, target=POWER):
    """Smallest |delta| detected with power `target`."""
    return optimize.brentq(lambda d: power(d, se, df, alpha) - target, 1e-9, 12 * se)


def n_needed(delta, va, vb, alpha=ALPHA, target=POWER, n_max=100000):
    """Seeds per arm (both arms) for power `target` at `delta`; inf if never reached."""
    if delta == 0:
        return np.inf
    for n in range(2, n_max):
        se = np.sqrt((va + vb) / n)
        if power(delta, se, welch_df(va, n, vb, n), alpha) >= target:
            return n
    return np.inf


def analyse(scores, control):
    """One row per level of LEVELS against the control."""
    c = np.array([s[0] for s in scores[control]], dtype=float)
    vc, nc_ = c.var(ddof=1), c.size
    rows = []
    for lvl in LEVELS:
        a = np.array([s[0] for s in scores[lvl]], dtype=float)
        va, na = a.var(ddof=1), a.size
        d = a.mean() - c.mean()
        se = np.sqrt(va / na + vc / nc_)
        df = welch_df(va, na, vc, nc_)
        h = stats.t.ppf(1 - ALPHA / 2, df) * se
        sp = np.sqrt(((na - 1) * va + (nc_ - 1) * vc) / (na + nc_ - 2))
        rows.append(dict(
            level=lvl, n=na, n_ctrl=nc_, median=np.median(a), q1=np.percentile(a, 25),
            q3=np.percentile(a, 75), delta=d, ci_lo=d - h, ci_hi=d + h, se=se,
            hedges_g=d / sp * (1 - 3 / (4 * (na + nc_) - 9)),
            p=float(stats.ttest_ind(a, c, equal_var=False).pvalue),
            power_obs=power(d, se, df), mde80=mde(se, df),
            mde80_bonf=mde(se, df, ALPHA / len(LEVELS)), n80=n_needed(d, va, vc)))
    t = pd.DataFrame(rows)
    t["q_bh"] = benjamini_hochberg(t.p)
    j = t.level.isin(JOINT_PCT)
    t["p_holm_joint"] = np.nan
    t.loc[j, "p_holm_joint"] = holm(t.loc[j, "p"])
    return t


# ------------------------------------------------------------------------------- LaTeX
def num(x, nd=3):
    return f"{x:+.{nd}f}"  # explicit sign; '-' in math mode typesets as a minus


def pval(p):
    if p >= 0.1:
        return f"{p:.2f}"
    if p >= 0.01:
        return f"{p:.3f}"
    if p >= 0.001:
        return f"{p:.4f}"
    m, e = f"{p:.1e}".split("e")
    return f"{m}\\times10^{{{int(e)}}}"


def n_text(ns):
    ns = sorted(set(int(n) for n in ns))
    return str(ns[0]) if len(ns) == 1 else f"{ns[0]}--{ns[-1]}"


def emit_table(t, source):
    t = t.set_index("level")
    width = max(len(v) for v in KIND_LABELS.values())
    bold = "\\bf "

    def row(name, rate, lvl, q, dagger=""):
        r = t.loc[lvl]
        n80 = "$>$1000" if not np.isfinite(r.n80) or r.n80 >= 1000 else f"{int(r.n80)}"
        # Braced so a dagger after an "m\times10^{e}" value is not a double superscript.
        q_s = f"${bold if q < ALPHA else ''}{{{pval(q)}}}{dagger}$"
        ci = f"${num(r.delta)}\\;[{num(r.ci_lo)},{num(r.ci_hi)}]$"
        return (f"    {name:<{width}} & {rate} & {ci} & ${pval(r.p)}$ & {q_s} & "
                f"{r.mde80:.3f} & {n80} \\\\")

    blocks = []
    for k in RATE_KINDS:
        lvls = [f"{k}_d{d}" for d in DOSES]
        blocks.append([row(KIND_LABELS[k] if i == 0 else "", RATES[i], lvl, t.loc[lvl, "q_bh"])
                       for i, lvl in enumerate(lvls)])
    blocks.append([row("Joint" if i == 0 else "", JOINT_RATES[i], lvl,
                       t.loc[lvl, "p_holm_joint"], "^\\dagger")
                   for i, lvl in enumerate(JOINT_PCT)])
    body = "\n    \\midrule\n".join("\n".join(b) for b in blocks)
    n = n_text(list(t.n) + list(t.n_ctrl))
    caption = (
        "Significance and power of each segmentation ablation. $\\Delta$ARI is the difference "
        "in mean $k$-means ARI from the control, with its 95\\% Welch confidence interval, over "
        f"{n} seeds per arm. $p$ is the two-sided Welch test against the control. $q$ is the "
        f"Benjamini-Hochberg corrected over all {len(LEVELS)} ablated levels; $^\\dagger$Holm "
        "corrected over the four joint rates, as in Table~\\ref{tab:seg_joint}, with bold values "
        "representing $q < 0.05$. MDE$_{80}$ is the smallest $|\\Delta|$ detectable with 80\\% "
        "power at two-sided $\\alpha = 0.05$, given the observed variances. $n_{80}$ is the seeds "
        "per arm needed for 80\\% power at the observed $\\Delta$.")
    return f"""\
% Generated by paper_figures/seg_power_table.py from {source}
% FINAL checkpoint, k-means ARI on {PRIMARY}; control = tag `none`. Needs booktabs.
\\begin{{table}}[ht]
  \\caption{{{caption}}}
  \\label{{tab:seg_power}}
  \\centering
  \\small
  \\setlength{{\\tabcolsep}}{{3.5pt}}
    \\begin{{tabular}}{{llccccc}}
    \\toprule
    Error mode & Rate & $\\Delta$ARI [95\\% CI] & $p$ & $q$ & MDE$_{{80}}$ & $n_{{80}}$ \\\\
    \\midrule
{body}
    \\bottomrule
  \\end{{tabular}}
\\end{{table}}
"""


# ------------------------------------------------------------------------------- report
def report(t, scores, control):
    c = np.array([s[0] for s in scores[control]], dtype=float)
    print(f"\ncontrol `{control}` n={c.size}: median {np.median(c):.2f} "
          f"[{np.percentile(c, 25):.2f}, {np.percentile(c, 75):.2f}], SD {c.std(ddof=1):.3f}")
    hdr = (f"{'level':12s} {'n':>3s} {'delta':>7s} {'95% CI':>17s} {'g':>6s} {'p':>9s} "
           f"{'q_BH':>9s} {'Holm':>7s} {'MDE80':>6s} {'bonf':>6s} {'n80':>6s}")
    print(hdr + "\n" + "-" * len(hdr))
    for _, r in t.iterrows():
        holm_s = f"{r.p_holm_joint:7.3f}" if np.isfinite(r.p_holm_joint) else " " * 7
        n80 = "-" if not np.isfinite(r.n80) else (f"{int(r.n80)}" if r.n80 < 10000 else ">10k")
        print(f"{r.level:12s} {r.n:3d} {r.delta:+7.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] "
              f"{r.hedges_g:+6.2f} {r.p:9.2g} {r.q_bh:9.2g}{'*' if r.q_bh < ALPHA else ' '}"
              f"{holm_s} {r.mde80:6.3f} {r.mde80_bonf:6.3f} {n80:>6s}")

    # MDE vs seeds per arm at the median SD over levels (control included, merge_d4
    # excluded: its ARI has collapsed, so its SD is not typical).
    sds = [np.std([s[0] for s in scores[l]], ddof=1) for l in LEVELS + [control]
           if l != "merge_d4"]
    s = float(np.median(sds))
    print(f"\nMDE80 vs seeds per arm, SD={s:.3f} (median over levels, merge_d4 excluded):")
    for n in (10, 20, 30, 50, 100):
        se, df = s * np.sqrt(2 / n), 2 * n - 2
        print(f"  n={n:3d}: alpha=0.05 {mde(se, df):.3f}   "
              f"alpha=0.05/{len(LEVELS)} {mde(se, df, ALPHA / len(LEVELS)):.3f}")


def main():
    cfg = load_experiments_yaml().get("seg_ablation", {})
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", default=cfg.get("experiment", "segabl_oscillation"))
    ap.add_argument("--control", default=cfg.get("control", "none"),
                    help="tags.seg_ablation of the matched-control arm")
    ap.add_argument("--save-dir", default="figures")
    add_source_args(ap)
    args = apply_source_args(ap.parse_args())
    source = setup_mlflow_uri()
    print(f"tracking uri: {source}")
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    scores, _ = load_levels(args.experiment, PRIMARY)
    missing = [l for l in [args.control] + LEVELS if len(scores.get(l, [])) < 2]
    if missing:
        raise SystemExit(f"fewer than 2 scored runs in {args.experiment!r} for: {missing}")
    extra = sorted(set(scores) - set(LEVELS) - {args.control})
    if extra:
        print(f"not in the table or the BH family: {extra}")

    t = analyse(scores, args.control)
    report(t, scores, args.control)
    csv_path = save_dir / "seg_power.csv"
    t.to_csv(csv_path, index=False)
    print(f"\nSaved {csv_path}")
    table = emit_table(t, source)
    print("\n" + table)
    tex_path = save_dir / "seg_power.tex"
    tex_path.write_text(table)
    print(f"Saved {tex_path}")


if __name__ == "__main__":
    main()
