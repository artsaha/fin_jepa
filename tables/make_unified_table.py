#!/usr/bin/env python3
"""Build the unified model-comparison table from one protocol, in both output formats.

Reads predictions/metrics_agg.csv and predictions/metrics_seeds.csv -- both written by a
single run of run_final_predictions.py, so every row shares one window, one seed count and one
evaluation path. Nothing here is hand-typed; re-run the sweep and re-run this to propagate.

    python tables/make_unified_table.py

Writes, next to this file:
    _unified_table.md   ":::table" blocks for survey/results_content.md  (-> the .docx)
    _unified_table.tex  booktabs tables for survey/results.tex

Reported aggregation is seed_mean +- seed_sd: how a TYPICAL SINGLE head performs, and how much
that moves under reseeding. The `ensemble` rows (score of the averaged forecast) stay in the
CSV but not in the table -- an ensemble of N heads is a different predictor from the one the
text describes, and it carries no error bar.

Ranking is by Theil U_2 ascending. VAR(1) and the naive forecast are held out of the ranking
and printed as a reference block: both are near-constant, so their respectable squared error
measures how much MSE is available without forecasting at all, not forecasting skill.
"""

import csv
import math
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
AGG_CSV = REPO / "predictions" / "metrics_agg.csv"
SEEDS_CSV = REPO / "predictions" / "metrics_seeds.csv"

# Held out of the ranking -- near-constant by construction, not competitors.
REFERENCE = ("VAR(1) (end-to-end)", "naive (last value)")

HEAD_ORDER = ["linear", "mlp", "cnn", "lstm", "cnn-xpatch"]
TRUNK_ORDER = ["UV-LeJEPA", "MV-LeJEPA", "MV-flatten"]


# --------------------------------------------------------------------------- loading

def load_agg():
    """{model: {aggregation: {metric: float}}} plus a {model: (family, n_seeds)} sidecar."""
    by_model = defaultdict(dict)
    meta = {}
    with open(AGG_CSV, newline="") as f:
        for r in csv.DictReader(f):
            vals = {k: _f(v) for k, v in r.items()
                    if k not in ("model", "aggregation", "n_seeds", "family",
                                 "stage_1", "stage_2", "ticker", "score_days",
                                 "horizon_start")}
            by_model[r["model"]][r["aggregation"]] = vals
            meta[r["model"]] = (r["family"], int(r["n_seeds"]),
                                int(r["score_days"]), r["horizon_start"])
    return by_model, meta


def load_seeds():
    """{model: [per-seed metric dicts]} -- used for the min/max range, which at n = 3 says
    as much as the sd does."""
    out = defaultdict(list)
    with open(SEEDS_CSV, newline="") as f:
        for r in csv.DictReader(f):
            out[r["model"]].append({k: _f(v) for k, v in r.items()
                                    if k not in ("model", "seed", "family", "ticker",
                                                 "score_days", "horizon_start")})
    return out


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


# --------------------------------------------------------------------------- formatting

def split_name(model):
    """'MV-LeJEPA . cnn-xpatch head (per-patch)' -> ('MV-LeJEPA', 'cnn-xpatch')."""
    if " . " not in model:
        return model, None
    trunk, rest = model.split(" . ", 1)
    return trunk, rest.replace(" head (per-patch)", "").replace(" head", "").strip()


def pretty(model):
    trunk, head = split_name(model)
    return f"{trunk} + {head}" if head else trunk


def num(x, places=3):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{places}f}"


def pm(mean, sd, places=3):
    """mean ± sd, or a bare mean when the model is deterministic (sd is nan by construction)."""
    if math.isnan(sd):
        return num(mean, places)
    return f"{num(mean, places)} ± {num(sd, places)}"


def verdict(mean, sd):
    """1-sd overlap check against naive, NOT a significance test. At n = 3 the sd is a crude
    bound, which is why the three outcomes are named rather than starred."""
    if math.isnan(mean):
        return "—"
    if math.isnan(sd):
        return "yes" if mean < 1 else "no"
    if mean + sd < 1:
        return "yes"
    if mean < 1:
        return "marginal"
    return "no"


# --------------------------------------------------------------------------- table build

def ranked_rows(agg):
    """Learned forecasters, best U_2 first; then the reference block."""
    learned = [m for m in agg if m not in REFERENCE]
    learned.sort(key=lambda m: agg[m]["seed_mean"]["theil_u"])
    return learned, [m for m in REFERENCE if m in agg]


COLUMNS = ["Model", "U₂ ± sd", "MSE", "vol_ratio", "corr", "dir. acc.", "beats naive"]


def row_cells(model, agg):
    mean, sd = agg[model]["seed_mean"], agg[model]["seed_sd"]
    return [
        pretty(model),
        pm(mean["theil_u"], sd["theil_u"]),
        f"{mean['mse']:.6f}",
        num(mean["vol_ratio"], 3),
        f"{mean['corr']:+.3f}" if not math.isnan(mean["corr"]) else "—",
        f"{mean['dir_acc']:.1f}",
        verdict(mean["theil_u"], sd["theil_u"]),
    ]


def build_caption(agg, meta, seeds, learned):
    n_seeds = max(n for _, n, _, _ in meta.values())
    days, start = next((d, s) for _, _, d, s in meta.values())
    best = learned[0]
    rng = [m["theil_u"] for m in seeds.get(best, [])]
    span = (f" Per-seed U₂ for {pretty(best)} spans {min(rng):.3f}–{max(rng):.3f}."
            if len(rng) > 1 else "")
    return (
        f"Every model on one protocol: AAPL, {days} genuinely unseen days from {start}, "
        f"{n_seeds} seeds each, ranked by Theil's U₂ (RMSE relative to the naive last-value "
        f"forecast; below 1 beats it). Figures are the mean over seeds ± the spread across "
        f"them, i.e. how a typical single head performs and how much reseeding moves it. "
        f"\"beats naive\" is a 1-sd overlap check, not a significance test.{span} "
        f"VAR(1) and naive are listed separately because both are near-constant: their "
        f"squared error measures how much MSE is available without forecasting at all. "
        f"Source: predictions/metrics_agg.csv."
    )


def grid_rows(agg):
    """U₂ by trunk × head -- the ablation view, from the same run as the ranking."""
    cells = {}
    for m in agg:
        trunk, head = split_name(m)
        if head:
            cells[(trunk, head)] = agg[m]["seed_mean"]["theil_u"]
    trunks = [t for t in TRUNK_ORDER if any(k[0] == t for k in cells)]
    heads = [h for h in HEAD_ORDER if any(k[1] == h for k in cells)]
    return trunks, heads, cells


# --------------------------------------------------------------------------- emit

def emit_md(agg, meta, seeds):
    learned, refs = ranked_rows(agg)
    out = [f":::table Table 1. {build_caption(agg, meta, seeds, learned)}",
           "! " + " | ".join(COLUMNS)]
    out += [" | ".join(row_cells(m, agg)) for m in learned]
    if refs:
        out.append("- Near-constant — reference points, not ranked" + " |" * (len(COLUMNS) - 1))
        out += [" | ".join(row_cells(m, agg)) for m in refs]
    out.append(":::endtable")

    trunks, heads, cells = grid_rows(agg)
    out += ["", f":::table Table 2. Theil's U₂ by trunk and decoding head, same run as "
                f"Table 1. Reading across a row isolates the head; reading down a column "
                f"isolates the trunk — UV-LeJEPA against MV-LeJEPA is the cross-section, "
                f"MV-LeJEPA against MV-flatten is the db4 decomposition with cross-ticker "
                f"mixing held constant. Below 1 beats naive.",
           "! Trunk | " + " | ".join(heads)]
    for t in trunks:
        out.append(t + " | " + " | ".join(num(cells.get((t, h), float("nan"))) for h in heads))
    out.append(":::endtable")
    return "\n".join(out) + "\n"


def esc(s):
    """LaTeX-escape, then substitute the few Unicode glyphs the tables use.

    Order matters: escape the specials FIRST, so that underscores in the source text become
    \\_ , and only then inject math ($_2$, $\\pm$) whose own underscores must survive intact.
    """
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                 ("#", r"\#"), ("_", r"\_")):
        s = s.replace(a, b)
    return (s.replace("₂", "$_2$").replace("±", r"$\pm$")
             .replace("—", "---").replace("–", "--")
             .replace("×", r"$\times$").replace('"', "'"))


def emit_tex(agg, meta, seeds):
    learned, refs = ranked_rows(agg)
    hdr = " & ".join(esc(c) for c in COLUMNS) + r" \\"
    out = [r"\begin{table}[htbp]", r"    \centering", r"    \small",
           "    \\caption{" + esc(build_caption(agg, meta, seeds, learned)) + "}",
           r"    \label{tab:unified}",
           r"    \begin{tabular}{lcccccc}", r"        \toprule", "        " + hdr,
           r"        \midrule"]
    out += ["        " + " & ".join(esc(c) for c in row_cells(m, agg)) + r" \\"
            for m in learned]
    if refs:
        out += [r"        \midrule",
                r"        \multicolumn{7}{l}{\emph{Near-constant --- reference points, not "
                r"ranked}} \\"]
        out += ["        " + " & ".join(esc(c) for c in row_cells(m, agg)) + r" \\"
                for m in refs]
    out += [r"        \bottomrule", r"    \end{tabular}", r"\end{table}", ""]

    trunks, heads, cells = grid_rows(agg)
    out += [r"\begin{table}[htbp]", r"    \centering",
            r"    \caption{Theil's $U_2$ by trunk and decoding head, same run as "
            r"Table~\ref{tab:unified}. Rows isolate the trunk, columns the head; UV-LeJEPA "
            r"against MV-LeJEPA is the cross-section, MV-LeJEPA against MV-flatten is the "
            r"db4 decomposition with cross-ticker mixing held constant.}",
            r"    \label{tab:unified-grid}",
            r"    \begin{tabular}{l" + "c" * len(heads) + "}", r"        \toprule",
            "        Trunk & " + " & ".join(esc(h) for h in heads) + r" \\",
            r"        \midrule"]
    for t in trunks:
        out.append("        " + esc(t) + " & "
                   + " & ".join(esc(num(cells.get((t, h), float("nan")))) for h in heads)
                   + r" \\")
    out += [r"        \bottomrule", r"    \end{tabular}", r"\end{table}"]
    return "\n".join(out) + "\n"


def main():
    for p in (AGG_CSV, SEEDS_CSV):
        if not p.exists():
            raise SystemExit(f"missing {p} -- run run_final_predictions.py first "
                             f"(see the plan in survey/make_unified_table.py's docstring)")
    agg, meta = load_agg()
    seeds = load_seeds()
    (HERE / "_unified_table.md").write_text(emit_md(agg, meta, seeds))
    (HERE / "_unified_table.tex").write_text(emit_tex(agg, meta, seeds))

    learned, refs = ranked_rows(agg)
    print(f"{len(agg)} models ({len(learned)} ranked + {len(refs)} reference)")
    w = max(len(pretty(m)) for m in agg)
    for i, m in enumerate(learned + refs, 1):
        mean, sd = agg[m]["seed_mean"], agg[m]["seed_sd"]
        mark = "  (reference)" if m in REFERENCE else ""
        print(f"  {i:2d}. {pretty(m):{w}s}  U2={pm(mean['theil_u'], sd['theil_u'])}"
              f"  MSE={mean['mse']:.6f}  vr={mean['vol_ratio']:.3f}"
              f"  r={mean['corr']:+.3f}  beats_naive={verdict(mean['theil_u'], sd['theil_u'])}"
              f"{mark}")
    print(f"\nwrote {HERE/'_unified_table.md'}\n      {HERE/'_unified_table.tex'}")


if __name__ == "__main__":
    main()
