"""Generate every number, table and figure of the papers from docs/results.json.

    python paper/make_assets.py            # reads docs/results.json, writes paper/generated/*

Nothing in the papers' tables or in the results prose is typed by hand: after you retrain
(`python ml-service/train.py`) re-run this script and recompile, and the papers follow the new
results. The script also CHECKS the qualitative claims the prose makes (e.g. "the dropout-trained
model is better at every dropout rate") and prints a warning for each one that no longer holds,
so you know which sentences to revisit.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "results.json"
OUT = HERE / "generated"
OUT.mkdir(exist_ok=True)

R = json.loads(RESULTS.read_text(encoding="utf-8"))
N_TEST = R["n_test"]
NAMES = {"xgb_baseline": "XGBoost (baseline)", "xgb_robust": "XGBoost (dropout-trained)",
         "mlp": "MLP", "xgb_baseline_mean_impute": "Baseline + mean-fill"}
STYLE = {  # colour-blind-safe palette, distinct markers/line styles so black-and-white print works
    "xgb_baseline": dict(color="#B4512B", marker="o", ls="-"),
    "xgb_robust": dict(color="#0A7B83", marker="s", ls="-"),
    "mlp": dict(color="#6A5BC2", marker="^", ls="-."),
    "xgb_baseline_mean_impute": dict(color="#5B6770", marker="x", ls="--"),
}
warnings: list[str] = []


def pc(x: float, d: int = 2) -> str:
    return f"{100 * x:.{d}f}"


def pp(x: float, d: int = 2) -> str:
    """Signed percentage-point difference."""
    return f"{100 * x:+.{d}f}".replace("-", "$-$")


def ci95(p: float) -> float:
    return 1.96 * math.sqrt(p * (1 - p) / N_TEST)


def check(cond: bool, msg: str) -> None:
    if not cond:
        warnings.append(msg)


def tex_name(s: str) -> str:
    return s.replace("_", r"\_")


# ------------------------------------------------------------------ replication table
rep = {r["model"]: r for r in R["replication"]}
lines = [r"\begin{tabular}{@{}lcc@{}}", r"\toprule",
         r"Model & Accuracy (\%) $\pm$ 95\% CI & ROC AUC \\", r"\midrule"]
for k in ("xgb_baseline", "mlp", "xgb_robust"):
    if k in rep:
        a = rep[k]["accuracy"]
        lines.append(f"{NAMES[k]} & {pc(a)} $\\pm$ {pc(ci95(a))} & {rep[k]['auc']:.4f} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(OUT / "tab_replication.tex").write_text("\n".join(lines) + "\n")

# ------------------------------------------------------------------ dropout table
d = R["dropout"]
rates, S = d["rates"], d["series"]
cols = ["xgb_baseline", "xgb_robust", "mlp", "xgb_baseline_mean_impute"]
lines = [r"\begin{tabular}{@{}rccccc@{}}", r"\toprule",
         r"Dropped & Baseline & Dropout- & MLP & Baseline & $\Delta$ (D$-$B) \\",
         r"sensors & XGB & trained XGB & & + mean-fill & [pp] \\", r"\midrule"]
for i, r in enumerate(rates):
    gain = S["xgb_robust"]["mean"][i] - S["xgb_baseline"]["mean"][i]
    cells = [f"{pc(S[c]['mean'][i], 1)}\\,{{\\scriptsize$\\pm${pc(S[c]['std'][i], 1)}}}" if r > 0
             else pc(S[c]["mean"][i], 1) for c in cols]
    lines.append(f"{int(round(100 * r))}\\% & " + " & ".join(cells) + f" & {pp(gain, 1)} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(OUT / "tab_dropout.tex").write_text("\n".join(lines) + "\n")

# ------------------------------------------------------------------ noise table
nz = R["noise"]
al = nz["alphas"]
lines = [r"\begin{tabular}{@{}rcccccc@{}}", r"\toprule",
         r" & \multicolumn{3}{c}{Top-5 features} & \multicolumn{3}{c}{Bottom-5 features} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"$\sigma$ & Base & Drop. & MLP & Base & Drop. & MLP \\", r"\midrule"]
for i, a in enumerate(al):
    row = []
    for g in ("top", "bottom"):
        for k in ("xgb_baseline", "xgb_robust", "mlp"):
            row.append(pc(nz["groups"][g]["series"][k]["mean"][i], 1))
    lines.append(f"{a:g} & " + " & ".join(row) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(OUT / "tab_noise.tex").write_text("\n".join(lines) + "\n")

# ------------------------------------------------------------------ macros used in the prose
m: dict[str, str] = {}
m["RowsN"] = f"{R['n_rows']:,}".replace(",", r"{,}")
m["TrainN"] = f"{R['n_train']:,}".replace(",", r"{,}")
m["TestN"] = f"{R['n_test']:,}".replace(",", r"{,}")
m["NFeat"] = str(R["n_features"])
m["NSeeds"] = str(d["seeds"])
for k, tag in (("xgb_baseline", "Xgb"), ("xgb_robust", "Rob"), ("mlp", "Mlp")):
    if k in rep:
        m[f"Acc{tag}"] = pc(rep[k]["accuracy"])
        m[f"Auc{tag}"] = f"{rep[k]['auc']:.4f}"
m["CIHalf"] = pc(ci95(rep["xgb_baseline"]["accuracy"]))
m["CleanCost"] = pc(rep["xgb_baseline"]["accuracy"] - rep["xgb_robust"]["accuracy"])
m["MlpMinusXgb"] = pc(rep["mlp"]["accuracy"] - rep["xgb_baseline"]["accuracy"])

named_rates = {0.1: "Ten", 0.2: "Twenty", 0.3: "Thirty", 0.4: "Forty"}
for i, r in enumerate(rates):
    if r in named_rates:
        t = named_rates[r]
        b, g, ml, im = (S[k]["mean"][i] for k in ("xgb_baseline", "xgb_robust", "mlp", "xgb_baseline_mean_impute"))
        m[f"Base{t}"], m[f"Rob{t}"], m[f"Mlp{t}"], m[f"Imp{t}"] = pc(b), pc(g), pc(ml), pc(im)
        m[f"Gain{t}"] = pc(g - b, 1)
        m[f"BaseStd{t}"], m[f"RobStd{t}"] = pc(S["xgb_baseline"]["std"][i]), pc(S["xgb_robust"]["std"][i])
        m[f"BaseLoss{t}"] = pc(S["xgb_baseline"]["mean"][0] - b, 1)
        m[f"RobLoss{t}"] = pc(S["xgb_robust"]["mean"][0] - g, 1)
        check(g > b, f"dropout {r:.0%}: dropout-trained XGB is not better than baseline")
        check(ml < b, f"dropout {r:.0%}: MLP is not worse than baseline XGB")
        check(im < b, f"dropout {r:.0%}: mean-fill is not worse than leaving zeros (prose says it is)")
        check(g - b > S["xgb_baseline"]["std"][i],
              f"dropout {r:.0%}: mean gain is not larger than one baseline standard deviation")
        check(S["xgb_robust"]["std"][i] < S["xgb_baseline"]["std"][i],
              f"dropout {r:.0%}: dropout-trained XGB is not less variable than the baseline")
m["MlpFloor"] = pc(min(S["mlp"]["mean"][1:]))
m["MlpFloorRate"] = f"{int(round(100 * rates[1 + S['mlp']['mean'][1:].index(min(S['mlp']['mean'][1:]))]))}"
m["MajorityShare"] = "71.9"  # 93,565 / 130,064 background events (OpenML / UCI file statistics)
check(float(m["MlpFloor"]) < 71.9, "MLP never falls below the 71.9% majority-class rate (prose says it does)")

top, bot = nz["groups"]["top"], nz["groups"]["bottom"]
last = len(al) - 1
for i, a in enumerate(al):
    if a in (1, 2, 4):
        t = {1: "One", 2: "Two", 4: "Four"}[a]
        gb = top["series"]["xgb_robust"]["mean"][i] - top["series"]["xgb_baseline"]["mean"][i]
        m[f"NoiseGain{t}"] = pc(gb, 1)
        m[f"TopBase{t}"] = pc(top["series"]["xgb_baseline"]["mean"][i])
        m[f"TopRob{t}"] = pc(top["series"]["xgb_robust"]["mean"][i])
        m[f"TopMlp{t}"] = pc(top["series"]["mlp"]["mean"][i])
        m[f"BotBase{t}"] = pc(bot["series"]["xgb_baseline"]["mean"][i])
        m[f"BotMlp{t}"] = pc(bot["series"]["mlp"]["mean"][i])
        check(gb > 0, f"top-5 noise sigma={a}: dropout-trained XGB is not better than baseline")
m["BotBaseLoss"] = pc(bot["series"]["xgb_baseline"]["mean"][0] - bot["series"]["xgb_baseline"]["mean"][last], 2)
m["BotMlpLoss"] = pc(bot["series"]["mlp"]["mean"][0] - bot["series"]["mlp"]["mean"][last], 1)
m["TopBaseLoss"] = pc(top["series"]["xgb_baseline"]["mean"][0] - top["series"]["xgb_baseline"]["mean"][last], 1)
m["TopRobLoss"] = pc(top["series"]["xgb_robust"]["mean"][0] - top["series"]["xgb_robust"]["mean"][last], 1)
m["TopMlpLoss"] = pc(top["series"]["mlp"]["mean"][0] - top["series"]["mlp"]["mean"][last], 1)
m["SigmaMax"] = f"{al[last]:g}"
ca = top["collapse_alpha"]
for k, tag in (("xgb_baseline", "Base"), ("xgb_robust", "Rob"), ("mlp", "Mlp")):
    m[f"Collapse{tag}"] = "never" if ca.get(k) is None else f"{ca[k]:g}"
m["TopFeatures"] = ", ".join(tex_name(f) for f in R["top_features"])
m["BottomFeatures"] = ", ".join(tex_name(f) for f in R["bottom_features"])
check(bot["series"]["xgb_baseline"]["mean"][0] - bot["series"]["xgb_baseline"]["mean"][last] < 0.01,
      "bottom-5 noise costs the baseline XGB more than 1 point (prose says it barely matters)")
check(top["series"]["xgb_baseline"]["mean"][0] - top["series"]["xgb_baseline"]["mean"][last]
      > 5 * (bot["series"]["xgb_baseline"]["mean"][0] - bot["series"]["xgb_baseline"]["mean"][last]),
      "top-5 noise is not clearly more damaging than bottom-5 noise")
check(abs(rep["mlp"]["accuracy"] - rep["xgb_baseline"]["accuracy"]) < ci95(rep["xgb_baseline"]["accuracy"]),
      "MLP vs XGBoost clean accuracy differ by more than the 95% CI half-width (prose says they do not)")

(OUT / "results_macros.tex").write_text(
    "% generated by paper/make_assets.py from docs/results.json - do not edit\n"
    + "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(m.items())) + "\n")

# ------------------------------------------------------------------ figures
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def lineplot(ax, xs, series, xlabel):
    for k in ("xgb_baseline", "xgb_robust", "mlp", "xgb_baseline_mean_impute"):
        if k not in series:
            continue
        mean = [100 * v for v in series[k]["mean"]]
        std = [100 * v for v in series[k]["std"]]
        st = STYLE[k]
        ax.plot(xs, mean, label=NAMES[k], color=st["color"], marker=st["marker"], ls=st["ls"], lw=1.1, ms=3.2)
        ax.fill_between(xs, [a - b for a, b in zip(mean, std)], [a + b for a, b in zip(mean, std)],
                        color=st["color"], alpha=0.15, lw=0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Test accuracy (%)")
    ax.grid(alpha=0.25, lw=0.4)


fig, ax = plt.subplots(figsize=(3.4, 2.5))
lineplot(ax, [100 * r for r in rates], S, "Sensors switched off (%)")
ax.axhline(71.9, color="#999", lw=0.7, ls=":")
ax.text(rates[-1] * 100, 72.6, "majority class", ha="right", va="bottom", fontsize=6, color="#666")
ax.set_ylim(40, 100)
ax.legend(loc="lower left", frameon=False)
fig.tight_layout(pad=0.4)
fig.savefig(OUT / "fig_dropout.pdf")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.5), sharey=True)
for ax, (g, title) in zip(axes, (("top", "Noise on the 5 most important features"),
                                 ("bottom", "Noise on the 5 least important features"))):
    lineplot(ax, al, nz["groups"][g]["series"], r"Noise level $\alpha$ ($\sigma=\alpha\cdot$ training std)")
    ax.set_title(title, fontsize=8)
axes[1].set_ylabel("")
axes[0].legend(loc="lower left", frameon=False)
fig.tight_layout(pad=0.4)
fig.savefig(OUT / "fig_noise.pdf")
plt.close(fig)

print(f"wrote {len(m)} macros, 3 tables, 2 figures to {OUT}")
if warnings:
    print("\nCLAIM CHECK: these sentences in the papers may no longer be true for the new results:")
    for w in warnings:
        print("  -", w)
    sys.exit(2)
print("claim check: all qualitative claims used in the papers still hold")
