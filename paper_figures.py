"""Draws Figs. 1-3 of the paper from the stored result files (vector PDF for the paper, 600 dpi PNG for viewing).

Run after the experiments, reference_scores.py and rule_aware_attack.py:   python paper_figures.py
Writes figures_print/fig1.pdf, fig2.pdf, fig3.pdf and the PNG files of the same names.
Sizes are in points at the printed width of 122 mm (345.8 pt); all lettering is 8 pt."""
import os, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

W = 345.845                                                  # text width in points
BLUE, GREEN, PURPLE, ORANGE = "#0072B2", "#1B7F5C", "#A6559D", "#D55E00"
STYLE = {"GEN": (BLUE, "o", 3.0), "KANON": (GREEN, "s", 2.8), "PERT": (PURPLE, "^", 3.4), "RCR": (ORANGE, "D", 2.8)}
PANELS = [("Adult A", "Adult A (QIs only)", "adult_sweep", "adult_A"), ("Adult B", "Adult B (QIs + predictors)", "adult_r2_sweep", "adult_B"),
          ("Heart", "Heart (302 patients)", "heart_sweep", "heart")]
LEFT = [30.67, 136.92, 243.17]; PANEL_W = 101.59             # panel positions in points
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"], "font.size": 8,
                     "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "xtick.major.pad": 2.2, "ytick.major.pad": 2.2, "axes.spines.top": False, "axes.spines.right": False, "axes.titlepad": 3.4,
                     "pdf.fonttype": 42, "lines.dash_capstyle": "butt", "mathtext.fontset": "custom", "mathtext.it": "sans:italic", "mathtext.rm": "sans", "mathtext.cal": "sans"})


def canvas(height, boxes):
    """Figure of the given height with axes at exact positions; a box is (left, top, width, height) in points."""
    fig = plt.figure(figsize=(W / 72, height / 72))
    return fig, [fig.add_axes([l / W, 1 - (t + h) / height, w / W, h / height]) for l, t, w, h in boxes]


def marker(t, **kw):
    c, m, s = STYLE[t]; return dict(color=c, marker=m, ms=s, lw=0.9, mec="white", mew=0.25, **kw)


OPEN = ["RCR"]                    # also drawn under the rule-aware attack; for the other techniques the curves nearly coincide


def opened(t):
    c, m, s = STYLE[t]; return dict(color=c, marker=m, ms=s, lw=0.6, ls=(0, (1, 1)), mfc="white", mew=0.6)


def legend(fig, height, items, **kw):
    fig.legend(handles=items, loc="upper center", bbox_to_anchor=(0.5, 1 - 0.8 / height), ncols=len(items), frameon=False,
               borderpad=0, borderaxespad=0, handletextpad=0.35, **{"handlelength": 1.6, "columnspacing": 1.15, **kw})


def ylabel(fig, ax, x=6.95):
    p = ax.get_position(); fig.text(x / W, (p.y0 + p.y1) / 2, "Weighted F1", rotation=90, rotation_mode="anchor", ha="center", va="baseline")


def save(fig, name):
    os.makedirs("figures_print", exist_ok=True)
    fig.savefig(f"figures_print/{name}.pdf", metadata={"CreationDate": None}); fig.savefig(f"figures_print/{name}.png", dpi=600); plt.close(fig); print("figures_print/" + name)


REF = pd.read_csv("results/reference_scores.csv").set_index("dataset")
SWEEP = {k: pd.read_csv(f"results/{f}.csv") for k, _, f, _ in PANELS}


def fig1():
    """Weighted F1 against masking intensity."""
    h = 118; fig, axs = canvas(h, [(l, 20.07, PANEL_W, 74.68) for l in LEFT])
    for ax, (k, title, _, ref) in zip(axs, PANELS):
        d = SWEEP[k]; e = d[d.technique == "EXACT"].iloc[0]
        if k == "Heart":
            ax.axhspan(e.f1 - e.f1_sd, e.f1 + e.f1_sd, color="#E3E3E3", lw=0, zorder=0)
        ax.axhline(REF.qis_removed_f1[ref], color="k", lw=0.9, ls=(0, (4, 2)), zorder=1)
        for i, t in enumerate(STYLE):
            g = d[d.technique == t].groupby("theta").f1; m = g.mean()
            if k == "Heart" and t in ("PERT", "RCR"):
                ax.errorbar(m.index, m.values, yerr=g.std().values, fmt="none", ecolor=STYLE[t][0], elinewidth=0.6, capsize=1, capthick=0.25, zorder=2 + i)
            ax.plot(m.index, m.values, zorder=2 + i, **marker(t))
        ax.set(xlim=(0, 1), ylim=(0.685, 0.89), xticks=[0.2, 0.4, 0.6, 0.8], yticks=[0.70, 0.75, 0.80, 0.85]); ax.set_title(title)
        ax.set_yticklabels(["0.70", "0.75", "0.80", "0.85"] if ax is axs[0] else [])
    ylabel(fig, axs[0]); fig.text(0.5, 3.3 / h, r"Masking intensity $\theta$", ha="center", va="baseline")
    legend(fig, h, [Line2D([], [], label=t, **marker(t)) for t in STYLE] + [Line2D([], [], color="k", lw=0.9, ls=(0, (4, 2)), label="QIs removed"),
                    Patch(facecolor="#E3E3E3", label="Unmasked ± SD")])
    save(fig, "fig1")


def fig2():
    """Weighted F1 against linkage risk: filled markers for the attack of Eq. (1), open markers for the rule-aware attack."""
    h = 115; fig, axs = canvas(h, [(l, 20.06, PANEL_W, 71.69) for l in LEFT]); a = pd.read_csv("results/rule_aware_attack.csv")
    ticks = [([0, 0.2, 0.4, 0.6], ["0", "0.2", "0.4", "0.6"], (-0.03, 0.66)), ([0, 0.2, 0.4, 0.6, 0.8], ["0", "0.2", "0.4", "0.6", "0.8"], (-0.0405, 0.89)),
             ([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"], (-0.0478, 1.05))]
    for ax, (k, title, _, ref), (xt, xl, lim) in zip(axs, PANELS, ticks):
        d = SWEEP[k]; r = a[(a.data == k) & ((a.seed == 0) | (k == "Heart"))]
        ax.axhline(REF.qis_removed_f1[ref], color="k", lw=0.9, ls=(0, (4, 2)), zorder=1)
        for i, t in enumerate(STYLE):
            if t in OPEN:                                    # rule-aware attack: same releases, same F1, other risk
                g = r[r.technique == t].groupby("theta")[["risk_rule_aware", "f1"]].mean()
                ax.plot(g.risk_rule_aware, g.f1, zorder=2 + i, **opened(t))
            g = d[d.technique == t].groupby("theta")[["risk", "f1"]].mean()
            ax.plot(g.risk, g.f1, zorder=7 + i, **marker(t))
        ax.set(xlim=lim, ylim=(0.685, 0.87), xticks=xt, yticks=[0.70, 0.75, 0.80, 0.85]); ax.set_xticklabels(xl); ax.set_title(title)
        ax.set_yticklabels(["0.70", "0.75", "0.80", "0.85"] if ax is axs[0] else [])
    ylabel(fig, axs[0]); fig.text(0.5, 3.3 / h, r"Linkage risk $R$; for open markers, $R$* (lower is more private)", ha="center", va="baseline")
    legend(fig, h, [Line2D([], [], label=t, **marker(t)) for t in STYLE] + [Line2D([], [], label=f"{t}, rule-aware", **opened(t)) for t in OPEN]
           + [Line2D([], [], color="k", lw=0.9, ls=(0, (4, 2)), label="QIs removed")])
    save(fig, "fig2")


def fig3():
    """Twitter: weighted F1 against masking intensity and identifier exposure."""
    h = 106; fig, axs = canvas(h, [(26.21, 10.74, 151.48, 72.18), (191.06, 10.74, 151.48, 72.18)])
    d = pd.concat([pd.read_csv("results/twitter_sweep.csv"), pd.read_csv("results/twitter_control_sweep.csv")], ignore_index=True)
    arms = {"ALL_RCR": ("ALL-RCR", dict(color=ORANGE, marker="D", ms=2.8, mec="white", mew=0.25)), "RND_MATCH": ("RND-MATCH (control)", dict(color=PURPLE, marker="v", ms=3.4, mec="white", mew=0.25)),
            "PII_GEN": ("PII-GEN", dict(color=GREEN, marker="s", ms=4.2, mfc="none", mew=0.8)), "PII_RCR": ("PII-RCR", dict(color=BLUE, marker="o", ms=2.4, mec="white", mew=0.2))}
    for i, (a, (label, st)) in enumerate(arms.items()):
        g = d[d.arm == a].groupby("theta"); m, s, x = g.f1.mean(), g.f1.std(), g.exposure.mean()
        axs[0].errorbar(m.index, m.values, yerr=s.values, fmt="none", ecolor=st["color"], elinewidth=0.6, capsize=1, capthick=0.25, zorder=2 + i)
        axs[0].plot(m.index, m.values, lw=0.9, zorder=2 + i, **st)
        if a != "RND_MATCH":                                 # its exposure is 1 at every level
            axs[1].plot(x.values, m.values, lw=0.9, zorder=2 + i, **st)
    for ax in axs:
        ax.axhline(REF.majority_f1["twitter"], color="k", lw=1.0, ls=(0, (1, 1.5)), zorder=1)
        ax.set(xlim=(0, 1), ylim=(0.45, 0.83), xticks=[0, 0.2, 0.4, 0.6, 0.8, 1], yticks=[0.5, 0.6, 0.7, 0.8]); ax.set_xticklabels(["0", "0.2", "0.4", "0.6", "0.8", "1"])
    axs[1].set_yticklabels([]); ylabel(fig, axs[0])
    for ax, t in zip(axs, (r"Masking intensity $\theta$", "Identifier exposure")):
        p = ax.get_position(); fig.text((p.x0 + p.x1) / 2, 3.3 / h, t, ha="center", va="baseline")
    legend(fig, h, [Line2D([], [], lw=0.9, label=l, **st) for l, st in arms.values()] + [Line2D([], [], color="k", lw=1.0, ls=(0, (1, 1.5)), label="Majority floor")],
           handlelength=1.55, columnspacing=1.0)
    save(fig, "fig3")


if __name__ == "__main__":
    fig1(); fig2(); fig3()
