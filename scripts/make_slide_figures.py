"""Slide-sized versions of the project figures, for the presentation.

Larger fonts and fewer panels than the figures in figures/; the numbers come from the same
results tables, so the two always agree. Each figure is explained in comments next to its code.

What it does (one PNG per slide figure):
  1. climate.png        cooling degree days, warm nights and summer dewpoint trends (RQ1)
  2. load_temp.png      daily peak load vs. temperature with the fitted M1 line (RQ2)
  3. sens_time.png      cooling sensitivity in rolling 5-year windows (RQ2)
  4. projections.png    1-in-10-year peak change and exceedance days under warming (RQ3)
  5. summer_per_c.png   each past summer's peak increase per 1 deg C (RQ3)
The heat-wave snapshot slide uses figures/heatwave_snapshot.png from mesonet_comparison.py.

Inputs:  results/*.csv; data/processed/ (load_temp.png only, via load_model.py)
Outputs: figures/slides/*.png

Run from the repository root:
    python scripts/make_slide_figures.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RES = Path("results")
OUT = Path("figures") / "slides"
OUT.mkdir(parents=True, exist_ok=True)

ZC = {"J": "#2a78d6", "K": "#eb6834", "C": "#1baf7a"}        # validated categorical palette
ZN = {"J": "NYC (J)", "K": "Long Island (K)", "C": "Central NY (C)"}
NM = {"J": "NYC", "K": "Long Island", "C": "Central NY"}
INK, INK2, GRID = "#1b1b1b", "#52514e", "#e4e3df"

SLIDE_STYLE = {
    # Carlito is a free look-alike of Calibri, the slide font; falls back if not installed.
    "font.family": ["Carlito", "Calibri", "DejaVu Sans"],
    "font.size": 15, "axes.titlesize": 17, "axes.labelsize": 15,
    "xtick.labelsize": 14, "ytick.labelsize": 14, "axes.edgecolor": "#9a9994",
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "lines.solid_capstyle": "round",
}
plt.rcParams.update(SLIDE_STYLE)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


# 1) Climate trends: cooling degree days and warm nights ------------------------------
def fig_climate():
    a = pd.read_csv(RES / "climate_annual_metrics.csv")
    t = pd.read_csv(RES / "climate_trends.csv")
    st = {"USW00014732": ("LaGuardia", "J"), "USW00004781": ("Islip", "K"), "USW00014771": ("Syracuse", "C")}
    # (metric, title, y label, first year, trend period, label format)
    panels = [("cdd_c", "Cooling degree days", "°C-days per year", 1964, "1964-2025", "{:+.0f}"),
              ("warm_nights", "Nights with Tmin ≥ 20 °C", "Nights per year", 1964, "1964-2025", "{:+.1f}"),
              ("jja_dewpoint_c", "Summer mean dewpoint", "June–August mean (°C)", 1973, "1973-2025", "{:+.2f}")]
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.4))  # same aspect as the box on the slide
    for i, (ax, (m, title, ylab, y0, period, fmt)) in enumerate(zip(axes, panels)):
        for sid, (name, z) in st.items():
            s = a[a["station"] == sid].set_index("year")[m].loc[y0:2025].dropna()
            ax.plot(s.index, s.values, color=ZC[z], lw=1.0, alpha=0.45)
            r = t[(t.station == sid) & (t.metric == m) & (t.period == period)].iloc[0]
            xm, ym = np.median(s.index), np.median(s.values)
            xs = np.array([s.index.min(), s.index.max()])
            ys = ym + r.sen_slope_per_decade / 10 * (xs - xm)
            sig = r.mk_p < 0.05
            ax.plot(xs, ys, color=ZC[z], lw=2.6, ls="-" if sig else (0, (1, 1.3)))
            val = fmt.format(r.sen_slope_per_decade) + ("" if sig else " n.s.")
            if m == "jja_dewpoint_c" and name == "Islip":
                val += "*"
            label = f"{name}\n{val}" if i == 0 else val
            dy = {"Islip": 5, "Syracuse": -5}.get(name, 0) if m == "cdd_c" else 0
            ax.annotate(label, (xs[1], ys[1]), xytext=(4, dy), textcoords="offset points", va="center",
                        fontsize=10.5, color=ZC[z] if i else INK)
        ax.set_title(title, loc="left", color=INK, fontsize=13)
        ax.set_xlim(1960, 2052)
        ax.set_xticks([1970, 2000])
        ax.set_xlabel("Year", fontsize=12)
        ax.set_ylabel(ylab, fontsize=11)
        ax.tick_params(labelsize=11)
        grid(ax)
    fig.text(0.01, 0.005, "Thin: yearly values. Thick: Sen's slope (labels: change per decade); solid = significant (Mann–Kendall p < 0.05), "
             "dotted/n.s. = not significant.\n*Islip's dewpoint rise follows a ~1 °C sensor step after 2012. "
             "Degree-day base 18.3 °C. NOAA GHCN-Daily, GHCNh.", fontsize=9.5, color=INK2)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(OUT / "climate.png", dpi=220, facecolor="white")
    plt.close(fig)


# 2) Load vs temperature with fitted curves ------------------------------------------
def fig_load_temp():
    # Reuse the model code from load_model.py (same folder), so the fitted line is identical.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import load_model as L
    data = L.load_data()
    coef = pd.read_csv(RES / "load_model_coefficients.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.5))
    for ax, z in zip(axes, ["J", "K", "C"]):
        d = data[(data.zone == z) & data.year.between(2015, 2025)].reset_index(drop=True)
        c = coef[(coef.zone == z) & (coef.model == "M1")].iloc[0]
        params = (c.cooling_balance_point_c, c.heating_balance_point_c, None)
        ax.scatter(d.tmean_c, d.peak_mw / 1000, s=6, color=ZC[z], alpha=0.25, lw=0, label="One day")
        grid_t = np.linspace(d.tmean_c.quantile(0.002), d.tmean_c.quantile(0.998), 80)
        for model, color, ls in (("M1", INK, "-"),):
            res, names = L.fit(d, model, params)
            curve = []
            for tt in grid_t:
                dd = d.copy()
                dd["tmean_c"] = tt
                dd["tmean_lag1_c"] = tt
                curve.append(res.predict(L.design(dd, model, *params)[names]).mean() / 1000)
            ax.plot(grid_t, curve, color=color, lw=2.5, ls=ls,
                    label="Fitted model (M1)")
        ax.axvline(params[0], color="#9a9994", lw=1.2, ls=":", label="Balance point (Tc)")
        ax.text(params[0], ax.get_ylim()[1], f" Tc = {params[0]:.0f} °C", va="top", fontsize=13, color=INK2)
        ax.set_title(ZN[z], loc="left", color=INK)
        ax.set_xlabel("Daily mean temperature (°C)")
        ax.set_ylabel("Daily peak load (GW)")  # each zone has its own scale
        grid(ax)
    axes[0].legend(frameon=False, fontsize=12, loc="upper left", bbox_to_anchor=(0, 0.92), markerscale=3)
    fig.text(0.01, 0.005, "Points: days 2015–2025, outages and spring-2020 lockdown excluded. Line: M1 fit, calendar "
             "effects averaged out. Tc: cooling balance point. Data: NYISO, NOAA GHCNh.",
             fontsize=12, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "load_temp.png", dpi=220, facecolor="white")
    plt.close(fig)


# 3) Cooling sensitivity over time ---------------------------------------------------
def fig_sens_time():
    s = pd.read_csv(RES / "load_sensitivity_over_time.csv")
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for z in ["K", "J", "C"]:
        d = s[s.zone == z]
        y, hw = d.cooling_sensitivity_pct_of_summer_peak, d.cooling_sensitivity_pct_ci95_halfwidth
        ax.fill_between(d.center_year, y - hw, y + hw, color=ZC[z], alpha=0.15, lw=0,
                        label="95% CI (Newey–West)" if z == "K" else None)
        ax.plot(d.center_year, y, color=ZC[z], lw=2.5, marker="o", ms=5)
        ax.annotate(ZN[z], (d.center_year.iloc[-1], y.iloc[-1]), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=14)
    ax.set_xlim(2003, 2029)
    ax.set_xticks(range(2005, 2025, 5))
    ax.set_ylabel("% of mean summer daily peak per °C")
    from matplotlib.patches import Patch
    ax.legend(handles=[plt.Line2D([], [], color=INK2, lw=2.5, marker="o", ms=5, label="Estimate (one 5-year window)"),
                       Patch(color=INK2, alpha=0.2, lw=0, label="Shading: 95% CI (Newey–West)")],
              frameon=False, fontsize=12, loc="center left", bbox_to_anchor=(0.0, 0.56))
    ax.set_xlabel("Center year of 5-year window")
    grid(ax)
    fig.text(0.01, 0.005, "Model M1 refit in rolling 5-year windows, each plotted at its center year.",
             fontsize=12, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "sens_time.png", dpi=220, facecolor="white")
    plt.close(fig)


# 4) Projections ------------------------------------------------------------------------
def fig_projections():
    p = pd.read_csv(RES / "projections_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.7))  # same aspect as the box on the slide
    ax = axes[0]
    for z in ["K", "J", "C"]:
        d = p[(p.zone == z) & (p.model == "M5")]
        ax.fill_between(d.warming_c, d.peak_1in10_change_pct_lo, d.peak_1in10_change_pct_hi,
                        color=ZC[z], alpha=0.15, lw=0)
        ax.plot(d.warming_c, d.peak_1in10_change_pct, color=ZC[z], lw=2.5, marker="o", ms=6)
        last = d.iloc[-1]
        ax.annotate(f"{NM[z]} +{last.peak_1in10_change_pct:.0f}%", (3, last.peak_1in10_change_pct),
                    xytext=(8, 0), textcoords="offset points", va="center", fontsize=13, color=ZC[z])
    tr = p[(p.zone == "J") & (p.model == "M5")]
    ax.plot(tr.warming_c, tr.transformer_capacity_change_pct, color=INK2, lw=2, ls=":")
    ax.annotate("Transformer\ncapacity −2%", (3, -0.68 * 3), xytext=(8, -2), textcoords="offset points",
                va="top", ha="left", fontsize=12, color=INK2)
    ax.set_ylim(-7, 19)
    ax.set_yticks([0, 5, 10, 15])
    ax.axhline(0, color="#9a9994", lw=1)
    ax.set_title("1-in-10-year peak load", loc="left")
    ax.set_ylabel("Change from today (%)")
    ax.set_xlim(-0.15, 4.6)

    ax = axes[1]
    for z in ["C", "J", "K"]:
        d = p[(p.zone == z) & (p.model == "M5")]
        ax.fill_between(d.warming_c, d.days_above_today_1in10_lo, d.days_above_today_1in10_hi,
                        color=ZC[z], alpha=0.15, lw=0)
        ax.plot(d.warming_c, d.days_above_today_1in10, color=ZC[z], lw=2.5, marker="o", ms=6)
        last = d.iloc[-1]
        dy = {"C": 7, "J": -6, "K": 0}[z]   # C and J end close together
        ax.annotate(f"{NM[z]} {last.days_above_today_1in10:.1f}", (3, last.days_above_today_1in10),
                    xytext=(8, dy), textcoords="offset points", va="center", fontsize=13, color=ZC[z])
    ax.set_title("Days above today's 1-in-10 peak", loc="left")
    ax.set_ylabel("Days per year")
    ax.set_xlim(-0.15, 4.6)
    for ax in axes:
        ax.set_xticks([0, 1, 2, 3], ["0 (today)", "+1", "+2", "+3"])
        ax.set_xlabel("Warming added to past weather (°C)")
        grid(ax)
    fig.text(0.01, 0.005, "Lines: model M5, today's grid; past weather (2005–2025; C: 2002–2025) warmed at constant RH.\n"
             "Shading: 95% range of 1,000 coefficient draws. Dotted: substation transformer capacity (−0.68%/°C).",
             fontsize=11, color=INK2)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.savefig(OUT / "projections.png", dpi=220, facecolor="white")
    plt.close(fig)


# 5) Summer peak increase per 1 C, year by year ---------------------------------------
def fig_summer_per_c():
    p = pd.read_csv(RES / "summer_peak_per_c.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.1))
    for ax, z in zip(axes, ["J", "K", "C"]):
        m5 = p[(p.zone == z) & (p.model == "M5")]
        m1 = p[(p.zone == z) & (p.model == "M1")]
        y = m5.summer_peak_increase_mw_per_c
        ax.errorbar(m5.year, y, yerr=[y - m5.summer_peak_increase_mw_per_c_lo,
                                      m5.summer_peak_increase_mw_per_c_hi - y],
                    fmt="o", ms=6, color=ZC[z], ecolor=ZC[z], elinewidth=1.3, capsize=0,
                    label="M5, one dot per summer")
        ax.plot(m1.year, m1.summer_peak_increase_mw_per_c, color=INK2, ls="--", lw=1.8,
                label="M1 (straight line)")
        ax.set_ylim(0, m5.summer_peak_increase_mw_per_c_hi.max() * 1.3)
        ax.set_xticks(range(2005, 2026, 10))
        ax.set_title(f"{ZN[z]}\n+{y.median():,.0f} MW/°C ({m5.summer_peak_increase_pct_per_c.median():.1f}% of summer peak)",
                     loc="left", color=INK, fontsize=15)
        ax.set_xlabel("Summer (weather year)")
        ax.set_ylabel("Peak increase per °C (MW)")
        grid(ax)
    h, l = axes[0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color=INK2, lw=1.3))
    l.append("Whiskers: 95% range, 1,000 draws")
    axes[0].legend(h, l, frameon=False, fontsize=12, loc="lower left")
    fig.text(0.01, 0.005, "Each dot: that summer's peak (highest June–August day) with its weather 1 °C warmer, minus the peak "
             "with its actual weather; today's grid, constant RH. Titles: M5 median.", fontsize=12, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "summer_per_c.png", dpi=220, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    fig_climate()
    fig_sens_time()
    fig_projections()
    fig_summer_per_c()
    fig_load_temp()
    print("done", sorted(p.name for p in OUT.iterdir()))
