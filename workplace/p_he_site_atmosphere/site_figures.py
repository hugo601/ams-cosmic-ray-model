"""Figures 03–05 for the two-site separation."""

import calendar
from itertools import product

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from probe_site_atmosphere import ANGLES, SITES


COLORS = ["#00748a", "#ba500e", "#6d5390", "#344553"]
LABEL = {"mu": r"$\mu^+ + \mu^-$", "numu": r"$\nu_\mu + \bar\nu_\mu$",
         "nue": r"$\nu_e + \bar\nu_e$"}
CAPTION = "1D MCEq 1.4.2 / SIBYLL2.3D   ·   NRLMSISE-00, local solar noon   ·   sea level (0 m)   ·   AMS p + He"
ENERGY_LABEL = "Secondary kinetic energy [GeV]"


def axes_frame(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(color="#8c999e")
    ax.grid(which="major", axis="both", lw=.5, color="#d8dfe1", alpha=.8)
    ax.set_axisbelow(True)


def panel_title(ax, title):
    ax.set_title(title, fontsize=11, fontweight="semibold", loc="left", pad=6)


def figure_header(fig, title, subtitle):
    fig.text(.075, .975, title, va="top", fontsize=18, fontweight="semibold")
    fig.text(.075, .922, subtitle, va="top", fontsize=10, color="#334e56")
    fig.text(.075, .019, CAPTION, fontsize=9, color="#435a60")


def seasonal_plot(atmosphere, output):
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 7.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=.075, right=.982, bottom=.13, top=.745, wspace=.16, hspace=.34)
    figure_header(fig, "Seasonal variation of the surface muon flux",
                  "2017 primary spectrum held fixed. Each month uses its nominal NRLMSISE-00 day; April is the reference.")
    data = atmosphere[atmosphere.species == "mu"]
    grid = np.unique(data.secondary_kinetic_GeV)
    chosen = [grid[np.argmin(abs(np.log(grid / target)))] for target in (.9, 8.9, 35.5, 89.1)]
    for (i, site), (j, theta) in product(enumerate(SITES), enumerate(ANGLES)):
        ax = axes[i, j]
        axes_frame(ax)
        ax.axhline(0, color="#5a666c", lw=.85)
        panel_title(ax, f"{site}  ·  {theta}°")
        case = data[(data.site == site) & (data.theta_deg == theta)]
        for en, color in zip(chosen, COLORS, strict=True):
            group = case[case.secondary_kinetic_GeV == en].sort_values("month")
            ax.plot(group.month, group.delta_atm_pct, color=color, lw=1.8, marker="o", ms=2.8)
        ax.set_xticks([1, 4, 7, 10, 12], [calendar.month_abbr[m] for m in (1, 4, 7, 10, 12)])
        ax.set_xlim(.8, 12.2)
        if j == 0:
            ax.set_ylabel("Change vs April [%]")
    handles = [Line2D([], [], color=c, lw=2, marker="o", ms=4, label=f"{e:.2f} GeV")
               for e, c in zip(chosen, COLORS, strict=True)]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.067, .881), ncol=4,
               frameon=False, title="Muon kinetic energy", alignment="left", columnspacing=2)
    fig.savefig(output, dpi=220, facecolor="white")
    plt.close(fig)


def energy_plot(amp, joint, output, coupling):
    fig, axes = plt.subplots(3, 2, figsize=(11, 10), sharex=True, sharey="row")
    fig.subplots_adjust(left=.095, right=.976, bottom=.10, top=.79, hspace=.32, wspace=.13)
    if coupling:
        figure_header(fig, "Residual of the additive flux prediction",
                      "Direct joint variation minus the sum of the primary-only and atmosphere-only changes; April 2017 baseline.")
        comparisons = [("January 2014", "-"), ("July 2014", "--")]
    else:
        figure_header(fig, "Annual primary variation and atmospheric seasonality",
                      "Peak-to-trough flux ranges across nine observed-year spectra or twelve atmospheric profiles, relative to April 2017.")
        comparisons = [("Annual primary (Apr. air)", "-"), ("Atmosphere (2017 primary)", "--")]
    handles = [Line2D([], [], c=c, lw=2, label=f"{angle}°") for angle, c in zip(ANGLES, COLORS)]
    handles.extend(Line2D([], [], c="#344553", lw=1.8, ls=s, label=l) for l, s in comparisons)
    if coupling:
        handles.append(Line2D([], [], c="#778185", lw=1, ls=":", label="2017 controls = 0"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.067, .882), ncol=len(handles),
               frameon=False, columnspacing=1.35, handlelength=2.0)
    for i, species in enumerate(LABEL):
        for j, site in enumerate(SITES):
            ax = axes[i, j]
            axes_frame(ax)
            panel_title(ax, f"{site}   ·   {LABEL[species]}")
            ax.set_xscale("log")
            ax.set_xlim(.1, 100)
            ax.set_xticks([.1, 1., 10., 100.], ["0.1", "1", "10", "100"])
            if coupling:
                ax.axhline(0, color="#778185", lw=1, ls=":")
            else:
                species_amp = amp[amp.species == species]
                if (species_amp[["solar_amplitude_pct", "atm_amplitude_pct"]] <= 0).any().any():
                    ax.set_yscale("symlog", linthresh=1e-4)
                else:
                    ax.set_yscale("log")
                ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
            for angle, color in zip(ANGLES, COLORS):
                if coupling:
                    case = joint[(joint.species == species) & (joint.site == site)
                                 & (joint.theta_deg == angle) & (joint.year == 2014)]
                    for month, style in ((1, "-"), (7, "--")):
                        subset = case[case.month == month]
                        ax.plot(subset.secondary_kinetic_GeV, subset.coupling_pp, lw=1.65,
                                ls=style, c=color)
                else:
                    case = amp[(amp.species == species) & (amp.site == site) & (amp.theta_deg == angle)]
                    for col, style in (("solar_amplitude_pct", "-"), ("atm_amplitude_pct", "--")):
                        ax.plot(case.secondary_kinetic_GeV, case[col], lw=1.65, ls=style, c=color)
            if j == 0:
                ax.set_ylabel("Residual [percentage points]" if coupling else "Peak-to-trough [%]")
            if i == 2:
                ax.set_xlabel(ENERGY_LABEL)
    fig.savefig(output, dpi=220, facecolor="white")
    plt.close(fig)


def plot_site_results(atmosphere, amp, joint, figures):
    figures.mkdir(exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10,
                         "text.color": "#243840", "axes.labelcolor": "#243840",
                         "xtick.color": "#43565e", "ytick.color": "#43565e"}):
        seasonal_plot(atmosphere, figures / "03_site_seasonal_variation.png")
        energy_plot(amp, joint, figures / "04_solar_vs_atmosphere_amplitude.png", coupling=False)
        energy_plot(amp, joint, figures / "05_2x2_coupling_residual.png", coupling=True)
