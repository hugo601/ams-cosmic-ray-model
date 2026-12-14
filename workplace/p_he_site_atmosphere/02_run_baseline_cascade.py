"""Run annual baseline cascades and replay historical input at identical nodes."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
# run_all.sh supplies its private scratch directory. For standalone runs give
# matplotlib an equally local, disposable font cache.
_plot_scratch = TemporaryDirectory(prefix=".mpl-", dir=HERE) if "MPLCONFIGDIR" not in os.environ else None
if _plot_scratch is not None:
    os.environ["MPLCONFIGDIR"] = _plot_scratch.name

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from MCEq import config
from cascade import (FIGURES, REFERENCE, RESULTS, ROOT, SECONDARIES, YEARS, file_hash,
                     injection_grid, make_run, secondary_grid, solve_annual, solve_h3a,
                     solve_nucleons)


OLD = ROOT / "workplace/ams_three_way_comparison"
OLD_PRIMARY = OLD / "results/primary_grid.csv"
OLD_CASCADE = OLD / "cascade/lepton_comparison.csv"
KEY = ["species", "secondary_kinetic_GeV"]
SITE = dict(interaction="SIBYLL2.3D", atmosphere="CORSIKA/BK_USStd", zenith_deg=0,
            observation_height_m=0, secondary_energy="kinetic_GeV",
            flux_unit="cm^-2 s^-1 sr^-1 GeV^-1")
PANEL = {"mu": r"$\mu^++\mu^-$", "numu": r"$\nu_\mu+\bar\nu_\mu$",
         "nue": r"$\nu_e+\bar\nu_e$"}
CONDITIONS = r"1D MCEq  ·  SIBYLL2.3D  ·  CORSIKA/BK_USStd  ·  $\theta=0^\circ$  ·  $h=0$ m"


def surface_endpoint(run):
    ground = float(run.density_model.max_X)
    endpoint = float(config.X_start + np.sum(run.integration_path[1]))
    return {"nominal_ground_g_cm2": ground, "archived_euler_endpoint_g_cm2": endpoint,
            "endpoint_minus_ground_g_cm2": endpoint - ground,
            "sampling": "MCEq default final Euler step for all standard-atmosphere models"}


def replay_m2(run, archived, year):
    group = archived.loc[archived.year == year].sort_values("total_energy_GeV")
    nodes = group.total_energy_GeV.to_numpy()
    intensity = group.m2_JE.to_numpy()
    if (np.diff(nodes) <= 0.).any():
        raise ValueError("Repeated energy in archive")

    def evaluate(energy):
        # The old CSV also contains measurement/plot nodes between injection nodes.
        right = np.minimum(np.searchsorted(nodes, energy), len(nodes) - 1)
        left = np.maximum(right - 1, 0)
        idx = np.where(abs(energy - nodes[left]) < abs(energy - nodes[right]), left, right)
        np.testing.assert_allclose(nodes[idx], energy, rtol=2.e-12, atol=0.)
        return intensity[idx], np.zeros_like(energy)

    return solve_nucleons(run, evaluate)


def plot_composition(data, path):
    models = [("p_flux", "AMS p", "#A6522D", "--"), ("p_he_flux", "AMS p + He", "#00796D", "-"),
              ("h3a_p_he_flux", "H3a p + He", "#536BA3", "-."),
              ("h3a_all_flux", "H3a all nuclei", "#2D3035", ":")]
    fig, axes = plt.subplots(2, 3, figsize=(11.6, 6.2), sharex=True,
                             gridspec_kw={"height_ratios": [1.65, 1]})
    fig.subplots_adjust(left=.085, right=.985, bottom=.12, top=.76, hspace=.12, wspace=.26)
    for col, species in enumerate(SECONDARIES):
        g = data[(data.year == REFERENCE) & (data.species == species)]
        for key, label, color, style in models:
            axes[0, col].loglog(g.secondary_kinetic_GeV, g[key], lw=2, color=color,
                                ls=style, label=label)
            if key != "h3a_all_flux":
                axes[1, col].semilogx(g.secondary_kinetic_GeV, g[key] / g.h3a_all_flux,
                                       lw=1.9, color=color, ls=style)
        axes[0, col].set_title(PANEL[species], fontsize=13)
        axes[1, col].axhline(1, lw=1, color=models[-1][2], ls=":")
        axes[1, col].set_xlabel(r"Secondary kinetic energy $T$ [GeV]")
    axes[0, 0].set_ylabel(r"$\Phi$ [cm$^{-2}$ s$^{-1}$ sr$^{-1}$ GeV$^{-1}$]")
    axes[1, 0].set_ylabel(r"$\Phi$ / H3a all nuclei")
    fig.suptitle("Primary composition and surface lepton intensities", x=.085, y=.985,
                 ha="left", fontsize=17, fontweight="bold")
    fig.text(.086, .91, "2017 common-day AMS spectra   |   " + CONDITIONS, fontsize=10)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper left",
               bbox_to_anchor=(.08, .901), ncol=4, frameon=False)
    for ax in axes.flat:
        ax.grid(which="major", color="#d8dddf", lw=.65)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=260, facecolor="white")
    plt.close(fig)


def plot_ratios(data, path):
    colors = ["#475783", "#6482AA", "#9C708C", "#9D3C42", "#BF640B",
              "#7C7866", "#24282A", "#327C69", "#399AA7"]
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.35), sharey=True)
    fig.subplots_adjust(left=.08, right=.982, bottom=.17, top=.66, wspace=.15)
    for ax, (species, name) in zip(axes, PANEL.items(), strict=True):
        for year, color in zip(YEARS, colors, strict=True):
            g = data[(data.year == year) & (data.species == species)]
            focus = year in (2014, 2015, 2017)
            ax.semilogx(g.secondary_kinetic_GeV, g.p_he_change_vs_2017_pct, label=str(year),
                        color=color, ls="--" if year == 2017 else "-",
                        lw=2.1 if focus else 1.15, zorder=3 if focus else 2)
        ax.set_title(name, fontsize=13)
        ax.set_xlabel(r"Secondary kinetic energy $T$ [GeV]")
        ax.grid(which="major", color="#d8dddf", lw=.65)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(r"$100(\Phi_y/\Phi_{2017}-1)$ [%]")
    fig.suptitle("Annual changes from the 2017 p + He reference", x=.08, y=.99,
                 ha="left", fontsize=17, fontweight="bold")
    fig.text(.081, .875, "Common observation days   |   " + CONDITIONS, fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", ncol=9,
               bbox_to_anchor=(.075, .855), frameon=False, columnspacing=1.05, handlelength=1.8)
    fig.savefig(path, dpi=260, facecolor="white")
    plt.close(fig)


def main():
    run = make_run()
    t = secondary_grid(run)
    archived_primary = pd.read_csv(OLD_PRIMARY, float_precision="round_trip")
    archived_flux = pd.read_csv(OLD_CASCADE, float_precision="round_trip")
    h3a = {comp: solve_h3a(run, comp) for comp in ("p", "p_he", "all")}
    annual, regression = [], []
    for year in YEARS:
        print(f"Baseline {year}: p, p + He, archived M2 proton control", flush=True)
        current = {comp: solve_annual(run, year, comp) for comp in ("p", "p_he")}
        old = replay_m2(run, archived_primary, year)
        for species in SECONDARIES:
            tbl = pd.DataFrame({"year": year, "species": species, "secondary_kinetic_GeV": t,
                                **{comp + "_flux": s[species] for comp, s in current.items()},
                                **{"h3a_" + comp + "_flux": s[species] for comp, s in h3a.items()}})
            annual.append(tbl)
            ref = archived_flux[(archived_flux.year == year) &
                                (archived_flux.species == species)].sort_values(KEY[1])
            np.testing.assert_allclose(t, ref.secondary_kinetic_GeV, rtol=2.e-14, atol=0.)
            np.testing.assert_allclose(old[species], ref.m2_flux, rtol=2.e-10, atol=0.)
            np.testing.assert_allclose(h3a["all"][species], ref.h3a_all_flux, rtol=2.e-10, atol=0.)
            np.testing.assert_allclose(h3a["p"][species], ref.m3_flux, rtol=2.e-10, atol=0.)
            regression.append(pd.DataFrame({"year": year, "species": species,
                "secondary_kinetic_GeV": t, "replay_m2_flux": old[species],
                "archived_m2_flux": ref.m2_flux.to_numpy(), "p_flux": current["p"][species],
                "p_vs_archived_m2_pct": 100 * (current["p"][species] / ref.m2_flux.to_numpy() - 1)}))

    absolute = pd.concat(annual, ignore_index=True)
    replay = pd.concat(regression, ignore_index=True)
    ref = absolute[absolute.year == REFERENCE].set_index(KEY)
    ratios = absolute[["year", *KEY]].copy()
    for comp in ("p", "p_he"):
        col = comp + "_flux"
        ratio = absolute[col].to_numpy() / ref.loc[pd.MultiIndex.from_frame(absolute[KEY]), col].to_numpy()
        ratios[comp + "_ratio_to_2017"] = ratio
        ratios[comp + "_change_vs_2017_pct"] = 100. * (ratio - 1.)

    scaled = solve_annual(run, REFERENCE, scale=1.2)
    lin = pd.concat([pd.DataFrame({"year": REFERENCE, "species": s, "secondary_kinetic_GeV": t,
                     "p_he_flux": ref.loc[s].p_he_flux.to_numpy(), "p_he_1p2_flux": scaled[s]})
                     for s in SECONDARIES], ignore_index=True)
    lin["scale_ratio"] = lin.p_he_1p2_flux / lin.p_he_flux
    lin_err = float(np.max(abs(lin.scale_ratio / 1.2 - 1)))
    if lin_err >= 1.e-10:
        raise ValueError(f"Linearity relative error: {lin_err:.4e}")
    replay_err = float(np.max(abs(replay.replay_m2_flux / replay.archived_m2_flux - 1.)))
    mu_ref = ref.loc["mu"]
    sample = []
    for target in (8.913, 28.184):
        row = mu_ref.iloc[np.argmin(abs(mu_ref.index - target))]
        p_diff = 100 * (row.p_flux / row.h3a_all_flux - 1)
        both_diff = 100 * (row.p_he_flux / row.h3a_all_flux - 1)
        if not abs(both_diff) < abs(p_diff):
            raise ValueError(f"Adding helium did not improve the 2017 comparison at {row.name}")
        # Linear superposition separates p and He spectral discrepancies. All other
        # controls (cascade, axes, atmosphere, geometry) are identical.
        p_d = 100 * (row.p_flux - row.h3a_p_flux) / row.h3a_p_he_flux
        he_d = 100 * ((row.p_he_flux - row.p_flux) -
                      (row.h3a_p_he_flux - row.h3a_p_flux)) / row.h3a_p_he_flux
        both_d = 100 * (row.p_he_flux / row.h3a_p_he_flux - 1)
        np.testing.assert_allclose(p_d + he_d, both_d, rtol=0., atol=1.e-12)
        sample.append(dict(T_mu_GeV=float(row.name), p_vs_h3a_all_pct=p_diff,
                           p_he_vs_h3a_all_pct=both_diff, p_he_vs_h3a_p_he_pct=both_d,
                           p_contribution_to_light_difference_pp=p_d,
                           he_contribution_to_light_difference_pp=he_d))
    native = injection_grid(run)
    info = {"controls": SITE, "secondary_channels": SECONDARIES, "solver": config.kernel_config,
            "surface_endpoint": surface_endpoint(run),
            "primary_energy": "total GeV/n", "minimal_primary_energy_setting_GeV": 3,
            "injected_node_range_GeV_per_nucleon": [float(native[0]), float(native[-1])],
            "injected_node_count": len(native), "secondary_node_count": len(t),
            "database": str((config.data_dir / config.mceq_db_fname).relative_to(ROOT)),
            "sha256": {str(p.relative_to(ROOT)): file_hash(p) for p in
                       (config.data_dir / config.mceq_db_fname, OLD_PRIMARY, OLD_CASCADE)},
            "reference_year": REFERENCE, "linearity_max_relative_error": lin_err,
            "replay_m2_max_relative_error": replay_err, "replay_cells": len(replay),
            "new_vs_archived_p_max_abs_pct": float(abs(replay.p_vs_archived_m2_pct).max()),
            "2017_muon_check": sample,
            "regression": "M2 archived nodes replayed for all years, secondary channels and energies. "
                          "New proton baseline uses common-day, bin-conserving inputs. Its physical "
                          "offset from the old global fit is retained in baseline_proton_regression.csv."}
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=HERE) as tmp:
        tmp = Path(tmp)
        for name, table in (("baseline_flux", absolute), ("baseline_ratios", ratios),
                            ("baseline_proton_regression", replay), ("baseline_linearity", lin)):
            table.assign(**SITE).to_csv(tmp / (name + ".csv"), index=False, float_format="%.17g")
        (tmp / "baseline_checks.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n")
        plot_composition(absolute, tmp / "01_p_he_vs_proton_vs_h3a_2017.png")
        plot_ratios(ratios, tmp / "02_p_he_annual_ratios_to_2017.png")
        for item in tmp.iterdir():
            item.replace((FIGURES if item.suffix == ".png" else RESULTS) / item.name)
    print(f"PASS  {len(lin)} linearity ratios, max relative error {lin_err:.3e}", flush=True)
    print(f"PASS  {len(replay)} archived M2 regression cells, max relative error {replay_err:.3e}")
    for row in sample:
        print("PASS  {T_mu_GeV:.3f} GeV: p {p_vs_h3a_all_pct:+.3f}%, "
              "p+He {p_he_vs_h3a_all_pct:+.3f}% vs full H3a".format(**row))


if __name__ == "__main__":
    main()
