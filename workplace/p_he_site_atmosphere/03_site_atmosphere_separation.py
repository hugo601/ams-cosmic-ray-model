"""Factor annual primary spectra and monthly atmosphere profiles at two sea-level sites."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from cascade import FIGURES, SECONDARIES, YEARS, make_run, secondary_grid, solve_annual
from probe_site_atmosphere import (
    ANGLES, HEIGHT_M, REF_MONTH, REF_YEAR, RESULTS, SITES, main as probe, site_profile,
)


KEYS = ["site", "theta_deg", "species", "secondary_kinetic_GeV"]
SPECIFICATIONS = {
    "model": "MCEq 1.4.2 / SIBYLL2.3D (1D)", "atmosphere": "NRLMSISE-00",
    "primary": "AMS annual p+He", "observation_height_m": HEIGHT_M,
    "secondary_energy_definition": "secondary kinetic energy in GeV",
    "flux_unit": "cm^-2 s^-1 sr^-1 GeV^-1",
    "ref_year": REF_YEAR, "ref_month": REF_MONTH,
}
_run = None


def prepare_worker():
    global _run
    _run = make_run()


def solve_site_angle(case):
    """22 unique year-month combinations: 9 in April + 11 other months + 2 joint cases."""
    site, theta = case
    run = _run
    grid = secondary_grid(run)
    month_results = []
    profile_log = json.loads((RESULTS / "site_profile_probe.json").read_text())
    depths = {(x["site"], x["month"]): x["slant_depth_g_cm2_by_theta"][str(theta)]
              for x in profile_log["profiles"]}
    for month in range(1, 13):
        model = site_profile(site, month)
        run.set_density_model(model)
        run.set_theta_deg(theta)
        assert (run.density_model is model and model.theta_deg == theta
                and model.geom.h_obs == HEIGHT_M * 100)
        np.testing.assert_allclose(model.max_X, depths[site, month], rtol=1.e-12)
        if month == REF_MONTH:
            years = YEARS
        elif month in (1, 7):
            years = (2014, REF_YEAR)
        else:
            years = (REF_YEAR,)
        for year in years:
            fluxes = solve_annual(run, year, exact_depth=True)
            integrated_depth = run.integration_path[1].sum()
            np.testing.assert_allclose(integrated_depth, model.max_X, rtol=2e-12)
            for species, flux in fluxes.items():
                month_results.append(pd.DataFrame({
                    "site": site, "theta_deg": theta, "species": species,
                    "secondary_kinetic_GeV": grid, "year": year, "month": month,
                    "flux": flux, "slant_depth_g_cm2": model.max_X,
                    "integrated_depth_g_cm2": integrated_depth,
                }))
    print(f"PASS direct site solves: {site}, theta={theta} deg, 22 primary/profile pairs", flush=True)
    return pd.concat(month_results, ignore_index=True)


def annotate(frame):
    return frame.assign(latitude_deg_n=frame.site.map({s: p[0] for s, p in SITES.items()}),
                        longitude_deg_e=frame.site.map({s: p[1] for s, p in SITES.items()}),
                        **SPECIFICATIONS)


def effect_tables(raw):
    reference = raw.query("year == @REF_YEAR and month == @REF_MONTH")[KEYS + ["flux"]]
    raw = raw.merge(reference.rename(columns={"flux": "ref_flux"}), on=KEYS, validate="many_to_one")
    raw["delta_pct"] = 100 * (raw.flux / raw.ref_flux - 1)
    solar = raw.query("month == @REF_MONTH").rename(columns={"delta_pct": "delta_solar_pct"}).copy()
    atmosphere = raw.query("year == @REF_YEAR").rename(columns={"delta_pct": "delta_atm_pct"}).copy()
    joint = raw.query("year in [2014, 2017] and month in [1, 7]").rename(
        columns={"delta_pct": "delta_joint_pct"})
    joint = joint.merge(solar[KEYS + ["year", "delta_solar_pct"]], on=KEYS + ["year"],
                        validate="many_to_one").merge(atmosphere[KEYS + ["month", "delta_atm_pct"]],
                                                      on=KEYS + ["month"], validate="many_to_one")
    joint["additive_pct"] = joint.delta_solar_pct + joint.delta_atm_pct
    joint["coupling_pp"] = joint.delta_joint_pct - joint.additive_pct
    for table, col, tag in ((solar, "delta_solar_pct", "solar"), (atmosphere, "delta_atm_pct", "atm")):
        by_energy = table.groupby(KEYS)[col]
        table[f"{tag}_amplitude_pct"] = by_energy.transform("max") - by_energy.transform("min")

    amp = solar.query("year == 2014")[KEYS + ["solar_amplitude_pct", "delta_solar_pct"]].rename(
        columns={"delta_solar_pct": "solar_2014_vs_2017_pct"})
    jan = atmosphere.query("month == 1")[KEYS + ["atm_amplitude_pct", "flux"]]
    july = atmosphere.query("month == 7")[KEYS + ["flux"]]
    amp = amp.merge(jan.rename(columns={"flux": "jan_flux"}), on=KEYS, validate="one_to_one")
    amp = amp.merge(july.rename(columns={"flux": "july_flux"}), on=KEYS, validate="one_to_one")
    amp["july_vs_january_pct"] = 100 * (amp.july_flux / amp.jan_flux - 1)
    return tuple(annotate(t).sort_values(KEYS + [v for v in ("year", "month") if v in t])
                 for t in (solar, atmosphere, joint, amp))


def amplitude_crossings(amp):
    """All crossings, retaining brackets; interpolate (A_solar-A_atm) linearly in log energy."""
    columns = KEYS[:3] + ["energy_low_GeV", "energy_high_GeV", "energy_log_interp_GeV",
                          "dominant_below", "dominant_above"]
    rows = []
    for (site, angle, species), group in amp.groupby(KEYS[:3]):
        energy = group.secondary_kinetic_GeV.to_numpy()
        diff = (group.solar_amplitude_pct - group.atm_amplitude_pct).to_numpy()
        for i in range(len(diff) - 1):
            if diff[i] * diff[i + 1] < 0:
                t = diff[i] / (diff[i] - diff[i + 1])
                crossing = np.exp(np.log(energy[i]) + t * np.log(energy[i + 1] / energy[i]))
                sides = ("solar", "atmosphere") if diff[i] > 0 else ("atmosphere", "solar")
                rows.append([site, angle, species, energy[i], energy[i+1], crossing, *sides])
        for i in np.flatnonzero(diff == 0):
            side = lambda j: ("outside" if j < 0 or j >= len(diff) else
                              ("solar" if diff[j] > 0 else "atmosphere" if diff[j] < 0 else "equal"))
            rows.append([site, angle, species, energy[i], energy[i], energy[i], side(i-1), side(i+1)])
    return annotate(pd.DataFrame(rows, columns=columns))


def physical_summary(amp, joint, crosses):
    cases = []
    for (site, theta, species), g in amp.groupby(KEYS[:3]):
        high = g[g.secondary_kinetic_GeV >= 30]
        lo, hi = g.iloc[0], g.iloc[-1]
        mask = (crosses.site == site) & (crosses.theta_deg == theta) & (crosses.species == species)
        cases.append({
            "site": site, "theta_deg": int(theta), "species": species,
            "low_node_GeV": lo.secondary_kinetic_GeV, "high_node_GeV": hi.secondary_kinetic_GeV,
            "solar_dominates_low_node": bool(lo.solar_amplitude_pct > lo.atm_amplitude_pct),
            "atmosphere_dominates_high_node": bool(hi.solar_amplitude_pct < hi.atm_amplitude_pct),
            "high_band_GeV": high.secondary_kinetic_GeV.tolist(),
            "july_vs_january_high_band_pct": high.july_vs_january_pct.tolist(),
            "crossings_GeV": crosses.loc[mask, "energy_log_interp_GeV"].tolist(),
        })
    extreme = joint.loc[joint.coupling_pp.abs().idxmax()]
    return {
        "effect_definition": "100*(Phi/Phi(2017,April)-1); both peak-to-trough amplitudes use this denominator.",
        "coupling_definition": "delta_joint_pct - delta_solar_pct - delta_atm_pct, in percentage points",
        "maximum_abs_coupling_pp": abs(extreme.coupling_pp),
        "maximum_coupling_row": extreme.to_dict(),
        "physics": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 7),
                        help="number of independent MCEq processes (default: 3)")
    args = parser.parse_args()
    probe()
    # The longest slant paths take the most solver steps; run those early.
    cases = [(site, angle) for angle in reversed(ANGLES) for site in SITES]
    if args.workers == 1:
        prepare_worker()
        data = list(map(solve_site_angle, cases))
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=prepare_worker) as pool:
            data = list(pool.map(solve_site_angle, cases))
    raw = pd.concat(data, ignore_index=True)
    assert len(raw) == 22 * len(cases) * len(SECONDARIES) * raw.secondary_kinetic_GeV.nunique()
    assert not raw.duplicated(KEYS + ["year", "month"]).any()
    solar, atmosphere, joint, amp = effect_tables(raw)
    crosses = amplitude_crossings(amp)
    summary = physical_summary(amp, joint, crosses)
    from site_figures import plot_site_results
    with TemporaryDirectory(prefix=".site-tables-", dir=RESULTS.parent) as tmp:
        stage = Path(tmp)
        for name, table in (("site_solar_only", solar), ("site_atm_only", atmosphere),
                            ("site_2x2_coupling", joint), ("site_amplitudes", amp), ("site_crossovers", crosses)):
            assert np.isfinite(table.select_dtypes("number")).all().all() and not table.isna().any().any()
            table.to_csv(stage / (name + ".csv"), index=False, float_format="%.17g")
        (stage / "site_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        plot_site_results(atmosphere, amp, joint, stage)
        FIGURES.mkdir(exist_ok=True)
        for path in sorted(stage.iterdir()):
            folder = FIGURES if path.suffix == ".png" else RESULTS
            path.replace(folder / path.name)
    print(f"Maximum absolute coupling = {summary['maximum_abs_coupling_pp']:.8g} percentage points. "
          f"Amplitude crossings in sampled range = {len(crosses)}.", flush=True)


if __name__ == "__main__":
    # Keep process sockets and font caches in the deliverable tree on standalone runs.
    with TemporaryDirectory(prefix=".site-run-", dir=RESULTS.parent) as scratch:
        os.environ.setdefault("MPLCONFIGDIR", scratch)
        os.environ["TMPDIR"] = scratch
        main()
