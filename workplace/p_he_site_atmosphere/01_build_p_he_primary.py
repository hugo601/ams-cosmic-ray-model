"""Build equal-weight common-day AMS primaries and verify their integrals."""
import calendar
import hashlib
from importlib.metadata import version
import json
import tempfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from numpy.polynomial.legendre import leggauss

from primary import AnnualPrimary, NUCLEI, RESULTS, ROOT, YEARS, conservative_parameters


WIDE = ROOT / "independent_research_2026-11-08/data/high_energy/ams_wide.csv"
DAILY = {name: ROOT / f"data/raw/ams_{name}_daily.csv" for name in NUCLEI}
KEY = ["date", "rmin_GV", "rmax_GV"]
JR_UNIT = "nuclei m^-2 s^-1 sr^-1 GV^-1"
PRIMARY_CONTEXT = "top-of-atmosphere primary; detector altitude, zenith and atmosphere inapplicable"


def daily_table(name):
    unit = " m^-2sr^-1s^-1GV^-1"
    columns = {"date YYYY-MM-DD": "date", "rigidity_min GV": "rmin_GV",
               "rigidity_max GV": "rmax_GV", f"{name}_flux{unit}": "JR",
               f"{name}_flux_error_statistical{unit}": "stat",
               f"{name}_flux_error_timedependent{unit}": "td",
               f"{name}_flux_error_systematic_total{unit}": "sys"}
    f = pd.read_csv(DAILY[name], usecols=list(columns)).rename(columns=columns)
    f["date"] = pd.to_datetime(f.date, format="%Y-%m-%d")
    assert f.date.notna().all() and not f.duplicated(KEY).any()
    # Missing bins are absent from these local products. Fail on malformed rows.
    assert np.isfinite(f.drop(columns="date")).all().all()
    assert (f.rmin_GV > 0).all() and (f.rmax_GV > f.rmin_GV).all()
    assert (f.JR > 0).all() and (f[["stat", "td", "sys"]] >= 0).all().all()
    assert (f.sys >= f.td).all(), "TD component larger than total systematic"
    f["ti"] = np.sqrt((f.sys - f.td) * (f.sys + f.td))
    return f


def aggregate_daily():
    daily = {name: daily_table(name) for name in NUCLEI}
    p, he = daily["proton"], daily["helium"]
    days = pd.DatetimeIndex(p.date.unique()).intersection(he.date.unique()).sort_values()
    joint = p[KEY].merge(he[KEY], on=KEY, validate="one_to_one")
    grids = {name: f[KEY[1:]].drop_duplicates() for name, f in daily.items()}
    he_min = he.rmin_GV.min()
    pd.testing.assert_frame_equal(grids["proton"].query("rmin_GV >= @he_min").reset_index(drop=True),
                                  grids["helium"].reset_index(drop=True))
    # For a shared bin, both nuclei must have a measurement on the day. Below
    # He's threshold only require its date to be present in the daily product.
    low = p[(p.rmax_GV <= he_min) & p.date.isin(days)][KEY]
    allowed_keys = {"proton": pd.concat([low, joint], ignore_index=True), "helium": joint}
    daily_complete = {}
    rows = []
    for name, f in daily.items():
        counts = f.groupby("date").size()
        daily_complete[name] = counts[counts == len(grids[name])].index
        f = f.merge(allowed_keys[name], on=KEY, validate="one_to_one")
        for (y, lo, hi), group in f.groupby([f.date.dt.year, *KEY[1:]], sort=True):
            n = len(group)
            year_days = 365 + calendar.isleap(y)
            rows.append(dict(year=y, species=name, rmin_GV=lo, rmax_GV=hi,
                             mean_JR=group.JR.mean(), stat_JR=np.linalg.norm(group.stat) / n,
                             td_ind_JR=np.linalg.norm(group.td) / n, td_corr_JR=group.td.mean(),
                             ti_corr_JR=group.ti.mean(), n_days=n, calendar_days=year_days,
                             coverage_fraction=n/year_days, first_date=str(group.date.min().date()),
                             last_date=str(group.date.max().date()), boundary_year=y in (2011, 2019)))
    annual = pd.DataFrame(rows)
    all_complete = daily_complete["proton"].intersection(daily_complete["helium"])
    assert set(annual.year) == set(YEARS)
    coverage = []
    for y in YEARS:
        d = days[days.year == y]
        n_all = sum(all_complete.year == y)
        for s in NUCLEI:
            part = annual[(annual.year == y) & (annual.species == s)]
            assert len(part) == len(grids[s])
            coverage.append(dict(year=y, species=s, calendar_days=365 + calendar.isleap(y),
                                 first_joint_date=str(d.min().date()), last_joint_date=str(d.max().date()),
                                 joint_dates=len(d), joint_complete_dates=n_all,
                                 min_effective_days=part.n_days.min(), max_effective_days=part.n_days.max(),
                                 min_coverage_fraction=part.coverage_fraction.min(),
                                 max_coverage_fraction=part.coverage_fraction.max(), boundary_year=y in (2011, 2019)))
    return annual, pd.DataFrame(coverage)


def build_bins(annual, wide):
    fields = ["rmin_GV", "rmax_GV", "mean_JR", "stat_JR"]
    high = wide.rename(columns={"rmin": fields[0], "rmax": fields[1], "flux": fields[2], "stat": fields[3]})
    assert set(high.species) == set(NUCLEI)
    assert not ((high.rmin_GV < 100) & (high.rmax_GV > 100)).any()
    assert np.isfinite(high.drop(columns="species")).all().all()
    high = high.loc[high.rmin_GV >= 100]
    groups = []
    for (y, name), low in annual.groupby(["year", "species"]):
        h = high[high.species == name]
        n = NUCLEI[name]
        assert low.rmax_GV.max() == h.rmin_GV.min() == 100.
        assert h.rmax_GV.max() == n.rigidity_end
        for source, data in (("AMS_daily_joint", low), ("AMS_seven_year", h)):
            part = data.sort_values("rmin_GV")[fields].copy()
            part["year"], part["species"], part["source"] = y, name, source
            lo, hi, jr = (part[c].to_numpy() for c in fields[:3])
            assert (jr > 0).all() and (hi > lo).all()
            part["slope"], part["JR_left"] = conservative_parameters(lo, hi, jr)
            part["EN_low_GeV"], part["EN_high_GeV"] = n.energy_per_nucleon(lo), n.energy_per_nucleon(hi)
            part["integral_JR"] = jr * (hi - lo)
            part["mean_JEN"] = part.integral_JR / (part.EN_high_GeV - part.EN_low_GeV)
            part["mean_JEnucleus"] = part.mean_JEN / n.A
            groups.append(part)
    return pd.concat(groups, ignore_index=True)


def injection_grid():
    from MCEq import config
    from MCEq.misc import _eval_energy_cuts
    from particletools.tables import PYTHIAParticleData

    path = ROOT / "data/mceq" / config.mceq_db_fname
    with h5py.File(path, "r") as database:
        centers = database["common"].attrs["e_grid"]
    _, _, cuts = _eval_energy_cuts(centers, config.e_min, config.e_max)
    pdg = PYTHIAParticleData(use_cache=False)
    mass = (pdg.mass(2212) + pdg.mass(2112)) / 2
    en = centers[cuts] + mass
    return en[np.argmin(np.abs(en - 3.)):], mass


def check_and_sample(bins):
    en, mass = injection_grid()
    x, w = leggauss(64)
    grids, anchors, static_shapes = [], {}, {}
    errors = []
    hand = {}
    for y in YEARS:
        annual = AnnualPrimary(y, measured_bins=bins)
        for s, c in annual.curves.items():
            n = c.nucleus
            part = bins[(bins.year == y) & (bins.species == s)]
            low, high = part.EN_low_GeV.to_numpy(), part.EN_high_GeV.to_numpy()
            bandwidth = high - low
            nodes = low[:, None] + bandwidth[:, None] * (x + 1) / 2
            # Independent integration in E_N evaluates the exact function handed
            # to the cascade, including the Jacobian and the fitted bin shape.
            integ = (c.per_nucleon_energy(nodes) @ (w / 2)) * bandwidth
            bins.loc[part.index, "integral_JEN"] = integ
            frac = np.abs(integ / part.integral_JR.to_numpy() - 1)
            errors.extend(frac.tolist())
            assert np.max(frac) < 1e-12
            # Also verify the differential and bin-integrated forms of the
            # He-4 superposition rule directly against crflux's Z*A convention.
            nucleus_average = part.integral_JR.to_numpy() / (n.A * bandwidth)
            np.testing.assert_allclose(part.mean_JEN, n.A * nucleus_average, rtol=1e-14)
            r = np.geomspace(100.00001, n.rigidity_end * 1e2, 199)
            sample = c.per_nucleon_energy(n.energy_per_nucleon(r))
            if s in static_shapes:
                np.testing.assert_array_equal(sample, static_shapes[s])
            static_shapes[s] = sample
            anchors[s] = {"Z": n.Z, "A": n.A, "mass_GeV": n.mass, "H3a_id": n.corsika_id,
                          "rigidity_end_GV": n.rigidity_end, "H3a_scale": c.tail_scale}
            np.testing.assert_allclose(c.per_nucleon_energy(c.e_end), c.h3a_per_nucleon_energy([c.e_end])[0]
                                       * c.tail_scale, rtol=1e-14)
            if s == "helium" and y == 2017:
                row = part.iloc[0]
                assert (row.rmin_GV, row.rmax_GV) == (1.71, 1.92)
                hand = {"R1_GV": row.rmin_GV, "R2_GV": row.rmax_GV,
                        "EN1_GeV": low[0], "EN2_GeV": high[0], "mean_JR": row.mean_JR,
                        "mean_JEN": row.mean_JEN, "mean_JR_deltaR": row.integral_JR,
                        "mean_JEN_deltaEN": row.mean_JEN * bandwidth[0], "quadrature_JEN_dEN": integ[0]}
        p, neutron = annual.nucleon_flux(en)
        p_only, unused_neutron = annual.nucleon_flux(en, include_helium=False)
        he = annual.curves["helium"].per_nucleon_energy(en)
        np.testing.assert_array_equal(unused_neutron, np.zeros_like(p))
        np.testing.assert_allclose(neutron, 8 * (he/4), rtol=1e-14, atol=0)
        np.testing.assert_allclose(p, p_only + 8 * (he/4), rtol=1e-14, atol=0)
        np.testing.assert_allclose(p + neutron, p_only + 4 * he, rtol=1e-14, atol=0)
        grids.append(pd.DataFrame({"year": y, "EN_GeV": en, "proton_JEN": p_only, "helium_JEN": he,
                                   "p_flux": p, "n_flux": neutron, "energy_axis": "total energy per nucleon",
                                   "flux_unit": "m^-2 s^-1 sr^-1 (GeV/n)^-1", "model_context": PRIMARY_CONTEXT}))
    return pd.concat(grids), anchors, mass, max(errors), hand


def main():
    versions = {d: version(d) for d in ["MCEq", "crflux"]}
    assert versions == {"MCEq": "1.4.2", "crflux": "2.1.0"}, versions
    wide = pd.read_csv(WIDE, float_precision="round_trip")
    print(f"Wide table header and first five rows:\n{wide.head(5).to_string(index=False)}", flush=True)
    print(f"Species {wide.species.unique().tolist()}; R in GV; J_R in {JR_UNIT}.")
    annual, coverage = aggregate_daily()
    bins = build_bins(annual, wide)
    RESULTS.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=RESULTS) as d:
        # particletools opens an anonymous scratch file at import time.
        previous_temp = tempfile.tempdir
        try:
            tempfile.tempdir = d
            grid, anchors, mass, err, hand = check_and_sample(bins)
        finally:
            tempfile.tempdir = previous_temp
        meta = {"versions": versions, "sha256_inputs": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in [*DAILY.values(), WIDE]},
            "species": anchors, "input_units": JR_UNIT,
            "dates": "Intersection of available dates in both species. In overlapping bins require a valid row for both species on that date. Below 1.71 GV use available p on joint dates. No imputations. Coverage denominator is the full calendar year.",
            "uncertainty": "stat: independent days; TD: independent and fully correlated scenarios; TI: mean of sqrt(total_systematic^2 - TD^2), fully correlated between days. No published joint covariance; TI and TD not double counted.",
            "reconstruction": "Within each bin J_R = JR_left*(R/rmin)^slope, normalized to observed mean times bin width. Slopes from neighboring log means vs log geometric centers, fitted separately on either side of 100 GV. Finite one-sided bin jumps allowed. Above upper edge match H3a nucleus_flux at the edge in differential E_nucleus; use unaltered scaled H3a shape. Below measured threshold this injection is zero.",
            "time_dependence": "100 GV and above shared AMS seven-year rows and fixed H3a tail for all annual inputs. Not annual TeV measurements.",
            "primary_context": PRIMARY_CONTEXT, "injection_energy": "total E_N in GeV per nucleon",
            "nucleon_mass_offset_used_by_MCEq_GeV": mass, "minimal_primary_energy_setting_GeV": 3.0,
            "first_injected_EN_GeV": grid.EN_GeV.min(), "last_injected_EN_GeV": grid.EN_GeV.max(),
            "grid_units": "proton_JEN and helium_JEN are nuclei, p_flux and n_flux are equivalent nucleons; per m² s sr and GeV/n",
            "MCEq_units": "crflux.p_and_n_flux returns (proton fraction, equivalent p, equivalent n) per m². MCEq.core.MCEqRun.set_primary_model multiplies each intensity by 1e-4 exactly once when filling _phi0.",
            "integral_quadrature": "64-point Gauss-Legendre integrated independently in E_N on every daily/retained wide bin",
            "measured_bin_instances": len(bins), "max_integral_relative_error": err, "helium_2017_lowest": hand}
        for name, frame in (("p_he_annual_rigidity", annual), ("coverage_summary", coverage),
                            ("p_he_measured_bins", bins), ("p_he_primary_grid", grid)):
            if name in ("p_he_annual_rigidity", "p_he_measured_bins"):
                frame["rigidity_unit"], frame["rigidity_flux_unit"] = "GV", JR_UNIT
            if name != "p_he_primary_grid":
                frame["model_context"] = PRIMARY_CONTEXT
            frame.to_csv(Path(d) / f"{name}.csv", index=False, float_format="%.17g")
        (Path(d) / "primary_checks.json").write_text(json.dumps(meta, indent=2) + "\n")
        for file in Path(d).iterdir():
            file.replace(RESULTS / file.name)
    print("2017 He, 1.71–1.92 GV (nuclei per m² s sr)\n" + json.dumps(hand, indent=2))
    print(f"PASS Step 1: {len(bins)} measured-bin instances, max relative error {err:.3g}.")


if __name__ == "__main__":
    main()
