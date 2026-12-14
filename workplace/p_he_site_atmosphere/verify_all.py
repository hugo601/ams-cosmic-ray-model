"""Independently audit the frozen inputs, published tables and factorial contrasts."""
import calendar
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / "results"
YEARS = list(range(2011, 2020))
CHANNELS = ["mu", "numu", "nue"]
SITES = ["JUNO", "Kamioka"]
ANGLES = [0, 30, 60]
ENERGY = "secondary_kinetic_GeV"
SITE_KEY = ["site", "theta_deg", "species", ENERGY]
COUPLING_LIMIT_PP = 1.0  # chosen before the site solves, in percentage points
PINS = {
    "data/raw/ams_proton_daily.csv": "e13b7654b5381afb1549816e60b75e31bd02d56c0e0a6d62a3f572364666ce22",
    "data/raw/ams_helium_daily.csv": "03e0b497f071d946cfffd2973f5ea478f8b2dae4b1c77d5c8ec53e6b0632e011",
    "independent_research_2026-11-08/data/high_energy/ams_wide.csv": "ee51f6eeff7fa05da18aca7422125f87e711cd13550993a841734ba155265ed6",
    "workplace/ams_three_way_comparison/results/primary_grid.csv": "b137f77e8539a03b5fa215ba6ae271da29aca52911b002c5dc90a7e6dc457bd0",
    "workplace/ams_three_way_comparison/cascade/lepton_comparison.csv": "346246baf1369d91e8647245d920c2dbcb6f5862b29e0d72374ccb68e9888d86",
    "data/mceq/mceq_db_lext_dpm193_v142.h5": "247f40203436c69431db4d393316940636badb2c231f68d51870fb49bf476946",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(name):
    return pd.read_csv(RESULTS / (name + ".csv"), float_precision="round_trip")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def near(actual, expected, rtol=2e-12, atol=0.0):
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)


def rectangle(frame, axes):
    keys = list(axes)
    expected = pd.MultiIndex.from_product(axes.values(), names=keys).sort_values()
    actual = pd.MultiIndex.from_frame(frame[keys]).sort_values()
    require(actual.equals(expected), f"Missing, unexpected or duplicate keys: {keys}")


def finite(frame):
    require(not frame.isna().any().any(), "Blank field or NaN")
    require(np.isfinite(frame.select_dtypes("number")).all().all(), "NaN or Inf")


def frozen_inputs():
    for name, expected in PINS.items():
        require(digest(ROOT / name) == expected, f"Input fingerprint changed: {name}")
    for package, expected in [("MCEq", "1.4.2"), ("crflux", "2.1.0")]:
        require(version(package) == expected, f"Unexpected {package} version")
    return f"{len(PINS)} SHA-256 fingerprints; MCEq 1.4.2, crflux 2.1.0"


def common_days():
    annual = read("p_he_annual_rigidity")
    coverage = read("coverage_summary")
    raw = {}
    for species in ("proton", "helium"):
        frame = pd.read_csv(ROOT / f"data/raw/ams_{species}_daily.csv").iloc[:, :7].copy()
        frame.columns = ["date", "rmin_GV", "rmax_GV", "flux", "stat", "td", "sys"]
        valid = np.isfinite(frame.iloc[:, 1:]).all(axis=1) & (frame.flux > 0)
        valid &= (frame[["stat", "td", "sys"]] >= 0).all(axis=1)
        raw[species] = frame.loc[valid]
    common = set(raw["proton"].date) & set(raw["helium"].date)
    complete = set(common)
    for source in raw.values():
        bin_count = len(source[["rmin_GV", "rmax_GV"]].drop_duplicates())
        day_counts = source.groupby("date").size()
        complete &= set(day_counts.index[day_counts == bin_count])
    rectangle(coverage, {"year": YEARS, "species": ["proton", "helium"]})
    for row in coverage.itertuples():
        sampled = sorted(d for d in common if int(d[:4]) == row.year)
        require((row.joint_dates, row.joint_complete_dates, row.first_joint_date, row.last_joint_date)
                == (len(sampled), len(complete.intersection(sampled)), sampled[0], sampled[-1]),
                "Common/complete date count or boundary")
    row_key = ["date", "rmin_GV", "rmax_GV"]
    common_bins = raw["proton"][row_key].merge(raw["helium"][row_key], validate="one_to_one")
    keys = ["year", "rmin_GV", "rmax_GV"]
    for species, frame in raw.items():
        matched = frame.merge(common_bins, on=row_key, validate="one_to_one")
        if species == "proton":
            subthreshold = frame[(frame.rmax_GV <= 1.71) & frame.date.isin(common)]
            matched = pd.concat([matched, subthreshold], ignore_index=True)
        matched["year"] = matched.date.str[:4].astype(int)
        matched["ti"] = np.sqrt(np.maximum(matched.sys**2 - matched.td**2, 0.0))
        matched["stat2"], matched["td2"] = matched.stat**2, matched.td**2
        groups = matched.groupby(keys)
        observed = annual[annual.species == species].set_index(keys).sort_index()
        counts = groups.size()
        require(observed.index.equals(counts.index), f"{species} annual bin keys")
        np.testing.assert_array_equal(observed.n_days, counts)
        near(observed.mean_JR, groups.flux.mean())
        near(observed.stat_JR, np.sqrt(groups.stat2.sum()) / counts)
        near(observed.td_ind_JR, np.sqrt(groups.td2.sum()) / counts)
        near(observed.td_corr_JR, groups.td.mean())
        near(observed.ti_corr_JR, groups.ti.mean())
        np.testing.assert_array_equal(observed.first_date, groups.date.min())
        np.testing.assert_array_equal(observed.last_date, groups.date.max())
        denominator = [365 + calendar.isleap(year) for year in counts.index.get_level_values("year")]
        near(observed.coverage_fraction, counts / denominator)
    return f"{len(common)} common dates, {len(annual)} species/year/bin means and uncertainties"


def conserved_bins():
    from primary import AnnualPrimary

    bins = read("p_he_measured_bins")
    grid = read("p_he_primary_grid")
    annual = read("p_he_annual_rigidity")
    wide = pd.read_csv(ROOT / "independent_research_2026-11-08/data/high_energy/ams_wide.csv")
    x, w = np.polynomial.legendre.leggauss(32)
    worst = 0.
    for year in YEARS:
        model = AnnualPrimary(year)
        sample = grid[grid.year == year]
        require(len(sample) > 0, "Missing primary grid")
        for species, (z, a, mass) in {"proton": (1, 1, .93827208816),
                                      "helium": (2, 4, 3.7273794066)}.items():
            part = bins[(bins.year == year) & (bins.species == species)].sort_values("rmin_GV")
            lo, hi = part.rmin_GV.to_numpy(), part.rmax_GV.to_numpy()
            daily = annual[(annual.year == year) & (annual.species == species)].sort_values("rmin_GV")
            high = wide[(wide.species == species) & (wide.rmin >= 100)].sort_values("rmin")
            near(lo, np.r_[daily.rmin_GV, high.rmin])
            near(hi, np.r_[daily.rmax_GV, high.rmax])
            near(part.mean_JR, np.r_[daily.mean_JR, high.flux])
            e0, e1 = np.hypot(z * lo, mass) / a, np.hypot(z * hi, mass) / a
            near(part.EN_low_GeV, e0)
            near(part.EN_high_GeV, e1)
            half = (e1 - e0) / 2
            en = e0[:, None] + half[:, None] * (x + 1)
            integrated = half * (model.curves[species].per_nucleon_energy(en) @ w)
            target = part.mean_JR * (hi - lo)
            worst = max(worst, float(np.max(np.abs(integrated / target - 1))))
            near(part.mean_JEN * (e1 - e0), target, rtol=1e-12)
            near(sample[species + "_JEN"], model.curves[species].per_nucleon_energy(sample.EN_GeV))
        near(sample.p_flux, sample.proton_JEN + 2 * sample.helium_JEN)
        near(sample.n_flux, 2 * sample.helium_JEN)
        p, n = model.nucleon_flux(sample.EN_GeV)
        near(p, sample.p_flux)
        near(n, sample.n_flux)
    require(worst < 1.e-12, f"Integral relative error {worst}")
    return f"{len(bins)} measured year/bins; independent quadrature max relative error {worst:.3g}; He p/n OK"


def energy_nodes():
    # Thirty native kinetic-energy bin centres strictly inside [0.1, 100] GeV.
    native = np.sort(read("baseline_flux")[ENERGY].unique())
    near(native, 10.**np.arange(-.95, 2., .1))
    return native


def baseline():
    flux, ratios, scaled = (read(name) for name in
                            ["baseline_flux", "baseline_ratios", "baseline_linearity"])
    nodes = energy_nodes()
    axes = {"year": YEARS, "species": CHANNELS, ENERGY: nodes}
    for frame in [flux, ratios]:
        rectangle(frame, axes)
        finite(frame)
    rectangle(scaled, {"species": CHANNELS, ENERGY: nodes})
    finite(scaled)
    ordered = ["species", ENERGY]
    ref = flux[flux.year == 2017].set_index(ordered)
    idx = pd.MultiIndex.from_frame(flux[ordered])
    ratios = ratios.set_index(list(axes)).loc[pd.MultiIndex.from_frame(flux[list(axes)])]
    for comp in ("p", "p_he"):
        values = flux[comp + "_flux"].to_numpy()
        require(min(values) > 0, "Nonpositive secondary")
        near(ratios[comp + "_ratio_to_2017"], values / ref.loc[idx, comp + "_flux"].to_numpy())
    near(scaled.p_he_flux, ref.loc[pd.MultiIndex.from_frame(scaled[ordered]), "p_he_flux"])
    linear_err = float(abs(scaled.p_he_1p2_flux / scaled.p_he_flux / 1.2 - 1.).max())
    require(linear_err < 1.e-10, "1.2x closure tolerance")
    old = pd.read_csv(ROOT / "workplace/ams_three_way_comparison/cascade/lepton_comparison.csv",
                      float_precision="round_trip").set_index(list(axes)).sort_index()
    near(flux.set_index(list(axes)).sort_index().h3a_all_flux, old.h3a_all_flux, rtol=2e-10)
    replay = read("baseline_proton_regression")
    rectangle(replay, axes)
    replay = replay.set_index(list(axes)).sort_index()
    near(replay.archived_m2_flux, old.m2_flux)
    near(replay.replay_m2_flux, old.m2_flux, rtol=2e-10)
    near(replay.p_flux, flux.set_index(list(axes)).sort_index().p_flux)
    mu = ref.loc["mu"]
    for energy in (8.913, 28.184):
        point = mu.iloc[np.argmin(abs(mu.index - energy))]
        require(abs(point.p_he_flux - point.h3a_all_flux) < abs(point.p_flux - point.h3a_all_flux),
                f"Composition comparison at {energy} GeV")
    return f"{len(flux)} archived M2 and H3a comparisons; 1.2x closure {linear_err:.3g} ({len(scaled)} points); composition OK"


def profiles():
    probe = json.loads((RESULTS / "site_profile_probe.json").read_text())
    coords = {"JUNO": (22.12, 112.52), "Kamioka": (36.43, 137.31)}
    for name, (lat, lon) in coords.items():
        near([probe["sites"][name]["latitude_deg_n"], probe["sites"][name]["longitude_deg_e"]], [lat, lon])
    records = pd.DataFrame(probe["profiles"])
    rectangle(records, {"site": SITES, "month": range(1, 13)})
    require(probe["observation_height_m"] == 0 and probe["local_solar_hour"] == 12, "Site height/hour")
    vertical = []
    for row in records.itertuples():
        near([row.f107, row.f107a, row.ap], [150., 150., 4.])
        depths = [row.slant_depth_g_cm2_by_theta[str(theta)] for theta in ANGLES]
        require(0 < depths[0] < depths[1] < depths[2], "Slant depth ordering")
        vertical.append(depths[0])
    require(len(set(vertical)) == 24, "Duplicate vertical profiles")
    return "24 site-month profiles, explicit coordinates, local noon, 0 m; 72 slant depths"


def factorial():
    solar, atm, groups = (read("site_" + suffix) for suffix in
                          ["solar_only", "atm_only", "2x2_coupling"])
    base_axes = dict(zip(SITE_KEY, [SITES, ANGLES, CHANNELS, energy_nodes()], strict=True))
    for frame, years, months in [(solar, YEARS, [4]), (atm, [2017], range(1, 13)),
                                 (groups, [2014, 2017], [1, 7])]:
        finite(frame)
        rectangle(frame, {**base_axes, "year": years, "month": months})
        require((frame.ref_year == 2017).all() and (frame.ref_month == 4).all(), "Reference controls")
        require((frame.flux > 0).all(), "Nonpositive site flux")
        near(frame.integrated_depth_g_cm2, frame.slant_depth_g_cm2)
        require((frame.observation_height_m == 0).all() and (frame.atmosphere == "NRLMSISE-00").all(),
                "Unexpected site atmosphere/height")
    reference = solar[solar.year == 2017].set_index(SITE_KEY).flux
    for frame, delta in [(solar, "delta_solar_pct"), (atm, "delta_atm_pct"), (groups, "delta_joint_pct")]:
        ref = reference.loc[pd.MultiIndex.from_frame(frame[SITE_KEY])].to_numpy()
        near(frame.ref_flux, ref)
        near(frame[delta], 100 * (frame.flux / ref - 1), atol=3e-11)
    for frame, col, axis in [(solar, "solar", "year"), (atm, "atm", "month")]:
        delta = "delta_" + col + "_pct"
        values = frame.groupby(SITE_KEY)[delta]
        near(frame[col + "_amplitude_pct"], values.transform("max") - values.transform("min"), atol=3e-11)
        matches = frame.set_index(SITE_KEY + [axis])
        factors = matches.loc[pd.MultiIndex.from_frame(groups[SITE_KEY + [axis]]), delta]
        near(groups[delta], factors, atol=3e-11)
    near(groups.additive_pct, groups.delta_solar_pct + groups.delta_atm_pct, atol=3e-11)
    near(groups.coupling_pp, groups.delta_joint_pct - groups.additive_pct, atol=3e-11)
    peak = float(groups.coupling_pp.abs().max())
    require(peak < COUPLING_LIMIT_PP, f"Coupling {peak} exceeds {COUPLING_LIMIT_PP} pp")
    return f"{len(solar)}/{len(atm)}/{len(groups)} complete A/B/C rows; max |coupling| {peak:.6g} pp < {COUPLING_LIMIT_PP} pp"


def amplitude_audit():
    amp = read("site_amplitudes")
    cross = read("site_crossovers")
    solar, atm = read("site_solar_only"), read("site_atm_only")
    rectangle(amp, dict(zip(SITE_KEY, [SITES, ANGLES, CHANNELS, energy_nodes()], strict=True)))
    finite(amp)
    finite(cross)
    ix = pd.MultiIndex.from_frame(amp[SITE_KEY])
    a = solar[solar.year == 2014].set_index(SITE_KEY).loc[ix]
    january = atm[atm.month == 1].set_index(SITE_KEY).loc[ix]
    july = atm[atm.month == 7].set_index(SITE_KEY).loc[ix]
    near(amp.solar_2014_vs_2017_pct, a.delta_solar_pct)
    near(amp.solar_amplitude_pct, a.solar_amplitude_pct)
    near(amp.atm_amplitude_pct, january.atm_amplitude_pct)
    near(amp.july_vs_january_pct, 100 * (july.flux / january.flux - 1), atol=3e-11)
    expected_count = 0
    for key, data in amp.groupby(SITE_KEY[:-1]):
        data = data.sort_values(ENERGY)
        diff = (data.solar_amplitude_pct - data.atm_amplitude_pct).to_numpy()
        e = data[ENERGY].to_numpy()
        intervals = np.flatnonzero(diff[:-1] * diff[1:] < 0)
        tab = cross[(cross.site == key[0]) & (cross.theta_deg == key[1]) & (cross.species == key[2])]
        for i in intervals:
            match = tab[(tab.energy_low_GeV == e[i]) & (tab.energy_high_GeV == e[i+1])]
            require(len(match) == 1, "Missing or repeated crossover")
            log_e = np.interp(0., sorted(diff[i:i+2]), np.log(e[i:i+2])[np.argsort(diff[i:i+2])])
            near(match.energy_log_interp_GeV, np.exp(log_e))
        exact = e[diff == 0]
        near(tab.loc[tab.energy_low_GeV == tab.energy_high_GeV, "energy_log_interp_GeV"], exact)
        expected_count += len(intervals) + len(exact)
    require(expected_count == len(cross), "Unexpected crossover rows")
    return f"{len(amp)} amplitude comparisons; {len(cross)} bracketed crossings"


def physical_predictions():
    """Report sign tests explicitly, including any energy or angular exceptions."""
    amp = read("site_amplitudes")
    high_mu = amp[(amp.species == "mu") & (amp[ENERGY] >= 30) & (amp[ENERGY] <= 100)]
    lo = amp[amp[ENERGY] == amp[ENERGY].min()]
    hi = amp[amp[ENERGY] == amp[ENERGY].max()]
    trials = {"mu_July_above_January_30_to_100_GeV": (high_mu, high_mu.july_vs_january_pct > 0),
              "solar_amplitude_larger_at_lowest_node": (lo, lo.solar_amplitude_pct > lo.atm_amplitude_pct),
              "atmosphere_amplitude_larger_at_highest_node": (hi, hi.atm_amplitude_pct > hi.solar_amplitude_pct)}
    observations = {}
    for name, (sample, condition) in trials.items():
        count = int(condition.sum())
        status = "SUPPORTED" if count == len(sample) else ("MIXED" if count else "UNSUPPORTED")
        observations[name] = {
            "status": status, "matching": count, "tested": len(sample),
            "exceptions": sample.loc[~condition, SITE_KEY + ["july_vs_january_pct", "solar_amplitude_pct",
                                                              "atm_amplitude_pct"]].to_dict(orient="records")}
        print(f"{status}  {name}  {count}/{len(sample)}", flush=True)
    return observations


def figures():
    stems = ["01_p_he_vs_proton_vs_h3a_2017", "02_p_he_annual_ratios_to_2017",
             "03_site_seasonal_variation", "04_solar_vs_atmosphere_amplitude", "05_2x2_coupling_residual"]
    for stem in stems:
        with Image.open(HERE / "figures" / (stem + ".png")) as im:
            require(min(im.size) >= 900, f"Undersized {stem}")
            im.verify()
    return "5 readable PNG figures"


def provenance():
    primary = json.loads((RESULTS / "primary_checks.json").read_text())
    standard = json.loads((RESULTS / "baseline_checks.json").read_text())
    for inputs in (primary["sha256_inputs"], standard["sha256"]):
        for name, recorded in inputs.items():
            require(PINS[name] == recorded, f"Run-time hash disagrees for {name}")
    require(primary["versions"] == {"MCEq": "1.4.2", "crflux": "2.1.0"}, "Primary software")
    controls = standard["controls"]
    require((controls["interaction"], controls["atmosphere"], controls["zenith_deg"],
             controls["observation_height_m"]) == ("SIBYLL2.3D", "CORSIKA/BK_USStd", 0, 0), "Baseline controls")
    return "input hashes at build and audit agree; primary, model and baseline controls recorded"


def write_json(name, content):
    path = RESULTS / (name + ".json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


if __name__ == "__main__":
    checks = {}
    for name, check in [("inputs", frozen_inputs), ("common_days", common_days),
                        ("bin_integrals_and_He", conserved_bins), ("standard_atmosphere", baseline),
                        ("site_profiles", profiles), ("site_factorial", factorial),
                        ("amplitudes_and_crossovers", amplitude_audit), ("figures", figures),
                        ("provenance", provenance)]:
        try:
            result = check()
            checks[name] = {"status": "PASS", "detail": result}
        except Exception as exc:
            checks[name] = {"status": "FAIL", "detail": f"{type(exc).__name__}: {exc}"}
        print(f"{checks[name]['status']}  {name}  {checks[name]['detail']}", flush=True)
    success = all(item["status"] == "PASS" for item in checks.values())
    report = {"status": "PASS" if success else "FAIL", "status_scope": "numerical and reproducibility checks",
              "checks": checks}
    if checks["amplitudes_and_crossovers"]["status"] == "PASS":
        report["physical_predictions"] = physical_predictions()
    write_json("verification", report)
    if not success:
        raise SystemExit(1)
    metadata = {"software": {p: version(p) for p in ("MCEq", "crflux", "numpy", "scipy", "pandas", "matplotlib")},
                "python": platform.python_version(), "sha256_inputs": PINS,
                "coupling_absolute_limit_pp": COUPLING_LIMIT_PP,
                "reference": {"year": 2017, "month": 4, "altitude_m": 0},
                "primary": json.loads((RESULTS / "primary_checks.json").read_text()),
                "baseline": json.loads((RESULTS / "baseline_checks.json").read_text()),
                "site": json.loads((RESULTS / "site_profile_probe.json").read_text())}
    files = sorted([*HERE.glob("*.py"), HERE / "run_all.sh", *RESULTS.glob("*.csv"),
                    *(HERE / "figures").glob("*.png")])
    metadata["sha256_scripts_tables_figures"] = {p.relative_to(HERE).as_posix(): digest(p) for p in files}
    write_json("metadata", metadata)
    print("PASS  ALL numerical and reproducibility checks", flush=True)
