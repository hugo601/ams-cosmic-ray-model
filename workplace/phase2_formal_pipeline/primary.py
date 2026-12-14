"""Annual AMS nuclei and conditional group scenarios in m^-2 s^-1 sr^-1."""
from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from crflux import models

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / "results"
BASE = ROOT / "workplace/p_he_site_atmosphere/results"
sys.path.insert(0, str(ROOT))
from workplace.p_he_site_atmosphere.primary import Nucleus, NUCLEI as LIGHT, conservative_parameters
from conservative_curve import ContinuousBins
from published_tables import archive

YEARS = tuple(range(2011, 2020))
CORE = ("proton", "helium", "carbon", "oxygen")
AUX = ("lithium", "beryllium", "boron", "nitrogen")
GROUPS = {"intermediate": 2814, "iron": 5426}
HEAVY_EXTRA = (*AUX, *GROUPS)
FULL = (*CORE, *HEAVY_EXTRA)
SCENARIOS = ("central", "low", "high")
H3A, GH = models.HillasGaisser2012("H3a"), models.GaisserHonda()
WIDE_LIGHT = ROOT / "independent_research_2026-11-08/data/high_energy/ams_wide.csv"
AMU_GEV, ELECTRON_GEV = 0.93149410242, 0.00051099895000
# Representative isotopes for elemental fluxes. Atomic masses from NIST.
ISOTOPES = {"carbon": (6, 12, 12.0), "oxygen": (8, 16, 15.99491461957),
            "lithium": (3, 7, 7.0160034366), "beryllium": (4, 9, 9.012183065),
            "boron": (5, 11, 11.00930536), "nitrogen": (7, 14, 14.00307400443)}
# 13 official AMS-02 published Z>8 heavy elements replacing H3a intermediate/iron groups.
HEAVY_ISOTOPES = {
    "F":  (9,  19, 18.99840316273),
    "Ne": (10, 20, 19.9924401762),
    "Na": (11, 23, 22.9897692820),
    "Mg": (12, 24, 23.985041697),
    "Al": (13, 27, 26.98153853),
    "Si": (14, 28, 27.97692653465),
    "P":  (15, 31, 30.97376199842),
    "S":  (16, 32, 31.9720711744),
    "Cl": (17, 35, 34.968852682),
    "Ar": (18, 40, 39.9623831237),
    "K":  (19, 39, 38.9637064864),
    "Ca": (20, 40, 39.962590863),
    "Fe": (26, 56, 55.93493633),
}
GROUP_ELEMENTS = {
    "intermediate": ("F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca"),
    "iron": ("Fe",),
}
NUCLEI = {**LIGHT, **{name: Nucleus(z, a, am * AMU_GEV - z * ELECTRON_GEV, 100*a+z, 3000.)
                      for name, (z, a, am) in ISOTOPES.items()}}


def read_csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def bartels_bins(species):
    path = ROOT / f"data/processed/ams_{species}_bartels_calendar_year.csv"
    names = {"rigidity_min_GV": "rmin_GV", "rigidity_max_GV": "rmax_GV", "flux_mean": "mean_JR",
             "error_stat": "stat_JR", "error_td_independent": "td_ind_JR",
             "error_td_correlated": "td_corr_JR", "error_ti_correlated": "ti_corr_JR",
             "represented_days": "represented_days", "year": "year", "coverage_fraction": "coverage_fraction",
             "error_total_td_correlated": "combined_JR"}
    table = read_csv(path).loc[:, list(names)].rename(columns=names)
    table = table[table.year.isin(YEARS)].assign(species=species, source="AMS_Bartels_calendar")
    return table


def wide_heavy(species):
    path = ROOT / f"data/raw/ams_{species}_time_averaged.csv"
    unit = " m^-2sr^-1s^-1GV^-1"
    names = {"rigidity_min GV": "rmin_GV", "rigidity_max GV": "rmax_GV",
             species + "_flux" + unit: "mean_JR",
             species + "_flux_error_statistical" + unit: "stat_JR",
             species + "_flux_error_systematic_total" + unit: "total_syst_JR"}
    data = read_csv(path).loc[:, list(names)].rename(columns=names)
    if ((data.rmin_GV < 60.3) & (data.rmax_GV > 60.3)).any():
        raise ValueError(f"Wide bin straddles 60.3 GV: {species}")
    return data[data.rmin_GV >= 60.3].assign(species=species, source="AMS_time_averaged_CO")


def aux_extension(low, oxygen, wide):
    """Oxygen proxy bracket from the measured ratio trend and a frozen-ratio alternative."""
    keys = ["year", "rmin_GV", "rmax_GV"]
    ratio = low.merge(oxygen, on=keys, suffixes=("", "_o"), validate="one_to_one")
    if not np.array_equal(ratio.represented_days, ratio.represented_days_o):
        raise ValueError("Proxy ratio requires matching Bartels support")
    fit = ratio[ratio.rmin_GV >= 20].copy()
    fit["weighted"] = fit.mean_JR * fit.represented_days
    fit["weighted_o"] = fit.mean_JR_o * fit.represented_days
    pooled = fit.groupby(["rmin_GV", "rmax_GV"])[["weighted", "weighted_o"]].sum().reset_index()
    x = np.log(np.sqrt(pooled.rmin_GV * pooled.rmax_GV) / 60.3)
    exponent, log_anchor = np.polyfit(x, np.log(pooled.weighted / pooled.weighted_o), 1)
    last = fit[fit.rmax_GV == 60.3]
    err_lo = (last.mean_JR - last.combined_JR) / (last.mean_JR_o + last.combined_JR_o)
    err_hi = (last.mean_JR + last.combined_JR) / (last.mean_JR_o - last.combined_JR_o)
    anchor = np.exp(log_anchor)
    scale = (60.3 / np.sqrt(last.rmin_GV * last.rmax_GV))**exponent
    anchor_lo = min(anchor, (err_lo * scale).min())
    anchor_hi = max(anchor, (err_hi * scale).max())
    # Integrate O's source-bin power law times the ratio in rigidity.
    nodes, wt = np.polynomial.legendre.leggauss(32)
    lo, hi = wide.rmin_GV.to_numpy(), wide.rmax_GV.to_numpy()
    s, left = conservative_parameters(lo, hi, wide.mean_JR.to_numpy())
    r = lo[:, None] + (hi-lo)[:, None] * (1+nodes) / 2
    o = left[:, None] * (r/lo[:, None])**s[:, None]
    trend = (r/60.3)**exponent
    central = o * anchor * trend
    lower = o * anchor_lo * np.minimum(trend, 1.)
    upper = o * anchor_hi * np.maximum(trend, 1.)
    extension = wide[["rmin_GV", "rmax_GV"]].copy()
    extension["mean_JR"] = central @ (wt/2)
    extension["low_factor"] = (lower @ (wt/2)) / extension.mean_JR
    extension["high_factor"] = (upper @ (wt/2)) / extension.mean_JR
    name = low.species.iloc[0]
    extension["source"], extension["species"] = "model_O_ratio", name
    params = dict(species=name, log_ratio_slope=exponent, anchor_ratio_60p3=anchor,
                  anchor_low=anchor_lo, anchor_high=anchor_hi, fitted_bins=len(pooled))
    return extension, params


def assemble_bins():
    fields = ["year", "species", "source", "rmin_GV", "rmax_GV", "mean_JR", "stat_JR",
              "slope", "JR_left"]
    light = read_csv(BASE / "p_he_measured_bins.csv")[fields].copy()
    join = ["year", "species", "rmin_GV", "rmax_GV"]
    stats = read_csv(BASE / "p_he_annual_rigidity.csv")[join + ["td_ind_JR", "td_corr_JR", "ti_corr_JR",
                                                               "n_days", "coverage_fraction"]]
    light = light.merge(stats.rename(columns={"n_days": "effective_days"}), on=join, how="left",
                        validate="one_to_one")
    high = read_csv(WIDE_LIGHT).rename(columns={"rmin":"rmin_GV", "rmax":"rmax_GV", "sys":"total_syst_JR"})
    light = light.merge(high[high.rmin_GV >= 100][["species","rmin_GV","rmax_GV","total_syst_JR"]],
                        on=["species","rmin_GV","rmax_GV"], how="left", validate="many_to_one")
    lows = {name: bartels_bins(name) for name in ISOTOPES}
    wides = {name: wide_heavy(name) for name in ("carbon","oxygen")}
    params = []
    for name in AUX:
        wides[name], fit = aux_extension(lows[name], lows["oxygen"], wides["oxygen"])
        params.append(fit)
        lows[name]["low_factor"] = 1 - lows[name].combined_JR/lows[name].mean_JR
        lows[name]["high_factor"] = 1 + lows[name].combined_JR/lows[name].mean_JR
    pieces = [light]
    for name in ISOTOPES:
        for year in YEARS:
            for part in (lows[name][lows[name].year == year], wides[name].assign(year=year)):
                part = part.sort_values("rmin_GV").copy()
                part["slope"], part["JR_left"] = conservative_parameters(
                    *(part[c].to_numpy() for c in ("rmin_GV","rmax_GV","mean_JR")))
                pieces.append(part)
    bins = pd.concat(pieces, ignore_index=True)
    for c in ("low_factor","high_factor"):
        bins[c] = bins[c].fillna(1.)
    if not ((bins.low_factor > 0) & (bins.low_factor <= 1) & (bins.high_factor >= 1)).all():
        raise ValueError("Invalid abundance envelope")
    bins["integral_JR"] = bins.mean_JR * (bins.rmax_GV - bins.rmin_GV)
    for name, part in bins.groupby("species"):
        n = NUCLEI[name]
        bins.loc[part.index, "EN_low_GeV"] = n.energy_per_nucleon(part.rmin_GV)
        bins.loc[part.index, "EN_high_GeV"] = n.energy_per_nucleon(part.rmax_GV)
    bins["mean_JEN"] = bins.integral_JR / (bins.EN_high_GeV-bins.EN_low_GeV)
    return bins.sort_values(["year","species","rmin_GV"]).reset_index(drop=True), pd.DataFrame(params)


@lru_cache(maxsize=1)
def load_bins():
    return read_csv(RESULTS / "primary_bins.csv")


class Spectrum:
    """One species, analytic one-sided evaluations, intensity in total E/n."""
    def __init__(self, name, bins, reconstruction, grid_mass, *, nucleus=None):
        self.nucleus = n = NUCLEI[name] if nucleus is None else nucleus
        if grid_mass is not None and name != "proton":
            self.nucleus = n = replace(n, mass=n.A*grid_mass)
        self.lo, self.hi, self.mean, self.slope, self.left = (
            bins[c].to_numpy() for c in ("rmin_GV","rmax_GV","mean_JR","slope","JR_left"))
        self.source = bins.source.to_numpy()
        self.factors = {s: bins[s + "_factor"].to_numpy() for s in ("low","high")}
        if (not np.array_equal(self.hi[:-1], self.lo[1:]) or self.hi[-1] != n.rigidity_end
                or np.any(self.mean <= 0)):
            raise ValueError(f"Invalid bins for {name}")
        self.e_start, self.e_end = n.energy_per_nucleon([self.lo[0],self.hi[-1]])
        join = self.hi[:-1][self.source[:-1] != self.source[1:]]
        self.smooth = None
        if reconstruction != "independent":
            self.smooth = ContinuousBins(self.lo,self.hi,self.mean,self.slope,self.left,
                                         **({"breaks":join} if reconstruction=="internal_only"
                                            else {"fixed_right":join}))
        self.tail_group = n.corsika_id if name in LIGHT else 1206
        self.tail_A = H3A.Z_A(self.tail_group)[1]
        jr_end = self.rigidity_value(-1, self.hi[-1])
        self.tail_scale = float(jr_end * n.dr_den(self.e_end, self.hi[-1])
                                / self.tail_shape(self.e_end).item())

    def rigidity_value(self, index, r):
        if self.smooth is not None:
            return self.smooth.value(index,r)
        return self.left[index] * (np.asarray(r)/self.lo[index])**self.slope[index]

    def rigidity_slope(self, index, r):
        if self.smooth is not None:
            return self.smooth.log_slope(index,r)
        return self.slope[index] + np.zeros_like(r, dtype=float)

    def tail_shape(self,en):
        # All heavy tails use only the SHAPE of the same CNO group in total E/n.
        return self.tail_A * H3A.nucleus_flux(self.tail_group, self.tail_A*np.asarray(en))

    def tail_jr(self, r):
        en = self.nucleus.energy_per_nucleon(r)
        return self.tail_scale*self.tail_shape(en)/self.nucleus.dr_den(en,r)

    def per_nucleon_energy(self, en, scenario="central"):
        en = np.asarray(en, dtype=float)
        result = np.zeros_like(en)
        in_bins = (en >= self.e_start) & (en <= self.e_end)
        r = np.clip(self.nucleus.rigidity(en[in_bins]),self.lo[0],self.hi[-1])
        ix = np.minimum(np.searchsorted(self.hi,r,side="right"), len(self.hi)-1)
        result[in_bins] = self.rigidity_value(ix,r) * self.nucleus.dr_den(en[in_bins],r)
        above = en > self.e_end
        result[above] = self.tail_scale*self.tail_shape(en[above])
        if scenario != "central":
            factor = self.factors[scenario]
            result[in_bins] *= factor[ix]
            result[above] *= factor[-1]
        return result


def group_flux(energy, group, scenario):
    """Historical H3a/Gaisser-Honda mass-group parameterization retained for cross-checks."""
    key = GROUPS[group]
    z,a = H3A.Z_A(key)
    h3a = a*H3A.nucleus_flux(key,a*energy)
    if scenario == "central":
        return z,a,h3a
    # GH is a low-energy parametrization. Preserve its flux at the chosen handoff.
    e_join = 1e4
    gh = a*GH.nucleus_flux(key,a*energy)
    gh_scale = (GH.nucleus_flux(key,a*e_join)/H3A.nucleus_flux(key,a*e_join)).item()
    gh = np.where(energy > e_join, gh_scale*h3a, gh)
    return z,a,(np.minimum if scenario == "low" else np.maximum)(gh,h3a)


class PublishedHeavyElement:
    """Official AMS-02 published Z>8 element spectrum with matched H3a group tail."""
    def __init__(self, element, reconstruction, grid_mass=None):
        self.element = element
        z, a, am = HEAVY_ISOTOPES[element]
        table = read_csv(archive(element))
        self.lo, self.hi, self.mean, self.stat, self.syst = table.iloc[:, [0, 1, 2, 3, 7]].to_numpy(dtype=float).T
        if not np.array_equal(self.hi[:-1], self.lo[1:]) or np.any(self.mean <= 0):
            raise ValueError(f"Invalid AMS published heavy bins for {element}")
        mass = a * grid_mass if grid_mass is not None else am * AMU_GEV - z * ELECTRON_GEV
        self.nucleus = n = Nucleus(z, a, mass, 100*a + z, float(self.hi[-1]))
        self.slope, self.left = conservative_parameters(self.lo, self.hi, self.mean)
        self.smooth = (None if reconstruction == "independent"
                       else ContinuousBins(self.lo, self.hi, self.mean, self.slope, self.left))
        combined = np.hypot(self.stat, self.syst)
        self.factors = {"low": 1. - combined / self.mean, "high": 1. + combined / self.mean}
        if not ((self.factors["low"] > 0) & (self.factors["low"] <= 1) & (self.factors["high"] >= 1)).all():
            raise ValueError(f"Invalid AMS uncertainty envelope for {element}")
        self.e_start, self.e_end = n.energy_per_nucleon([self.lo[0], self.hi[-1]])
        self.tail_group = GROUPS["iron"] if element == "Fe" else GROUPS["intermediate"]
        self.tail_A = H3A.Z_A(self.tail_group)[1]
        jr_end = self.rigidity_value(-1, self.hi[-1])
        self.tail_scale = float(jr_end * n.dr_den(self.e_end, self.hi[-1])
                                / self.tail_shape(self.e_end).item())

    def rigidity_value(self, index, r):
        if self.smooth is not None:
            return self.smooth.value(index, r)
        return self.left[index] * (np.asarray(r) / self.lo[index])**self.slope[index]

    def tail_shape(self, en):
        return self.tail_A * H3A.nucleus_flux(self.tail_group, self.tail_A * np.asarray(en))

    def tail_jr(self, r):
        en = self.nucleus.energy_per_nucleon(r)
        return self.tail_scale * self.tail_shape(en) / self.nucleus.dr_den(en, r)

    def per_nucleon_energy(self, en, scenario="central", modulation=None):
        en = np.asarray(en, dtype=float)
        result = np.zeros_like(en)
        in_bins = (en >= self.e_start) & (en <= self.e_end)
        r = np.clip(self.nucleus.rigidity(en[in_bins]), self.lo[0], self.hi[-1])
        ix = np.minimum(np.searchsorted(self.hi, r, side="right"), len(self.hi) - 1)
        jr = self.rigidity_value(ix, r)
        if modulation is not None:
            jr = jr * modulation(r)
        result[in_bins] = jr * self.nucleus.dr_den(en[in_bins], r)
        above = en > self.e_end
        result[above] = self.tail_scale * self.tail_shape(en[above])
        if scenario != "central":
            factor = self.factors[scenario]
            result[in_bins] *= factor[ix]
            result[above] *= factor[-1]
        return result


@lru_cache(maxsize=None)
def load_heavy_element(element, reconstruction, grid_mass=None):
    return PublishedHeavyElement(element, reconstruction, grid_mass)


@lru_cache(maxsize=4)
def load_wide_oxygen(reconstruction):
    table = read_csv(ROOT / "data/raw/ams_oxygen_time_averaged.csv")
    lo, hi, means = table.iloc[:, :3].to_numpy(dtype=float).T
    if not np.array_equal(hi[:-1], lo[1:]):
        raise ValueError("Non-contiguous AMS oxygen time-averaged bins")
    slope, left = conservative_parameters(lo, hi, means)
    smooth = None if reconstruction == "independent" else ContinuousBins(lo, hi, means, slope, left)
    return lo, hi, slope, left, smooth


class AnnualPrimary:
    def __init__(self, year, reconstruction=None, mass_mode="physical", grid_mass=None, *,
                 bins=None, high_rigidity_flux=None):
        """Optional callable (species, R_GV) -> nuclear intensity per m² s sr GV at R >= 100."""
        if high_rigidity_flux is not None and not callable(high_rigidity_flux):
            raise TypeError("high_rigidity_flux must be callable")
        self.high_rigidity_flux = high_rigidity_flux
        if reconstruction is None:
            # Only the cascade comparison selects the official reconstruction.
            # Controls can be run before this file exists via an explicit mode.
            report = RESULTS / "cascade_checks.json"
            if not report.is_file():
                raise RuntimeError("Build cascade_checks.json or specify an explicit reconstruction control")
            reconstruction = json.loads(report.read_text())["adopted_reconstruction"]
        if year not in YEARS or reconstruction not in ("independent","continuous","internal_only"):
            raise ValueError(f"Invalid year or reconstruction: {year}, {reconstruction}")
        if mass_mode not in ("physical","grid") or (mass_mode == "grid" and
                (grid_mass is None or not np.isfinite(grid_mass) or grid_mass <= 0)):
            raise ValueError("Grid-mass control needs the actual positive MCEq nucleon mass")
        self.reconstruction = reconstruction
        gmass = grid_mass if mass_mode == "grid" else None
        data = load_bins() if bins is None else bins
        selected = data[data.year == year]
        self.curves = {name: Spectrum(name, selected[selected.species==name].sort_values("rmin_GV"),
                                      reconstruction, gmass)
                       for name in NUCLEI}
        self.heavy_curves = {el: load_heavy_element(el, reconstruction, gmass)
                             for el in HEAVY_ISOTOPES}
        self._wide_oxygen = load_wide_oxygen(reconstruction)

    def oxygen_modulation(self, r):
        """Annual 2011-2019 oxygen rigidity ratio relative to AMS time-averaged oxygen (< 60.3 GV)."""
        r = np.asarray(r, dtype=float)
        out = np.ones_like(r, dtype=float)
        lo, hi, slope, left, smooth = self._wide_oxygen
        curve = self.curves["oxygen"]

        def wide_val(rv):
            ix = np.minimum(np.searchsorted(hi, rv, side="right"), len(hi) - 1)
            return smooth.value(ix, rv) if smooth is not None else left[ix] * (rv / lo[ix])**slope[ix]

        def ratio_at(rv):
            j = np.minimum(np.searchsorted(curve.hi, rv, side="right"), len(curve.hi) - 1)
            return curve.rigidity_value(j, rv) / wide_val(rv)

        edge = lo[0]
        low = r < edge
        measured = (r >= edge) & (r < 60.3)
        if np.any(low):
            j0 = int(np.searchsorted(curve.hi, edge, side="right"))
            wide_slope = float(smooth.log_slope(0, edge)) if smooth is not None else float(slope[0])
            gradient = float(curve.rigidity_slope(j0, edge)) - wide_slope
            out[low] = float(ratio_at(np.array([edge]))[0]) * (r[low] / edge)**gradient
        if np.any(measured):
            out[measured] = ratio_at(r[measured])
        return out

    def _external_spectrum(self, name, energy, curve, scenario):
        nucleus = curve.nucleus
        edge = nucleus.energy_per_nucleon(100.)
        high = energy >= edge
        result = np.empty_like(energy)
        result[~high] = curve.per_nucleon_energy(energy[~high], scenario)
        if np.any(high):
            en = energy[high]
            rigidity = np.where(en == edge, 100., np.maximum(100., nucleus.rigidity(en)))
            supplied = self.high_rigidity_flux(name, rigidity)
            if np.ma.is_masked(supplied) or np.iscomplexobj(supplied):
                raise ValueError(f"External rigidity flux for {name} contains missing or complex values")
            flux = np.asarray(supplied, dtype=float)
            if flux.shape != rigidity.shape or not np.all(np.isfinite(flux) & (flux >= 0.)):
                raise ValueError(f"Invalid external rigidity flux for {name}; expected {rigidity.shape} finite nonnegative values")
            result[high] = flux * nucleus.dr_den(en, rigidity)
        return result

    def nucleon_flux(self, en, species=CORE, scenario="central"):
        en = np.asarray(en,dtype=float)
        if isinstance(species, str):
            species = (species,)
        if (scenario not in SCENARIOS or len(set(species)) != len(species)
                or not set(species).issubset(FULL) or not np.all(np.isfinite(en) & (en > 0))):
            raise ValueError("Unexpected abundance scenario, species, or total energies")
        p, neutron = np.zeros_like(en), np.zeros_like(en)
        for name in species:
            if name in GROUPS:
                for el in GROUP_ELEMENTS[name]:
                    curve = self.heavy_curves[el]
                    z, a = curve.nucleus.Z, curve.nucleus.A
                    intensity = curve.per_nucleon_energy(en, scenario, self.oxygen_modulation)
                    p += z * intensity
                    neutron += (a - z) * intensity
            else:
                curve = self.curves[name]
                z,a = curve.nucleus.Z, curve.nucleus.A
                if self.high_rigidity_flux is not None and name in CORE:
                    intensity = self._external_spectrum(name, en, curve, scenario)
                else:
                    intensity = curve.per_nucleon_energy(en,scenario)
                p += z*intensity
                neutron += (a-z)*intensity
        return p,neutron


def write_table(table, path):
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", newline="",
                            prefix=f".{path.stem}-", suffix=".tmp", delete=False) as stream:
        temp = Path(stream.name)
        try:
            table.to_csv(stream,index=False,float_format="%.17g")
        except BaseException:
            stream.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        temp.chmod(0o644)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def validate_sources(bins):
    """Check the light regression and the time-independent high-rigidity construction."""
    from workplace.p_he_site_atmosphere.primary import AnnualPrimary as Baseline
    base_bins = read_csv(BASE / "p_he_measured_bins.csv")
    e = np.geomspace(0.95,1e8,2021)
    rows, shared = [], {}
    for year in YEARS:
        light = Baseline(year, measured_bins=base_bins)
        for mode in ("independent","continuous","internal_only"):
            annual = AnnualPrimary(year,reconstruction=mode,bins=bins)
            for name,curve in annual.curves.items():
                s = 100. if name in LIGHT else 60.3
                r = np.geomspace(np.nextafter(s,np.inf),curve.hi[-1]*100,251)
                sample = curve.per_nucleon_energy(curve.nucleus.energy_per_nucleon(r))
                key = (mode,name)
                if key not in shared:
                    shared[key] = sample
                reference = shared[key]
                np.testing.assert_allclose(sample,reference,rtol=5e-13,atol=0.)
                j = curve.per_nucleon_energy(e)
                p,n = annual.nucleon_flux(e,(name,))
                np.testing.assert_allclose(p+n,curve.nucleus.A*j,rtol=3e-15,atol=0.)
                discrepancy = np.nan
                if mode=="independent" and name in LIGHT:
                    old = light.curves[name].per_nucleon_energy(e)
                    np.testing.assert_allclose(j,old,rtol=5e-14,atol=0.)
                    keep = old>0
                    discrepancy = np.max(np.abs(j[keep]/old[keep]-1))
                rows.append(dict(year=year,reconstruction=mode,species=name,
                                 common_tail_max_rel=np.max(abs(sample/reference-1)),
                                 light_baseline_max_rel=discrepancy))
        for name in (*AUX,*GROUPS):
            strengths = [sum(annual.nucleon_flux(e,(name,),case)) for case in ("low","central","high")]
            if np.any(strengths[0] > strengths[1]*(1+1e-14)) or np.any(strengths[1] > strengths[2]*(1+1e-14)):
                raise ValueError(f"Abundance ordering failed for {name}/{year}")
    return pd.DataFrame(rows)


def check_high_rigidity_hook(bins):
    """Synthetic finite lookup table exercises the inclusive transition and missing coverage."""
    nodes = np.array([100., 170., 250.])
    table = {name: (i+1) * np.array([.001, .0005, .0001]) for i, name in enumerate(CORE)}

    def lookup(name, rigidity):
        if np.any((rigidity < nodes[0]) | (rigidity > nodes[-1])):
            raise LookupError(f"Synthetic table does not cover the requested {name} rigidity")
        return np.interp(rigidity, nodes, table[name])

    baseline = AnnualPrimary(2017, reconstruction="independent", bins=bins)
    external = AnnualPrimary(2017, reconstruction="independent", bins=bins, high_rigidity_flux=lookup)
    for name in CORE:
        nucleus = NUCLEI[name]
        edge = nucleus.energy_per_nucleon(100.)
        en = np.array([np.nextafter(edge, -np.inf), edge, nucleus.energy_per_nucleon(170.)])
        pn = np.asarray(external.nucleon_flux(en, (name,)))
        np.testing.assert_array_equal(pn[:, :1], baseline.nucleon_flux(en[:1], (name,)))
        r = np.array([100., 170.])
        ion = table[name][:2] * nucleus.dr_den(en[1:], r)
        expected = np.array([nucleus.Z, nucleus.A - nucleus.Z])[:, None] * ion
        np.testing.assert_allclose(pn[:, 1:], expected, rtol=2.e-15, atol=0.)
    e = np.array([45., 101., 275.])
    np.testing.assert_array_equal(external.nucleon_flux(e, HEAVY_EXTRA), baseline.nucleon_flux(e, HEAVY_EXTRA))
    with np.testing.assert_raises(LookupError):
        external.nucleon_flux(np.array([1000.]), ("carbon",))
    for value in ([np.nan], [-1.], [np.inf], [1., 2.], [1j], np.ma.array([1.], mask=[True])):
        external.high_rigidity_flux = lambda name, r: value
        with np.testing.assert_raises(ValueError):
            external.nucleon_flux(np.array([150.]), ("proton",))


def plot_carbon_oxygen(bins):
    """Show the tabulated annual means, common reference, and tail separately."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullFormatter
    from tempfile import TemporaryDirectory

    styles = {2011: ("#805198", "-"), 2014: ("#c45628", "--"),
              2017: ("#263b49", "-"), 2019: ("#147a69", "-.")}
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, sharey="row",
                             gridspec_kw={"height_ratios": [1.45, 1.]})
    fig.subplots_adjust(left=.103, right=.985, bottom=.14, top=.78, wspace=.12, hspace=.10)
    for col, name in enumerate(("carbon", "oxygen")):
        upper, lower = axes[:, col]
        table = bins[bins.species == name]
        ref = table[(table.year == 2017) & (table.source == "AMS_Bartels_calendar")]
        for year, (color, style) in styles.items():
            measured = table[(table.year == year) & (table.source == "AMS_Bartels_calendar")]
            np.testing.assert_array_equal(measured.rmin_GV, ref.rmin_GV)
            r = np.sqrt(measured.rmin_GV.to_numpy() * measured.rmax_GV.to_numpy())
            label = str(year)
            if year in (2011, 2019):
                days, = measured.represented_days.unique()
                label += f" ({days:.0f} d)"
            upper.plot(r, measured.mean_JR * r**2.7, lw=1.8, ls=style, color=color, label=label)
            lower.plot(r, measured.mean_JR.to_numpy()/ref.mean_JR.to_numpy(), lw=1.8, ls=style, color=color)
        wide = table[(table.year == 2017) & (table.source == "AMS_time_averaged_CO")]
        r = np.sqrt(wide.rmin_GV.to_numpy() * wide.rmax_GV.to_numpy())
        # Bins appear at geometric centers for display only. Tail values are continuous model evaluations.
        upper.plot(r, wide.mean_JR * r**2.7, color="#325d96", lw=2, label="Shared AMS wide bins")
        curve = Spectrum(name, table[table.year == 2017], "independent", None)
        tail = np.geomspace(wide.rmax_GV.max(), 1e4, 80)
        upper.plot(tail, curve.tail_jr(tail)*tail**2.7, lw=2, ls=":", color="#325d96", label="Matched H3a tail")
        lower.plot([60.3, 3000], [1, 1], color="#325d96", lw=2)
        lower.plot([3000, 1e4], [1, 1], color="#325d96", ls=":", lw=2)
        for ax in (upper, lower):
            ax.set_xscale("log")
            ax.axvspan(60.3, 1e4, color="#e9f0f7", zorder=-3)
            ax.axvline(60.3, color="#546c83", lw=1.0)
            ax.axvline(100, color="#7b8892", lw=1.0, ls="--")
            ax.axvline(3000, color="#8396a7", lw=.8, ls=":")
            ax.grid(axis="y", alpha=.23)
            ax.spines[["top","right"]].set_visible(False)
        upper.set_title(name.capitalize(), loc="left", weight="bold", fontsize=14)
        upper.set_yscale("log")
        lower.set_xlabel("Rigidity  [GV]")
        ticks = [2, 10, 60.3, 100, 1000, 3000, 10000]
        lower.xaxis.set_major_locator(FixedLocator(ticks))
        lower.set_xticklabels(["2","10","60.3","100","1000","3000","10000"], rotation=25, ha="right")
        lower.xaxis.set_minor_formatter(NullFormatter())
        lower.set_xlim(1.85, 1.15e4)
    axes[0,0].set_ylabel(r"$R^{2.7}\,\overline{J}_R$  [GV$^{1.7}$ m$^{-2}$ s$^{-1}$ sr$^{-1}$]")
    axes[1,0].set_ylabel(r"$\overline{J}_{R,y}$ / $\overline{J}_{R,2017}$")
    fig.suptitle("AMS carbon and oxygen across calendar years", x=.103, ha="left",
                 y=.99, weight="bold", fontsize=17)
    fig.text(.103,.925,"60.3 GV  Annual Bartels bins end and the shared wide spectrum begins.     "
             "100 GV  The p/He reference boundary lies inside the C/O wide spectrum.", fontsize=10)
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="upper left",
               bbox_to_anchor=(.097,.904), ncol=6, frameon=False, columnspacing=1.4, fontsize=9)
    fig.text(.103,.017,"Lines connect bin means at geometric centers. Boundary-year labels give represented "
             "Bartels days. Above 3000 GV the shared input follows a matched H3a shape.", fontsize=9)
    target = HERE / "figures/carbon_oxygen_annual_spectra.png"
    target.parent.mkdir(exist_ok=True)
    try:
        with TemporaryDirectory(dir=target.parent) as tmp:
            staged = Path(tmp) / target.name
            fig.savefig(staged, dpi=180, facecolor="white")
            staged.replace(target)
    finally:
        plt.close(fig)


def main():
    bins, proxies = assemble_bins()
    checks = validate_sources(bins)
    check_high_rigidity_hook(bins)
    RESULTS.mkdir(exist_ok=True)
    # Atomic replacement also lets a concurrent cascade read the previous complete product.
    for name, table in (("primary_bins",bins),("auxiliary_tail_parameters",proxies)):
        write_table(table,RESULTS / (name+".csv"))
    load_bins.cache_clear()
    directory = RESULTS / "annual_spectra"
    directory.mkdir(exist_ok=True)
    for (year,name),part in bins[bins.species.isin(CORE)].groupby(["year","species"]):
        write_table(part,directory / f"{year}_{name}.csv")
    write_table(checks,RESULTS / "primary_source_checks.csv")
    plot_carbon_oxygen(bins)
    print(f"Primary spectra: {len(bins)} bins; {len(proxies)} conditional abundance fits",flush=True)


if __name__=="__main__":
    main()
