"""Phase A composition and numerical sensitivity with a verified native MCEq response."""

from functools import lru_cache
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from crflux import models

from cascade_response import BASE, CHANNELS, HERE, RESULTS
from primary import AMU_GEV, ELECTRON_GEV, NUCLEI, AnnualPrimary, FULL, Spectrum, load_bins
from dataclasses import replace


YEARS = range(2011, 2020)
LIGHT = ("proton", "helium")
MEASURED = (*LIGHT, "carbon", "oxygen")
COMPOSITIONS = {"p": LIGHT[:1], "p_he": LIGHT, "p_he_co": MEASURED, "full": FULL}
EXTRA = tuple(s for s in FULL if s not in MEASURED)
SCENARIOS = ("low", "central", "high")
ALTERNATE_ISOTOPES = {"lithium": {6: 6.0151228874},
                      "beryllium": {7: 7.016928717, 10: 10.013534695},
                      "boron": {10: 10.01293695}, "nitrogen": {15: 15.00010889888}}


class Response:
    def __init__(self):
        with np.load(RESULTS / "phase_a_response.npz") as data:
            self.energy = data["total_energy_GeV_n"]
            self.kinetic = data["kinetic_GeV"]
            self.kernel = data["K"]
            self.mass = float(data["mass_GeV"])

    def start(self, threshold):
        return np.argmin(abs(self.energy - threshold))

    def solve(self, evaluate, threshold=3.):
        start = self.start(threshold)
        input_cells = np.asarray(evaluate(self.energy[start:]))
        if input_cells.shape != (2, len(self.energy) - start):
            raise ValueError("Mismatched native p/n input vector")
        if not np.all(np.isfinite(input_cells)) or np.any(input_cells < 0):
            raise ValueError("Nonfinite or negative nucleon intensity")
        flux = np.einsum("cepi,pi->ce", self.kernel[:, :, :, start:], 1.e-4 * input_cells)
        if np.any(flux <= 0) or not np.all(np.isfinite(flux)):
            raise ValueError("Nonpositive or nonfinite lepton flux")
        return flux

    def h3a(self, ids=None):
        model = models.HillasGaisser2012("H3a")
        if ids is not None:
            model.nucleus_ids = ids
        return self.solve(lambda e: model.p_and_n_flux(e)[1:])

    def table(self, year, columns, **tags):
        return pd.DataFrame({"year": year, "channel": np.repeat(CHANNELS, len(self.kinetic)),
                             "kinetic_GeV": np.tile(self.kinetic, len(CHANNELS)), **tags,
                             **{key: values.ravel() for key, values in columns.items()}})


def pct(a, reference):
    return 100 * (a / reference - 1)


def measured_at_equal_kinetic(curve, energy, grid_mass):
    """Evaluate each physical nuclear spectrum at the transport T/n; dE_phys/dE_grid=1."""
    pn = np.zeros((2, len(energy)))
    for species in MEASURED:
        nucleus = curve.curves[species].nucleus
        shifted_energy = energy - grid_mass + nucleus.mass / nucleus.A
        pn += curve.nucleon_flux(shifted_energy, species=species)
    return pn


def isotope_limits(response, annual, year, method, reference, threshold):
    """Bound all rigidity-independent mixtures of the tested isotopes, row by row."""
    rows, lower, upper = [], np.zeros_like(reference), np.zeros_like(reference)
    bins = load_bins()
    for name, alternatives in ALTERNATE_ISOTOPES.items():
        nucleus = NUCLEI[name]
        current = response.solve(lambda e: annual.nucleon_flux(e, name), threshold)
        deltas = [np.zeros_like(current)]
        for a, am in alternatives.items():
            variant = replace(nucleus, A=a, mass=am*AMU_GEV - nucleus.Z*ELECTRON_GEV,
                              corsika_id=100*a+nucleus.Z)
            part = bins[(bins.year == year) & (bins.species == name)].sort_values("rmin_GV")
            spectrum = Spectrum(name, part, method, None, nucleus=variant)
            factors = np.array([variant.Z, a-variant.Z])[:, None]
            delta = response.solve(lambda e: factors*spectrum.per_nucleon_energy(e), threshold) - current
            deltas.append(delta)
            rows.append(response.table(year, {"lower_vs_default_pct": 100*delta/reference,
                                              "upper_vs_default_pct": 100*delta/reference},
                                       species=name, alternate_A=a, cutoff_GeV_n=threshold))
        lower += np.min(deltas, axis=0)
        upper += np.max(deltas, axis=0)
    rows.append(response.table(year, {"lower_vs_default_pct": 100*lower/reference,
                                      "upper_vs_default_pct": 100*upper/reference},
                               species="LiBeBN_mixture", alternate_A=None, cutoff_GeV_n=threshold))
    return rows


def comparison_figure(rows, path):
    colors = {"p": "#856644", "p_he": "#357597", "p_he_co": "#16806d", "full_central": "#462856"}
    labels = {"p": "AMS p", "p_he": "p + He", "p_he_co": "p + He + C + O",
              "full_central": "with additional nuclei"}
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.3), sharex=True, sharey=True, layout="constrained")
    for ax, (channel, title) in zip(axes, zip(CHANNELS, (r"$\mu^++\mu^-$",
                r"$\nu_\mu+\bar\nu_\mu$", r"$\nu_e+\bar\nu_e$"), strict=True), strict=True):
        view = rows[rows.channel == channel]
        x = view.kinetic_GeV.to_numpy()
        ax.axhline(0, color="black", lw=.9, ls="--")
        ax.fill_between(x, view.full_low_vs_h3a_pct, view.full_high_vs_h3a_pct,
                        color=colors["full_central"], alpha=.18, label="extra-nuclei scenarios")
        for key in labels:
            ax.semilogx(x, view[key + "_vs_h3a_pct"], color=colors[key], lw=1.8, label=labels[key])
        ax.set(title=title, xlabel="Secondary kinetic energy [GeV]")
        ax.grid(which="major", alpha=.25)
    axes[0].set_ylabel("Change relative to H3a all [%]")
    fig.suptitle("2017 vertical sea-level leptons | SIBYLL 2.3d, US standard atmosphere",
                 fontsize=13)
    axes[-1].legend(frameon=False, loc="lower left", fontsize=8)
    fig.savefig(path, dpi=185)
    plt.close(fig)


def main():
    response = Response()
    h3a = response.h3a()
    h3a_light = response.h3a([14, 402])
    model = models.HillasGaisser2012("H3a")
    h3a_heavy = response.h3a([s for s in model.nucleus_ids if s not in (14, 402)])
    h3a_closure = float(np.max(abs((h3a_light + h3a_heavy) / h3a - 1)))
    if h3a_closure > 2.e-13:
        raise AssertionError("H3a component sum failed")

    @lru_cache(maxsize=None)
    def annual(year, reconstruction, mass_mode):
        return AnnualPrimary(year, reconstruction=reconstruction, mass_mode=mass_mode,
                             grid_mass=response.mass)

    @lru_cache(maxsize=None)
    def flux(year, method, species, scenario="central", mass_mode="physical", threshold=3.):
        curve = annual(year, method, mass_mode)
        return response.solve(lambda e: curve.nucleon_flux(e, species=species, scenario=scenario),
                              threshold=threshold)

    reconstruction = []
    for year in YEARS:
        for name, species in COMPOSITIONS.items():
            versions = {mode: flux(year, mode, species) for mode in
                        ("independent", "internal_only", "continuous")}
            reconstruction.append(response.table(year, {
                **{mode + "_flux": val for mode, val in versions.items()},
                "internal_only_vs_independent_pct": pct(versions["internal_only"], versions["independent"]),
                "continuous_vs_independent_pct": pct(versions["continuous"], versions["independent"]),
                "continuous_vs_internal_only_pct": pct(versions["continuous"], versions["internal_only"])
            }, composition=name))
    reconstruction = pd.concat(reconstruction, ignore_index=True)
    # Apply the predefined response criterion on all requested channels and
    # years, throughout the explicitly sampled 0.1–1000 GeV interval.
    effect = reconstruction[["internal_only_vs_independent_pct", "continuous_vs_independent_pct"]].abs().max()
    method = "continuous" if effect.max() > .1 else "independent"

    composition, decomposition, mass, cutoff, contributions, injection, isotopes = [], [], [], [], [], [], []
    for year in YEARS:
        for reconstruction_name in dict.fromkeys(("independent", method)):
            by_spec = {name: flux(year, reconstruction_name, species)
                       for name, species in COMPOSITIONS.items() if name != "full"}
            for scenario in SCENARIOS:
                by_spec["full_" + scenario] = flux(year, reconstruction_name, FULL, scenario)
            composition.append(response.table(year, {
                **{key + "_flux": val for key, val in by_spec.items()},
                **{key + "_vs_h3a_pct": pct(val, h3a) for key, val in by_spec.items()},
                "h3a_all_flux": h3a, "h3a_p_he_flux": h3a_light,
            }, reconstruction=reconstruction_name))
            for name, species in COMPOSITIONS.items():
                if name == "p":
                    continue
                all_flux = flux(year, reconstruction_name, species)
                co = (flux(year, reconstruction_name, ("carbon", "oxygen"))
                      if name != "p_he" else np.zeros_like(h3a))
                extra = (flux(year, reconstruction_name, EXTRA)
                         if name == "full" else np.zeros_like(h3a))
                light_delta = by_spec["p_he"] - h3a_light
                predicted = light_delta - h3a_heavy + co + extra
                decomposition.append(response.table(year, {
                    "total_vs_h3a_pct": pct(all_flux, h3a),
                    "light_spectra_difference_pp": 100 * light_delta / h3a,
                    "h3a_heavy_reference_removed_pp": -100 * h3a_heavy / h3a,
                    "added_co_pp": 100 * co / h3a, "added_extra_pp": 100 * extra / h3a,
                    "heavy_net_pp": 100 * (co + extra - h3a_heavy) / h3a,
                    "linear_closure_pp": 100 * (all_flux - h3a - predicted) / h3a
                }, reconstruction=reconstruction_name, composition=name))
        standard = flux(year, method, MEASURED)
        curve = annual(year, method, "physical")
        for threshold in (1., 3.):
            physical = flux(year, method, MEASURED, threshold=threshold)
            grid = flux(year, method, MEASURED, mass_mode="grid", threshold=threshold)
            kinetic = response.solve(lambda e: measured_at_equal_kinetic(curve, e, response.mass), threshold)
            mass.append(response.table(year, {"physical_flux": physical, "grid_mass_flux": grid,
                                              "physical_kinetic_aligned_flux": kinetic,
                                              "grid_vs_physical_pct": pct(grid, physical),
                                              "kinetic_vs_total_aligned_pct": pct(kinetic, physical)},
                                       composition="p_he_co", cutoff_GeV_n=threshold))
            isotopes.extend(isotope_limits(response, curve, year, method,
                                           flux(year, method, FULL, threshold=threshold), threshold))
        low = flux(year, method, MEASURED, threshold=1.)
        upper = flux(year, method, MEASURED, threshold=5.)
        cutoff.append(response.table(year, {
            "default_3_flux": standard, "lowered_1_flux": low, "raised_5_flux": upper,
            "lowered_vs_default_pct": pct(low, standard), "raised_vs_default_pct": pct(upper, standard)
        }, composition="p_he_co"))
        low_nodes = response.energy[response.start(1.):response.start(3.)]
        for species in MEASURED:
            proton, neutron = curve.nucleon_flux(low_nodes, species=(species,))
            for e, p, n in zip(low_nodes, proton, neutron, strict=True):
                injection.append(dict(year=year, species=species, total_energy_GeV_n=e,
                                      injected_protons_m2=p, injected_neutrons_m2=n))
        for species in ("carbon", "oxygen", *EXTRA):
            piece = {sc: flux(year, method, (species,), sc) for sc in SCENARIOS}
            contributions.append(response.table(year, {
                **{s + "_flux": f for s, f in piece.items()},
                **{s + "_pp_of_h3a_all": 100 * f / h3a for s, f in piece.items()},
            }, species=species))

    composition = pd.concat(composition, ignore_index=True)
    decomposition = pd.concat(decomposition, ignore_index=True)
    mass = pd.concat(mass, ignore_index=True)
    cutoff = pd.concat(cutoff, ignore_index=True)
    contributions = pd.concat(contributions, ignore_index=True)
    isotopes = pd.concat(isotopes, ignore_index=True)
    injection = pd.DataFrame(injection)
    low = cutoff[cutoff.kinetic_GeV <= 3]
    bounds = {}
    for channel in CHANNELS:
        max_year = low[low.channel == channel].groupby("kinetic_GeV").lowered_vs_default_pct.apply(
            lambda d: d.abs().max()).sort_index()
        domain = max_year.index[np.maximum.accumulate(max_year.to_numpy()[::-1])[::-1] < .1]
        bounds[channel] = float(domain[0]) if len(domain) else None
    closure = float(decomposition.linear_closure_pp.abs().max())
    if closure > 1.e-10:
        raise AssertionError(f"Linear decomposition failed at {closure} pp")
    archived = pd.read_csv(BASE / "results/baseline_flux.csv", float_precision="round_trip")
    keys = ["year", "channel", "kinetic_GeV"]
    archived = archived.rename(columns={"species": "channel", "secondary_kinetic_GeV": "kinetic_GeV"})
    replay = composition[composition.reconstruction == "independent"].merge(
        archived[keys + ["p_flux", "p_he_flux", "h3a_all_flux"]], on=keys, suffixes=("", "_archived"),
        validate="one_to_one")
    if len(replay) != len(archived):
        raise RuntimeError(f"Matched only {len(replay)}/{len(archived)} archived points")
    regression = {s: float(np.max(abs(replay[s] / replay[s + "_archived"] - 1)))
                  for s in ("p_flux", "p_he_flux", "h3a_all_flux")}
    if max(regression.values()) >= 2.e-10:
        raise AssertionError(f"Archived forward regression failed: {regression}")
    if (composition.full_low_flux > composition.full_central_flux * (1+1.e-12)).any() or (
            composition.full_central_flux > composition.full_high_flux * (1+1.e-12)).any():
        raise AssertionError("Flux ordering in the declared scenarios is inconsistent")
    selected = composition[composition.reconstruction == method]
    samples = response.kinetic[[np.argmin(abs(response.kinetic - t)) for t in (.891, 8.913, 28.184)]]
    keys2017 = selected[(selected.year == 2017) & selected.kinetic_GeV.isin(samples)]
    start = response.start(3.)
    energy = response.energy[start:]
    light_split = {label: np.zeros_like(h3a) for label in ("below_100_GV_pp", "above_100_GV_pp")}
    annual_2017 = annual(2017, method, "physical")
    for species in LIGHT:
        nucleus = NUCLEI[species]
        reference = models.HillasGaisser2012("H3a")
        reference.nucleus_ids = [nucleus.corsika_id]
        difference = np.asarray(annual_2017.nucleon_flux(energy, species)) - reference.p_and_n_flux(energy)[1:]
        low = energy < nucleus.energy_per_nucleon(100.)
        for label, mask in zip(light_split, (low, ~low), strict=True):
            light_split[label] += .01 * np.einsum("cepi,pi->ce", response.kernel[:,:,:,start:][:,:,:,mask],
                                                  difference[:,mask]) / h3a
    np.testing.assert_allclose(sum(light_split.values()), 100*(flux(2017, method, LIGHT) - h3a_light)/h3a,
                               atol=1e-12)
    diagnostics = {"adopted_reconstruction": method, "decision_threshold_pct": .1,
        "reconstruction_compositions": list(COMPOSITIONS),
        "max_abs_internal_only_vs_independent_pct": float(effect.iloc[0]),
        "max_abs_continuous_vs_independent_pct": float(effect.iloc[1]),
        "secondary_grid_range_GeV": response.kinetic[[0,-1]].tolist(),
        "actual_first_primary_node_GeV_n": {c: float(response.energy[response.start(c)]) for c in (1,3,5)},
        "grid_mass_GeV": response.mass, "max_decomposition_closure_pp": closure,
        "max_h3a_sum_closure_relative": h3a_closure, "archived_p_phe_h3a_max_relative": regression,
        "archived_regression_rows_per_flux": len(replay),
        "first_sampled_secondary_GeV_with_sub_0p1pct_lowering_effect_through_3_GeV": bounds}
    (HERE / "figures").mkdir(exist_ok=True)
    with TemporaryDirectory(dir=HERE) as tmp:
        tmp = Path(tmp)
        outputs = {"composition_flux": composition, "composition_key_2017": keys2017,
                   "reconstruction_flux": reconstruction, "mass_sensitivity": mass,
                   "isotope_sensitivity": isotopes,
                   "cutoff_sensitivity": cutoff, "heavy_flux_contributions": contributions,
                   "light_spectrum_regions": response.table(2017, light_split),
                   "composition_decomposition": decomposition, "lower_cutoff_injection": injection}
        for name, table in outputs.items():
            table.to_csv(tmp / (name + ".csv"), index=False, float_format="%.17g")
        (tmp / "cascade_checks.json").write_text(json.dumps(diagnostics, indent=2) + "\n")
        comparison_figure(selected[selected.year == 2017], tmp / "composition_2017.png")
        for path in tmp.iterdir():
            path.replace(((HERE / "figures") if path.suffix == ".png" else RESULTS) / path.name)
    print(json.dumps(diagnostics, indent=2))


if __name__ == "__main__":
    main()
