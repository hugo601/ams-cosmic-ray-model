"""Conservative AMS primary spectra; all intensities use square metres."""
from dataclasses import dataclass
from pathlib import Path

import crflux.models as pm
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / "results"
YEARS = range(2011, 2020)


@dataclass(frozen=True)
class Nucleus:
    Z: int
    A: int
    mass: float              # bare nucleus rest energy, GeV
    corsika_id: int
    rigidity_end: float

    def energy_per_nucleon(self, r):
        return np.hypot(self.Z * np.asarray(r), self.mass) / self.A

    def rigidity(self, en):
        energy = self.A * np.asarray(en)
        return np.sqrt((energy - self.mass) * (energy + self.mass)) / self.Z

    def dr_den(self, en, r):
        return self.A**2 * en / (self.Z**2 * r)


NUCLEI = {"proton": Nucleus(1, 1, 0.93827208816, 14, 1800.),
          "helium": Nucleus(2, 4, 3.7273794066, 402, 3000.)}


def conservative_parameters(lo, hi, flux):
    """Estimate local log slopes, rescale each bin to its published integral."""
    log_center = (np.log(lo) + np.log(hi)) / 2
    slope = np.gradient(np.log(flux), log_center)
    log_ratio = np.log1p((hi - lo) / lo)
    exponent = (1 + slope) * log_ratio
    # Integral of (R/lo)^s between lo and hi, stable for s near -1.
    relative = np.ones_like(exponent)
    np.divide(np.expm1(exponent), exponent, out=relative, where=exponent != 0)
    integral = lo * log_ratio * relative
    return slope, flux * (hi - lo) / integral


class BinnedSpectrum:
    """Single-species differential intensity per total energy per nucleon."""
    def __init__(self, species, bins):
        self.nucleus = NUCLEI[species]
        self.model = pm.HillasGaisser2012("H3a")
        self.lo = bins.rmin_GV.to_numpy()
        self.hi = bins.rmax_GV.to_numpy()
        self.slope = bins.slope.to_numpy()
        self.left = bins.JR_left.to_numpy()
        np.testing.assert_array_equal(self.hi[:-1], self.lo[1:])
        assert self.hi[-1] == self.nucleus.rigidity_end
        self.e_start, self.e_end = self.nucleus.energy_per_nucleon([self.lo[0], self.hi[-1]])
        jr_last = self.left[-1] * (self.hi[-1] / self.lo[-1])**self.slope[-1]
        j_en_last = jr_last * self.nucleus.dr_den(self.e_end, self.hi[-1])
        self.tail_scale = float(j_en_last / self.h3a_per_nucleon_energy([self.e_end])[0])

    def h3a_per_nucleon_energy(self, en):
        n = self.nucleus
        return n.A * self.model.nucleus_flux(n.corsika_id, n.A * np.asarray(en))

    def per_nucleon_energy(self, en):
        """Nuclei (not nucleons) per m² s sr and GeV/n of TOTAL energy."""
        en = np.asarray(en, dtype=float)
        result = np.zeros_like(en)
        measured = (en >= self.e_start) & (en <= self.e_end)
        r = np.clip(self.nucleus.rigidity(en[measured]), self.lo[0], self.hi[-1])
        ix = np.minimum(np.searchsorted(self.hi, r, side="right"), len(self.hi) - 1)
        jr = self.left[ix] * (r / self.lo[ix])**self.slope[ix]
        result[measured] = jr * self.nucleus.dr_den(en[measured], r)
        tail = en > self.e_end
        result[tail] = self.tail_scale * self.h3a_per_nucleon_energy(en[tail])
        return result


class AnnualPrimary:
    """Observed-day p and He-4 input. Convert areas only inside MCEq."""
    def __init__(self, year, *, measured_bins=None):
        if year not in YEARS:
            raise ValueError(f"Expected year in {YEARS.start}–{YEARS.stop - 1}")
        if measured_bins is None:
            measured_bins = pd.read_csv(RESULTS / "p_he_measured_bins.csv", float_precision="round_trip")
        selected = measured_bins.loc[measured_bins.year == year]
        self.curves = {s: BinnedSpectrum(s, selected[selected.species == s].sort_values("rmin_GV"))
                       for s in NUCLEI}

    def nucleon_flux(self, en, include_helium=True):
        """Return equivalent proton and neutron flux per m² s sr GeV/n."""
        protons = self.curves["proton"].per_nucleon_energy(en)
        if not include_helium:
            return protons, np.zeros_like(protons)
        he = NUCLEI["helium"]
        helium = self.curves["helium"].per_nucleon_energy(en)
        return protons + he.Z * helium, (he.A - he.Z) * helium
