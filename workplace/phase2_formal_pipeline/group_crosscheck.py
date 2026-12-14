"""Compare time-average AMS elemental subtotals to mass groups on common support."""
import numpy as np
import pandas as pd
from numpy.polynomial.legendre import leggauss

from cascade_study import Response, CHANNELS, RESULTS
from primary import Nucleus, conservative_parameters, group_flux, AMU_GEV
from published_tables import archive

ISOTOPES = dict(F=(9, 19), Ne=(10, 20), Na=(11, 23), Mg=(12, 24), Al=(13, 27),
                Si=(14, 28), P=(15, 31), S=(16, 32), Cl=(17, 35), Ar=(18, 40),
                K=(19, 39), Ca=(20, 40), Fe=(26, 56))


class PublishedSpectrum:
    def __init__(self, name):
        data = pd.read_csv(archive(name))
        self.lo, self.hi, mean = data.iloc[:, :3].to_numpy().T
        np.testing.assert_array_equal(self.hi[:-1], self.lo[1:])
        self.slope, self.left = conservative_parameters(self.lo, self.hi, mean)
        z, a = ISOTOPES[name]
        # Representative-isotope, mass-number approximation for this cross-check.
        self.n = Nucleus(z, a, a * AMU_GEV, 100*a+z, self.hi[-1])
        self.start, self.end = self.n.energy_per_nucleon([self.lo[0], self.hi[-1]])
        x, w = leggauss(80)
        elo, ehi = self.n.energy_per_nucleon(self.lo), self.n.energy_per_nucleon(self.hi)
        integrals = (self.intensity(elo[:, None] + (ehi-elo)[:, None]*(x+1)/2) @ (w/2)) * (ehi-elo)
        self.max_area_error = float(abs(integrals / (mean * (self.hi-self.lo)) - 1).max())
        if self.max_area_error >= 1.e-12:
            raise ArithmeticError(f"Published {name} area check failed")

    def intensity(self, en):
        r = self.n.rigidity(en)
        j = np.minimum(np.searchsorted(self.hi, r, side="right"), len(self.hi)-1)
        return self.left[j]*(r/self.lo[j])**self.slope[j]*self.n.dr_den(en,r)


def main():
    response = Response()
    energies = response.energy
    key_indices = [np.argmin(abs(response.kinetic-e)) for e in (.891,8.913,28.184)]
    key_h3a = response.h3a()[:,key_indices]
    phase_a = pd.read_csv(RESULTS / "composition_key_2017.csv",float_precision="round_trip").set_index(
        ["channel","kinetic_GeV"])
    spectra = {name: PublishedSpectrum(name) for name in ISOTOPES}
    rows = []
    for label, elements, groups in [("Ne+Mg+Si", ("Ne","Mg","Si"), ("intermediate",)),
                                    ("Fe", ("Fe",), ("iron",)),
                                    ("Ne+Mg+Si+Fe", ("Ne","Mg","Si","Fe"), ("intermediate","iron")),
                                    ("all_13", tuple(ISOTOPES), ("intermediate","iron"))]:
        lower = max(spectra[name].start for name in elements)
        upper = min(spectra[name].end for name in elements)
        use = (energies >= max(lower, energies[response.start(3.)])) & (energies <= upper)
        en = energies[use]
        kernel = response.kernel[:,key_indices,:,:][:,:,:,use]

        def secondary(injection):
            return 1e-4 * np.einsum("ckpi,pi->ck", kernel, injection)

        pn = np.zeros((2,len(en)))
        for el in elements:
            spec = spectra[el]
            pn += np.array([[spec.n.Z], [spec.n.A-spec.n.Z]]) * spec.intensity(en)
        measured = secondary(pn)
        values = {}
        for scenario in ("low","central","high"):
            pn = np.zeros_like(pn)
            for group in groups:
                z, a, intensity = group_flux(en, group, scenario)
                pn += np.array([[z], [a-z]]) * intensity
            values[scenario] = secondary(pn)
        for c, channel in enumerate(CHANNELS):
            for j, k in enumerate(key_indices):
                standard = phase_a.loc[(channel,response.kinetic[k])]
                np.testing.assert_allclose(standard.h3a_all_flux, key_h3a[c,j], rtol=1e-13)
                shift_pp = 100*(measured[c,j]-values["central"][c,j])/key_h3a[c,j]
                rows.append(dict(subset=label, elements=" ".join(elements), model_groups=" ".join(groups),
                    channel=channel, kinetic_GeV=response.kinetic[k], first_injected_GeV_n=en.min(),
                    last_injected_GeV_n=en.max(), nodes=len(en), published_subtotal_flux=measured[c,j],
                    group_low_flux=values["low"][c,j], group_central_flux=values["central"][c,j],
                    group_high_flux=values["high"][c,j], h3a_all_unrestricted_flux=key_h3a[c,j],
                    subtotal_vs_group_central_pct=100*(measured[c,j]/values["central"][c,j]-1),
                    difference_pp_of_unrestricted_h3a=shift_pp,
                    historical_group_2017_vs_unrestricted_h3a_pct=standard.full_central_vs_h3a_pct-shift_pp,
                    max_bin_area_error=max(spectra[n].max_area_error for n in elements)))
    pd.DataFrame(rows).to_csv(RESULTS / "published_group_crosscheck.csv",index=False,float_format="%.17g")


if __name__ == "__main__":
    main()
