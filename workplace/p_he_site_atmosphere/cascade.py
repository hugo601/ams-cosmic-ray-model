"""Shared sea-level MCEq configuration, native energies and p/n injection."""

from functools import lru_cache
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path

import numpy as np
from crflux import models
from MCEq import config
from MCEq.core import MCEqRun


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
SECONDARIES = {
    "mu": ("total_mu+", "total_mu-"),
    "numu": ("total_numu", "total_antinumu"),
    "nue": ("total_nue", "total_antinue"),
}
YEARS = tuple(range(2011, 2020))
REFERENCE = 2017


def file_hash(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def make_run():
    for package, expected in (("MCEq", "1.4.2"), ("crflux", "2.1.0")):
        if version(package) != expected:
            raise RuntimeError(f"Expected {package} {expected}; found {version(package)}")
    config.data_dir = ROOT / "data/mceq"
    # MCEq will otherwise download or unlink files here. Check its preconditions
    # without changing the shared data directory.
    database = config.data_dir / config.mceq_db_fname
    if (config.data_dir / "mceq_db_lext_dpm193_v140.h5").exists():
        raise RuntimeError("MCEq startup would remove an older database in data/mceq")
    if not database.is_file() or file_hash(database) != config.file_checksum:
        raise RuntimeError(f"Missing or modified local MCEq database: {database}")
    config.debug_level = 0
    config.h_obs = 0.0
    config.minimal_primary_energy = 3.0
    config.kernel_config = "numpy"
    return MCEqRun(interaction_model="SIBYLL2.3D", theta_deg=0.0,
                   primary_model=(models.HillasGaisser2012, "H3a"),
                   density_model=("CORSIKA", ("BK_USStd", None)))


def secondary_mask(run):
    return (run.e_grid >= 0.1) & (run.e_grid <= 100.0)


def secondary_grid(run):
    return run.e_grid[secondary_mask(run)]


def injection_grid(run):
    mass = (run.pman[(2212, 0)].mass + run.pman[(2112, 0)].mass) / 2
    total = run.e_grid + mass
    return total[np.argmin(abs(total - config.minimal_primary_energy)):]


class NucleonInput(models.PrimaryFlux):
    """Callable returns (p,n) per m² s sr GeV/n on the queried total-E/n nodes."""

    def __init__(self, evaluate):
        super().__init__()
        self.name = "Nucleon intensity per m2"
        self.evaluate = evaluate

    def _nucleus_flux(self, corsika_id, energy):
        raise NotImplementedError("This input exposes equivalent nucleons via p_and_n_flux")

    def p_and_n_flux(self, energy):
        p, n = self.evaluate(energy)
        if p.shape != energy.shape or n.shape != energy.shape:
            raise ValueError("Primary intensities do not match the MCEq query grid")
        if not (np.isfinite(p).all() and np.isfinite(n).all()
                and (p >= 0).all() and (n >= 0).all()):
            raise ValueError("Invalid nucleon intensity")
        total = p + n
        frac = np.divide(p, total, out=np.zeros_like(total), where=total > 0)
        return frac, p, n


def _solve_current(run, exact_depth=False):
    # The default integrator may step past max_X. Reproduce the archived
    # convention for baseline regression; for varying atmospheres force a
    # final Euler step at each profile's actual ground column.
    depths = [run.density_model.max_X] if exact_depth else None
    run.solve(int_grid=depths)
    depth_index = 0 if exact_depth else None
    use = secondary_mask(run)
    fluxes = {}
    for name, (positive, negative) in SECONDARIES.items():
        flux = (run.get_solution(positive, 0, grid_idx=depth_index)
                + run.get_solution(negative, 0, grid_idx=depth_index))[use]
        if not np.isfinite(flux).all() or np.any(flux <= 0):
            raise ValueError(f"Nonpositive or nonfinite {name} intensity")
        fluxes[name] = flux
    return fluxes


def solve_nucleons(run, evaluate, exact_depth=False):
    run.set_primary_model(NucleonInput, evaluate)
    # Confirm MCEq 1.4.2 itself converted m^-2 to cm^-2 exactly once and
    # kept the neutron source separate. _phi0 is the actual injection vector.
    energy = injection_grid(run)
    start = len(run.e_grid) - len(energy)
    for pdg, intensity in zip((2212, 2112), evaluate(energy), strict=True):
        particle = run.pman[(pdg, 0)]
        np.testing.assert_array_equal(run._phi0[particle.lidx:particle.lidx + start], 0.)
        np.testing.assert_allclose(run._phi0[particle.lidx + start:particle.uidx],
                                   1.e-4 * intensity, rtol=1.e-14, atol=0.)
    return _solve_current(run, exact_depth)


@lru_cache(maxsize=len(YEARS))
def _primary(year):
    from primary import AnnualPrimary
    return AnnualPrimary(year)


def solve_annual(run, year, component="p_he", scale=1.0, *, exact_depth=False):
    if component not in ("p", "p_he"):
        raise ValueError(f"Unexpected composition: {component}")
    primary = _primary(year)

    def evaluate(energy):
        p, n = primary.nucleon_flux(energy, include_helium=(component == "p_he"))
        return scale * p, scale * n

    return solve_nucleons(run, evaluate, exact_depth)


def solve_h3a(run, component):
    model = models.HillasGaisser2012("H3a")
    if component == "p_he":
        model.nucleus_ids = [14, 402]
    elif component == "p":
        model.nucleus_ids = [14]
    elif component != "all":
        raise ValueError(f"Unexpected H3a composition: {component}")
    run.set_primary_model(model)
    return _solve_current(run)
