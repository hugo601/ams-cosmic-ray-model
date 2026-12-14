"""Fixed-primary forward solves on the native MCEq grid."""
from pathlib import Path

import numpy as np
from MCEq import config
from MCEq.solvers import solv_numpy

from cascade_response import ROOT, baseline, CHANNELS, expand_indices, state_indices

DIRECTORY = Path(__file__).resolve().parent.parent
OUT = DIRECTORY / "results/phase_b"
FIG = DIRECTORY / "figures/phase_b"
YEAR = 2017
SITES = {"JUNO": (22.12, 112.52), "Kamioka": (36.43, 137.31)}
ANGLES = (0, 30, 60)
POINTS = (.891, 8.913, 28.184, 89.125)


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)


class Forward:
    """Use MCEq's Euler integrator, pruning states disconnected from the requested outputs."""
    def __init__(self, model="SIBYLL23D", max_secondary=100.):
        self.run = run = baseline.make_run()
        if model != "SIBYLL23D":
            run.set_interaction_model(model)
        self.mask = (run.e_grid >= .1) & (run.e_grid <= max_secondary)
        self.kinetic = run.e_grid[self.mask]
        targets = [state_indices(run, channel, np.flatnonzero(self.mask)) for channel in CHANNELS]
        injections = [run.pman[(pid, 0)] for pid in (2212, 2112)]
        interaction, decay = run.int_m.tocsr(), run.dec_m.tocsr()
        graph = interaction.astype(bool).maximum(decay.astype(bool))
        start = np.zeros(graph.shape[0], bool)
        for particle in injections:
            start[particle.lidx:particle.uidx] = True
        finish = np.zeros_like(start)
        for compound in targets:
            finish[compound.ravel()] = True
        active = expand_indices(graph, start) & expand_indices(graph.T, finish)
        self.indices = np.flatnonzero(active)
        self.transfer = [matrix[self.indices, :][:, self.indices].tocsr() for matrix in (interaction, decay)]
        mapping = np.full(len(active), len(self.indices), dtype=int)
        mapping[self.indices] = np.arange(len(self.indices))
        self.outputs = [mapping[index] for index in targets]

    def source(self, evaluate):
        self.run.set_primary_model(baseline.NucleonInput, evaluate)
        return self.run._phi0.copy()

    def density(self, model, theta):
        self.run.set_density_model(model)
        self.run.set_theta_deg(theta)

    def solve(self, source, *, exact=True, direct=False):
        run = self.run
        depth = float(run.density_model.max_X)
        record = [depth] if exact else None
        run._calculate_integration_path(record, "X", force=True)
        nsteps, dx, rho_inv, indices = run.integration_path
        if exact:
            np.testing.assert_allclose(config.X_start + dx[:indices[0]+1].sum(), depth, rtol=0, atol=1e-8)
        if direct:
            run._phi0 = source.copy()
            run.solve(skip_integration_path=True)
            return np.array([sum(run.get_solution(label, mag=0, grid_idx=0 if exact else None)
                                 for label in baseline.SECONDARIES[channel])[self.mask] for channel in CHANNELS])
        endpoint, history = solv_numpy(nsteps, dx, rho_inv, *self.transfer, source[self.indices], indices)
        solution = np.append(history[0] if exact else endpoint, 0.)
        flux = np.array([solution[index].sum(axis=0) for index in self.outputs])
        if not np.all(np.isfinite(flux) & (flux > 0)):
            raise ArithmeticError("Invalid secondary intensity")
        return flux
