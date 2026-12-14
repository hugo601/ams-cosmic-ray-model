"""Exact linear response of the archived MCEq Euler cascade at its native nodes.

For a fixed atmosphere, every forward step is a linear operator. Propagating
the selected ground-level output rows through its transpose (in reverse depth
order) gives the proton and neutron response to all primary energies at once.
The independent forward solve at the end checks the complete calculation.
"""

import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from multiprocessing import get_context

import numpy as np
from MCEq import config


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / "results"
BASE = HERE.parent / "p_he_site_atmosphere"
spec = importlib.util.spec_from_file_location("archived_cascade", BASE / "cascade.py")
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)
CHANNELS = tuple(baseline.SECONDARIES)


def expand_indices(matrix, active):
    """All states with any path from active in a sparse dependency graph."""
    graph = matrix.astype(bool).tocsr()
    while True:
        expanded = active | (graph @ active)
        if np.array_equal(expanded, active):
            return active
        active = expanded


def state_indices(run, name, selected):
    ref = run.pman.pname2pref
    offsets = [ref[label].lidx for total in baseline.SECONDARIES[name]
               for label in (total[6:], total[6:] + "_l", total[6:] + "_r")
               if label in ref]
    if not offsets:
        raise ValueError(f"No native lepton state for {name}")
    return np.array(offsets)[:, None] + selected[None, :]


def channel_response(work):
    name, outputs, input_indices, interactions, decays, dx, invrho, reachable = work
    # Exclude disconnected tracking counters and states that cannot influence
    # this output, without deleting a nonzero path from an injected nucleon.
    active = np.zeros_like(reachable)
    active[outputs.ravel()] = True
    graph_t = interactions.astype(bool).T.maximum(decays.astype(bool).T)
    active = reachable & expand_indices(graph_t, active)
    reduced = np.flatnonzero(active)
    imt = interactions[reduced, :][:, reduced].T.tocsr()
    dmt = decays[reduced, :][:, reduced].T.tocsr()
    indices = np.flatnonzero(active[outputs])
    phi = np.zeros((len(reduced), outputs.shape[1]))
    phi[np.searchsorted(reduced, outputs.ravel()[indices]), indices % outputs.shape[1]] = 1.
    print(f"Adjoint {name}: {phi.shape[1]} energy nodes, {len(reduced)} active states", flush=True)
    for step, rho in zip(dx[::-1], invrho[::-1], strict=True):
        phi += step * (imt @ phi + rho * (dmt @ phi))
    kernel = np.zeros((outputs.shape[1], *input_indices.shape))
    ii, jj = np.nonzero(active[input_indices])
    kernel[:, ii, jj] = phi[np.searchsorted(reduced, input_indices[ii, jj])].T
    return kernel


def main():
    RESULTS.mkdir(exist_ok=True)
    run = baseline.make_run()
    run.solve()
    energy = run.e_grid
    use = np.flatnonzero((energy >= .1) & (energy <= 1000))
    n = len(energy)
    inputs = np.array([np.arange(n) + run.pman[(pdg, 0)].lidx for pdg in (2212, 2112)])
    im, dm = run.int_m.tocsr(), run.dec_m.tocsr()
    reachable = np.zeros(im.shape[0], bool)
    reachable[inputs.ravel()] = True
    reachable = expand_indices(im.astype(bool).maximum(dm.astype(bool)), reachable)
    _, dx, invrho, _ = run.integration_path
    work = [(name, state_indices(run, name, use), inputs, im, dm, dx, invrho, reachable)
            for name in CHANNELS]
    # The three channels are independent rows of the same fixed operator.
    workers = min(int(os.environ.get("PHASE2_RESPONSE_JOBS", "3")), len(CHANNELS))
    if workers > 1:
        with get_context("fork").Pool(workers) as pool:
            K = np.stack(pool.map(channel_response, work))
    else:
        K = np.stack([channel_response(task) for task in work])

    def check(tag):
        response = np.einsum("cepi,pi->ce", K, run._phi0[inputs])
        direct = np.array([sum(run.get_solution(c, mag=0) for c in baseline.SECONDARIES[name])[use]
                           for name in CHANNELS])
        error = float(np.max(abs(response / direct - 1)))
        print(f"{tag} native forward/adjoint closure: {error:.3e}", flush=True)
        np.testing.assert_allclose(response, direct, rtol=2.e-11, atol=0)
        return error

    errors = {"h3a_all": check("H3a all")}
    mass = .5 * (run.pman[(2212, 0)].mass + run.pman[(2112, 0)].mass)
    total = energy + mass
    # A distinct nonsymmetric input exercises the extra low nodes on both legs.
    config.minimal_primary_energy = 1.
    run.set_primary_model(baseline.NucleonInput,
                          lambda e: (50 * e**-2.7, 7 * e**-2.5 * (1 + .1 * np.sin(np.log(e)))))
    run.solve()
    errors["smooth_low_threshold"] = check("p,n at lowered threshold")
    endpoint = float(config.X_start + np.sum(dx))
    info = {
        "controls": {"interaction": "SIBYLL2.3D", "atmosphere": "CORSIKA/BK_USStd",
                     "zenith_deg": 0., "observation_height_m": 0., "kernel": "numpy",
                     "energy_axis": "native secondary kinetic GeV; primary total GeV/n",
                     "flux_unit": "cm^-2 s^-1 sr^-1 GeV^-1", "ground_g_cm2": run.density_model.max_X,
                     "default_Euler_endpoint_g_cm2": endpoint},
        "native_grid_average_mass_GeV": mass, "input_nodes": n,
        "output_nodes": len(use), "depth_steps": len(dx), "channels": CHANNELS,
        "forward_adjoint_max_rel_error": errors,
        "response_definition": "Native differential secondary flux per native differential nucleon input cell, both in cm units; no width factor.",
        "database_sha256": baseline.file_hash(config.data_dir / config.mceq_db_fname)}
    with TemporaryDirectory(dir=HERE) as tmp:
        tmp = Path(tmp)
        np.savez_compressed(tmp / "phase_a_response.npz", K=K, total_energy_GeV_n=total,
                            mass_GeV=mass, kinetic_GeV=energy[use])
        (tmp / "cascade_response_checks.json").write_text(json.dumps(info, indent=2) + "\n")
        for item in tmp.iterdir():
            item.replace(RESULTS / item.name)


if __name__ == "__main__":
    main()
