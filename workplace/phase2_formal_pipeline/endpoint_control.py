"""Forward MCEq control for the numerical ground-recording convention."""

import json
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import pandas as pd
from MCEq import config
from crflux import models

from cascade_response import HERE, RESULTS, baseline, CHANNELS
from cascade_study import Response, LIGHT, MEASURED, FULL, pct
from primary import AnnualPrimary, write_table


def cutoff_loss_control(response, primary, run, default):
    """Replay the added low-primary cells with and without MCEq continuous losses."""
    use = (run.e_grid >= .1) & (run.e_grid <= 1000)

    def forward(current, threshold):
        config.minimal_primary_energy = threshold
        current.set_primary_model(baseline.NucleonInput, lambda e: primary.nucleon_flux(e, MEASURED))
        current.solve()
        return np.array([sum(current.get_solution(label, 0) for label in baseline.SECONDARIES[ch])[use]
                         for ch in CHANNELS])

    lowered = forward(run, 1.)
    np.testing.assert_allclose(lowered, response.solve(lambda e: primary.nucleon_flux(e, MEASURED), 1.),
                               rtol=2e-11)
    try:
        config.enable_energy_loss = False
        stripped = baseline.make_run()
        off_default, off_low = (forward(stripped, cutoff) for cutoff in (3., 1.))
    finally:
        config.enable_energy_loss = True
        config.minimal_primary_energy = 3.
    table = response.table(2017, {"on_forward_3_flux": default, "on_forward_1_flux": lowered,
                                  "off_forward_3_flux": off_default, "off_forward_1_flux": off_low,
                                  "on_lowered_pct": pct(lowered, default),
                                  "off_lowered_pct": pct(off_low, off_default)})
    write_table(table, RESULTS / "cutoff_loss_control.csv")


def main():
    method = json.loads((RESULTS / "cascade_checks.json").read_text())["adopted_reconstruction"]
    year = 2017
    response = Response()
    primary = AnnualPrimary(year, reconstruction=method)
    run = baseline.make_run()
    use = (run.e_grid >= .1) & (run.e_grid <= 1000)
    ground = float(run.density_model.max_X)
    flux, endpoint, regression = {}, {}, {}
    inputs = {"h3a_all": None, "p_he": LIGHT, "p_he_co": MEASURED, "full": FULL}
    for exact in (False, True):
        for name, species in inputs.items():
            if name == "h3a_all":
                run.set_primary_model(models.HillasGaisser2012, "H3a")
                calculated = response.h3a()
            else:
                def evaluate(e, species=species):
                    return primary.nucleon_flux(e, species)
                run.set_primary_model(baseline.NucleonInput, evaluate)
                calculated = response.solve(evaluate)
            # int_grid specifies where to record the solution on this profile.
            # Read grid_idx=0 on the exact path, as MCEq may continue stepping.
            run.solve(int_grid=[ground] if exact else None)
            index = 0 if exact else None
            kind = "exact" if exact else "default"
            flux[kind, name] = np.stack([sum(run.get_solution(label, 0, grid_idx=index)
                for label in baseline.SECONDARIES[channel])[use] for channel in CHANNELS])
            steps = run.integration_path[1]
            stop = run.integration_path[3][0] + 1 if exact else len(steps)
            endpoint[kind] = float(config.X_start + np.sum(steps[:stop]))
            print(f"{kind} forward {name}, record at {endpoint[kind]:.9f} g/cm2", flush=True)
            if not exact:
                regression[name] = float(np.max(abs(flux[kind, name] / calculated - 1)))
                np.testing.assert_allclose(flux[kind, name], calculated, rtol=2.e-11, atol=0)
    np.testing.assert_allclose(endpoint["exact"], ground, rtol=0, atol=1.e-9)
    rows = []
    for name in inputs:
        default = flux["default", name]
        exact = flux["exact", name]
        default_delta = pct(default, flux["default", "h3a_all"])
        exact_delta = pct(exact, flux["exact", "h3a_all"])
        rows.append(response.table(year, {
            "default_flux": default, "exact_ground_flux": exact,
            "exact_vs_default_abs_flux_pct": pct(exact, default),
            "default_vs_h3a_pct": default_delta, "exact_ground_vs_h3a_pct": exact_delta,
            "exact_minus_default_contrast_pp": exact_delta - default_delta
        }, composition=name, reconstruction=method))
    table = pd.concat(rows, ignore_index=True)
    target = response.kinetic[[np.argmin(abs(response.kinetic - t)) for t in (.891, 8.913, 28.184)]]
    keys = table[table.kinetic_GeV.isin(target)]
    info = {"year": year, "ground_g_cm2": ground, "recorded_depth_g_cm2": endpoint,
            "default_forward_vs_response_max_abs_relative": regression,
            "max_abs_contrast_change_key_points_pp": float(keys.exact_minus_default_contrast_pp.abs().max()),
            "max_abs_contrast_change_all_nodes_pp": float(table.exact_minus_default_contrast_pp.abs().max()),
            "convention": "Identical BK_USStd density and geometry; exact recording at the physical ground vs archived default last Euler step. Both contrasts use their own identically recorded H3a reference."}
    with TemporaryDirectory(dir=HERE) as tmp:
        tmp = Path(tmp)
        for name, data in (("endpoint_control", table), ("endpoint_key_2017", keys)):
            data.to_csv(tmp / (name + ".csv"), index=False, float_format="%.17g")
        (tmp / "endpoint_checks.json").write_text(json.dumps(info, indent=2) + "\n")
        for file in tmp.iterdir():
            file.replace(RESULTS / file.name)
    cutoff_loss_control(response, primary, run, flux["default", "p_he_co"])
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
