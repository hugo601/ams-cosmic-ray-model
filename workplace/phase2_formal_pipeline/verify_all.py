"""Check Phase A products, verify input provenance and record reproducible artifacts."""
import argparse
import json
import platform
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path
from stat import S_IMODE

import numpy as np
import pandas as pd
from PIL import Image

from exposure import BR_CAL, SYMBOLS, RAW
from published_tables import TABLES, archive

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / "results"
BASE = HERE.parent / "p_he_site_atmosphere"
YEARS = set(range(2011,2020))
EIGHT = {"proton","helium","carbon","oxygen","lithium","beryllium","boron","nitrogen"}
METHODS = {"independent","continuous","internal_only"}


def read(name):
    return pd.read_csv(RESULTS / (name + ".csv"),float_precision="round_trip")


def read_json(name):
    return json.loads((RESULTS / (name + ".json")).read_text())


def hashes(paths):
    result = {}
    for path in sorted(paths):
        with path.open("rb") as fp:
            result[path.relative_to(ROOT).as_posix()] = file_digest(fp, "sha256").hexdigest()
    return result


def inputs():
    processed = ROOT / "data/processed"
    clean = processed / "annual_proton_clean"
    return hashes([
        BR_CAL, RAW / "ams_proton_daily.csv", RAW / "ams_helium_daily.csv",
        *[RAW / f"ams_{s}_bartels.csv" for s in SYMBOLS],
        *[processed / f"ams_{s}_bartels_calendar_year.csv" for s in SYMBOLS],
        *[RAW / f"ams_{s}_time_averaged.csv" for s in ("carbon","oxygen")],
        *[archive(s) for s in TABLES],
        clean / "annual_proton_total_energy.csv", clean / "annual_proton_rigidity.csv",
        ROOT / "scripts/learnbymyself/midpoint_2017/results/bin_integrals.csv",
        ROOT / "independent_research_2026-11-08/data/high_energy/ams_wide.csv",
        ROOT / "data/mceq/mceq_db_lext_dpm193_v142.h5", ROOT / "data/mceq_manifest.json",
        ROOT / "references/AMS_nuclei_Bartels_tables.pdf",
        *[BASE / "results" / f for f in ("p_he_annual_rigidity.csv","p_he_measured_bins.csv","baseline_flux.csv")],
        BASE / "primary.py", BASE / "cascade.py", ROOT / "scripts/annual_nuclei_root.py",
        ROOT / "requirements.lock.txt"])


def finite(frame, cols):
    assert np.isfinite(frame[cols].to_numpy(dtype=float)).all(), cols


def provenance():
    data_inputs = inputs()
    checks = read_json("cascade_checks")
    transport = read_json("cascade_response_checks")
    db_key = "data/mceq/mceq_db_lext_dpm193_v142.h5"
    db_manifest = json.loads((ROOT / "data/mceq_manifest.json").read_text())
    assert data_inputs[db_key] == transport["database_sha256"] == db_manifest["sha256"]
    products = [p for p in RESULTS.rglob("*") if p.is_file()
                and p.relative_to(RESULTS).parts[0] != "phase_b"
                and p.name not in ("verification.json","metadata.json")]
    products += list((HERE / "figures").glob("*.png")) + list(HERE.glob("*.md"))
    return dict(scope="Phase A / WP1 and WP3", command="bash workplace/phase2_formal_pipeline/run_all.sh",
                python=platform.python_version(), versions={p:version(p) for p in
                ("MCEq","crflux","particletools","pandas","numpy","scipy","h5py","matplotlib","Pillow")},
                years=sorted(YEARS), controls=transport["controls"], mass_GeV=transport["native_grid_average_mass_GeV"],
                primary_scheme="ams7yr_ams13_h3a (C/O time-averaged above 60.3 GV; Z>8 from 13 official AMS heavy elements)",
                adopted_reconstruction=checks["adopted_reconstruction"],
                default_minimal_primary_energy_GeV_n=3.,
                actual_first_nodes_GeV_n=checks["actual_first_primary_node_GeV_n"],
                input_sha256=data_inputs, pipeline_sha256=hashes([*HERE.glob("*.py"), HERE / "run_all.sh"]),
                product_sha256=hashes(products))


def physics_checks():
    stats = {}
    inv = read("heavy_nuclei_inventory")
    br = inv[inv.cadence == "Bartels"]
    assert set(br.species) == set(SYMBOLS.values()) and (br.rows == 147 * 40).all()
    assert (br.missing_BR == "2472 2473 2526 2535 2541 2542 2549 2550 2551").all()
    assert set(inv.loc[inv.cadence == "published_time_average","species"]) == set(TABLES)
    exp = read("annual_exposure_summary")
    daily, br = exp[exp.cadence == "daily_joint"], exp[exp.cadence == "Bartels"]
    assert len(exp) == 9*2 + 12*7 and not exp.duplicated(["year","cadence","species"]).any()
    assert br.min_effective_observation_dates_per_bin.isna().all()
    assert daily.min_effective_observation_dates_per_bin.notna().all()
    np.testing.assert_allclose(exp.coverage_fraction_min, exp.min_represented_days_per_bin/exp.calendar_days)
    assert (daily[daily.year == 2019].source_periods == 174).all()
    assert (br[br.year == 2019].represented_days_any_bin == 290).all()
    stats["observed_daily_and_nominal_BR_annual_rows"] = len(exp)

    bins = read("primary_bins")
    assert set(bins.year) == YEARS and set(bins.species) == EIGHT
    from primary import check_high_rigidity_hook
    check_high_rigidity_hook(bins)
    stats["external_primary_callback_100_GV"] = "synthetic boundary and invalid-input checks passed"
    key = ["year","species","rmin_GV","rmax_GV"]
    assert not bins.duplicated(key).any()
    files = list((RESULTS / "annual_spectra").glob("*.csv"))
    assert len(files) == 36
    assert all(S_IMODE(f.stat().st_mode) == 0o644 for f in
               [*files, RESULTS / "primary_bins.csv", RESULTS / "auxiliary_tail_parameters.csv"])
    for (year, name), part in bins[bins.species.isin(["proton","helium","carbon","oxygen"])].groupby(["year","species"]):
        table = read(f"annual_spectra/{year}_{name}")
        pd.testing.assert_frame_equal(part.reset_index(drop=True),table,check_dtype=False,check_exact=True)
    audit = read("bin_area_checks")
    cols = ["relative_area_error_R","relative_area_error_EN"]
    finite(audit,cols)
    assert set(audit.reconstruction) == METHODS
    for _, group in audit.groupby("reconstruction"):
        assert len(group) == len(bins) and not group.duplicated(key).any()
        assert len(group.merge(bins[key],on=key,validate="one_to_one")) == len(bins)
    area_error = audit[cols].abs().to_numpy().max()
    assert area_error < 1e-12
    stats.update(annual_bins=len(bins), exported_annual_core_files=len(files), max_rel_bin_area_error=area_error)

    edges = read("edge_audit")
    finite(edges,["R_GV","J_left","J_right","relative_jump_pct","gamma_left","gamma_right"])
    np.testing.assert_allclose(edges.relative_jump_pct,100*(edges.J_right/edges.J_left-1),atol=1e-12)
    for (_, _, method), part in edges.groupby(["year","species","reconstruction"]):
        assert {60.3,100.}.issubset(set(part.R_GV)) and (part.edge_kind == "tail_match").sum() == 1
        if method == "continuous":
            assert part.relative_jump_pct.abs().max() < 1e-9
    assert len(read("worst_internal_edges")) == len(METHODS)*9*8
    assert read("group_tail_joins").relative_jump_pct.abs().max() < 1e-9
    midpoint = read("midpoint_decomposition")
    assert len(midpoint) == 2*30
    np.testing.assert_allclose(midpoint.exact_midpoint_assignment_pp+midpoint.amplitude_residual_on_area_pp,
                               midpoint.original_spline_area_error_pct,atol=1e-12)
    e28 = midpoint[(midpoint.bin == 28) & (midpoint.coordinate == "total_energy_GeV")].iloc[0]
    assert abs(e28.original_spline_area_error_pct - 6.92420029) < 1e-6
    stats["historical_bin28_spline_bias_pct"] = e28.original_spline_area_error_pct

    chosen = read_json("cascade_checks")
    recon = read("reconstruction_flux")
    assert len(recon) == 9*4*3*40 and set(recon.year) == YEARS
    effects = recon[["continuous_vs_independent_pct","internal_only_vs_independent_pct"]].abs().to_numpy().max()
    assert chosen["adopted_reconstruction"] == ("continuous" if effects > .1 else "independent")
    response = read_json("cascade_response_checks")
    assert max(response["forward_adjoint_max_rel_error"].values()) < 2e-11
    regression = max(chosen["archived_p_phe_h3a_max_relative"].values())
    assert regression < 2e-10 and chosen["archived_regression_rows_per_flux"] == 810
    scores = read("composition_key_2017")
    assert len(scores) == 9 and set(scores.channel) == {"mu","numu","nue"}
    for col in ["p", "p_he", "p_he_co", "full_low", "full_central", "full_high"]:
        np.testing.assert_allclose(scores[col + "_vs_h3a_pct"],100*(scores[col + "_flux"]/scores.h3a_all_flux-1),atol=1e-12)
    components = read("composition_decomposition")
    cols = ["light_spectra_difference_pp","h3a_heavy_reference_removed_pp","added_co_pp","added_extra_pp"]
    np.testing.assert_allclose(components[cols].sum(axis=1),components.total_vs_h3a_pct,atol=1e-11)
    assert components.linear_closure_pp.abs().max() < 1e-10
    fluxes = read("heavy_flux_contributions")
    assert set(fluxes.species) == EIGHT.difference({"proton","helium"}) | {"intermediate","iron"}
    assert len(fluxes) == 9*3*40*8
    mass = read("mass_sensitivity")
    cutoff = read("cutoff_sensitivity")
    assert set(mass.cutoff_GeV_n) == {1.,3.}
    for _, table in mass.groupby("cutoff_GeV_n"):
        assert len(table) == len(cutoff) == 9*3*40
        assert len(table[table.kinetic_GeV <= 3]) == 9*3*15
    for frame, base, var, change in [
            (mass,"physical_flux","grid_mass_flux","grid_vs_physical_pct"),
            (mass,"physical_flux","physical_kinetic_aligned_flux","kinetic_vs_total_aligned_pct"),
            (cutoff,"default_3_flux","lowered_1_flux","lowered_vs_default_pct")]:
        np.testing.assert_allclose(frame[change],100*(frame[var]/frame[base]-1),atol=1e-12)
    loss = read("cutoff_loss_control")
    assert len(loss) == 3*40
    expected = cutoff.query("year == 2017").merge(loss,on=["channel","kinetic_GeV"],validate="one_to_one")
    np.testing.assert_allclose(expected.on_lowered_pct,expected.lowered_vs_default_pct,atol=2e-10)
    assert loss.query("channel == 'mu'").on_lowered_pct.min() < -.008
    assert loss.query("channel == 'mu'").off_lowered_pct.min() >= -1e-9
    isotope = read("isotope_sensitivity")
    bounds = isotope.query("species == 'LiBeBN_mixture'")
    assert len(bounds) == 9*3*40*2 and (bounds.lower_vs_default_pct <= 0.).all() and (bounds.upper_vs_default_pct >= 0.).all()
    stats["max_fixed_isotope_mixture_effect_pct"] = bounds[["lower_vs_default_pct","upper_vs_default_pct"]].abs().to_numpy().max()
    endpoints = read("endpoint_key_2017")
    assert len(endpoints) == 4*3*3
    np.testing.assert_allclose(endpoints.exact_minus_default_contrast_pp,
        endpoints.exact_ground_vs_h3a_pct-endpoints.default_vs_h3a_pct,atol=1e-12)
    stats.update(max_reconstruction_effect_pct=effects,max_baseline_replay_relative_error=regression,
                 max_endpoint_key_contrast_change_pp=endpoints.exact_minus_default_contrast_pp.abs().max())
    heavy = read("published_group_crosscheck")
    assert len(heavy) == 36 and heavy.max_bin_area_error.max() < 1e-12
    assert heavy.query("subset == 'Ne+Mg+Si+Fe'").last_injected_GeV_n.between(1122,1124).all()
    np.testing.assert_allclose(heavy.difference_pp_of_unrestricted_h3a,
        100*(heavy.published_subtotal_flux-heavy.group_central_flux)/heavy.h3a_all_unrestricted_flux,atol=1e-12)
    hybrids = heavy.merge(scores, on=["channel","kinetic_GeV"],validate="many_to_one")
    np.testing.assert_allclose(hybrids.historical_group_2017_vs_unrestricted_h3a_pct,
        hybrids.full_central_vs_h3a_pct - hybrids.difference_pp_of_unrestricted_h3a,atol=1e-12)
    for name in ["carbon_oxygen_annual_spectra","composition_2017","internal_edge_jumps",
                 "midpoint_decomposition","secondary_method_sensitivities"]:
        with Image.open(HERE / "figures" / (name+".png")) as picture:
            picture.verify()
    for doc in ["README.md","primary_spectra.md","heavy_nuclei_inventory.md","composition_report.md","diagnostics_summary.md"]:
        assert (HERE / doc).stat().st_size > 0
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record",action="store_true",help="Record a verified build, preserving the input lock")
    parser.add_argument("--phase-b",action="store_true",help="Also verify the Phase B products")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Verification requires Python assertions enabled")
    stats, current = physics_checks(), provenance()
    meta = RESULTS / "metadata.json"
    if meta.exists():
        old = json.loads(meta.read_text())
        if current["input_sha256"] != old["input_sha256"]:
            raise ValueError("Input SHA-256 mismatch with recorded Phase A dataset")
        if not args.record and old != current:
            raise ValueError("Software, code, parameters or product hashes differ from the recorded build")
    elif not args.record:
        raise FileNotFoundError("Run the full pipeline to create metadata.json")
    if args.record:
        tmp = meta.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(current,ensure_ascii=False,indent=2)+"\n")
        tmp.replace(meta)
    result = dict(status="passed",**stats, hashed_inputs=len(current["input_sha256"]),
                  hashed_products=len(current["product_sha256"]))
    print(json.dumps(result,indent=2))
    if args.record:
        verification = RESULTS / "verification.json"
        tmp = verification.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(result,indent=2)+"\n")
        tmp.replace(verification)
    if args.phase_b:
        from phase_b.verify import verify
        verify(args.record)


if __name__ == "__main__":
    main()
