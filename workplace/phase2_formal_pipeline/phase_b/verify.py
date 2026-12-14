"""Independent Phase B numerical validation and reproducibility manifest."""
import argparse
import json
from importlib.metadata import version
from pathlib import Path
from stat import S_IMODE

import numpy as np
import pandas as pd
from PIL import Image

from cascade_study import Response
from primary import AUX, CORE
from .ams_uncertainty import RIGIDITY_SCENARIOS, TOTAL_REL_COLUMNS
from .primary_scheme import digest, HighTable
from .report import read
from .transport import CHANNELS, DIRECTORY, FIG, OUT, ROOT, SITES, YEAR


def info(name):
    return json.loads((OUT/(name+".json")).read_text(encoding="utf-8"))


def site_checks(response):
    months,hours,summary,control,decomp = (read(name) for name in
        ("site_monthly_flux","site_solar_time_flux","site_sampling_summary","site_column_cases","site_shape_column"))
    size = len(SITES)*3*len(CHANNELS)*int((response.kinetic<100).sum())
    assert len(months) == size*12*5 and len(hours) == size*12*8 and len(summary) == size*5
    assert len(control) == size*2*3 and len(decomp) == size
    assert set(months.site) == set(SITES) and set(months.month) == set(range(1,13)) and set(months.theta_deg) == {0,30,60}
    assert (months.flux > 0).all() and (hours.flux > 0).all()
    keys = ["site","theta_deg","channel","kinetic_GeV","month"]
    average = hours.groupby(keys).flux.mean()
    selected = months[months.method == "mean_3h_flux"].set_index(keys).sort_index().flux
    np.testing.assert_allclose(average,selected,rtol=2e-14)
    fixed = control[control.method == "shape_only"]
    np.testing.assert_allclose(fixed.slant_X_g_cm2,fixed.fixed_column_g_cm2,rtol=2e-12)
    ground = control[control.method == "column_only"].merge(control[control.method == "both"],
                                                           on=keys,validate="one_to_one")
    np.testing.assert_allclose(ground.slant_X_g_cm2_x,ground.slant_X_g_cm2_y,rtol=2e-12)
    np.testing.assert_allclose(decomp.shape_only_pp_of_unmodified_jan+decomp.column_only_pp_of_unmodified_jan+
                               decomp.interaction_pp,decomp.both_pp_of_unmodified_jan,atol=2e-13)
    site = info("site_checks")
    assert site["day_count"] == 365 and site["year"] == YEAR and site["archived_replay_max_relative"] < 2e-10
    audit = read("juno_month_start_audit")
    first = audit[audit["sample"]=="month_name"].set_index("month")
    mean = audit[audit["sample"]=="monthly_mean_noon"].set_index("month")
    column = audit[audit["sample"]=="monthly_shape_at_day1_column"].set_index("month")
    assert len(audit) == 10 and first.day_of_year.to_dict() == {1:1,7:182}
    np.testing.assert_allclose(first.column_g_cm2,column.column_g_cm2,atol=1e-8,rtol=0.)
    source = months.query("site == 'JUNO' and theta_deg == 0 and channel == 'mu'").merge(
        audit.loc[audit["sample"].isin(["month_name","monthly_mean_noon"]),
                  ["month","kinetic_GeV","sample","flux","column_g_cm2"]].assign(
            method=lambda d:d["sample"].map({"month_name":"representative_noon","monthly_mean_noon":"daily_noon"})),
        on=["month","kinetic_GeV","method"],validate="one_to_one")
    assert len(source) == 4
    np.testing.assert_allclose(source.flux_x,source.flux_y,rtol=2e-12)
    np.testing.assert_allclose(source.slant_X_g_cm2,source.column_g_cm2,rtol=2e-12)
    assert mean.loc[7,"flux"] > mean.loc[1,"flux"] and mean.loc[7,"flux"] < column.loc[1,"flux"]
    return {"paired_monthly_rows":len(months),"solved_solar_time_rows":len(hours),
            "juno_january_day1_column_shortfall_g_cm2":float(mean.loc[1,"column_g_cm2"]-first.loc[1,"column_g_cm2"]),
            "archived_representative_replay_relative":site["archived_replay_max_relative"]}


def uncertainty_checks():
    absolute,annual = read("ams_flux_uncertainty"),read("ams_ratio_uncertainty")
    assert len(absolute) == 9*3*3*40 and len(annual) == 2*3*3*40
    assert set(annual.denominator_year) == {2017} and set(annual.year) == {2014,2015}
    for data,ref in [(absolute,"central_flux"),(annual,"ratio")]:
        assert (data[ref] > 0.).all()
        for suffix,systematic in RIGIDITY_SCENARIOS.items():
            rigidity = sum(data["sigma_"+name]**2 for name in systematic)
            for case in ("independent","correlated"):
                system = data[f"sigma_syst_{case}_td{suffix}"]
                total = data[f"sigma_total_{case}_td{suffix}"]
                np.testing.assert_allclose(system**2,data["sigma_td_"+case]**2+rigidity,rtol=4e-13,atol=0.)
                np.testing.assert_allclose(total,np.hypot(system,data.sigma_stat),rtol=3e-14)
                np.testing.assert_allclose(data[f"sigma_total_{case}_td{suffix}_rel_pct"],100*total/data[ref],rtol=3e-14)
    # Check the ratio against an independent two-year propagation. This fails if one TD
    # nuisance is reused across both years, even when all variance sums are internally consistent.
    key = ["channel","kinetic_GeV","composition"]
    cols = [*key,"year","central_flux","sigma_td_correlated"]
    numerator = absolute[cols].rename(columns={"central_flux":"num_flux","sigma_td_correlated":"num_td"})
    denominator = absolute[cols].rename(columns={"year":"denominator_year","central_flux":"den_flux","sigma_td_correlated":"den_td"})
    check = annual.merge(numerator,on=[*key,"year"],validate="many_to_one").merge(
        denominator,on=[*key,"denominator_year"],validate="many_to_one")
    assert len(check) == len(annual)
    np.testing.assert_allclose(check.ratio,check.num_flux/check.den_flux,rtol=2e-14)
    expected_td = np.hypot(check.num_td,check.ratio*check.den_td)/check.den_flux
    np.testing.assert_allclose(check.sigma_td_correlated,expected_td,rtol=4e-14,atol=0.)
    key_budget = read("error_budget")
    key_scenarios = key_budget[list(TOTAL_REL_COLUMNS)]
    np.testing.assert_array_equal(key_budget.ams_lower_rel_pct,key_scenarios.min(axis=1))
    np.testing.assert_array_equal(key_budget.ams_segment_correlated_rel_pct,key_budget.sigma_total_correlated_td_segment_correlated_rel_pct)
    np.testing.assert_array_equal(key_budget.ams_upper_rel_pct,key_scenarios.max(axis=1))
    np.testing.assert_allclose(key_budget.ams_lower_rel_pct,key_budget.sigma_total_independent_td_rel_pct,rtol=1e-12)
    np.testing.assert_allclose(key_budget.ams_upper_rel_pct,key_budget.sigma_total_correlated_td_joint_correlated_rel_pct,rtol=1e-12)
    node = (check.year == 2014) & (check.channel == "mu") & (check.composition == "full")
    selected = check[node & np.isclose(check.kinetic_GeV,8.913,atol=.001)].iloc[0]
    assert .0014 < selected.sigma_total_correlated_td < .0016 and abs(selected.ratio-1.) < selected.sigma_total_correlated_td
    return {"AMS_absolute_rows":len(absolute),"AMS_annual_ratio_rows":len(annual),
            "AMS_independent_year_TD_checks":len(check),"AMS_absolute_systematic_scenarios":3,
            "muon_8p913_GeV_2014_2017_correlated_TD_total_pp":100*selected.sigma_total_correlated_td}


def validate_catalogue(location, scheme, groups):
    record = json.loads((location/"manifest.json").read_text(encoding="utf-8"))
    assert record["primary_scheme"] == scheme and record["years"] == list(range(2011,2020))
    for rel,sha in record["product_sha256"].items():
        piece = location/rel
        assert digest(piece) == sha and S_IMODE(piece.stat().st_mode) == 0o644
    master = pd.read_csv(location/"primary_catalog_master.csv",float_precision="round_trip")
    assert len(master) > 4545 and (master.mean_JR > 0.).all() and (master.EN_high_GeV > master.EN_low_GeV).all()
    np.testing.assert_allclose(master.integral_JR,master.mean_JR*(master.rmax_GV-master.rmin_GV),rtol=3e-14)
    np.testing.assert_allclose(master.integral_JR,master.mean_JEN*(master.EN_high_GeV-master.EN_low_GeV),rtol=3e-14)
    native = pd.read_csv(location/"mceq_nucleon_input.csv",float_precision="round_trip")
    assert len(native) == 9*121 and not native.duplicated(["year","EN_GeV_n"]).any()
    if groups:
        splices = pd.read_csv(location/"group_splices.csv")
        assert len(splices) == groups*9
        switched = master[master.source.str.startswith("honda_group")]
        np.testing.assert_allclose(switched.groupby(["year","owner"]).rmin_GV.min(),100.)
    else:
        assert not master.source.str.startswith("honda_group").any()
    return len(master)


def physics():
    response = Response()
    results = {**site_checks(response),**uncertainty_checks()}
    hadron = read("hadronic_flux")
    assert set(hadron.model) == {"SIBYLL23D","EPOSLHC","QGSJETII04"} and len(hadron) == 3*3*3*40
    np.testing.assert_allclose(hadron.vs_sibyll_pct,100*(hadron.flux/hadron.sibyll_flux-1),atol=1e-12)
    assert hadron.direct_rel_diff.abs().max() < 2e-11 and (hadron.flux > 0.).all()
    results["hadronic_model_count"] = hadron.model.nunique()
    checks = info("primary_checks")
    assert checks["five_mass_groups"]["synthetic_splices"] == 5
    assert checks["element_resolved"]["synthetic_splices"] == 10
    library = OUT/"primary_catalog"
    results["annual_catalogue_bins"] = validate_catalogue(library/"ams7yr_h3a","ams7yr_h3a",0)
    external = checks["honda_group"]
    if external["status"] == "external_configured":
        high = HighTable(external["config"])
        results["external_catalogue_bins"] = validate_catalogue(library/"honda_group","honda_group",len(high.buckets))
    results["Honda_primary_status"] = external["status"]
    era = info("era5_checks")
    assert era["synthetic_netcdf_import"] == "passed" and era["synthetic_column_relative_error"] < 1.e-5
    assert era["synthetic_MCEq_forward_relative_error"] < 2.e-11
    if era["status"] == "real_ERA5_compared":
        compared = read("era5_vs_msis")
        assert len(compared) and set(compared.site).issubset(SITES)
        np.testing.assert_allclose(compared.era5_vs_msis_pct,100*(compared.era5_flux/compared.msis_flux-1.),atol=1e-12)
    results["ERA5_status"] = era["status"]
    honda = info("honda_checks")
    public = read("hkkm2014_aligned")
    assert len(honda["public_inputs_sha256"]) == 4 and honda["synthetic_matched_relative_error"] < 2.e-12
    assert set(public.site) == set(SITES) and set(public.channel) == {"numu","nue"} and (public.mceq_m2 > 0.).all()
    np.testing.assert_allclose(public.mceq_vs_honda_pct,100*(public.mceq_m2/public.honda_m2-1.),atol=1e-12)
    if honda["status"] == "group_same_input_compared":
        assert len(read("honda_matched_flux")) == honda["external_rows"]
    results["Honda_secondary_status"] = honda["status"]
    results["public_HKKM_aligned_rows"] = len(public)
    assert len(read("error_budget")) == 12 and (OUT/"report.md").stat().st_size > 1000
    for name in ("site_atmosphere_sampling","hadronic_comparison","ams_uncertainty","hkkm2014_context"):
        with Image.open(FIG/(name+".png")) as image:
            image.verify()
    return results


def provenance():
    def checksums(files):
        return {path.relative_to(ROOT).as_posix():digest(path) for path in sorted(files)}
    base = ROOT/"workplace/p_he_site_atmosphere"
    honda,era,primary = (info(name+"_checks") for name in ("honda","era5","primary"))
    source = [DIRECTORY/"results/metadata.json",base/"results/site_atm_only.csv",base/"results/baseline_ratios.csv",
              *[ROOT/file for file in honda["public_inputs_sha256"]],
              *[ROOT/f"outputs/annual_nuclei/{name}_bartels/annual_covariance.csv" for name in (*CORE[2:],*AUX)]]
    extras = {}
    if era["status"] == "real_ERA5_compared":
        extras["ERA5"] = {str(path):digest(path) for path in
                         ([era["profiles_file"]] if era["profiles_file"] else [p for _,a,b in era["netcdf_files"] for p in (a,b)])}
    if primary["honda_group"]["status"] == "external_configured":
        high = HighTable(primary["honda_group"]["config"])
        extras["Honda_primary"] = {str(path):digest(path) for path in (high.path,high.file)}
    if honda["status"] == "group_same_input_compared":
        extras["Honda_secondary"] = {str(path):digest(path) for path in (honda["group_config"],honda["group_table"])}
    products = [p for p in OUT.rglob("*") if p.is_file() and p.name not in ("metadata.json","verification.json")]
    return dict(command="bash workplace/phase2_formal_pipeline/phase_b/run.sh",
                years=list(range(2011,2020)),versions={p:version(p) for p in ("MCEq","crflux","numpy","pandas","scipy","h5py")},
                controls=info("site_checks"),input_sha256=checksums(source),external_input_sha256=extras,
                code_sha256=checksums([*Path(__file__).parent.glob("*.py"),*Path(__file__).parent.glob("*.json"),
                                       *Path(__file__).parent.glob("*.md"),Path(__file__).parent/"run.sh"]),
                product_sha256=checksums(products+list(FIG.glob("*.png"))))


def verify(record=False):
    stats, meta = physics(),provenance()
    target = OUT/"metadata.json"
    if record:
        for name, contents in [(target,meta),(OUT/"verification.json",{"status":"passed",**stats})]:
            stage = name.with_suffix(".tmp")
            stage.write_text(json.dumps(contents,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
            stage.replace(name)
    elif json.loads(target.read_text(encoding="utf-8")) != meta:
        raise ValueError("Phase B input, code or output fingerprint differs from the recorded build")
    print(json.dumps({"status":"passed",**stats},indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record",action="store_true")
    verify(p.parse_args().record)
