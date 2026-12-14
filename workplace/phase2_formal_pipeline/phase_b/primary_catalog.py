"""Build the formal annual spectrum catalogue and full response for either primary scheme."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from numpy.polynomial.legendre import leggauss

from cascade_study import LIGHT, MEASURED, FULL, Response
from primary import GROUP_ELEMENTS, GROUPS, NUCLEI, YEARS, AnnualPrimary, load_bins, write_table
from .primary_scheme import MODES, HighTable, SplicedPrimary, group_nucleus, from_axis, check_adapter, digest, synthetic_table
from .transport import DIRECTORY, OUT, prepare

DOCK = DIRECTORY/"inputs/honda_primary.json"
ERROR_FIELDS = ["stat_JR","td_ind_JR","td_corr_JR","ti_corr_JR","total_syst_JR",
                "effective_days","represented_days","coverage_fraction"]
NODES, WEIGHTS = leggauss(48)


def integrate(function, lo, hi):
    lo, hi = np.atleast_1d(lo),np.atleast_1d(hi)
    r = lo[:,None]+(hi-lo)[:,None]*(1+NODES)/2
    return np.asarray(function(r.ravel())).reshape(r.shape)@(WEIGHTS/2)


def records(year, name, owner, n, lo, hi, mean, source):
    elo, ehi = n.energy_per_nucleon(lo), n.energy_per_nucleon(hi)
    integral = mean*(hi-lo)
    return pd.DataFrame(dict(year=year,component=name,owner=owner,Z=n.Z,A=n.A,nuclear_mass_GeV=n.mass,
                  source=source,rmin_GV=lo,rmax_GV=hi,EN_low_GeV=elo,EN_high_GeV=ehi,
                  mean_JR=mean,integral_JR=integral,mean_JEN=integral/(ehi-elo)))


def continuous_bins(low, high):
    return np.geomspace(low,high,max(2,int(np.ceil(8*np.log10(high/low)))+1))


def annual_records(year, curve, en, high):
    parts = []
    low_year = load_bins().query("year == @year")
    owner = {name:b for b in high.buckets.values() for name in b.members} if high else {}
    for name,spectrum in curve.curves.items():
        n = spectrum.nucleus
        view = low_year[low_year.species == name].sort_values("rmin_GV")
        bucket = owner.get(name)
        boundary = bucket.edge_energy if bucket else en[-1]
        r_boundary = float(n.rigidity(boundary))
        lo = spectrum.lo
        # Exact 100 GV seams in p/He and some C/O models can differ by one ulp after inversion.
        use = lo < r_boundary*(1.-2e-14)
        right = np.minimum(spectrum.hi[use],r_boundary)
        full = np.isclose(right,spectrum.hi[use],rtol=2e-14,atol=0.)
        right[full] = spectrum.hi[use][full]
        selected = view.loc[use].reset_index(drop=True)
        means = selected.mean_JR.to_numpy(copy=True)
        for local in np.flatnonzero(~full):
            index = np.flatnonzero(use)[local]
            means[local] = integrate(lambda r: spectrum.rigidity_value(index,r),lo[use][local],right[local])[0]
        binned = records(year,name,bucket.name if bucket else name,n,lo[use],right,means,selected.source)
        binned["origin_R_low_GV"],binned["origin_R_high_GV"] = selected.rmin_GV,selected.rmax_GV
        for key in ERROR_FIELDS:
            binned[key] = (selected[key]*means/selected.mean_JR if key.endswith("_JR") else selected[key])
        parts.append(binned)
        if r_boundary > spectrum.hi[-1]*(1.+2e-14):
            edges = continuous_bins(spectrum.hi[-1],r_boundary)
            parts.append(records(year,name,bucket.name if bucket else name,n,edges[:-1],edges[1:],
                                 integrate(spectrum.tail_jr,edges[:-1],edges[1:]),"scaled_H3a_tail"))
    for group_name in GROUPS:
        bucket = owner.get(group_name)
        for el in GROUP_ELEMENTS[group_name]:
            spec = curve.heavy_curves[el]
            n = spec.nucleus
            boundary = bucket.edge_energy if bucket else en[-1]
            r_boundary = float(n.rigidity(boundary))
            lo = spec.lo
            use = lo < r_boundary*(1.-2e-14)
            right = np.minimum(spec.hi[use], r_boundary)
            full = np.isclose(right, spec.hi[use], rtol=2e-14, atol=0.)
            right[full] = spec.hi[use][full]
            idx_used = np.flatnonzero(use)
            means = np.empty(len(idx_used), dtype=float)
            sources = []
            for local, idx in enumerate(idx_used):
                r0, r1 = float(lo[idx]), float(right[local])
                if r0 < 60.3:
                    means[local] = integrate(
                        lambda r, k=idx: spec.rigidity_value(k, r) * curve.oxygen_modulation(r),
                        r0, r1)[0]
                    sources.append("AMS_published_O_modulated")
                else:
                    means[local] = (float(spec.mean[idx]) if full[local]
                                    else integrate(lambda r, k=idx: spec.rigidity_value(k, r), r0, r1)[0])
                    sources.append("AMS_published_heavy")
            binned = records(year, el, bucket.name if bucket else group_name, n, lo[use], right, means, sources)
            binned["origin_R_low_GV"], binned["origin_R_high_GV"] = spec.lo[use], spec.hi[use]
            scale = means / spec.mean[use]
            binned["stat_JR"] = spec.stat[use] * scale
            binned["total_syst_JR"] = spec.syst[use] * scale
            parts.append(binned)
            if r_boundary > spec.hi[-1]*(1.+2e-14):
                edges = continuous_bins(spec.hi[-1], r_boundary)
                parts.append(records(year, el, bucket.name if bucket else group_name, n, edges[:-1], edges[1:],
                                     integrate(spec.tail_jr, edges[:-1], edges[1:]), "scaled_H3a_tail"))
    if high:
        for name,bucket in high.buckets.items():
            n = bucket.nucleus
            # Evaluate the native endpoint explicitly; quadrature only samples the interior.
            high.nuclear_flux(name,np.array([bucket.edge_energy,en[-1]]))
            nodes = high.nodes[name][0]
            raw = n.rigidity(from_axis(high.axis,nodes,n))
            end = float(n.rigidity(en[-1]))
            edges = np.r_[100.,raw[(raw > 100.*(1+2e-14)) & (raw < end*(1-2e-14))],end]
            means = integrate(lambda r:high.nuclear_flux(name,n.energy_per_nucleon(r))/
                              n.dr_den(n.energy_per_nucleon(r),r),edges[:-1],edges[1:])
            table_end = float(n.rigidity(high.last_table_energy(name)))
            source = np.where(edges[:-1] > table_end*(1.-2e-14),"honda_group_power_law","honda_group_table")
            parts.append(records(year,name,name,n,edges[:-1],edges[1:],means,source))
    return pd.concat(parts,ignore_index=True)


def join_report(year, model):
    rows = []
    step = 1.e-5
    for name,bucket in model.high.buckets.items():
        edge = bucket.edge_energy
        ev = edge*np.exp(np.r_[-2*step,-step,0.,step])
        pn = np.array(model.primary_group(name,ev))
        both = pn.sum(axis=0)
        gamma_left = -np.log(both[1]/both[0])/step
        gamma_right = -np.log(both[3]/both[2])/step
        left = both[1]*np.exp(-step*gamma_left)
        rows.append(dict(year=year,owner=name,left_members=" ".join(bucket.members),R_representative_GV=100.,
                         energy_nucleon_GeV=edge,left_nucleons=left,right_nucleons=both[2],
                         jump_pct=100*(both[2]/left-1),gamma_E_left=gamma_left,gamma_E_right=gamma_right))
    return rows


def build(high=None, output=None, years=YEARS):
    response = Response()
    output = output or (OUT/"primary_catalog"/("honda_group" if high else "ams7yr_h3a"))
    output.mkdir(parents=True,exist_ok=True)
    names = {"p_he":LIGHT,"p_he_co":MEASURED,"full":FULL}
    if high and high.mode == "five_mass_groups":
        names = {"p_he":LIGHT,"p_he_cno":(*LIGHT,*high.buckets["cno"].members),"full":FULL}
    source_data, families, fluxes, joins = [],[],[],[]
    en = response.energy
    h3a = response.h3a()
    for year in years:
        baseline = AnnualPrimary(year)
        model = SplicedPrimary(year,high) if high else baseline
        families.append(annual_records(year,baseline,en,high))
        if high:
            joins.extend(join_report(year,model))
        p,n = model.nucleon_flux(en,FULL)
        source_data.append(pd.DataFrame(dict(year=year,EN_GeV_n=en,proton_flux_m2=p,neutron_flux_m2=n,
                                             accepted_primary_node=np.arange(len(en))>=response.start(3.))))
        for name,members in names.items():
            original = response.solve(lambda x:baseline.nucleon_flux(x,members))
            flux = response.solve(lambda x:model.nucleon_flux(x,members))
            fluxes.append(response.table(year,{"flux":flux,"h3a_flux":h3a,"ams7yr_h3a_flux":original,
                "vs_ams7yr_h3a_pct":100*(flux/original-1.)},composition=name))
    master = pd.concat(families,ignore_index=True).sort_values(["year","owner","component","rmin_GV"])
    if not ((master.rmax_GV > master.rmin_GV) & (master.mean_JR > 0.)).all():
        raise ArithmeticError("Invalid catalogue bin")
    np.testing.assert_allclose(master.integral_JR,master.mean_JEN*(master.EN_high_GeV-master.EN_low_GeV),rtol=2e-14)
    honda_rows = master.source.str.startswith("honda_group")
    if high and honda_rows.sum() == 0:
        raise ValueError("Empty high-energy catalogue")
    products = []

    def save(data,path):
        path.parent.mkdir(parents=True,exist_ok=True)
        write_table(data,path)
        products.append(path)

    save(master,output/"primary_catalog_master.csv")
    for (year,name),data in master.groupby(["year","component"]):
        save(data,output/"annual"/f"{year}_{name}.csv")
    save(pd.concat(source_data,ignore_index=True),output/"mceq_nucleon_input.csv")
    save(pd.concat(fluxes,ignore_index=True),output/"cascade.csv")
    if joins:
        save(pd.DataFrame(joins),output/"group_splices.csv")
    manifest = dict(primary_scheme="honda_group" if high else "ams7yr_h3a",years=list(years),
        representation=high.mode if high else "element_resolved",source=high.config if high else "Phase A AMS annual, wide and H3a controls",
        run_command="python -m phase_b.primary_catalog"+(" --honda-config "+str(high.path) if high else ""),
        units={"rigidity":"GV","EN":"total GeV per nucleon","mean_JR":"nuclei/(m² s sr GV)",
               "mean_JEN":"nuclei/(m² s sr (GeV/n))","*_JR":"absolute uncertainties in mean_JR units",
               "secondary":"cm^-2 s^-1 sr^-1 GeV^-1"},
        input_sha256={"phase_a_primary_bins.csv":digest(DIRECTORY/"results/primary_bins.csv"),
                      "phase_a_response.npz":digest(DIRECTORY/"results/phase_a_response.npz")},
        product_sha256={p.relative_to(output).as_posix():digest(p) for p in products})
    if high:
        manifest["input_sha256"] |= {"external_config":digest(high.path),"external_table":digest(high.file)}
        manifest["groups"] = {name:dict(Z=b.nucleus.Z,A=b.nucleus.A,mass_GeV=b.nucleus.mass,
                                       low_members=list(b.members),join_EN_GeV_n=b.edge_energy) for name,b in high.buckets.items()}
    (output/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--honda-config",type=Path)
    args = p.parse_args()
    prepare()
    checks = {}
    with TemporaryDirectory() as temp:
        scratch = Path(temp)
        check_adapter(scratch)
        for mode in MODES:
            path,_ = synthetic_table(scratch,mode)
            destination = scratch/mode
            fixture = build(HighTable(path),destination,years=(2017,))
            assert fixture["representation"] == mode and len(fixture["groups"]) == (5 if mode == "five_mass_groups" else 10)
            joins = pd.read_csv(destination/"group_splices.csv")
            assert set(joins.owner) == set(fixture["groups"])
            assert (pd.read_csv(destination/"cascade.csv").vs_ams7yr_h3a_pct.abs() > 0.).any()
            checks[mode] = {"synthetic_splices":len(joins),"catalogue_and_cascade":"passed"}
    default = build()
    checks["ams7yr_h3a"] = {"years":default["years"]}
    config = args.honda_config or (DOCK if DOCK.is_file() else None)
    if config:
        external = build(HighTable(config))
        checks["honda_group"] = {"status":"external_configured","config":str(Path(config).resolve()),
                                 "representation":external["representation"]}
    else:
        checks["honda_group"] = {"status":"awaiting_group_primary"}
    (OUT/"primary_checks.json").write_text(json.dumps(checks,indent=2)+"\n")
    print(json.dumps(checks))


if __name__ == "__main__":
    main()
