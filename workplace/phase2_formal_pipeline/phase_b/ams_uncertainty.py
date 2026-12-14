"""Propagate AMS annual measurement covariances through the native MCEq response."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cascade_study import FULL, LIGHT, MEASURED, Response
from primary import AUX, YEARS, AnnualPrimary, load_bins, write_table
from .transport import CHANNELS, FIG, OUT, ROOT, YEAR, prepare

SOURCES = ("stat", "td_independent", "td_correlated", "ti", "wide_total_syst",
           "ti_bin_correlated", "wide_total_syst_bin_correlated", "ti_wide_joint")
RIGIDITY_SCENARIOS = {
    "": ("ti", "wide_total_syst"),
    "_segment_correlated": ("ti_bin_correlated", "wide_total_syst_bin_correlated"),
    "_joint_correlated": ("ti_wide_joint",),
}
TOTAL_REL_COLUMNS = tuple(f"sigma_total_{td}_td{suffix}_rel_pct"
                          for suffix in RIGIDITY_SCENARIOS for td in ("independent","correlated"))
INPUT_SETS = {"p_he":LIGHT, "p_he_co":MEASURED, "full":FULL}
YEAR_PAIRS = ((2014,2017), (2015,2017))


def response_columns(response, curve):
    """Exact derivative at fixed within-bin shape and tail tied to the last bin."""
    start = response.start(3.)
    en = response.energy[start:]
    index = np.full(len(en), -1)
    active = en >= curve.e_start
    r = curve.nucleus.rigidity(en[active])
    index[active] = np.minimum(np.searchsorted(curve.hi,r,side="right"),len(curve.mean)-1)
    ion = curve.per_nucleon_energy(en)
    valid = np.flatnonzero(active)
    weights = np.zeros((len(en),len(curve.mean)))
    weights[valid,index[active]] = ion[active]/curve.mean[index[active]]
    z, a = curve.nucleus.Z, curve.nucleus.A
    composition = np.array([z,a-z])
    columns = 1.e-4*np.einsum("cepi,p,ib->ceb",response.kernel[:,:,:,start:],composition,weights)
    nominal = response.solve(lambda e: composition[:,None]*curve.per_nucleon_energy(e))
    np.testing.assert_allclose(columns@curve.mean,nominal,rtol=2e-13,atol=0.)
    # A held-shape finite perturbation also tests the energy-node/bin mapping.
    perturbed = curve.mean * (1.+.02*np.cos(np.arange(len(curve.mean))))
    direct = response.solve(lambda e: composition[:,None]*(weights@perturbed))
    np.testing.assert_allclose(columns@perturbed,direct,rtol=2e-13,atol=0.)
    return columns


def external_covariance(name, part, measured):
    path = ROOT / f"outputs/annual_nuclei/{name}_bartels/annual_covariance.csv"
    cov = pd.read_csv(path,float_precision="round_trip")
    keys = ["year_a","year_b","rigidity_min_GV","rigidity_max_GV"]
    selected = part.loc[measured,["rmin_GV","rmax_GV"]].to_numpy()
    packed = pd.DataFrame([(a,b,lo,hi) for a in YEARS for b in YEARS for lo,hi in selected],columns=keys)
    packed = packed.merge(cov,on=keys,how="left",validate="one_to_one")
    if packed[["cov_stat","cov_td_independent"]].isna().any().any():
        raise ValueError(f"Incomplete Bartels covariance grid for {name}")
    n = len(YEARS)
    return [packed[key].to_numpy().reshape(n,n,len(selected)) for key in ("cov_stat","cov_td_independent")]


def independent_modes(cov, derivative):
    """Turn per-rigidity time covariance into separate linear nuisance amplitudes."""
    matrix = cov.transpose(2,0,1)
    np.testing.assert_allclose(matrix,matrix.swapaxes(1,2),rtol=2e-12,atol=0.)
    values,vectors = np.linalg.eigh(matrix)
    if np.any(values[:,0] < -1.e-10*np.abs(values).max(axis=1)):
        raise ArithmeticError("Non-PSD source time covariance")
    # The archived covariance is decimal-rounded. Ignore only negative eigenvalues at roundoff.
    modes = vectors*np.sqrt(np.maximum(values,0.))[:,None,:]
    result = derivative[...,None]*modes.transpose(1,0,2)[:,None,None,:,:]
    return result.reshape((*derivative.shape[:3],-1))


def species_modes(response, annual, name, data):
    times_tables = [data[(data.year == year) & (data.species == name)].sort_values("rmin_GV")
                    for year in YEARS]
    first = times_tables[0]
    for other in times_tables[1:]:
        np.testing.assert_array_equal(first[["rmin_GV","rmax_GV","source"]],other[["rmin_GV","rmax_GV","source"]])
    measured = first.source.str.startswith(("AMS_daily","AMS_Bartels")).to_numpy()
    wide = first.source.isin(["AMS_seven_year","AMS_time_averaged_CO"]).to_numpy()
    n = len(YEARS)
    fields = {key:np.stack([table[key].fillna(0.).to_numpy() for table in times_tables])
              for key in ("stat_JR","td_ind_JR","td_corr_JR","ti_corr_JR","total_syst_JR")}
    shape = (n,n,len(first))
    stat, tdind = np.zeros(shape), np.zeros(shape)
    diagonal = np.arange(n)
    if name in LIGHT:
        stat[diagonal, diagonal, :] = fields["stat_JR"]**2 * measured
        tdind[diagonal, diagonal, :] = fields["td_ind_JR"]**2
    else:
        stat[:,:,measured],tdind[:,:,measured] = external_covariance(name,first,measured)
        np.testing.assert_allclose(stat[diagonal,diagonal,:][:,measured],fields["stat_JR"][:,measured]**2,rtol=2e-10)
        np.testing.assert_allclose(tdind[diagonal,diagonal,:][:,measured],fields["td_ind_JR"][:,measured]**2,rtol=2e-10)
    derivative = np.stack([response_columns(response,annual[y].curves[name]) for y in YEARS])
    # Common wide-band modes are shared exactly, even when a ratio is unity to machine precision.
    wide_stat = derivative[...,wide]*fields["stat_JR"][0,wide]
    wide_syst = derivative[...,wide]*fields["total_syst_JR"][0,wide]
    ti = derivative[...,measured]*fields["ti_corr_JR"][:,None,None,measured]
    ti_coherent = ti.sum(axis=-1,keepdims=True)
    wide_coherent = wide_syst.sum(axis=-1,keepdims=True)
    td_coherent = np.einsum("aceb,ab->ace",derivative,fields["td_corr_JR"])
    # One mode per year. Numerator and denominator TD shifts occupy disjoint modes.
    td_year_modes = td_coherent[...,None]*np.eye(n)[:,None,None,:]
    return {"stat":np.concatenate((independent_modes(stat[:,:,measured],derivative[...,measured]),wide_stat),axis=-1),
            "td_independent":independent_modes(tdind[:,:,measured],derivative[...,measured]),
            "td_correlated":td_year_modes,"ti":ti,"wide_total_syst":wide_syst,
            "ti_bin_correlated":ti_coherent,"wide_total_syst_bin_correlated":wide_coherent,
            "ti_wide_joint":ti_coherent+wide_coherent}


def components(variances):
    budget = dict(variances)
    for suffix,systematic in RIGIDITY_SCENARIOS.items():
        rigidity_variance = sum(variances[k] for k in systematic)
        for td in ("independent","correlated"):
            variance = variances["td_"+td]+rigidity_variance
            budget[f"syst_{td}_td{suffix}"] = variance
            budget[f"total_{td}_td{suffix}"] = variance+variances["stat"]
    return {f"sigma_{key}":np.sqrt(value) for key,value in budget.items()}


def propagate(response):
    data = load_bins()
    annual = {year:AnnualPrimary(year) for year in YEARS}
    individual = {name:species_modes(response,annual,name,data) for name in (*MEASURED,*AUX)}
    absolute, ratios = [], []
    for composition, members in INPUT_SETS.items():
        modes = {key:[individual[name][key] for name in members if name in individual] for key in SOURCES}
        flux = np.stack([response.solve(lambda en:annual[y].nucleon_flux(en,members)) for y in YEARS])
        for i,year in enumerate(YEARS):
            var = {key:sum((m[i]**2).sum(axis=-1) for m in terms) for key,terms in modes.items()}
            budget = components(var)
            percent = {k+"_rel_pct":100*v/flux[i] for k,v in budget.items()}
            absolute.append(response.table(year,{"central_flux":flux[i],**budget,**percent},composition=composition))
        for num,den in YEAR_PAIRS:
            i, j = YEARS.index(num), YEARS.index(den)
            ratio = flux[i]/flux[j]
            # Subtract each shared nuisance first, avoiding cancellation of nearly equal variances.
            var = {key:sum(((m[i]-ratio[...,None]*m[j])**2).sum(axis=-1) for m in terms)/flux[j]**2
                   for key,terms in modes.items()}
            budget = components(var)
            percent = {k+"_rel_pct":100*v/ratio for k,v in budget.items()}
            ratios.append(response.table(num,{"ratio":ratio,**budget,**percent},composition=composition,denominator_year=den))
    return pd.concat(absolute,ignore_index=True),pd.concat(ratios,ignore_index=True)


def main():
    prepare()
    response = Response()
    absolute, ratios = propagate(response)
    write_table(absolute,OUT/"ams_flux_uncertainty.csv")
    write_table(ratios,OUT/"ams_ratio_uncertainty.csv")
    info = {"ratio_covariance_evaluation":"subtract shared linear nuisance amplitudes before squaring",
            "energy_uncertainty":"elemental bin amplitudes at fixed shape; last box anchors tail",
            "td_independent":"independent primary bins, source times and species; preserve shared Bartels rotations",
            "td_correlated":"one mode per element and year, coherent across source times and rigidity bins within that year, independent between years",
            "persistent_systematics":"TI and wide total systematics shared across years, independent elements",
            "rigidity_correlation":{
                "bin_independent":"independent TI and wide bins",
                "segment_correlated":"one mode for annual measurement TI and a separate mode for wide total systematic within each element",
                "joint_correlated":"one shared mode for annual-measurement TI and wide total systematic within each element"},
            "modeled_segments":"auxiliary high-rigidity abundance and intermediate/Fe model held fixed during AMS propagation",
            "ratio_pairs":[list(pair) for pair in YEAR_PAIRS]}
    (OUT/"uncertainty_checks.json").write_text(json.dumps(info,indent=2)+"\n")
    fig, axes = plt.subplots(2,3,figsize=(12,7.4),layout="constrained",sharex=True)
    lines = [
        ("total_independent_td","Independent bins, independent TD","#50708e","-"),
        ("total_correlated_td","Independent TI/wide bins, coherent TD","#7e6e43","--"),
        ("total_correlated_td_segment_correlated","TI and wide coherent separately","#25806b","-."),
        ("total_correlated_td_joint_correlated","TI and wide jointly coherent","#87395b","-"),
    ]
    for column,(channel,title) in enumerate(zip(CHANNELS,[r"$\mu^++\mu^-$",r"$\nu_\mu+\bar\nu_\mu$",r"$\nu_e+\bar\nu_e$"],strict=True)):
        for row, (frame, query, heading) in enumerate([(absolute,"year == 2017","2017 absolute intensity"),
                                                      (ratios,"year == 2014","2014 / 2017 ratio")]):
            sub = frame.query("composition == 'full' and channel == @channel and "+query)
            ax = axes[row,column]
            for field,label,color,style in lines:
                ax.semilogx(sub.kinetic_GeV,sub["sigma_"+field+"_rel_pct"],label=label,color=color,ls=style)
            ax.set(title=f"{title} • {heading}",ylabel="Relative uncertainty (%)")
            if row == 0:
                ax.set_yscale("log")
                scenarios = sub[list(TOTAL_REL_COLUMNS)]
                ax.fill_between(sub.kinetic_GeV,scenarios.min(axis=1),scenarios.max(axis=1),color="#c9b4c0",alpha=.20)
            else:
                ax.set_ylim(bottom=0.)
            ax.grid(alpha=.2)
            if row:
                ax.set_xlabel("Secondary kinetic energy (GeV)")
    fig.suptitle("AMS measurement uncertainty | coherent TD within each year, independent TD between years",
                 fontsize=12)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="outside lower center",ncols=2,
               fontsize=9,frameon=False)
    fig.savefig(FIG/"ams_uncertainty.png",dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
