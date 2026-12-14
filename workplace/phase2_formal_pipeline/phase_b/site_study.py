"""Two-site time sampling and density-shape / total-column controls."""
import json
import os
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cascade_study import LIGHT
from primary import AnnualPrimary, write_table
from .site_profiles import TabulatedAtmosphere, HEIGHT_M, HOURS, MONTH_DAYS, representative, sample_site
from .transport import ANGLES, CHANNELS, FIG, OUT, POINTS, ROOT, SITES, YEAR, Forward, prepare

KEY = ["site", "theta_deg", "channel", "kinetic_GeV"]
METHODS = ("representative_noon", "daily_noon", "daily_midnight", "mean_3h_flux", "mean_3h_density")


def solve_case(case):
    site, theta, density = case
    solver = Forward()
    primary = AnnualPrimary(YEAR)
    source = solver.source(lambda en: primary.nucleon_flux(en, LIGHT))
    annual_density = np.average(density[:,4,:], axis=0, weights=MONTH_DAYS)

    def solve(profile):
        solver.density(profile, theta)
        return solver.solve(source), profile.max_X

    def tabulated(rho, scale=1.):
        return TabulatedAtmosphere(HEIGHT_M, rho, scale)

    def column(rho):
        profile = tabulated(rho)
        profile.set_theta(theta)
        return profile.max_X

    def table(values, slant, month, **labels):
        return pd.DataFrame({"site":site, "theta_deg":theta, "month":month,
                             "channel":np.repeat(CHANNELS,len(solver.kinetic)),
                             "kinetic_GeV":np.tile(solver.kinetic,len(CHANNELS)),
                             "flux":values.ravel(),"slant_X_g_cm2":slant, **labels})

    months, hours, controls = [], [], []
    actual = {}
    noon_cols = []
    for month, rho in enumerate(density, start=1):
        rep = solve(representative(site, month))
        hourly = [solve(h) for h in (tabulated(v) for v in rho)]
        for hour, (flux, slant) in zip(HOURS, hourly, strict=True):
            hours.append(table(flux, slant, month, mean_solar_hour=hour))
        average = tuple(np.mean(v, axis=0) for v in zip(*hourly, strict=True))
        mean_profile = solve(tabulated(rho.mean(axis=0)))
        for label, (flux, slant) in zip(METHODS, (rep, hourly[4], hourly[0], average, mean_profile), strict=True):
            months.append(table(flux, slant, month, method=label))
        actual[month] = hourly[4]
        noon_cols.append(hourly[4][1])
    reference_X = np.average(noon_cols, weights=MONTH_DAYS)
    annual_X = column(annual_density)
    np.testing.assert_allclose(annual_X, reference_X, rtol=5e-7)
    for month in (1,7):
        season_rho = density[month-1,4]
        seasonal_X = actual[month][1]
        shape_at_fixed_X = solve(tabulated(season_rho, reference_X/seasonal_X))
        X_at_fixed_shape = solve(tabulated(annual_density, seasonal_X/annual_X))
        for label, (flux, slant), expected in [
                ("both", actual[month], seasonal_X),
                ("shape_only", shape_at_fixed_X, reference_X),
                ("column_only", X_at_fixed_shape, seasonal_X)]:
            np.testing.assert_allclose(slant, expected, rtol=2e-12)
            controls.append(table(flux, slant, month, method=label, fixed_column_g_cm2=reference_X))
    print(f"{site} {theta}°: monthly sampling and Jan/Jul controls solved", flush=True)
    return tuple(pd.concat(frames, ignore_index=True) for frames in (months,hours,controls))


def variations(months, controls):
    flux = months.pivot(index=[*KEY,"method"], columns="month", values="flux")
    monthly = flux.reset_index()[[*KEY,"method"]].assign(
        july_vs_jan_pct=(100*(flux[7]/flux[1]-1)).to_numpy(),
        annual_range_pct=(100*(flux.max(axis=1)-flux.min(axis=1))/flux[4]).to_numpy(),
        max_month=flux.idxmax(axis=1).to_numpy(), min_month=flux.idxmin(axis=1).to_numpy())
    control = controls.pivot(index=KEY,columns=["method","month"],values="flux")
    january = control["both",1]
    decomp = control.index.to_frame(index=False)
    for method in ("both","shape_only","column_only"):
        jan, jul = control[method,1], control[method,7]
        decomp[method+"_july_vs_jan_pct"] = (100*(jul/jan-1)).to_numpy()
        decomp[method+"_pp_of_unmodified_jan"] = (100*(jul-jan)/january).to_numpy()
    decomp["interaction_pp"] = (decomp.both_pp_of_unmodified_jan - decomp.shape_only_pp_of_unmodified_jan -
                                decomp.column_only_pp_of_unmodified_jan)
    return monthly, decomp


def audit_juno_month_start(months, monthly_density):
    """Isolate the first-day column bias with the normalised monthly profile fixed."""
    solver = Forward()
    primary = AnnualPrimary(YEAR)
    source = solver.source(lambda en:primary.nucleon_flux(en,LIGHT))
    index = int(np.argmin(abs(solver.kinetic-POINTS[0])))
    kinetic = solver.kinetic[index]
    site = "JUNO"
    selected = months.query("site == @site and theta_deg == 0 and channel == 'mu' and kinetic_GeV == @kinetic")
    rows = []
    for month in (1,7):
        by_method = selected[selected.month == month].set_index("method")
        first, mean = (by_method.loc[mode] for mode in ("representative_noon","daily_noon"))
        model = representative(site,month)
        rows.append(dict(month=month,sample="month_name",month_day=1,day_of_year=model._msis.inp.doy,
                         column_g_cm2=first.slant_X_g_cm2,flux=first.flux))
        rows.append(dict(month=month,sample="monthly_mean_noon",column_g_cm2=mean.slant_X_g_cm2,flux=mean.flux))
        for sample,day in (("day_15",15),("last_day",int(MONTH_DAYS[month-1]))):
            atmosphere = representative(site,month,day=day)
            solver.density(atmosphere,0.)
            day_of_year = atmosphere._msis.inp.doy
            rows.append(dict(month=month,sample=sample,month_day=day,day_of_year=int(getattr(day_of_year,"value",day_of_year)),
                             column_g_cm2=atmosphere.max_X,flux=solver.solve(source)[0,index]))
        scale = first.slant_X_g_cm2/mean.slant_X_g_cm2
        fixed_shape = TabulatedAtmosphere(HEIGHT_M,monthly_density[month-1,HOURS.tolist().index(12)],scale)
        solver.density(fixed_shape,0.)
        np.testing.assert_allclose(fixed_shape.max_X,first.slant_X_g_cm2,rtol=2e-12)
        rows.append(dict(month=month,sample="monthly_shape_at_day1_column",column_g_cm2=fixed_shape.max_X,
                         flux=solver.solve(source)[0,index]))
    audit = pd.DataFrame(rows).assign(site=site,year=YEAR,theta_deg=0,channel="mu",kinetic_GeV=kinetic)
    audit = audit.astype({"month_day":"Int64","day_of_year":"Int64"})
    mean = audit[audit["sample"]=="monthly_mean_noon"].set_index("month")
    audit["flux_vs_monthly_noon_pct"] = 100*(audit.flux/audit.month.map(mean.flux)-1)
    audit["column_minus_monthly_g_cm2"] = audit.column_g_cm2-audit.month.map(mean.column_g_cm2)
    return audit


def plot(months, seasons, target):
    fig, axes = plt.subplots(2,2,figsize=(10,6.4),layout="constrained")
    labels = dict(zip(METHODS,("First of month, noon","All days, noon","All days, midnight",
                             "Mean of 8 fluxes","Flux of mean density"),strict=True))
    for index, site in enumerate(SITES):
        cases = months[(months.site == site) & (months.theta_deg == 0) &
                       (months.channel == "mu") & (months.kinetic_GeV == target[0])]
        reference = cases[(cases.method == METHODS[0]) & (cases.month == 4)].flux.item()
        for method, rows in cases.groupby("method",sort=False):
            axes[index,0].plot(rows.month,100*(rows.flux/reference-1), "o-", ms=3, label=labels[method])
        subset = seasons[(seasons.site == site) & (seasons.theta_deg == 0) & (seasons.channel == "mu")]
        for key, label in [("both","Seasonal shape + column"), ("shape_only","Shape at fixed column"),
                           ("column_only","Column at fixed shape")]:
            axes[index,1].semilogx(subset.kinetic_GeV,subset[key+"_july_vs_jan_pct"],label=label)
        axes[index,0].set(title=f"{site} | muons at {target[0]:.3f} GeV",xlabel="Month",
                          ylabel="Relative to April 1 (%)",xticks=range(1,13))
        axes[index,1].set(title=f"{site} | monthly noon profiles",xlabel="Muon kinetic energy (GeV)",
                          ylabel="July / January − 1 (%)")
        axes[index,1].axhline(0.,color=".65",lw=.8)
    for ax in axes.flat:
        ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8,frameon=False)
    axes[0,1].legend(fontsize=8,frameon=False)
    fig.savefig(FIG/"site_atmosphere_sampling.png",dpi=175)
    plt.close(fig)


def main():
    prepare()
    workers = int(os.getenv("PHASE_B_WORKERS","6"))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        density = list(pool.map(sample_site,SITES))
        cases = [(s,t,d) for s,d in zip(SITES,density,strict=True) for t in ANGLES]
        results = list(pool.map(solve_case,cases))
    np.savez_compressed(OUT/"nrlmsise_monthly_density.npz",sites=list(SITES),heights_m=HEIGHT_M,
                        dates=np.arange(1,13),solar_hours=HOURS,density_g_cm3=density,days=MONTH_DAYS)
    months, hours, controls = (pd.concat(part,ignore_index=True) for part in zip(*results,strict=True))
    annual, seasons = variations(months,controls)
    keys = [*KEY,"month"]
    old_path = ROOT/"workplace/p_he_site_atmosphere/results/site_atm_only.csv"
    replay = pd.read_csv(old_path,float_precision="round_trip").rename(
        columns={"species":"channel","secondary_kinetic_GeV":"kinetic_GeV"})
    check = months[months.method == METHODS[0]].merge(replay[keys+["flux"]],on=keys,validate="one_to_one")
    assert len(check) == len(replay) == 2*3*3*30*12
    regression = float(abs(check.flux_x/check.flux_y-1).max())
    np.testing.assert_allclose(check.flux_x,check.flux_y,rtol=2e-10)
    nodes = np.sort(months.kinetic_GeV.unique())
    target = nodes[[np.argmin(abs(nodes-x)) for x in POINTS]]
    key_rows = annual[annual.kinetic_GeV.isin(target)]
    month_start = audit_juno_month_start(months,density[list(SITES).index("JUNO")])
    plot(months,seasons,target)
    for name, frame in [("site_monthly_flux",months),("site_solar_time_flux",hours),
                        ("site_sampling_summary",annual),("site_sampling_key",key_rows),
                        ("site_column_cases",controls),("site_shape_column",seasons),
                        ("juno_month_start_audit",month_start)]:
        write_table(frame,OUT/(name+".csv"))
    info = {"year":YEAR,"height_m":0.,"space_weather":{"F10.7":150.,"F10.7A":150.,"Ap":4.},
            "local_mean_solar_hours":HOURS.tolist(),"day_count":int(MONTH_DAYS.sum()),
            "fixed_primary":"2017 AMS p+He","archived_replay_max_relative":regression,
            "recording":"exact ground slant X per profile; spherical MCEq geometry"}
    (OUT/"site_checks.json").write_text(json.dumps(info,indent=2)+"\n")


if __name__ == "__main__":
    main()
