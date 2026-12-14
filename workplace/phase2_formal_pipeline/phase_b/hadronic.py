"""Change only the hadronic production model in a controlled 2017 cascade."""
import json
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cascade_study import LIGHT, MEASURED, FULL, Response
from primary import AnnualPrimary, write_table
from .transport import CHANNELS, FIG, OUT, YEAR, POINTS, Forward, prepare

MODELS = ("SIBYLL23D","EPOSLHC","QGSJETII04")
COMPOSITIONS = {"p_he":LIGHT,"p_he_co":MEASURED,"full":FULL}


def calculate(model):
    solver = Forward(model, max_secondary=1000.)
    primary = AnnualPrimary(YEAR)
    response = Response()
    np.testing.assert_array_equal(solver.kinetic,response.kinetic)
    rows = []
    for name, species in COMPOSITIONS.items():
        source = solver.source(lambda e: primary.nucleon_flux(e, species))
        flux = solver.solve(source)
        direct = solver.solve(source, direct=True)
        np.testing.assert_allclose(flux,direct,rtol=2.e-11,atol=0.)
        rows.append(response.table(YEAR,{"flux":flux, "direct_rel_diff":flux/direct-1},
                                   model=model,composition=name,ground_X_g_cm2=solver.run.density_model.max_X))
    print(f"{model}: all three primary compositions and native forward cross-check passed",flush=True)
    return pd.concat(rows,ignore_index=True)


def main():
    prepare()
    with ProcessPoolExecutor(max_workers=len(MODELS)) as pool:
        data = pd.concat(list(pool.map(calculate,MODELS)),ignore_index=True)
    keys = ["year","channel","kinetic_GeV","composition"]
    ref = data[data.model == MODELS[0]][keys+["flux"]].rename(columns={"flux":"sibyll_flux"})
    data = data.merge(ref,on=keys,validate="many_to_one")
    data["vs_sibyll_pct"] = 100*(data.flux/data.sibyll_flux-1)
    nodes = np.sort(data.kinetic_GeV.unique())
    target = nodes[[np.argmin(abs(nodes-e)) for e in POINTS]]
    write_table(data,OUT/"hadronic_flux.csv")
    write_table(data[data.kinetic_GeV.isin(target)],OUT/"hadronic_key.csv")
    models = data[data.model != MODELS[0]].pivot(
        index=["channel","model","kinetic_GeV"],columns="composition",values="vs_sibyll_pct")
    span = float((models.max(axis=1)-models.min(axis=1)).max())
    (OUT/"hadronic_checks.json").write_text(json.dumps({"models":MODELS, "compositions":list(COMPOSITIONS),
        "sampled_kinetic_GeV":nodes[[0,-1]].tolist(),"ground_X_g_cm2":float(data.ground_X_g_cm2.iloc[0]),
        "plotted_lines_composition":"full","model_change_composition_span_max_pp":span,
        "max_reduced_vs_native_forward_relative":float(data.direct_rel_diff.abs().max())},indent=2)+"\n")
    fig, axes = plt.subplots(1,3,figsize=(11,4.1),layout="constrained",sharey=True)
    for ax,ch,title in zip(axes,CHANNELS,[r"$\mu^++\mu^-$",r"$\nu_\mu+\bar\nu_\mu$",r"$\nu_e+\bar\nu_e$"],strict=True):
        for model,label,color in [("EPOSLHC","EPOS-LHC","#1b7970"),("QGSJETII04","QGSJET-II-04","#924b32")]:
            curves = models.xs((ch,model),level=("channel","model")).sort_index()
            ax.semilogx(curves.index,curves.full,label=label,color=color,lw=1.8)
            ax.fill_between(curves.index,curves.min(axis=1),curves.max(axis=1),color=color,alpha=.25)
        ax.axhline(0.,color=".5",lw=.7)
        ax.grid(alpha=.2)
        ax.set(title=title,xlabel="Secondary kinetic energy (GeV)")
    axes[0].set_ylabel("Relative to SIBYLL 2.3d (%)")
    axes[-1].legend(fontsize=8,frameon=False)
    fig.suptitle("Full composition (lines) | range across p + He, p + He + C + O and full (shading)",
                 fontsize=12)
    fig.savefig(FIG/"hadronic_comparison.png",dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
