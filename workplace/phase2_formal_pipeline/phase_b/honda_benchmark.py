"""Align local HKKM2014 tables and accept a same-primary group benchmark."""
import argparse
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.polynomial.legendre import leggauss

from cascade_study import FULL
from primary import AnnualPrimary, write_table
from .primary_catalog import DOCK
from .primary_scheme import HighTable, SplicedPrimary, digest
from .site_profiles import TabulatedAtmosphere
from .transport import CHANNELS, DIRECTORY, FIG, OUT, ROOT, SITES, YEAR, Forward, prepare

PUBLIC = ROOT/"data/raw/honda2014"
WINDOW = (.9,1.)
ANGLE = re.compile(r"average flux in \[cosZ\s*=\s*([\d.\-]+)\s*--\s*([\d.\-]+),\s*phi_Az\s*=\s*(\d+)\s*--\s*(\d+)\]")
BENCHMARK = DIRECTORY/"inputs/honda_secondary.json"


def read_public(path):
    blocks = {}
    for line in path.read_text(encoding="ascii").splitlines():
        match = ANGLE.fullmatch(line.strip())
        if match:
            angle = tuple(float(x) for x in match.groups())
            if angle in blocks:
                raise ValueError(f"Duplicate HKKM angular block {angle}")
            blocks[angle] = []
        elif "Enu(GeV)" in line:
            if "(m^2 sec sr GeV)^-1" not in line:
                raise ValueError(f"Unknown HKKM flux units in {path}")
        elif line.strip():
            blocks[angle].append([float(x) for x in line.split()])
    if len(blocks) != 20:
        raise ValueError(f"Expected 20 HKKM cos-zenith bins in {path}")
    angles = sorted(blocks)
    np.testing.assert_allclose(np.array(angles[:-1])[:,1],np.array(angles[1:])[:,0],atol=1e-12)
    reference = None
    for angle, block in blocks.items():
        ar = np.array(block)
        if (ar.shape != (101,5) or not np.all(np.diff(ar[:,0])>0.) or not np.all(np.isfinite(ar) & (ar > 0.))
                or angle[2:] != (0.,360.)):
            raise ValueError(f"Unexpected HKKM energy or angle grid in {path}")
        if reference is not None:
            np.testing.assert_array_equal(reference,ar[:,0])
        reference = ar[:,0]
    return blocks


def annual_density(site):
    with np.load(OUT/"nrlmsise_monthly_density.npz") as profiles:
        i, = np.flatnonzero(profiles["sites"] == site)
        means = profiles["density_g_cm3"][i].mean(axis=1)
        return TabulatedAtmosphere(profiles["heights_m"],np.average(means,weights=profiles["days"],axis=0))


def angle_average(forward, source, profile, interval):
    lo,hi = interval
    if not 0. <= lo <= hi <= 1.:
        raise ValueError("Only downward zenith cosine intervals are supported")
    if lo == hi:
        samples,weights = [lo],[1.]
    else:
        x,w = leggauss(4)
        samples,weights = lo+(x+1)*(hi-lo)/2,w/2
    spectra = []
    for cosine in samples:
        forward.density(profile,np.degrees(np.arccos(cosine)))
        spectra.append(forward.solve(source))
    return np.einsum("a,ace->ce",weights,spectra)


def align(channel, kinetic, secondary, peer_energy, peer_flux):
    supported = (peer_energy >= kinetic[0]) & (peer_energy <= kinetic[-1])
    if not supported.any():
        raise ValueError(f"No common energy support for {channel}")
    energy = peer_energy[supported]
    simulation = np.exp(np.interp(np.log(energy),np.log(kinetic),np.log(secondary)))*1.e4
    peer = peer_flux[supported]
    return pd.DataFrame(dict(channel=channel,kinetic_GeV=energy,mceq_m2=simulation,
                             honda_m2=peer,mceq_vs_honda_pct=100*(simulation/peer-1)))


def public_comparison():
    forward = Forward()
    primary = AnnualPrimary(YEAR)
    source = forward.source(lambda e:primary.nucleon_flux(e,FULL))
    files, rows = {}, []
    for prefix,site in (("juno","JUNO"),("kam","Kamioka")):
        flux = angle_average(forward,source,annual_density(site),WINDOW)
        for activity in ("solmin","solmax"):
            path = PUBLIC/f"{prefix}-ally-20-01-{activity}.d"
            files[path.relative_to(ROOT).as_posix()] = digest(path)
            data = np.array(read_public(path)[(*WINDOW,0.,360.)])
            for channel,start in [("numu",1),("nue",3)]:
                view = align(channel,forward.kinetic,flux[CHANNELS.index(channel)],data[:,0],data[:,start:start+2].sum(axis=1))
                rows.append(view.assign(site=site,hkkm_activity=activity,cos_lo=WINDOW[0],cos_hi=WINDOW[1],
                    status="public_HKKM_context_different_primaries_and_geomagnetic_treatment"))
    return pd.concat(rows,ignore_index=True),files


def read_benchmark_manifest(path, library):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    checks = {"schema_version":1,"azimuth_deg":[0,360],"geomagnetic_cutoff":False,
              "observation_height_m":0,"flux_definition":"particle_plus_antiparticle_differential"}
    if any(config.get(key) != value for key,value in checks.items()):
        raise ValueError(f"Honda benchmark controls must match {checks}")
    if config["primary_nucleon_sha256"] != digest(library/"mceq_nucleon_input.csv"):
        raise ValueError("Honda same-input benchmark has a different primary catalogue fingerprint")
    if config["energy_axis"] not in ("kinetic_GeV","total_GeV") or config["flux_area"] not in ("m2","cm2"):
        raise ValueError("Supply a supported energy axis and flux area unit")
    if config["atmosphere"] == "CORSIKA/BK_USStd":
        if config.get("site") != "standard":
            raise ValueError("Use site=standard for BK_USStd")
    elif config["atmosphere"] == "NRLMSISE00_2017_day_hour_density_mean":
        if config.get("site") not in SITES or config.get("atmosphere_density_sha256") != digest(OUT/"nrlmsise_monthly_density.npz"):
            raise ValueError("Honda benchmark must identify the same annual profile array")
    else:
        raise ValueError("Unknown reference atmosphere")
    return config


def same_input(path, primary_config):
    scheme = json.loads(Path(path).read_text(encoding="utf-8"))["primary_scheme"]
    if scheme not in ("ams7yr_h3a","honda_group"):
        raise ValueError("Unknown benchmark primary scheme")
    library = OUT/"primary_catalog"/scheme
    config = read_benchmark_manifest(path,library)
    inputs = pd.read_csv(library/"mceq_nucleon_input.csv",float_precision="round_trip")
    year = config["year"]
    primary = AnnualPrimary(year) if scheme == "ams7yr_h3a" else SplicedPrimary(year,HighTable(primary_config))
    saved = inputs[inputs.year == year]
    np.testing.assert_allclose(primary.nucleon_flux(saved.EN_GeV_n.to_numpy(),FULL),
                               saved[["proton_flux_m2","neutron_flux_m2"]].to_numpy().T,rtol=3e-13,atol=0.)
    forward = Forward(max_secondary=1000.)
    source = forward.source(lambda e:primary.nucleon_flux(e,FULL))
    profile = (forward.run.density_model if config["site"] == "standard" else annual_density(config["site"]))
    flux = angle_average(forward,source,profile,config["cos_zenith_bounds"])
    raw = Path(path).parent/config["table"]
    table = pd.read_csv(raw,float_precision="round_trip")
    if (set(table.columns) != {"channel","energy_GeV","flux"} or set(table.channel)-set(CHANNELS)
            or table.empty or table.duplicated(["channel","energy_GeV"]).any()
            or not np.all(np.isfinite(table[["energy_GeV","flux"]]) & (table[["energy_GeV","flux"]]>0.))):
        raise ValueError("Invalid Honda benchmark secondary table")
    rows = []
    for channel, block in table.sort_values("energy_GeV").groupby("channel"):
        mass = .1056583755 if channel == "mu" and config["energy_axis"] == "total_GeV" else 0.
        unit = 1.e4 if config["flux_area"] == "cm2" else 1.
        if (block.energy_GeV <= mass).any():
            raise ValueError("A Honda total energy is at or below the channel rest mass")
        rows.append(align(channel,forward.kinetic,flux[CHANNELS.index(channel)],
                          block.energy_GeV.to_numpy()-mass,block.flux.to_numpy()*unit))
    return pd.concat(rows,ignore_index=True),raw


def synthetic():
    """Replay a small native muon and neutrino table through metadata/units alignment."""
    base = pd.read_csv(OUT/"hadronic_flux.csv",float_precision="round_trip").query(
        "model == 'SIBYLL23D' and composition == 'full' and 0.2 < kinetic_GeV < 70").iloc[::6].copy()
    base["energy_GeV"] = base.kinetic_GeV + .1056583755*(base.channel == "mu")
    library = OUT/"primary_catalog/ams7yr_h3a"
    with TemporaryDirectory() as scratch:
        directory = Path(scratch)
        table = directory/"same_input.csv"
        config = directory/"same_input.json"
        write_table(base[["channel","energy_GeV","flux"]],table)
        config.write_text(json.dumps(dict(schema_version=1,azimuth_deg=[0,360],geomagnetic_cutoff=False,
            observation_height_m=0,flux_definition="particle_plus_antiparticle_differential",year=YEAR,
            primary_scheme="ams7yr_h3a",primary_nucleon_sha256=digest(library/"mceq_nucleon_input.csv"),
            energy_axis="total_GeV",flux_area="cm2",table=table.name,site="standard",cos_zenith_bounds=[1,1],
            atmosphere="CORSIKA/BK_USStd")))
        aligned,_ = same_input(config,None)
        plot_matched(aligned,directory/"fixture.png")
        assert len(aligned) == len(base)
        error = float(aligned.mceq_vs_honda_pct.abs().max())/100.
        assert error < 2.e-12
        invalid = json.loads(config.read_text())
        invalid["primary_nucleon_sha256"] = "0"*64
        config.write_text(json.dumps(invalid))
        with np.testing.assert_raises(ValueError):
            read_benchmark_manifest(config,library)
    return error


def plot_matched(frame,path):
    axis_labels = {"mu":r"$\mu^++\mu^-$","numu":r"$\nu_\mu+\bar\nu_\mu$","nue":r"$\nu_e+\bar\nu_e$"}
    fig,axes = plt.subplots(1,2,figsize=(9,3.8),layout="constrained")
    for (channel,view),color in zip(frame.groupby("channel"),("#236e8c","#8e4b34","#507346"),strict=False):
        axes[0].loglog(view.kinetic_GeV,view.mceq_m2,color=color,label=axis_labels[channel]+" MCEq")
        axes[0].loglog(view.kinetic_GeV,view.honda_m2,"--",color=color,label=axis_labels[channel]+" Honda")
        axes[1].semilogx(view.kinetic_GeV,view.mceq_vs_honda_pct,color=color,label=axis_labels[channel])
    for ax,label in zip(axes,("Flux (m⁻² s⁻¹ sr⁻¹ GeV⁻¹)","Relative to Honda (%)"),strict=True):
        ax.set(xlabel="Secondary kinetic energy (GeV)",ylabel=label)
        ax.grid(alpha=.18)
        ax.legend(frameon=False,fontsize=8)
    axes[1].axhline(0.,color=".6",lw=.7)
    fig.savefig(path,dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--honda-benchmark",type=Path)
    parser.add_argument("--primary-config",type=Path,default=DOCK)
    args = parser.parse_args()
    prepare()
    public, files = public_comparison()
    write_table(public,OUT/"hkkm2014_aligned.csv")
    info = dict(status="awaiting_group_same_input_output",public_inputs_sha256=files,year=YEAR,
                synthetic_matched_relative_error=synthetic(),
                cosine_range=WINDOW,azimuth_range=[0,360],
                public_context="HKKM public solmin/solmax; different primary spectra and geomagnetic cutoff treatment")
    benchmark = args.honda_benchmark or BENCHMARK
    if args.honda_benchmark is not None or benchmark.is_file():
        values, source = same_input(benchmark,args.primary_config)
        write_table(values,OUT/"honda_matched_flux.csv")
        plot_matched(values,FIG/"honda_matched_flux.png")
        info.update(status="group_same_input_compared",group_config=str(benchmark),
                    group_table=str(source),external_rows=len(values))
    (OUT/"honda_checks.json").write_text(json.dumps(info,indent=2)+"\n")
    fig, axes = plt.subplots(1,2,figsize=(9.5,3.8),layout="constrained",sharey=True)
    for ax,(site,part) in zip(axes,public.groupby("site"),strict=True):
        for (channel,solar),view in part.groupby(["channel","hkkm_activity"]):
            ax.semilogx(view.kinetic_GeV,view.mceq_vs_honda_pct,ls="-" if solar=="solmin" else "--",
                        color="#237c77" if channel=="numu" else "#aa5b35",label=f"{channel} {solar}")
        ax.axhline(0.,color=".6",lw=.7)
        ax.set(title=site,xlabel="Neutrino energy (GeV)")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("MCEq / public HKKM2014 − 1 (%)")
    axes[1].legend(frameon=False,fontsize=8)
    fig.suptitle("Public HKKM2014 comparison | downward cosine 0.90–1.00\n"
                 "MCEq has no geomagnetic cutoff, increasing the low-energy flux",fontsize=12)
    fig.savefig(FIG/"hkkm2014_context.png",dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
