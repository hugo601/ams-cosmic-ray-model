"""Adapt a checked element or five-mass-group table to the MCEq nucleon input."""
from dataclasses import dataclass
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cascade_study import FULL, LIGHT
from primary import AMU_GEV, GROUPS, H3A, NUCLEI, AnnualPrimary, Nucleus

JOIN_R = 100.
AXES = ("rigidity_GV","total_energy_per_nucleon_GeV","kinetic_energy_per_nucleon_GeV",
        "total_energy_per_nucleus_GeV","kinetic_energy_per_nucleus_GeV")
MODES = ("element_resolved","five_mass_groups")
LIGHT_NUCLEI = ("lithium","beryllium","boron","carbon","nitrogen","oxygen")


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def group_nucleus(name):
    z,a = H3A.Z_A(GROUPS[name])
    return Nucleus(z,a,a*AMU_GEV,GROUPS[name],np.inf)


@dataclass(frozen=True)
class Bucket:
    name: str
    nucleus: Nucleus
    members: tuple[str, ...]

    @property
    def edge_energy(self):
        return float(self.nucleus.energy_per_nucleon(JOIN_R))


def buckets(mode):
    entries = {name:Bucket(name,NUCLEI[name] if name in NUCLEI else group_nucleus(name),(name,)) for name in FULL}
    if mode == "element_resolved":
        return entries
    if mode == "five_mass_groups":
        return {name:entries[name] for name in ("proton","helium")} | {
            "cno":Bucket("cno",NUCLEI["carbon"],LIGHT_NUCLEI),
            "intermediate":entries["intermediate"], "iron":entries["iron"]}
    raise ValueError(f"Unknown primary representation: {mode}")


def coordinates(axis, en, nucleus):
    e = np.asarray(en,dtype=float)
    if axis == "rigidity_GV":
        r = nucleus.rigidity(e)
        return r,nucleus.dr_den(e,r)
    if axis.startswith("kinetic"):
        e = e-nucleus.mass/nucleus.A
    if axis.endswith("per_nucleus_GeV"):
        return e*nucleus.A,nucleus.A
    return e,1.


def from_axis(axis, coordinate, n):
    if axis == "rigidity_GV":
        return n.energy_per_nucleon(coordinate)
    energy = np.asarray(coordinate,dtype=float)
    if axis.endswith("per_nucleus_GeV"):
        energy = energy/n.A
    if axis.startswith("kinetic"):
        energy = energy+n.mass/n.A
    return energy


class HighTable:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.config = config = json.loads(self.path.read_text(encoding="utf-8"))
        if config.get("schema_version") != 1 or config.get("primary_scheme") != "honda_group":
            raise ValueError("Expected Honda primary manifest schema version 1")
        self.mode = config["representation"]
        self.buckets = buckets(self.mode)
        self.axis, basis, area = (config[key] for key in ("axis","flux_basis","area_unit"))
        self.upper = config.get("upper_end","error")
        if (self.axis not in AXES or basis not in ("nuclei","nucleons") or area not in ("m2","cm2") or
                self.upper not in ("error","last_power_law") or config.get("join_rigidity_GV") != JOIN_R or
                not all(isinstance(config.get(k),str) and config[k].strip() for k in ("source","version"))):
            raise ValueError("Invalid Honda primary units, source, boundary or extrapolation option")
        overrides = config.get("representative_nuclei",{})
        if set(overrides)-set(self.buckets):
            raise ValueError("Unknown representative nucleus override")
        for name,values in overrides.items():
            bucket = self.buckets[name]
            z,a,m = (values[k] for k in ("Z","A","mass_GeV"))
            n = bucket.nucleus
            resolved = name in ("proton","helium") or name in NUCLEI
            if (type(z) is not int or type(a) is not int or not (1 <= z <= a) or not (.9 < m/a < .96) or
                    (resolved and (z,a) != (n.Z,n.A))):
                raise ValueError(f"Invalid Z, A or mass for {name}")
            self.buckets[name] = Bucket(name,Nucleus(z,a,m,14 if a==1 else 100*a+z,np.inf),bucket.members)
        owners = [s for b in self.buckets.values() for s in b.members]
        if set(owners) != set(FULL) or len(owners) != len(set(owners)):
            raise ValueError("Every low-energy component must have exactly one high-energy owner")
        self.file = (self.path.parent / config["table"]).resolve()
        table = pd.read_csv(self.file,float_precision="round_trip")
        if set(table.columns) != {"component","coordinate","flux"} or set(table.component) != set(self.buckets):
            raise ValueError("Honda table component set must exactly match the selected representation")
        self.nodes = {}
        for name,bucket in self.buckets.items():
            selected = table[table.component == name].sort_values("coordinate")
            x,y = selected[["coordinate","flux"]].to_numpy(dtype=float).T
            if len(x) < 2 or not np.all(np.isfinite(x+y) & (x > 0.) & (y > 0.)) or np.any(np.diff(x) <= 0.):
                raise ValueError(f"Invalid or repeated high-energy node for {name}")
            if from_axis(self.axis,x[0],bucket.nucleus) <= bucket.nucleus.mass/bucket.nucleus.A:
                raise ValueError(f"{name} extends below rest energy")
            if self.upper == "last_power_law" and y[-1] >= y[-2]:
                raise ValueError(f"{name} high-rigidity extrapolation needs a declining last segment")
            y *= (1. if area == "m2" else 1.e4)/(1 if basis == "nuclei" else bucket.nucleus.A)
            self.nodes[name] = x,y
            self.nuclear_flux(name,np.array([bucket.edge_energy]))

    def nuclear_flux(self, name, en):
        """Return nuclei/(m² s sr GeV/n) after coordinate and count conversion."""
        bucket = self.buckets[name]
        x,y = self.nodes[name]
        v,jacobian = coordinates(self.axis,en,bucket.nucleus)
        if (np.any(v < x[0]*(1.-2e-13)) or
                (self.upper == "error" and np.any(v > x[-1]*(1.+2e-13)))):
            raise LookupError(f"{name} high-energy table covers {x[0]} to {x[-1]} in {self.axis}")
        lnx,lny = np.log(x),np.log(y)
        values = np.interp(np.log(v),lnx,lny)
        if self.upper == "last_power_law":
            slope = (lny[-1]-lny[-2])/(lnx[-1]-lnx[-2])
            values += np.maximum(0.,np.log(v)-lnx[-1])*slope
        flux = np.exp(values)*jacobian
        if not np.all(np.isfinite(flux) & (flux > 0)):
            raise ArithmeticError(f"Nonpositive or nonfinite external flux for {name}")
        return flux

    def last_table_energy(self,name):
        return float(from_axis(self.axis,self.nodes[name][0][-1],self.buckets[name].nucleus))


class SplicedPrimary:
    """Each high-energy group replaces its complete low-energy partition."""
    def __init__(self, year, high):
        self.annual = AnnualPrimary(year)
        self.high = high

    def nucleon_flux(self, en, species=FULL, scenario="central"):
        selected = (species,) if isinstance(species,str) else tuple(species)
        names = set(selected)
        if len(names) != len(selected) or names-set(FULL) or scenario not in ("central","low","high"):
            raise ValueError("Unknown primary selection")
        energy = np.asarray(en,dtype=float)
        if not np.all(np.isfinite(energy) & (energy > 0.)):
            raise ValueError("Invalid total energy per nucleon")
        result = np.zeros((2,*energy.shape))
        for name,bucket in self.high.buckets.items():
            included = names.intersection(bucket.members)
            if not included:
                continue
            usable = energy < bucket.edge_energy
            result[:,usable] += self.annual.nucleon_flux(energy[usable],sorted(included),scenario)
            if np.any(~usable):
                if included != set(bucket.members):
                    raise ValueError(f"{name} is a complete mass group at high energy; cannot resolve {sorted(included)}")
                n = bucket.nucleus
                ion = self.high.nuclear_flux(name,energy[~usable])
                result[0,~usable] += n.Z*ion
                result[1,~usable] += (n.A-n.Z)*ion
        return result[0],result[1]

    def primary_group(self, name, en):
        """Direct way to audit both sides of a single splice."""
        return self.nucleon_flux(en,self.high.buckets[name].members)


def synthetic_table(directory,mode):
    plan = buckets(mode)
    axis = "rigidity_GV" if mode == "element_resolved" else "kinetic_energy_per_nucleus_GeV"
    basis = "nuclei" if mode == "element_resolved" else "nucleons"
    path = directory/"primary.json"
    table = directory/"primary.csv"
    config = {"schema_version":1,"primary_scheme":"honda_group","representation":mode,"source":"synthetic",
              "version":"test","axis":axis,"flux_basis":basis,"area_unit":"cm2","join_rigidity_GV":JOIN_R,
              "upper_end":"last_power_law","table":table.name}
    path.write_text(json.dumps(config))
    rows = []
    scales = {name:i+1. for i,name in enumerate(plan)}
    for name,bucket in plan.items():
        x = 100. if axis == "rigidity_GV" else float(coordinates(axis,bucket.edge_energy,bucket.nucleus)[0])
        rows.extend((name,node,scales[name]*node**-2) for node in (x,2*x,4*x))
    pd.DataFrame(rows,columns=["component","coordinate","flux"]).to_csv(table,index=False)
    return path,scales


def check_adapter(directory):
    """Synthetic fixtures verify dimensional conversion and group ownership."""
    energy = np.array([4.,51.,101.,1000.,1e12])
    expected = AnnualPrimary(2017)
    for mode in MODES:
        path,scales = synthetic_table(directory,mode)
        high = HighTable(path)
        config = high.config
        axis,basis = config["axis"],config["flux_basis"]
        splice = SplicedPrimary(2017,high)
        direct = np.zeros((2,len(energy)))
        for name,bucket in high.buckets.items():
            low = energy < bucket.edge_energy
            direct[:,low] += expected.nucleon_flux(energy[low],bucket.members)
            n = bucket.nucleus
            x,j = coordinates(axis,energy[~low],n)
            flux = scales[name]*x**-2*j*1.e4/(n.A if basis=="nucleons" else 1)
            direct[:,~low] += np.array([n.Z,n.A-n.Z])[:,None]*flux
            edge = np.array([bucket.edge_energy])
            e_coord,jac = coordinates(axis,edge,n)
            expected_edge = scales[name]*e_coord**-2*jac*1.e4/(n.A if basis=="nucleons" else 1)
            np.testing.assert_allclose(splice.primary_group(name,edge),
                np.array([[n.Z],[n.A-n.Z]])*expected_edge,rtol=3e-14,atol=0.)
        np.testing.assert_allclose(splice.nucleon_flux(energy),direct,rtol=5e-14,atol=0.)
        np.testing.assert_allclose(splice.nucleon_flux(energy,species=LIGHT)[0],
                                   np.sum([splice.primary_group(s,energy)[0] for s in LIGHT],axis=0),rtol=1e-14)
        if mode == "five_mass_groups":
            with np.testing.assert_raises(ValueError):
                splice.nucleon_flux(np.array([200.]),("carbon","oxygen"))
        config["upper_end"] = "error"
        path.write_text(json.dumps(config))
        checked = HighTable(path)
        with np.testing.assert_raises(LookupError):
            SplicedPrimary(2017,checked).nucleon_flux(np.array([1e12]))
        pd.read_csv(high.file).iloc[:-3].to_csv(high.file,index=False)
        with np.testing.assert_raises(ValueError):
            HighTable(path)
