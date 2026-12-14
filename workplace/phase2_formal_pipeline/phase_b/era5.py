"""Pressure-level ERA5 to a positive sea-level MCEq density profile."""
import argparse
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator, RegularGridInterpolator

from cascade_study import LIGHT
from primary import AnnualPrimary, write_table
from .site_profiles import HEIGHT_M, TabulatedAtmosphere, msis_utc
from .transport import ANGLES, CHANNELS, OUT, DIRECTORY, SITES, YEAR, Forward, prepare

G0, RD, RV, R_EARTH_M = 9.80665, 287.05, 461.5, 6_371_000.
COLUMNS = ("site","time_utc","pressure_hPa","temperature_K","geopotential_m2_s2",
           "specific_humidity","surface_pressure_Pa","surface_geopotential_m2_s2")


def height(geopotential):
    geopotential_height = np.asarray(geopotential) / G0
    return R_EARTH_M * geopotential_height / (R_EARTH_M-geopotential_height)


def density_profile(levels, ref_at_top):
    """Interpolate above-terrain layers and extend to the standard MCEq height grid."""
    surface_pressure, = levels.surface_pressure_Pa.unique()
    surface_z, = levels.surface_geopotential_m2_s2.unique()
    if not (30000. < surface_pressure < 110000.):
        raise ValueError("Surface pressure must be in Pa")
    pressure = 100.*levels.pressure_hPa.to_numpy()
    tv = levels.temperature_K.to_numpy()*(1.+(RV/RD-1.)*levels.specific_humidity.to_numpy())
    geometric = height(levels.geopotential_m2_s2)
    terrain = float(height(surface_z))
    use = (pressure <= surface_pressure) & (geometric > terrain)
    order = np.argsort(geometric[use])
    h, p, tv = (v[use][order] for v in (geometric,pressure,tv))
    if len(h) < 5 or np.any(np.diff(p) >= 0) or h[-1] < 25000. or h[0]-terrain > 3500.:
        raise ValueError("ERA5 column lacks a monotone pressure profile from the lower to upper atmosphere")
    surface_density = surface_pressure/(RD*tv[0])/1000.
    layers = np.r_[terrain,h]
    log_rho = np.log(np.r_[surface_density,p/(RD*tv)/1000.])
    interpolate = PchipInterpolator(layers,log_rho,extrapolate=False)
    profile = np.empty_like(HEIGHT_M)
    bottom = HEIGHT_M < terrain
    top = HEIGHT_M > h[-1]
    profile[~(bottom|top)] = np.exp(interpolate(HEIGHT_M[~(bottom|top)]))
    profile[bottom] = surface_density*np.exp((terrain-HEIGHT_M[bottom])*G0/(RD*tv[0]))
    ref_density = np.asarray(ref_at_top)
    ref_anchor = np.exp(PchipInterpolator(HEIGHT_M,np.log(ref_density))(h[-1]))
    profile[top] = np.exp(log_rho[-1])*ref_density[top]/ref_anchor
    return profile, h[-1], terrain


def read_profiles(path):
    table = pd.read_csv(path)
    return validate_profiles(table)


def validate_profiles(table):
    if set(COLUMNS)-set(table.columns):
        raise ValueError(f"ERA5 CSV needs columns {COLUMNS}")
    table = table[list(COLUMNS)].copy()
    table["time_utc"] = pd.to_datetime(table.time_utc,format="ISO8601",utc=True)
    numeric = COLUMNS[2:]
    values = table[list(numeric)].to_numpy(dtype=float)
    if (table.empty or table.time_utc.isna().any() or set(table.site)-set(SITES) or
            table.duplicated(["site","time_utc","pressure_hPa"]).any() or not np.isfinite(values).all()):
        raise ValueError("Duplicate, incomplete or invalid ERA5 row")
    if not (table.pressure_hPa.between(1,1000) & table.temperature_K.between(160,340) &
            table.specific_humidity.between(0,.1)).all():
        raise ValueError("Check units of ERA5 pressure, temperature or humidity")
    return table


def nc_coordinate(file, names):
    for key in names:
        if key in file:
            return file[key]
    raise ValueError(f"Missing NetCDF coordinate {names}")


def nc_times(coordinate):
    units = coordinate.attrs.get("units",b"")
    units = units.decode() if isinstance(units,bytes) else str(units)
    match = re.fullmatch(r"(seconds|hours|days) since (.+)",units.strip())
    if not match:
        raise ValueError(f"Unknown NetCDF time units {units!r}")
    unit, start = match.groups()
    return pd.to_datetime(start,utc=True) + pd.to_timedelta(coordinate[:],unit={"seconds":"s","hours":"h","days":"d"}[unit])


def nc_values(file, name, site, axes):
    ds = file[name]
    members = [ds.dims[i][0].name.rsplit("/",1)[-1] for i in range(ds.ndim)]
    spatial = {axes["latitude"].name[1:],axes["longitude"].name[1:]}
    leading = [axes[k].name[1:] for k in ("time","level") if k in axes and axes[k].name[1:] in members]
    if set(members) != spatial.union(leading):
        raise ValueError(f"Unexpected dimensions for ERA5 {name}: {members}")
    raw = ds[:].astype(float)
    if "_FillValue" in ds.attrs:
        raw[raw == ds.attrs["_FillValue"]] = np.nan
    raw = raw*ds.attrs.get("scale_factor",1.)+ds.attrs.get("add_offset",0.)
    order = [members.index(axes[k].name[1:]) for k in ("latitude","longitude")]
    order += [members.index(d) for d in leading]
    value = np.transpose(raw,order)
    return RegularGridInterpolator((axes["latitude"][:],axes["longitude"][:]),value,
                                   bounds_error=True)(np.array([SITES[site]]))[0]


def normalize_netcdf(site, pressure_file, surface_file):
    """Read regular-grid CDS NetCDF4, bilinearly interpolating to the named site."""
    with h5py.File(pressure_file) as pressure, h5py.File(surface_file) as surface:
        def coordinates(file):
            return {"time":nc_coordinate(file,("valid_time","time")),
                    "latitude":nc_coordinate(file,("latitude",)),
                    "longitude":nc_coordinate(file,("longitude",))}
        p_axes,s_axes = coordinates(pressure),coordinates(surface)
        p_axes["level"] = nc_coordinate(pressure,("pressure_level","level"))
        timestamp = nc_times(p_axes["time"])
        np.testing.assert_array_equal(timestamp,nc_times(s_axes["time"]))
        levels = p_axes["level"][:]
        units = p_axes["level"].attrs.get("units",b"hPa")
        if units in (b"Pa","Pa"):
            levels = levels/100.
        p_values = [nc_values(pressure,k,site,p_axes) for k in ("t","z","q")]
        if any(x.shape != (len(timestamp),len(levels)) for x in p_values):
            raise ValueError("Unexpected time/pressure shape in CDS NetCDF4")
        sp = nc_values(surface,"sp",site,s_axes)
        terrain = np.broadcast_to(nc_values(surface,"z",site,s_axes),(len(timestamp),))
        if sp.shape != (len(timestamp),):
            raise ValueError("CDS surface pressure requires one value per timestamp")
    table = pd.DataFrame(dict(zip(COLUMNS,[site,np.repeat(timestamp,len(levels)),np.tile(levels,len(timestamp)),
                       *(val.ravel() for val in p_values),np.repeat(sp,len(levels)),np.repeat(terrain,len(levels))],
                       strict=True)))
    return validate_profiles(table)


def synthetic():
    """Verify moist-density conversion, hydrostatic column and exact ground injection."""
    # Isothermal geometric altitude, with geopotential consistent with the converter.
    tv, p0, scale = 260., 100000., RD*260./G0
    h = -scale*np.log(np.geomspace(.95,.0011,37))
    gph = G0*h/(1+h/R_EARTH_M)
    q = .004
    levels = pd.DataFrame(dict(site="JUNO",time_utc="2017-01-01T00:00:00Z",pressure_hPa=p0*np.exp(-h/scale)/100.,
                  temperature_K=tv/(1+(RV/RD-1)*q),geopotential_m2_s2=gph,specific_humidity=q,
                  surface_pressure_Pa=p0,surface_geopotential_m2_s2=0.))
    validate_profiles(levels)
    with TemporaryDirectory() as scratch:
        pressure, surface = Path(scratch)/"levels.nc",Path(scratch)/"surface.nc"
        lat,lon = SITES["JUNO"]
        for path in (pressure,surface):
            with h5py.File(path,"w") as handle:
                axes = [handle.create_dataset("valid_time",data=[0]),
                        handle.create_dataset("latitude",data=[lat+.1,lat-.1]),
                        handle.create_dataset("longitude",data=[lon-.1,lon+.1])]
                axes[0].attrs["units"] = "seconds since 2017-01-01 00:00:00"
                if path == pressure:
                    axes.insert(1,handle.create_dataset("pressure_level",data=levels.pressure_hPa))
                    input_fields = {"t":levels.temperature_K,"z":levels.geopotential_m2_s2,"q":levels.specific_humidity}
                else:
                    input_fields = {"sp":[p0],"z":[0.]}
                for axis in axes:
                    axis.make_scale()
                shape = tuple(len(axis) for axis in axes)
                for field,data in input_fields.items():
                    ds = handle.create_dataset(field,data=np.broadcast_to(np.asarray(data).reshape((*shape[:-2],1,1)),shape))
                    for i,axis in enumerate(axes):
                        ds.dims[i].attach_scale(axis)
        decoded = normalize_netcdf("JUNO",pressure,surface)
        np.testing.assert_allclose(decoded[list(COLUMNS[2:])],levels[list(COLUMNS[2:])],rtol=3e-15)
    analytic = p0/(RD*tv)*np.exp(-HEIGHT_M/scale)/1000.
    recovered, _, _ = density_profile(levels,analytic)
    np.testing.assert_allclose(recovered,analytic,rtol=3e-13)
    solver = Forward()
    primary = AnnualPrimary(YEAR)
    source = solver.source(lambda e:primary.nucleon_flux(e,LIGHT))
    injected = TabulatedAtmosphere(HEIGHT_M,recovered)
    solver.density(injected,0)
    column_error = abs(injected.max_X/(p0/G0/10.)-1)
    if column_error > 1.e-5:
        raise ArithmeticError("Synthetic column does not match p0/g")
    fast, native = solver.solve(source), solver.solve(source,direct=True)
    np.testing.assert_allclose(fast,native,rtol=2e-11)
    return {"synthetic_netcdf_import":"passed","synthetic_column_relative_error":float(column_error),
            "synthetic_MCEq_forward_relative_error":float(abs(fast/native-1).max())}


def compare(table):
    solver = Forward()
    primary = AnnualPrimary(YEAR)
    source = solver.source(lambda e:primary.nucleon_flux(e,LIGHT))
    rows = []
    table = table.assign(month=table.time_utc.dt.month,year=table.time_utc.dt.year)
    for (site, year, month), batch in table.groupby(["site","year","month"]):
        observations = list(batch.groupby("time_utc"))
        msis = msis_utc(site,[time.to_pydatetime() for time,_ in observations])
        era = np.array([density_profile(levels,ref)[0] for (_,levels),ref in zip(observations,msis,strict=True)])
        for theta in ANGLES:
            flux, depth = {}, {}
            for label, profiles in [("ERA5",era),("NRLMSISE00",msis)]:
                atmosphere = TabulatedAtmosphere(HEIGHT_M,profiles.mean(axis=0))
                solver.density(atmosphere,theta)
                flux[label], depth[label] = solver.solve(source), atmosphere.max_X
            rows.append(pd.DataFrame({"site":site,"year":year,"month":month,"theta_deg":theta,"sampling_times":len(era),
                                     "channel":np.repeat(CHANNELS,len(solver.kinetic)),
                                     "kinetic_GeV":np.tile(solver.kinetic,len(CHANNELS)),
                                     "era5_flux":flux["ERA5"].ravel(),"msis_flux":flux["NRLMSISE00"].ravel(),
                                     "era5_vs_msis_pct":100*(flux["ERA5"]/flux["NRLMSISE00"]-1).ravel(),
                                     "era5_slant_X_g_cm2":depth["ERA5"],"msis_slant_X_g_cm2":depth["NRLMSISE00"]}))
    return pd.concat(rows,ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles",type=Path)
    parser.add_argument("--netcdf",nargs=3,metavar=("SITE","PRESSURE_NC","SURFACE_NC"),action="append")
    args = parser.parse_args()
    prepare()
    checks = synthetic()
    profiles = args.profiles or DIRECTORY/"inputs/era5_profiles.csv"
    if args.netcdf:
        frame = validate_profiles(pd.concat([normalize_netcdf(*paths) for paths in args.netcdf],ignore_index=True))
    elif args.profiles is not None or profiles.is_file():
        frame = read_profiles(profiles)
    else:
        frame = None
    checks["status"] = "awaiting_observational_ERA5" if frame is None else "real_ERA5_compared"
    if frame is not None:
        write_table(compare(frame),OUT/"era5_vs_msis.csv")
        checks["timestamps"] = len(frame[["site","time_utc"]].drop_duplicates())
        checks["years"] = sorted(map(int,frame.time_utc.dt.year.unique()))
        checks["netcdf_files"] = args.netcdf or []
        checks["profiles_file"] = str(profiles) if not args.netcdf else None
    (OUT/"era5_checks.json").write_text(json.dumps(checks,indent=2)+"\n")
    print(json.dumps(checks))


if __name__ == "__main__":
    main()
