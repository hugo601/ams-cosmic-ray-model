"""Probe the installed NRLMSISE-00 wrapper and construct the profiles used in Step 3."""

import calendar
import ctypes
import inspect
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
from MCEq import config
from MCEq.geometry.atmosphere_parameters import LOCATIONS, MONTH_TO_DAY_OF_YEAR
from MCEq.geometry.density_profiles import MSIS00Atmosphere


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
SITES = {"JUNO": (22.12, 112.52), "Kamioka": (36.43, 137.31)}  # north, east
ANGLES = (0, 30, 60)
REF_MONTH = 4
REF_YEAR = 2017
LOCAL_SOLAR_HOUR = 12.0
HEIGHT_M = 0.0


def scalar(x):
    return float(x.value if hasattr(x, "value") else x)


def site_profile(site, month):
    """One independent atmosphere per site/month; no reuse of stale C-wrapper caches."""
    lat, lon = SITES[site]
    name = calendar.month_name[month]
    matching = next((key for key, (x, y, _) in LOCATIONS.items() if (x, y) == (lon, lat)), None)
    config.h_obs = HEIGHT_M  # EarthGeometry reads this in metres upon construction
    profile = MSIS00Atmosphere(matching or "Tokyo", name, use_loc_altitudes=False)
    profile.set_location_coord(lon, lat)
    # In 1.4.2 set_location_coord updates g_long/g_lat only. Set consistent UT / LST
    # explicitly before making any density calls. sec is UTC seconds of day.
    inp = profile._msis.inp
    inp.sec = ctypes.c_double(((LOCAL_SOLAR_HOUR - lon / 15.0) % 24) * 3600.0)
    inp.lst = ctypes.c_double(LOCAL_SOLAR_HOUR)
    profile.location, profile.season = site, name
    np.testing.assert_allclose(
        [scalar(inp.g_long), scalar(inp.g_lat), scalar(inp.doy), profile.geom.h_obs,
         (scalar(inp.sec) / 3600 + scalar(inp.g_long) / 15.0) % 24, scalar(inp.lst)],
        [lon, lat, MONTH_TO_DAY_OF_YEAR[name], HEIGHT_M * 100, LOCAL_SOLAR_HOUR, LOCAL_SOLAR_HOUR],
        atol=1e-12, rtol=0,
    )
    return profile


def main():
    if version("MCEq") != "1.4.2":
        raise RuntimeError("This atmosphere probe targets MCEq 1.4.2")
    config.debug_level = 0
    result = {
        "model": "1D MCEq 1.4.2, SIBYLL2.3D", "atmosphere": "NRLMSISE-00",
        "class": "MCEq.geometry.density_profiles.MSIS00Atmosphere",
        "constructor": str(inspect.signature(MSIS00Atmosphere)),
        "longitude_latitude_setter": str(inspect.signature(MSIS00Atmosphere.set_location_coord)),
        "supported_locations": LOCATIONS,
        "coordinate_method": "No built-in coordinate match; initialize Tokyo, override lon/lat before any sampling.",
        "height_method": "config.h_obs in metres is read by EarthGeometry on construction; geom.h_obs validated in cm.",
        "sites": {site: {"latitude_deg_n": lat, "longitude_deg_e": lon} for site, (lat, lon) in SITES.items()},
        "zenith_deg": ANGLES, "observation_height_m": HEIGHT_M,
        "reference_year": REF_YEAR, "reference_month": REF_MONTH,
        "month_days": MONTH_TO_DAY_OF_YEAR, "local_solar_hour": LOCAL_SOLAR_HOUR,
        "time_sampling": "English month names select one nominal day, at local solar noon; no monthly or diurnal averaging.",
        "solver_endpoint": "For sites pass int_grid=[max_X] to solve, read grid_idx=0 and check sum(dX)=max_X. The baseline uses archived default path stepping.",
        "secondary_energy": "kinetic GeV (for neutrinos, equivalent to total energy)",
        "profiles": [],
    }
    for site in SITES:
        for month in range(1, 13):
            p = site_profile(site, month)
            inp = p._msis.inp
            values = {
                "site": site, "month": month, "day_of_year": int(scalar(inp.doy)),
                "ut_seconds": scalar(inp.sec), "f107": scalar(inp.f107),
                "f107a": scalar(inp.f107A), "ap": scalar(inp.ap),
                "top_of_atmosphere_km": p.geom.h_atm / 1e5,
                "density_profile": [
                    {"altitude_km": h, "density_g_cm3": p.get_density(h * 1e5),
                     "temperature_K": p.get_temperature(h * 1e5)}
                    for h in (0, 5, 10, 15, 20, 30, 50, 80, 100)
                ],
            }
            density = [sample["density_g_cm3"] for sample in values["density_profile"]]
            assert np.isfinite(density).all() and (np.diff(density) < 0).all()
            np.testing.assert_equal([values["f107"], values["f107a"], values["ap"]], [150, 150, 4])
            depths = []
            for theta in ANGLES:
                p.set_theta(theta)
                depths.append(p.max_X)
            assert (np.diff(depths) > 0).all() and 800 < depths[0] < 1200
            values["slant_depth_g_cm2_by_theta"] = dict(zip(ANGLES, depths))
            result["profiles"].append(values)
    assert len({round(v["slant_depth_g_cm2_by_theta"][0], 6) for v in result["profiles"]}) == 24
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "site_profile_probe.json").write_text(json.dumps(result, indent=2) + "\n")
    print("PASS NRLMSISE-00: 2 explicit sites x 12 representative days x 3 zeniths; 0 m, local solar noon.")


if __name__ == "__main__":
    main()
