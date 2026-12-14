"""Climatological NRLMSISE-00 samples and tabulated spherical atmospheric profiles."""
import calendar
import ctypes
from datetime import datetime, timedelta

import numpy as np
from MCEq import config
from MCEq.geometry.density_profiles import EarthsAtmosphere, MSIS00Atmosphere
from scipy.interpolate import PchipInterpolator

from .transport import SITES, YEAR

HOURS = np.arange(0, 24, 3)
HEIGHT_M = np.unique(np.r_[np.arange(0., 30000., 100.), np.arange(30000., 70000., 250.),
                            np.arange(70000., config.h_atm, 500.), config.h_atm])
MONTH_DAYS = np.array([calendar.monthrange(YEAR, m)[1] for m in range(1, 13)])


class TabulatedAtmosphere(EarthsAtmosphere):
    def __init__(self, height_m, density_g_cm3, scale=1.):
        super().__init__()
        height_m = np.asarray(height_m)
        rho = np.asarray(density_g_cm3)
        if (height_m.shape != rho.shape or np.any(np.diff(height_m) <= 0) or
                not np.all(np.isfinite(rho) & (rho > 0)) or
                height_m[0] > 0 or height_m[-1] < config.h_atm or not (0 < scale < np.inf)):
            raise ValueError("Invalid height/density profile or column scale")
        self.scale = scale
        self.log_rho = PchipInterpolator(height_m * 100., np.log(rho))
        self.height_top_cm = height_m[-1] * 100.

    def get_density(self, h_cm):
        # Geometry roundoff can evaluate the top a few ulps above its nominal value.
        return self.scale * np.exp(self.log_rho(np.clip(h_cm, 0., self.height_top_cm)))


def representative(site, month, *, day=None):
    """Original month-name profile, or an explicit calendar day at the same solar noon."""
    when = {"season":calendar.month_name[month]} if day is None else {
        "doy":datetime(YEAR,month,day).timetuple().tm_yday}
    model = MSIS00Atmosphere("Tokyo", use_loc_altitudes=False, **when)
    lat, lon = SITES[site]
    model.set_location_coord(lon, lat)
    model._msis.inp.lst = ctypes.c_double(12.)
    model._msis.inp.sec = ctypes.c_double((12.-lon/15.)*3600.)
    return model


def msis_utc(site, timestamps, heights=HEIGHT_M):
    lat, lon = SITES[site]
    model = MSIS00Atmosphere("Tokyo", doy=1, use_loc_altitudes=False)
    model.set_location_coord(lon, lat)
    inp = model._msis.inp
    profiles = []
    for utc in timestamps:
        inp.year = ctypes.c_int(utc.year)
        inp.doy = ctypes.c_int(utc.timetuple().tm_yday)
        hour = utc.hour + utc.minute/60. + (utc.second + utc.microsecond/1e6)/3600.
        inp.sec = ctypes.c_double(hour*3600.)
        inp.lst = ctypes.c_double((hour+lon/15.) % 24.)
        # The 1.4.2 wrapper caches by altitude alone.
        model._msis.last_alt = None
        profiles.append(np.fromiter((model.get_density(h*100.) for h in heights), dtype=float, count=len(heights)))
    return np.array(profiles)


def sample_site(site):
    """Evaluate each local calendar day at eight equally spaced mean solar times."""
    _, lon = SITES[site]
    monthly = []
    for month, days in enumerate(MONTH_DAYS, start=1):
        timestamps = [datetime(YEAR,month,d) + timedelta(hours=float(hour)-lon/15.)
                      for d in range(1,days+1) for hour in HOURS]
        raw = msis_utc(site, timestamps)
        monthly.append(raw.reshape(days, len(HOURS), len(HEIGHT_M)).mean(axis=0))
    print(f"{site}: 365 days × {len(HOURS)} solar times", flush=True)
    return np.stack(monthly)
