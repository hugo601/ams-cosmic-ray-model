"""Annual AMS spectra for the Honda two-channel solar-maximum input.

Spectra here are differential counts of nuclei per square metre. Only the
channel assembly applies A/4. No high-energy flux library is imported.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
PHASE = ROOT / "workplace/phase2_formal_pipeline"
sys.path.insert(0, str(PHASE))
from conservative_curve import ContinuousBins
from published_tables import archive

LIS_PATH = ROOT / "data/raw/boschini2020_lis.json"
LIS_SHA = "9df7f3b6091fa3e8c0a4439416e3b9b32169942c737773af1993c23c7bc7ed6e"
FE_LIS_PATH = ROOT / "data/raw/boschini2021_fe_lis.json"
FE_LIS_SHA = "b272b23f2d2ad44645ce223773e790d80040f64fc6ce8f4a51c5902f674174f1"
BINS = PHASE / "results/primary_bins.csv"
EXPOSURE = PHASE / "results/annual_exposure_summary.csv"
BR_O = ROOT / "data/raw/ams_oxygen_bartels.csv"
WIDE_O = ROOT / "data/raw/ams_oxygen_time_averaged.csv"
BR_CAL = ROOT / "outputs/annual_nuclei/bartels_calendar.csv"
BLENDS = {"proton": (46, 50), "alpha": (39, 44)}
INDEX = np.arange(131)
IDEAL = 10.**(-.5 + .05*INDEX)
BASE = {k: ROOT / f"data/f2017-{k}.d" for k in BLENDS}
LIGHT = {"p": "proton", "He": "helium", "C": "carbon", "N": "nitrogen", "O": "oxygen"}
O_GROUP = ("Ne", "Mg", "Si", "S", "Ca")
HEAVY = (*O_GROUP, "Fe")
# Inclusive observation dates. Only the oxygen control uses Fe's window.
FIRST_DAY = "2011-05-19"
END_DAY = {"Ne": "2018-05-26", "Mg": "2018-05-26", "Si": "2018-05-26",
           "S": "2021-05-06", "Ca": "2024-11-26", "Fe": "2019-10-30"}
FIT_MAX = 30.
ANCHOR = (20., 50.)
AMU, ELECTRON = .93149410242, .00051099895


@dataclass(frozen=True)
class Nucleus:
    z: int
    a: int
    atomic_u: float

    @property
    def m(self):
        return (self.atomic_u*AMU - self.z*ELECTRON)/self.a

    def kinetic(self, r):
        return np.hypot(np.asarray(r)*self.z/self.a, self.m) - self.m

    def rigidity(self, t):
        return self.a/self.z*np.sqrt(t*(t+2*self.m))

    def jacobian(self, t):
        return self.a/self.z*(t+self.m)/np.sqrt(t*(t+2*self.m))


NUC = {
    "p": Nucleus(1, 1, 1.00782503223), "He": Nucleus(2, 4, 4.00260325413),
    "C": Nucleus(6, 12, 12.), "N": Nucleus(7, 14, 14.00307400443),
    "O": Nucleus(8, 16, 15.99491461957), "Ne": Nucleus(10, 20, 19.9924401762),
    "Mg": Nucleus(12, 24, 23.985041697), "Si": Nucleus(14, 28, 27.97692653465),
    "S": Nucleus(16, 32, 31.9720711744), "Ca": Nucleus(20, 40, 39.962590863),
    "Fe": Nucleus(26, 56, 55.93493633),
}
ALPHA = tuple(s for s in NUC if s != "p")
ANALYTIC = {
    "p": (2700, 1.12, 1., .67, -3.93), "He": (163.4, 1.10, .97, .58, -4.),
    "C": (3.3, 1.22, .90, .63, -4.43), "O": (3.3, 1.23, .86, .62, -4.62),
}
X, W = np.polynomial.legendre.leggauss(96)
X, W = (X+1)/2, W/2


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_lis():
    if digest(LIS_PATH) != LIS_SHA:
        raise ValueError("Boschini 2020 LIS file does not match the frozen extraction")
    data = json.loads(LIS_PATH.read_text(encoding="utf-8"))["tables"]
    grids = {}
    for s, n in NUC.items():
        d = data[s]
        t, j = np.array(d["T_GeV_n"]), np.array(d["J"])
        if (d["Z"] != n.z or d["table"] != f"C{2*n.z}" or len(t) != len(j)
                or not (np.diff(t) > 0).all() or not (j > 0).all()):
            raise ValueError(f"Invalid LIS for {s}")
        grids[s] = np.log(t), np.log(j)
    if digest(FE_LIS_PATH) != FE_LIS_SHA:
        raise ValueError("Updated Fe LIS does not match the frozen 2021 extraction")
    fe = json.loads(FE_LIS_PATH.read_text(encoding="utf-8"))["tables"]["Fe"]
    t, j = np.array(fe["T_GeV_n"]), np.array(fe["J"])
    if (fe["Z"] != 26 or fe["table"] != "5" or len(t) != len(j) or len(t) != 172
            or not (np.diff(t) > 0).all() or not (j > 0).all()):
        raise ValueError("Invalid 2021 Fe LIS")
    grids["Fe_2020"] = grids["Fe"]
    grids["Fe"] = np.log(t), np.log(j)
    return grids


def baseline(channel):
    lines = BASE[channel].read_bytes().splitlines(keepends=True)
    raw = np.loadtxt(lines)
    if (raw.shape != (131, 2) or len(lines) != 131 or not np.all(np.isfinite(raw) & (raw > 0))
            or np.max(abs(raw[:, 0]/IDEAL-1)) > 5e-6):
        raise ValueError(f"Invalid original grid or flux for {channel}")
    return lines, raw[:, 0], raw[:, 1]


def conservative_parameters(lo, hi, mean):
    # Same integral-normalized local power laws as the Phase A pipeline.
    slope = np.gradient(np.log(mean), (np.log(lo)+np.log(hi))/2)
    width = np.log1p((hi-lo)/lo)
    q = (1+slope)*width
    scale = np.divide(np.expm1(q), q, out=np.ones_like(q), where=q != 0)
    return slope, mean*(hi-lo)/(lo*width*scale)


class Curve:
    """Positive continuous J_R with fixed source-bin integrals and no tail."""
    def __init__(self, lo, hi, mean, *, source=None, params=None):
        self.lo, self.hi, self.mean = (np.asarray(v, float) for v in (lo, hi, mean))
        self.source = np.full(len(lo), "AMS_time_averaged", dtype=object) if source is None else source
        if params is None:
            params = conservative_parameters(self.lo, self.hi, self.mean)
        joins = self.hi[:-1][self.source[:-1] != self.source[1:]]
        self.curve = ContinuousBins(self.lo, self.hi, self.mean, *params, fixed_right=joins)

    def index(self, r):
        if np.any(r < self.lo[0]-1e-10) or np.any(r > self.hi[-1]+1e-10):
            raise ValueError("Rigidity outside measured range")
        return np.minimum(np.searchsorted(self.hi, r, side="right"), len(self.hi)-1)

    def __call__(self, r):
        return self.curve.value(self.index(r), r)

    def slope(self, r):
        return self.curve.log_slope(self.index(r), r)

    @classmethod
    def annual(cls, frame, year, symbol):
        a = frame[(frame.year == year) & (frame.species == LIGHT[symbol])].sort_values("rmin_GV")
        lo, hi, mean, slope, left, counts = a[["rmin_GV", "rmax_GV", "mean_JR", "slope",
                                              "JR_left", "integral_JR"]].to_numpy().T
        np.testing.assert_allclose(counts, mean*(hi-lo), rtol=2e-13, atol=0)
        return cls(lo, hi, mean, source=a.source.to_numpy(), params=(slope, left))


def oxygen_reference(annual):
    """Calendar overlap, not a count of live days. End dates in BR_CAL are exclusive."""
    rows = read(BR_O).iloc[:, :4].copy()
    rows.columns = ["br", "lo", "hi", "flux"]
    cal = read(BR_CAL).set_index("source_id")
    start, end = pd.to_datetime(cal.start), pd.to_datetime(cal.end)
    np.testing.assert_array_equal(start, pd.Timestamp("2011-05-15") +
                                  pd.to_timedelta(27*(cal.index-2426), unit="D"))
    if not ((end-start).dt.days == 27).all() or set(rows.br) != set(cal.index):
        raise ValueError("Oxygen calendar coverage mismatch")
    wide = rows.pivot(index="br", columns=["lo", "hi"], values="flux").sort_index(axis=1)
    if wide.isna().any().any() or wide.shape[1] != 40:
        raise ValueError("Incomplete O rotations")
    lo, hi = wide.columns.to_frame(index=False).to_numpy().T

    def average(left, right):
        stop = pd.Timestamp(right) + pd.Timedelta(days=1)
        days = (end.clip(upper=stop)-start.clip(lower=pd.Timestamp(left))).dt.days.clip(lower=0)
        w = days.loc[wide.index].to_numpy()
        return np.average(wide, axis=0, weights=w), int(w.sum()), int((w > 0).sum())

    y, days, periods = average("2014-01-01", "2014-12-31")
    np.testing.assert_array_equal(lo, annual.lo[:40])
    np.testing.assert_array_equal(hi, annual.hi[:40])
    np.testing.assert_allclose(y, annual.mean[:40], rtol=1e-10, atol=0.)
    # Attach identical, independently checked wide bins at 60.3 GV so the
    # oxygen ratio reaches exactly one at this edge without a step.
    w = read(WIDE_O).iloc[:, :3].to_numpy()
    w = w[w[:, 0] >= 60.3]
    np.testing.assert_array_equal(w.T, np.array([annual.lo[40:], annual.hi[40:], annual.mean[40:]]))
    # The calendar's last date is exclusive. All published dates below are inclusive.
    last_day = (end.loc[wide.index].max()-pd.Timedelta(days=1)).date().isoformat()
    refs, rows = {}, []
    for s in HEAVY:
        right = min(END_DAY[s], last_day)
        ref, ref_days, ref_periods = average(FIRST_DAY, right)
        params = [np.r_[a, b] for a, b in zip(conservative_parameters(lo, hi, ref),
                                             conservative_parameters(*w.T))]
        refs[s] = Curve(annual.lo, annual.hi, np.r_[ref, w[:, 2]], source=annual.source, params=params)
        rows.append(pd.DataFrame(dict(
            species=s, role="Fe_control_only" if s == "Fe" else "nominal",
            reference_start=FIRST_DAY, reference_end=right, measurement_end=END_DAY[s],
            missing_end_days=(pd.Timestamp(END_DAY[s])-pd.Timestamp(right)).days,
            BR_reference=ref_periods, days_reference=ref_days, R_min_GV=lo, R_max_GV=hi,
            O_2014=y, O_reference=ref, ratio_of_bin_means=y/ref, days_2014=days, BR_2014=periods)))
    return refs, pd.concat(rows, ignore_index=True)


def weight(start, stop):
    f = np.clip((INDEX-start)/(stop-start), 0., 1.)
    return .5*(1-np.cos(np.pi*f))


def blend(raw, old, limits):
    start, stop = limits
    result = old.copy()
    result[:start+1] = raw[:start+1]
    mid = slice(start+1, stop)
    w = weight(start, stop)[mid]
    result[mid] = np.exp((1-w)*np.log(raw[mid])+w*np.log(old[mid]))
    return result


def sum_alpha(nodes, equivalent=True):
    return sum(nodes[s]*(NUC[s].a/4 if equivalent else 1.) for s in ALPHA)


def integrate(t, flux, lo, hi):
    """Exact integral of each power-law segment, stable also for index -1."""
    if not t[0] <= lo < hi <= t[-1]:
        raise ValueError((lo, hi))
    edges = np.r_[lo, t[(t > lo) & (t < hi)], hi]
    y = np.interp(np.log(edges), np.log(t), np.log(flux))
    width = np.diff(np.log(edges))
    q = np.diff(y)+width
    return np.sum(np.exp(y[:-1])*edges[:-1]*width*
                  np.divide(np.expm1(q), q, out=np.ones_like(q), where=q != 0))


class SolarModel:
    def __init__(self):
        self.bases = {k: baseline(k) for k in BLENDS}
        self.lis = load_lis()
        bins = read(BINS)
        self.exposure = read(EXPOSURE).query("year == 2014")
        self.curves = {s: Curve.annual(bins, 2014, s) for s in LIGHT}
        self.control = {s: Curve.annual(bins, 2017, s) for s in LIGHT}
        self.curves.update({s: Curve(*read(archive(s)).iloc[:, :3].to_numpy().T) for s in HEAVY})
        self.oref, self.oxygen_bins = oxygen_reference(self.curves["O"])
        self.fits, self.ffa_checks, self.anchor_norm = [], [], {}
        self.phi = {s: self.fit(s, "2014") for s in LIGHT}
        # Equal weight to the three independently fitted effective potentials.
        self.global_phi = np.mean([self.phi[s] for s in ("He", "C", "O")])
        self.average_phi = {s: self.fit(s, "average") for s in HEAVY}
        self.fe_2020_phi = self.fit("Fe", "Fe_2020_control")
        # Retain the independently fitted scaled spectra as low-energy controls.
        # The nominal A/Z=2 fillers use the O potential and their own LIS.
        self.scaled_phi = {s: self.fit(s, "O_scaled") for s in O_GROUP}
        self.phi.update({s: self.phi["O"] for s in O_GROUP})
        self.phi["Fe"] = self.global_phi
        self.alt_phi = {s: self.fit(s, "2014", analytic=True) for s in ANALYTIC}
        self.nodes = {s: self.sample(s) for s in NUC}
        self.raw = {"proton": self.nodes["p"], "alpha": sum_alpha(self.nodes)}
        self.counts = sum_alpha(self.nodes, equivalent=False)

    def grid(self, s):
        return self.bases["proton" if s == "p" else "alpha"][1]

    def ffa(self, s, t, phi, analytic=False, *, fe_2020=False):
        n = NUC[s]
        u = t + (n.z/n.a)*phi
        if analytic:
            k, power, bend, scale, index = ANALYTIC[s]
            beta2 = u*(u+2*n.m)/(u+n.m)**2
            j = k*u**power/beta2*((u**bend+scale**bend)/(1+scale**bend))**index
        else:
            if fe_2020 and s != "Fe":
                raise ValueError("The old Fe LIS is a control for Fe only")
            x, y = self.lis["Fe_2020" if fe_2020 else s]
            logu = np.log(u)
            if np.any(logu < x[0]) or np.any(logu > x[-1]):
                raise ValueError(f"LIS extrapolation for {s}")
            j = np.exp(np.interp(logu, x, y))
        return j*t*(t+2*n.m)/(u*(u+2*n.m))

    def oxygen_ratio(self, s, r):
        rc = np.minimum(r, 60.3)
        return np.where(r < 60.3, self.curves["O"](rc)/self.oref[s](rc), 1.)

    def factor(self, s, r, method=None, shift=0.):
        if s in LIGHT:
            return np.ones_like(r)
        method = method or ("self" if s == "Fe" else "O")
        if method == "O":
            return self.oxygen_ratio(s, r)
        if method != "self":
            raise ValueError(method)
        # Use the same LIS in numerator and denominator. Fade the correction,
        # not the measured flux, between 60.3 and 100 GV.
        t = NUC[s].kinetic(np.minimum(r, 100.))
        ratio = self.ffa(s, t, self.global_phi+shift)/self.ffa(s, t, self.average_phi[s])
        fraction = np.clip(np.log(r/60.3)/np.log(100./60.3), 0., 1.)
        return np.exp(.5*(1+np.cos(np.pi*fraction))*np.log(ratio))

    def fit(self, s, target, analytic=False):
        """One potential per spectrum. Absolute scale is never fit in the low bins."""
        c, n = self.curves[s], NUC[s]
        keep = (c.hi <= FIT_MAX) | ((c.lo >= ANCHOR[0]) & (c.hi <= ANCHOR[1]))
        lo, hi = c.lo[keep], c.hi[keep]
        fit = hi <= FIT_MAX
        anchor = (lo >= ANCHOR[0]) & (hi <= ANCHOR[1])
        if not fit.any() or not anchor.any():
            raise ValueError(f"Missing FFA fit or anchor bins for {s}")
        t1, t2 = n.kinetic(lo), n.kinetic(hi)
        ts = t1[:, None] + (t2-t1)[:, None]*X
        observed = c.mean[keep]*(hi-lo)
        if target == "O_scaled":
            # Integrate the scaled spectrum, splitting at every oxygen edge.
            def scaled(l, h):
                edges = self.curves["O"].hi
                e = np.r_[l, edges[(edges > l) & (edges < h)], h]
                r = e[:-1, None] + np.diff(e)[:, None]*X
                return np.diff(e) @ ((c(r)*self.oxygen_ratio(s, r)) @ W)
            observed = np.array([scaled(l, h) for l, h in zip(lo, hi)])

        legacy = target == "Fe_2020_control"

        def integrals(phi):
            return (t2-t1)*(self.ffa(s, ts, phi, analytic, fe_2020=legacy) @ W)

        def reference_ratio(phi):
            return np.exp(np.mean(np.log(observed[anchor]/integrals(phi)[anchor])))

        def fit_at_scale(scale):
            def loss(phi):
                return np.mean(np.log(scale*integrals(phi)[fit]/observed[fit])**2)
            result = minimize_scalar(loss, bounds=(0., 3.), method="bounded", options={"xatol": 1e-10})
            if not result.success or not np.isfinite(result.fun):
                raise ValueError(f"FFA fit failed for {s}")
            return result

        rounds = 0
        if target == "2014":
            norm, rule = 1., "fixed_unity"
            best = fit_at_scale(norm)
        elif target == "O_scaled":
            # Same scale as the physical element's measured reference spectrum.
            norm, rule = self.anchor_norm[s], "reuse_average_anchor"
            best = fit_at_scale(norm)
        else:
            # Solve the fixed point between the high-bin scale and the one-
            # parameter fit. A secant step speeds up the third and later rounds.
            guess, previous, rule = .55, None, "high_R_anchor"
            for rounds in range(1, 10):
                norm = reference_ratio(guess)
                best = fit_at_scale(norm)
                step = best.x-guess
                if abs(step) < 1e-5 and abs(reference_ratio(best.x)/norm-1.) < 1e-5:
                    break
                nxt = best.x
                if previous is not None:
                    old_guess, old_step = previous
                    if abs(step-old_step) > 1e-12:
                        secant = guess-step*(guess-old_guess)/(step-old_step)
                        if 0. < secant < 3.:
                            nxt = secant
                previous, guess = (guess, step), nxt
            else:
                raise ValueError(f"High-rigidity scale did not converge for {s} ({target})")
            if not legacy:
                self.anchor_norm[s] = norm

        pred = integrals(best.x)
        err = 100*(norm*pred/observed-1)
        reference = "Boschini2021" if s == "Fe" and not legacy else "Boschini2020"
        if analytic:
            reference = "VosPotgieter" if s == "p" else "Bisschoff"
        meta = dict(species=s, target=target, LIS=reference, phi_GV=best.x, norm=norm,
                    norm_rule=rule, fit_bins=int(fit.sum()))
        ratio = reference_ratio(best.x)
        self.fits.append(dict(**meta, fit_log_rms_pct=100*np.sqrt(best.fun),
                              rms_to_30GV_pct=np.sqrt(np.mean(err[fit]**2)),
                              max_abs_pct=max(abs(err[fit])), R_max_GV=hi[fit][-1],
                              norm_minus_one_pct=100*(norm-1), high_R_obs_over_FFA=ratio,
                              high_R_obs_over_scaled_FFA=ratio/norm, anchor_iters=rounds,
                              anchor_bins=int(anchor.sum()), anchor_lo_GV=lo[anchor][0],
                              anchor_hi_GV=hi[anchor][-1]))
        for i, (l, h) in enumerate(zip(lo, hi)):
            self.ffa_checks.append(dict(**meta, bin=i+1, fitted=fit[i], in_high_R_band=anchor[i],
                                        R_min_GV=l, R_max_GV=h, observed_integral=observed[i],
                                        FFA_integral=norm*pred[i], residual_pct=err[i],
                                        without_norm_pct=100*(pred[i]/observed[i]-1)))
        return float(best.x)

    def sample(self, s, *, low_shift=0., analytic=False, method=None, epoch_shift=0., t=None):
        """Evaluate one component on valid support. No invented single-species tails."""
        t = self.grid(s) if t is None else np.asarray(t, float)
        n, c = NUC[s], self.curves[s]
        r = n.rigidity(t)
        edge = n.kinetic(c.lo[0])
        inside = (t >= edge) & (r <= c.hi[-1])
        out = np.full_like(t, np.nan)
        rv = np.clip(r[inside], c.lo[0], c.hi[-1])
        out[inside] = c(rv)*self.factor(s, rv, method, epoch_shift)*n.jacobian(t[inside])
        anchor = c(c.lo[0])*self.factor(s, c.lo[0], method, epoch_shift)*n.jacobian(edge)
        phi = (self.alt_phi if analytic else self.phi)[s]+low_shift
        if s == "Fe":
            phi += epoch_shift
        low = t < edge
        out[low] = anchor*self.ffa(s, t[low], phi, analytic)/self.ffa(s, edge, phi, analytic)
        return out

    def sources(self, s):
        c, t = self.curves[s], self.grid(s)
        r = NUC[s].rigidity(t)
        sources = c.source[c.index(np.clip(r, c.lo[0], c.hi[-1]))].copy()
        if s in HEAVY:
            bound = 100. if s == "Fe" else 60.3
            sources[r < bound] = "AMS_mean_Fe_FFA_ratio" if s == "Fe" else "AMS_mean_O_ratio"
        sources[r < c.lo[0]] = "anchored_LIS_FFA"
        sources[r > c.hi[-1]] = "outside_component_support"
        return sources
