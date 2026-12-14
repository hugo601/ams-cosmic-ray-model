"""Reproduce the midpoint bias, audit every rigidity edge, and summarize WP3."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.interpolate import make_lsq_spline

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
OLD = ROOT / "scripts/learnbymyself/midpoint_2017/results/bin_integrals.csv"
MASS_2017 = 0.93827  # Same bare proton mass as in the historical E table.


def save(frame, filename):
    frame.to_csv(RESULTS / filename, index=False, float_format="%.17g")


def midpoint_diagnostic():
    tables = ROOT / "data/processed/annual_proton_clean"
    erows = pd.read_csv(tables / "annual_proton_total_energy.csv", float_precision="round_trip")
    erows = erows.loc[erows.year.eq(2017)].sort_values("E_low_GeV")
    rrows = pd.read_csv(tables / "annual_proton_rigidity.csv", float_precision="round_trip")
    rrows = rrows.loc[rrows.year.eq(2017)].sort_values("R_low_GV")
    elo, ehi, j_e = erows[["E_low_GeV", "E_high_GeV", "phi_E_bin_m2"]].to_numpy().T
    rlo, rhi, j_r = rrows[["R_low_GV", "R_high_GV", "phi_R_bin_m2"]].to_numpy().T
    np.testing.assert_allclose(j_e * (ehi - elo), j_r * (rhi - rlo), rtol=2e-13)
    # Exact objective and knot convention of compare_2017.fit_midpoints.
    interior = np.array([3., 7., 15., 35.])
    knots = np.log([elo[0]] * 4 + list(interior) + [ehi[-1]] * 4)
    spline = make_lsq_spline(np.log((elo + ehi) / 2), np.log(j_e), knots, k=3)
    deriv = spline.derivative()

    def j_energy(x):
        return np.exp(spline(np.log(x)))

    def j_rigidity(x):
        en = np.hypot(x, MASS_2017)
        return j_energy(en) * x / en

    def slope_r(x):
        en = np.hypot(x, MASS_2017)
        return deriv(np.log(en)) * (x / en)**2 + (MASS_2017 / en)**2

    controls = [
        ("total_energy_GeV", elo, ehi, j_e, j_energy, lambda x: deriv(np.log(x)), interior),
        ("rigidity_GV", rlo, rhi, j_r, j_rigidity, slope_r, np.sqrt(interior**2 - MASS_2017**2)),
    ]
    records, bin28 = [], {}
    for coordinate, lows, highs, means, curve, log_slope, knot_x in controls:
        for i, (lo, hi, mean) in enumerate(zip(lows, highs, means), start=1):
            mid = (lo + hi) / 2
            mid_value = curve(mid)
            signed_slope = log_slope(mid)
            # The two controls below use exactly the same local tangent slope.
            integral_pattern = quad(lambda x: (x / mid)**signed_slope, lo, hi, epsabs=0, epsrel=2e-13)[0]
            p_shape = integral_pattern / (hi - lo)
            knots_inside = knot_x[(lo < knot_x) & (knot_x < hi)]
            integral = quad(curve, lo, hi, points=knots_inside, epsabs=0, epsrel=2e-13)[0]
            spline_avg = integral / (hi - lo)
            s_shape = spline_avg / mid_value
            final = spline_avg / mean
            rep_pp = 100 * (s_shape - 1)
            residual_pp = 100 * s_shape * (mid_value / mean - 1)
            np.testing.assert_allclose(rep_pp + residual_pp, 100 * (final - 1), atol=1e-12)
            records.append(dict(bin=i, coordinate=coordinate, lo=lo, hi=hi, midpoint=mid, mean=mean,
                                gamma_negative_dlnJ_dlnx=-signed_slope, method_A_midpoint=mean,
                                method_B_midpoint=mean/p_shape, method_A_area=mean*integral_pattern,
                                method_B_area=mean*(hi-lo), fixed_gamma_midpoint_bias_pp=100*(p_shape-1),
                                spline_midpoint_value=mid_value, spline_midpoint_error_pct=100*(mid_value/mean-1),
                                spline_unit_midpoint_shape_minus_powerlaw_pp=100*(s_shape-p_shape),
                                exact_midpoint_assignment_pp=rep_pp, amplitude_residual_on_area_pp=residual_pp,
                                original_spline_area_error_pct=100*(final-1)))
            if i == 28:
                x = np.linspace(lo, hi, 200)
                bin28[coordinate] = (x, curve(x)/mean, (x/mid)**signed_slope, (x/mid)**signed_slope / p_shape)
    table = pd.DataFrame(records)
    old = pd.read_csv(OLD, float_precision="round_trip")
    recomputed = table.loc[table.coordinate.eq("total_energy_GeV")]
    np.testing.assert_allclose(recomputed.spline_midpoint_value, old.midpoint_at_center_flux, rtol=2e-13)
    np.testing.assert_allclose(recomputed.original_spline_area_error_pct, old.midpoint_integral_pct, atol=2e-8)
    save(table, "midpoint_decomposition.csv")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    x, sj, aj, bj = bin28["rigidity_GV"]
    for y, name, fmt in [(aj, "A: flux fixed at midpoint", "--"), (bj, "B: bin area fixed", "-"),
                         (sj, "historical spline", ":")]:
        axes[0].plot(x, y, fmt, label=name)
    axes[0].axhline(1., color="0.5", lw=.8)
    axes[0].set(xlabel="Rigidity (GV)", ylabel="Differential flux / bin mean", title="2017 proton, bin 28")
    axes[0].legend(fontsize=8)
    for field, name in [("exact_midpoint_assignment_pp", "midpoint assignment"),
                        ("amplitude_residual_on_area_pp", "spline fit at midpoint"),
                        ("original_spline_area_error_pct", "sum")]:
        axes[1].plot(recomputed.bin, recomputed[field], label=name)
    axes[1].axhline(0., color="0.5", lw=.8)
    axes[1].set(xlabel="Published bin number", ylabel="Area residual (percentage points)",
                title="Original fit in total energy")
    axes[1].legend(fontsize=8)
    fig.savefig(FIGURES / "midpoint_decomposition.png", dpi=180)
    plt.close(fig)
    return table


def group_tail_audit():
    """One-sided checks of shared mass-group models in their own E/n coordinate."""
    from primary import GROUPS, group_flux

    e_join = 1.e4
    h = 1.e-4
    rows = []
    for group in GROUPS:
        for scenario in ("central", "low", "high"):
            values, slopes = [], []
            for side in (-1., 1.):
                energies = e_join * np.exp(side*h*np.arange(1,4))
                _, _, intensity = group_flux(energies, group, scenario)
                one, two, three = np.log(intensity)
                # Quadratic log-space extrapolation to the join from this side.
                values.append(float(np.exp(3*one - 3*two + three)))
                slopes.append(float(-(-2.5*one + 4*two - 1.5*three)/(side*h)))
            jump = 100 * (values[1]/values[0]-1)
            if abs(jump) > 1e-8:
                raise ValueError(f"Discontinuity in {group} {scenario} tail at {e_join:g} GeV/n")
            rows.append(dict(group=group, scenario=scenario, from_year=2011, to_year=2019,
                             EN_GeV_n=e_join, JEN_left=values[0], JEN_right=values[1],
                             relative_jump_pct=jump, gamma_EN_left=slopes[0], gamma_EN_right=slopes[1],
                             unit="nuclei m^-2 s^-1 sr^-1 (GeV/n)^-1"))
    save(pd.DataFrame(rows),"group_tail_joins.csv")


def edge_and_area_audit():
    from primary import AnnualPrimary

    rows, areas = [], []
    nodes, weights = leggauss(96)  # Independent of the reconstruction's 64-point quadrature.
    for model in ("independent", "internal_only", "continuous"):
        for year in range(2011, 2020):
            curves = AnnualPrimary(year, reconstruction=model).curves
            for species, curve in curves.items():
                lo, hi = curve.lo, curve.hi
                for i, (lower, upper, mean) in enumerate(zip(lo, hi, curve.mean)):
                    r = lower + (upper - lower) * (nodes + 1) / 2
                    jr = curve.rigidity_value(i, r)
                    error_r = np.dot(jr, weights) / (2 * mean) - 1
                    # Independently integrate J_E over the transformed, not the rigidity grid.
                    n = curve.nucleus
                    elo, ehi = n.energy_per_nucleon(np.array([lower, upper]))
                    en = elo + (ehi - elo) * (nodes + 1) / 2
                    je = curve.per_nucleon_energy(en)
                    error_e = np.dot(je, weights) * (ehi-elo) / (2 * (upper-lower) * mean) - 1
                    areas.append(dict(reconstruction=model, year=year, species=species, bin=i+1,
                                      rmin_GV=lower, rmax_GV=upper, source=curve.source[i],
                                      relative_area_error_R=error_r, relative_area_error_EN=error_e))
                # Record all internal edges and explicit 60.3/100 checks even within a bin.
                checkpoints = np.unique(np.r_[hi, [r for r in (60.3,100.) if lo[0] < r < hi[-1]]])
                for r in checkpoints:
                    il = int(np.searchsorted(hi, r, side="left"))
                    ir = int(np.searchsorted(hi, r, side="right"))
                    left = float(curve.rigidity_value(il, r))
                    gamma_l = -float(curve.rigidity_slope(il, r))
                    left_src = curve.source[il]
                    if ir == len(hi):
                        kind, right_src = "tail_match", "scaled_H3a_tail"
                        step = 1e-5
                        right = float(np.asarray(curve.tail_jr(np.array([r]))).item())
                        # Forward derivative uses the analytic continuation on the H3a side.
                        tail = np.asarray(curve.tail_jr(r*np.exp(step*np.arange(3))))
                        gamma_r = float(-(-3*np.log(tail[0]) + 4*np.log(tail[1]) - np.log(tail[2]))/(2*step))
                    else:
                        right = float(curve.rigidity_value(ir, r))
                        gamma_r = -float(curve.rigidity_slope(ir, r))
                        right_src = curve.source[ir]
                        kind = ("in_bin_checkpoint" if il == ir else
                                "source_join" if left_src != right_src else "internal_bin")
                    rows.append(dict(year=year, species=species, reconstruction=model, edge_kind=kind,
                                     R_GV=r, left_bin=il+1, right_bin=(ir+1 if ir<len(hi) else None),
                                     source_left=left_src, source_right=right_src, J_left=left, J_right=right,
                                     relative_jump_pct=100*(right/left-1), gamma_left=gamma_l,
                                     gamma_right=gamma_r))
    all_edges = pd.DataFrame(rows)
    all_areas = pd.DataFrame(areas)
    if all_areas[["relative_area_error_R", "relative_area_error_EN"]].abs().max().max() >= 1e-12:
        raise ValueError("Rigidity or per-nucleon energy bin integration failed")
    continuous = all_edges.loc[all_edges.reconstruction.eq("continuous")]
    if continuous.relative_jump_pct.abs().max() > 1e-9:
        raise ValueError("Discontinuity in nominal continuous reconstruction")
    save(all_edges, "edge_audit.csv")
    save(all_areas, "bin_area_checks.csv")
    all_edges["abs_jump"] = all_edges.relative_jump_pct.abs()
    internal = all_edges.loc[all_edges.edge_kind.eq("internal_bin")]
    peaks = internal.loc[internal.groupby(["reconstruction","species","year"]).abs_jump.idxmax()]
    save(peaks.drop(columns="abs_jump"), "worst_internal_edges.csv")
    fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    independent = all_edges.loc[all_edges.reconstruction.eq("independent") & all_edges.edge_kind.eq("internal_bin")]
    for species, group in independent.groupby("species"):
        worst = group.loc[group.groupby("R_GV").abs_jump.idxmax()]
        ax.plot(worst.R_GV, worst.abs_jump, marker=".", ms=2, lw=1, label=species.title())
    ax.set_yscale("symlog", linthresh=.1)
    ax.set(ylim=(0., 11.5), xscale="log", xlabel="Internal bin edge rigidity (GV)",
           ylabel="Maximum absolute jump across 2011–19 (%)",
           title="Independent integral-conserving power laws")
    ax.set_yticks([0., .1, 1., 10.], ["0", r"$10^{-1}$", r"$10^0$", r"$10^1$"])
    ax.grid(axis="y", alpha=.22)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=4, fontsize=8, frameon=False)
    fig.savefig(FIGURES / "internal_edge_jumps.png", dpi=180)
    plt.close(fig)
    return all_edges, all_areas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["midpoint","audit","report","all"], default="all", nargs="?")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    if args.stage in ("midpoint", "all"):
        midpoint_diagnostic()
    if args.stage in ("audit", "all"):
        edge_and_area_audit()
        group_tail_audit()
    if args.stage in ("report", "all"):
        from diagnostics_report import diagnostic_report
        diagnostic_report()


if __name__ == "__main__":
    main()
