#!/usr/bin/env python3
"""Build, read back and validate the 2014 AMS solar-maximum spectra for atmnc3."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import shutil

import numpy as np
import pandas as pd

from honda_solar import (ALPHA, ANALYTIC, BLENDS, END_DAY, FIRST_DAY, HEAVY, IDEAL, INDEX,
                         LIGHT, NUC, ROOT, SolarModel, blend, digest, read, weight)
from honda_diagnostics import (FILES, components, csv, low_sensitivity, matching, overlap,
                               oxygen_sensitivity, roundtrip, shape_check, write_table)

OUTPUT = ROOT / "outputs/honda_2014_primary"
MANIFEST = ROOT / "scripts/honda_2014_inputs.sha256"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def verify_inputs():
    paths = []
    for line in MANIFEST.read_text(encoding="ascii").splitlines():
        expected, name = line.split("  ", 1)
        if digest(ROOT / name) != expected:
            raise ValueError(f"Frozen input changed: {name}")
        paths.append(name)
    return paths


def write_hashes(folder):
    hashes = "".join(f"{digest(folder / f)}  {f}\n" for f in FILES.values())
    (folder / "SHA256SUMS").write_bytes(hashes.encode("ascii"))


def tables(folder, m):
    final, provenance, grids = {}, [], []
    for k, (start, stop) in BLENDS.items():
        base = m.bases[k]
        _, t, old = base
        final[k] = write_table(folder / FILES[k], base, blend(m.raw[k], old, (start, stop)), stop)
        slope = np.diff(np.log(final[k]))/np.diff(np.log(t))
        regime = np.where(INDEX <= start, "2014", np.where(INDEX < stop, "cosine", "Honda"))
        regime[:3 if k == "proton" else 6] = "2014_includes_low_fill"
        provenance.append(pd.DataFrame(dict(channel=k, i=INDEX, T_GeV_n=t,
            R_GV=NUC["p" if k == "proton" else "He"].rigidity(t), raw=m.raw[k],
            solar_max=final[k], f2017=old, ratio=final[k]/old, slope_to_next=np.r_[slope, np.nan],
            log_weight=weight(start, stop), regime=regime)))
        grids.append(pd.DataFrame(dict(channel=k, i=INDEX, original=t, ideal=IDEAL,
                                      relative_error_vs_ideal=t/IDEAL-1)))
    write_hashes(folder)
    csv(folder / "node_provenance.csv", pd.concat(provenance))
    csv(folder / "grid_precision.csv", pd.concat(grids))
    return final


def table_names(folder):
    return {p.relative_to(folder).as_posix() for p in folder.rglob("*.d") if p.is_file()}


def calibration_tables(folder, m):
    fits = csv(folder / "ffa_parameters.csv", m.fits)
    csv(folder / "ffa_bin_residuals.csv", m.ffa_checks)
    csv(folder / "oxygen_reference.csv", m.oxygen_bins)
    ov = csv(folder / "overlap_60_100GV_check.csv", overlap(m))
    oxygen = csv(folder / "sensitivity_oxygen_ratio.csv", oxygen_sensitivity(m))
    return fits, ov, oxygen


def validate_fits(folder, m, record):
    fits = read(folder / "ffa_parameters.csv")
    bins = read(folder / "ffa_bin_residuals.csv")
    refs = read(folder / "oxygen_reference.csv")
    sensitivity = read(folder / "sensitivity_oxygen_ratio.csv")
    complete = True
    for row in fits.itertuples():
        c = m.curves[row.species]
        group = bins[(bins.species == row.species) & (bins.target == row.target) & (bins.LIS == row.LIS)]
        use = group[group.fitted]
        hi = group[group.in_high_R_band]
        err = 100*(use.FFA_integral/use.observed_integral-1)
        high_ratio = np.exp(np.mean(np.log(hi.observed_integral/hi.FFA_integral)))
        complete &= (np.array_equal(use.R_max_GV, c.hi[c.hi <= 30.])
                     and np.array_equal(hi.R_max_GV, c.hi[(c.lo >= 20.) & (c.hi <= 50.)])
                     and len(use) == row.fit_bins and len(hi) == row.anchor_bins
                     and abs(np.sqrt(np.mean(err**2))-row.rms_to_30GV_pct) < 1e-10
                     and abs(err.abs().max()-row.max_abs_pct) < 1e-10
                     and abs(high_ratio-row.high_R_obs_over_scaled_FFA) < 1e-12)
    record("FFA_bin_coverage", "all", complete, "All complete bins to 30 GV and 20-50 GV reference band")
    year = fits[fits.target == "2014"]
    record("FFA_fixed_norm", "2014", len(year) == len(LIGHT)+len(ANALYTIC)
           and (year.norm == 1).all() and (year.norm_rule == "fixed_unity").all(),
           "All 2014 light-element and analytic LIS fits")
    primary = year[year.LIS == "Boschini2020"].set_index("species")
    for s in LIGHT:
        row = primary.loc[s]
        record("FFA_2014", s, .68 <= row.phi_GV <= .76 and row.rms_to_30GV_pct < 6.,
               f"phi={row.phi_GV:.6f} GV, RMS={row.rms_to_30GV_pct:.5f}%")
    average = fits[fits.target == "average"].set_index("species")
    global_phi = primary.loc[["He", "C", "O"], "phi_GV"].mean()
    for s in HEAVY:
        row = average.loc[s]
        r = np.geomspace(m.curves[s].lo[0], 99., 256)
        factor = m.factor(s, r, "self")
        scenario = "O_for_Fe_control" if s == "Fe" else "self_FFA"
        alt = sensitivity[(sensitivity.species == s) & (sensitivity.alternative == scenario)]
        record("FFA_average_anchor", s, row.norm_rule == "high_R_anchor" and row.norm > 0
               and abs(row.high_R_obs_over_scaled_FFA-1.) < 1e-5 and 0 < row.phi_GV < global_phi
               and np.all((factor > 0) & (factor < 1.)) and len(alt) == 45
               and (alt.self_FFA_vs_avg_pct <= 0).all(),
               f"norm={row.norm:.6f}, phi_avg={row.phi_GV:.6f} < {global_phi:.6f} GV")
        window = refs[refs.species == s]
        end = min(END_DAY[s], "2022-11-24")
        record("oxygen_window", s, len(window) == 40 and (window.reference_start == FIRST_DAY).all()
               and (window.reference_end == end).all() and (window.measurement_end == END_DAY[s]).all()
               and (window.role == ("Fe_control_only" if s == "Fe" else "nominal")).all()
               and (window.days_2014 == 311).all() and (window.BR_2014 == 13).all(),
               f"{FIRST_DAY} to {end}, {window.BR_reference.iloc[0]} rotations, "
               f"{window.days_reference.iloc[0]} representative days")
    fe_old = fits[fits.target == "Fe_2020_control"]
    record("Fe_LIS_sources", "Fe", average.loc["Fe", "LIS"] == "Boschini2021"
           and len(fe_old) == 1 and fe_old.LIS.iloc[0] == "Boschini2020"
           and fe_old.species.iloc[0] == "Fe", "2021 Table 5 nominal, 2020 Table C52 control")


def validate(folder, m):
    """Reopen the two input tables, component CSVs and bin checks before publication."""
    checks, legacy = [], []

    def record(key, channel, passed, detail):
        checks.append(dict(check=key, channel=channel, passed=bool(passed), detail=detail))

    data = {s: read(folder / "components" / f"{s}.csv") for s in NUC}
    raw, equiv, one = {}, {}, {}
    for s, df in data.items():
        n = NUC[s]
        t, r = df.T_GeV_n.to_numpy(), df.R_GV.to_numpy()
        y = df.flux_nuclei_m2_sr_s_GeVn.to_numpy()
        supported = r <= m.curves[s].hi[-1]
        used = INDEX <= BLENDS["proton" if s == "p" else "alpha"][1]
        valid = (np.array_equal(df.i, INDEX) and np.array_equal(t, m.grid(s))
                 and (df.A == n.a).all() and (df.Z == n.z).all()
                 and np.allclose(n.kinetic(r), t, rtol=1e-12, atol=0)
                 and supported[used].all() and np.all(np.isfinite(y[supported]) & (y[supported] > 0))
                 and np.isnan(y[~supported]).all())
        if s != "p":
            one[s], equiv[s] = y, df.flux_eq_alpha.to_numpy()
            valid = valid and (np.max(abs(equiv[s][supported]/(y[supported]*(n.a/4))-1)) < 1e-12
                               and (df.eq_alpha_weight_A_over_4 == n.a/4).all())
        else:
            raw["proton"] = y
        record("component_grid_mass_weight", s, valid, f"{supported.sum()} supported nodes of 131")
    raw["alpha"], counts = sum(equiv.values()), sum(one.values())
    detail = read(folder / "components/alph_component_sum_check.csv")
    keep = np.isfinite(raw["alpha"])
    residual = np.max(abs(raw["alpha"][keep]-detail.alph_raw.to_numpy()[keep]))
    record("unblended_A_over_4", "alpha", residual < 1e-12 and keep[:45].all(),
           f"max absolute error {residual:.3g} on common support including i=0..44")
    info = read(folder / "component_parameters.csv")
    record("low_edge_continuity", "all", len(info) == 11 and (info.edge_relative_error < 1e-10).all(),
           f"largest two-sided limit error {info.edge_relative_error.max():.3g}")
    record("Fe_own_LIS", "Fe", info.set_index("species").loc["Fe", "low_nodes"] == 6
           and "AMS_mean_O_ratio" not in set(data["Fe"].source_regime),
           "Independent same-LIS ratio in the measured region and six anchored nodes")
    for k, (start, stop) in BLENDS.items():
        original, t, old = m.bases[k]
        path = folder / FILES[k]
        lines = path.read_bytes().splitlines(keepends=True)
        parsed = np.loadtxt(path)
        ok = (len(lines) == 131 and all(len(line.split()) == 2 and line.isascii() for line in lines)
              and parsed.shape == (131, 2) and np.all(np.isfinite(parsed) & (parsed > 0))
              and (np.diff(parsed[:, 0]) > 0).all())
        record("positive_finite_131x2", k, ok, f"{len(lines)} ASCII data lines")
        record("original_grid", k, np.array_equal(parsed[:, 0], t) and all(
            line.split()[0] == ref.split()[0] for line, ref in zip(lines, original)),
            f"identical energy tokens; max |original/ideal - 1| = {max(abs(t/IDEAL-1)):.9g}")
        record("identical_tail", k, lines[stop:] == original[stop:], f"bytes i={stop}..130")
        j = parsed[:, 1]
        reference = raw[k]
        err = np.max(abs(j[:start+1]/reference[:start+1]-1))
        record("unmixed_region", k, err < 1e-12, f"i=0..{start}, max relative error {err:.3g}")
        ix = np.arange(start+1, stop)
        w = np.sin(np.pi*(ix-start)/(2*(stop-start)))**2
        expect = reference[ix]*(old[ix]/reference[ix])**w
        err = max(abs(j[ix]/expect-1))
        record("cosine_log_match", k, err < 1e-12, f"i={start+1}..{stop-1}, max relative error {err:.3g}")
        if k == "alpha":
            ledger = sum(data[s].final_channel_budget.to_numpy() for s in ALPHA)
            err = max(abs(ledger/j-1))
            record("final_budget", k, err < 1e-12, f"131 nodes; max relative error {err:.3g}")
        slope = np.diff(np.log(j))/np.diff(np.log(t))
        low = slope[:7]
        high = slope[start-1:stop+2]
        up = np.count_nonzero((low[:-1] < 0) & (low[1:] >= 0))
        down = np.count_nonzero((low[:-1] >= 0) & (low[1:] < 0))
        reversals = 0
        for v in [low, high]:
            diff = np.diff(v)
            reversals += np.count_nonzero((diff[:-1]*diff[1:] < 0) &
                                          (np.minimum(abs(diff[:-1]), abs(diff[1:])) > .15))
        jump = slope[stop]-slope[stop-1]
        record("slope_continuity", k,
               np.all(slope[t[1:] > .6] < 0) and np.all(high < 0) and abs(jump) < .15
               and not up and down <= 1 and not reversals,
               f"low +to-={down}, -to+={up}; large reversals={reversals}; join delta={jump:+.6f}")
        main = (t <= 30.) if k == "proton" else (t < 15.)
        ratio = j/old
        record("solar_suppression", k, np.all(ratio[main] < 1) and np.all(np.diff(ratio[main]) > 0)
               and np.all(ratio[stop:] == 1),
               f"primary region {ratio[main].min():.6f}..{ratio[main].max():.6f}; then joins to 1")
        if k == "alpha":
            sel = (t >= 15.) & (t <= 30.)
            for i in INDEX[sel]:
                legacy.append(dict(i=i, T_GeV_n=t[i], ratio=ratio[i],
                            within_previous_band=.99 <= ratio[i] <= 1.005,
                            previous_band_low=.99, previous_band_high=1.005,
                            abs_step=abs(ratio[i]-ratio[i-1])))
    expected = [f"{digest(folder / f)}  {f}" for f in FILES.values()]
    record("sha256", "main", (folder / "SHA256SUMS").read_text(encoding="ascii").splitlines() == expected,
           "Both .d files")
    record("two_input_tables", "main", table_names(folder) == set(FILES.values()), "P+ and A/4 ALPH only")
    control = read(folder / "overlap_60_100GV_check.csv").query("channel == 'ALPH_1to1'")
    record("unweighted_diagnostic", "alpha",
           np.array_equal(detail.sum_1to1_control, counts, equal_nan=True)
           and np.array_equal(control.i, np.arange(39, 45))
           and np.array_equal(control.unblended, counts[39:45]), "Unweighted sum and overlap retained in CSV")
    validate_fits(folder, m, record)
    rt = roundtrip(folder, m)
    for s, count in zip(LIGHT, (30, 26, 40, 40, 40)):
        part = rt[rt.species == s]
        maximum = part.dense_error_pct.abs().max()
        record("AMS_dense_integrals", s, len(part) == count and part.dense_error_pct.notna().all()
               and maximum < .25, f"{len(part)} bins, max abs error {maximum:.6f}%")
        if s in ("p", "He"):
            pure = part[part.regime == "pure_AMS_2014"]
            maximum = pure.relative_error_pct.abs().max()
            record("AMS_131_pure", s, len(pure) == (27 if s == "p" else 25) and maximum < .25,
                   f"{len(pure)} pure bins, max abs error {maximum:.6f}%")
    csv(folder / "previous_band_comparison.csv", legacy)
    return csv(folder / "acceptance_checks.csv", checks), rt


def build(folder):
    from honda_report import figures, report

    verify_inputs()
    m = SolarModel()
    final = tables(folder, m)
    shutil.copyfile(MANIFEST, folder / "input_SHA256SUMS")
    _, info = components(folder, m, final)
    fits, overlap_data, oxygen = calibration_tables(folder, m)
    shape = csv(folder / "oxygen_shape_check.csv", shape_check(m))
    low = csv(folder / "sensitivity_lowE_modulation.csv", low_sensitivity(m))
    joins = csv(folder / "sensitivity_100GV_matching.csv", matching(m))
    checks, rt = validate(folder, m)
    if not checks.passed.all():
        raise ValueError("Failed acceptance checks; no publication:\n" +
                         checks.loc[~checks.passed].to_string(index=False))
    figures(folder, m, final, rt, low, oxygen, joins)
    report(folder, m, info, fits, overlap_data, rt, shape, low, oxygen, joins, checks)
    return checks


def package(path, files):
    with ZipFile(path, mode="w") as z:
        for name, source in sorted(files.items()):
            entry = ZipInfo(name, date_time=(2026, 12, 11, 0, 0, 0))
            entry.compress_type = ZIP_DEFLATED
            entry.external_attr = 0o100644 << 16
            z.writestr(entry, source.read_bytes())
    with ZipFile(path) as z:
        if z.testzip() is not None or any(z.read(k) != v.read_bytes() for k, v in files.items()):
            raise ValueError(f"Archive verification failed: {path}")


def valid_png(path):
    if not path.is_file() or path.stat().st_size <= len(PNG_MAGIC):
        return False
    with path.open("rb") as f:
        return f.read(len(PNG_MAGIC)) == PNG_MAGIC


def verify_outputs(out, files):
    """Fonts may change PNG bytes. All other outputs must match the rebuild exactly."""
    images = {k for k in files if k.endswith(".png")}
    if images != {"diagnostics_solar_max_primary.png", "diagnostics_sensitivity.png"}:
        raise ValueError("Expected both diagnostic plots in the rebuild")
    invalid = [k for k in images if not valid_png(out / k) or not valid_png(files[k])]
    if invalid:
        raise ValueError(f"Missing or invalid PNG: {invalid}")
    changed = [k for k, f in files.items() if k not in images and
               (not (out / k).is_file() or digest(out / k) != digest(f))]
    if changed:
        raise ValueError(f"Rebuild differs: {changed}")
    if table_names(out) != set(FILES.values()):
        raise ValueError("Expected exactly two input tables, P+ and A/4 ALPH")
    return len(files)-len(images)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Directory for validated results")
    parser.add_argument("--verify", action="store_true", help="Verify existing outputs without writing them")
    args = parser.parse_args()
    out = args.output.resolve()
    inputs = verify_inputs()
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".honda-") as temp:
        stage = Path(temp) / "spectra"
        stage.mkdir()
        checks = build(stage)
        files = {f.relative_to(stage).as_posix(): f for f in stage.rglob("*") if f.is_file()}
        if args.verify:
            count = verify_outputs(out, files)
            print(f"Verified {count} data and text files byte for byte, {len(checks)} acceptance checks.")
            print("Both PNGs present, nonempty and signature checked. System fonts vary, "
                  "so PNG bytes are not compared.")
            return
        extra = table_names(out) - set(FILES.values())
        if extra:
            raise ValueError(f"Unexpected extra .d files in output directory: {sorted(extra)}")
        release = Path(temp) / (out.name + ".zip")
        package(release, files)
        code = ["scripts/" + f for f in ("build_honda_2014_primary.py", "honda_solar.py",
                "honda_report.py", "honda_diagnostics.py", "honda_2014_inputs.sha256",
                "extract_boschini_lis.py", "test_honda_2014_primary.py")]
        repro = Path(temp) / (out.name + "_reproduce.zip")
        # Supply the two local illustrations referenced by the offline notes.
        package(repro, {**{name: ROOT / name for name in inputs+code},
                        **{k: v for k, v in files.items() if k == "README.md" or k.endswith(".png")}})
        # Stage and validate the full build before replacing any previous deliverable.
        out.mkdir(exist_ok=True)
        for name, f in files.items():
            (out / name).parent.mkdir(parents=True, exist_ok=True)
            f.replace(out / name)
        for z in (release, repro):
            z.replace(out.parent / z.name)
    print(f"PASS: {len(checks)} checks, {len(files)} files in {out}")
    print((out / "SHA256SUMS").read_text(encoding="ascii"), end="")


if __name__ == "__main__":
    main()
