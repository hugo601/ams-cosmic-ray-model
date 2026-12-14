"""Regression tests for the two-channel Honda exporter. Run directly with Python."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from honda_solar import (ALPHA, BLENDS, HEAVY, LIGHT, NUC, O_GROUP, SolarModel, blend,
                         integrate, read, sum_alpha)
from honda_diagnostics import FILES, components, matching, roundtrip
from build_honda_2014_primary import (PNG_MAGIC, calibration_tables, tables, validate,
                                      verify_inputs, verify_outputs)


class HondaSolarTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        verify_inputs()
        cls.m = SolarModel()
        cls.tmp = TemporaryDirectory()
        cls.out = Path(cls.tmp.name)
        cls.final = tables(cls.out, cls.m)
        components(cls.out, cls.m, cls.final)
        cls.fits, cls.overlap, cls.oxygen = calibration_tables(cls.out, cls.m)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_inventory_and_lis(self):
        self.assertEqual(ALPHA, ("He", "C", "N", "O", "Ne", "Mg", "Si", "S", "Ca", "Fe"))
        self.assertNotIn("crflux.models", sys.modules)
        for s, ref in (("N", 5.224), ("Fe", 2.024), ("p", 10650.), ("He", 943.7)):
            self.assertAlmostEqual(self.m.ffa(s, .2949, 0.), ref, places=9)
        self.assertAlmostEqual(self.m.ffa("Fe", .2949, 0., fe_2020=True), 1.822, places=9)
        for s in NUC:
            with self.assertRaises(ValueError):
                self.m.ffa(s, .0001, 0.)

    def test_jacobians(self):
        for n in NUC.values():
            t = np.geomspace(.316, 100., 40)
            np.testing.assert_allclose(n.kinetic(n.rigidity(t)), t, rtol=1e-14)
            numerical = (n.rigidity(t*1.000001)-n.rigidity(t*.999999))/(2e-6*t)
            np.testing.assert_allclose(n.jacobian(t), numerical, rtol=5e-10)

    def test_calendar_and_oxygen(self):
        m = self.m
        self.assertEqual(len(m.oxygen_bins), 240)
        self.assertTrue((m.oxygen_bins.days_2014 == 311).all() and (m.oxygen_bins.BR_2014 == 13).all())
        r = np.array([2.15, 3., 8., 30., 60.29999999, 60.3, 100.])
        windows = {**dict.fromkeys(("Ne", "Mg", "Si"), ("2018-05-26", 94, 2511, 0)),
                   "S": ("2021-05-06", 126, 3398, 0), "Ca": ("2022-11-24", 147, 3965, 733),
                   "Fe": ("2019-10-30", 111, 2979, 0)}
        for s, expected in windows.items():
            w = m.oxygen_bins[m.oxygen_bins.species == s]
            self.assertEqual(len(w), 40)
            self.assertTrue((w.reference_start == "2011-05-19").all())
            for col, value in zip(("reference_end", "BR_reference", "days_reference", "missing_end_days"),
                                  expected):
                self.assertTrue((w[col] == value).all(), (s, col))
            if s in O_GROUP:
                np.testing.assert_allclose(m.factor(s, r), m.curves["O"](r)/m.oref[s](r), rtol=2e-12)
            self.assertAlmostEqual(m.oxygen_ratio(s, r)[-3], 1., places=8)
            np.testing.assert_array_equal(m.oxygen_ratio(s, r)[-2:], [1., 1.])
        self.assertGreater(m.oref["S"](2.15)/m.oref["Ne"](2.15), 1.1)

    def test_full_range_and_high_anchors(self):
        m, f = self.m, self.fits
        light = f[f.target == "2014"]
        self.assertTrue((light.norm == 1).all())
        np.testing.assert_allclose([m.phi[s] for s in LIGHT], [.744, .755, .697, .682, .699], atol=.0006)
        self.assertLess(light[light.LIS == "Boschini2020"].rms_to_30GV_pct.max(), 6.)
        self.assertAlmostEqual(m.global_phi, np.mean([m.phi[s] for s in ("He", "C", "O")]))
        avg = f[f.target == "average"]
        self.assertEqual(set(avg.species), set(HEAVY))
        self.assertTrue(avg.norm.between(.95, 1.15).all())
        self.assertTrue((avg.phi_GV < m.global_phi).all())
        for row in f.itertuples():
            c = m.curves[row.species]
            self.assertEqual(row.fit_bins, np.count_nonzero(c.hi <= 30.))
            if row.target in ("average", "Fe_2020_control"):
                self.assertLess(abs(row.high_R_obs_over_FFA/row.norm-1.), 1e-5)
                self.assertEqual(row.anchor_bins, np.count_nonzero((c.lo >= 20.) & (c.hi <= 50.)))

    def test_seasonal_factors_and_alternative_methods(self):
        for s in ("S", "Ca"):
            z = self.oxygen[self.oxygen.species == s]
            self.assertTrue(z.self_FFA_2014_over_avg.between(0., 1.).all())
            self.assertTrue((z.self_FFA_vs_avg_pct <= 0).all())
            edge = z[z.edge_anchor].iloc[0]
            self.assertAlmostEqual(edge.factor_R_GV, 2.15)
            self.assertLess(edge.O_2014_over_ref, edge.self_FFA_2014_over_avg)
            self.assertAlmostEqual(edge.component_change_pct,
                                   100*(edge.self_FFA_2014_over_avg/edge.O_2014_over_ref-1))
        for shift in (-.1, .1):
            z = self.oxygen[self.oxygen.alternative == f"phi2014_{shift:+.2f}"]
            np.testing.assert_allclose(z.self_FFA_2014_over_avg,
                                       self.m.factor("Fe", z.factor_R_GV.to_numpy(), "self", shift))

    def test_Fe_independent(self):
        m = self.m
        r = np.array([2.65, 4., 15., 42., 60.3])
        t = NUC["Fe"].kinetic(r)
        ratio = m.ffa("Fe", t, m.global_phi)/m.ffa("Fe", t, m.average_phi["Fe"])
        np.testing.assert_allclose(m.factor("Fe", r), ratio, rtol=1e-13)
        self.assertGreater(max(abs(ratio-m.oxygen_ratio("Fe", r))), .01)
        self.assertAlmostEqual(m.average_phi["Fe"], .53287, places=4)
        self.assertAlmostEqual(m.fe_2020_phi, .96189, places=4)
        self.assertLess(m.average_phi["Fe"], m.global_phi)
        self.assertGreater(m.fe_2020_phi, m.global_phi)
        self.assertEqual(m.factor("Fe", 100.), 1.)
        self.assertEqual((m.sources("Fe") == "anchored_LIS_FFA").sum(), 6)

    def test_only_missing_low_nodes_filled(self):
        for s, n in NUC.items():
            m, c, t = self.m, self.m.curves[s], self.m.grid(s)
            observed = (n.rigidity(t) >= c.lo[0]) & (n.rigidity(t) <= c.hi[-1])
            np.testing.assert_array_equal(m.sample(s, low_shift=.1)[observed], m.nodes[s][observed])
            self.assertTrue(np.any(m.sample(s, low_shift=.1)[~observed & (t < 1.)] !=
                                   m.nodes[s][~observed & (t < 1.)]))
            if s in LIGHT:
                np.testing.assert_allclose(m.nodes[s][observed]/n.jacobian(t[observed]),
                                           c(n.rigidity(t[observed])), rtol=1e-13)

    def test_area_and_exact_power_law(self):
        t = np.geomspace(.2, 1e3, 131)
        self.assertAlmostEqual(integrate(t, 7/t, .31, 123.), 7*np.log(123/.31), places=12)
        self.assertAlmostEqual(integrate(t, 4*t**-3, .5, 33.), 2*(.5**-2-33**-2), places=12)
        r = roundtrip(self.out, self.m)
        self.assertEqual(len(r), 176)
        self.assertLess(r.continuous_error_pct.abs().max(), 1.e-10)
        self.assertLess(r.dense_error_pct.abs().max(), .25)
        self.assertGreater(r.loc[r.species == "N", "relative_error_pct"].abs().max(), .25)

    def test_sums_matching_and_tail(self):
        m = self.m
        self.assertEqual(set(self.out.rglob("*.d")), {self.out / f for f in FILES.values()})
        audit = read(self.out / "components/alph_component_sum_check.csv")
        np.testing.assert_array_equal(audit.sum_1to1_control, sum_alpha(m.nodes, False))
        control = self.overlap[self.overlap.channel == "ALPH_1to1"]
        np.testing.assert_array_equal(control.unblended, m.counts[39:45])
        for k, (start, end) in BLENDS.items():
            lines, t, old = m.bases[k]
            path = self.out / FILES[k]
            self.assertEqual(path.read_bytes().splitlines(keepends=True)[end:], lines[end:])
            x, y = np.loadtxt(path).T
            np.testing.assert_array_equal(t, x)
            raw = m.nodes["p"] if k == "proton" else sum_alpha(m.nodes)
            np.testing.assert_allclose(y[:start+1], raw[:start+1], rtol=1e-13)
            self.assertLess(max(abs(y/blend(raw, old, (start, end))-1)), 1e-12)
        r = matching(m)
        for k in BLENDS:
            jumps = r[r.channel == k].groupby("scheme").slope_jump.first().abs()
            self.assertLess(jumps["60-100"], jumps["hard"])

    def test_verify_strict_text_and_png_signature(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            pngs = ("diagnostics_solar_max_primary.png", "diagnostics_sensitivity.png")
            files = {k: self.out / k for k in (*FILES.values(), "SHA256SUMS", "ffa_parameters.csv")}
            for k, path in files.items():
                (out / k).write_bytes(path.read_bytes())
            for k in pngs:
                files[k] = out / ("rebuilt_" + k)
                files[k].write_bytes(PNG_MAGIC + b"rebuilt")
                (out / k).write_bytes(PNG_MAGIC + b"another font")
            self.assertEqual(verify_outputs(out, files), 4)
            for k in ("SHA256SUMS", "ffa_parameters.csv", FILES["alpha"]):
                (out / k).write_bytes(files[k].read_bytes() + b" ")
                with self.assertRaisesRegex(ValueError, "Rebuild differs"):
                    verify_outputs(out, files)
                (out / k).write_bytes(files[k].read_bytes())
            path = out / pngs[0]
            for value in (b"", PNG_MAGIC, b"invalid header", None):
                path.write_bytes(value) if value is not None else path.unlink()
                with self.assertRaisesRegex(ValueError, "invalid PNG"):
                    verify_outputs(out, files)

    def test_validator_catches_corruption(self):
        checks, _ = validate(self.out, self.m)
        self.assertTrue(checks.passed.all(), checks[~checks.passed].to_string())
        path = self.out / FILES["alpha"]
        saved = path.read_bytes()
        try:
            lines = saved.splitlines(keepends=True)
            lines[42] = lines[42].split()[0] + b" 0.01234\n"
            lines[86] = lines[86].replace(b" ", b"  ", 1)
            path.write_bytes(b"".join(lines))
            checks, _ = validate(self.out, self.m)
            self.assertTrue({"cosine_log_match", "identical_tail", "sha256"}.issubset(
                set(checks.loc[~checks.passed, "check"])))
        finally:
            path.write_bytes(saved)


if __name__ == "__main__":
    unittest.main()
