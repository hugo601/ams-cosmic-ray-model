"""Numerical comparisons for the AMS/Honda 2014 two-channel tables."""
import numpy as np
import pandas as pd

from honda_solar import (ALPHA, ANALYTIC, BLENDS, HEAVY, INDEX, LIGHT, NUC, O_GROUP,
                         W, X, blend, integrate, read, sum_alpha, weight)

FILES = {k: f"fams02-solar-max-{k}.d" for k in BLENDS}


def csv(path, data):
    frame = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    frame.to_csv(path, index=False, float_format="%.17g", lineterminator="\n")
    return read(path)


def write_table(path, base, final, end):
    lines, _, _ = base
    path.write_bytes(b"".join(row.split()[0] + f" {final[i]:.16e}\n".encode("ascii")
                              if i < end else row for i, row in enumerate(lines)))
    return np.loadtxt(path)[:, 1]


def final_allocation(m, s, final):
    """Audit-only budget. No physical composition is inferred from an aggregate tail."""
    stop = BLENDS["alpha"][1]
    idx = np.minimum(INDEX, stop)
    share = m.nodes[s][idx]*(NUC[s].a/4)/m.raw["alpha"][idx]
    return final*share


def components(folder, m, final):
    out = folder / "components"
    fine = out / "dense"
    fine.mkdir(parents=True, exist_ok=True)
    elem, budget, counts, rows = {}, {}, {}, []
    for s, n in NUC.items():
        ch = "proton" if s == "p" else "alpha"
        t, r, c = m.grid(s), n.rigidity(m.grid(s)), m.curves[s]
        edge = n.kinetic(c.lo[0])
        low, stop = BLENDS[ch]
        value = m.nodes[s]
        # The proton is never part of ALPH.
        coeff = n.a/4 if s in ALPHA else 0.
        share = final_allocation(m, s, final[ch]) if s in ALPHA else final[ch]
        regime = np.where(INDEX <= low, "unmixed", np.where(INDEX < stop, "matched", "Honda_tail"))
        d = csv(out / f"{s}.csv", dict(i=INDEX, Z=n.z, A=n.a, T_GeV_n=t, R_GV=r,
                flux_nuclei_m2_sr_s_GeVn=value, eq_alpha_weight_A_over_4=coeff,
                flux_eq_alpha=value*coeff, source_regime=m.sources(s), channel_regime=regime,
                final_channel_budget=share))
        if s in ALPHA:
            elem[s], counts[s], budget[s] = (d.flux_eq_alpha.to_numpy(),
                                             d.flux_nuclei_m2_sr_s_GeVn.to_numpy(),
                                             d.final_channel_budget.to_numpy())
        # Each interval is divided geometrically and all source boundaries
        # are inserted exactly. The dense tables contain the same 131-grid
        # samples wherever the two tables' physical supports overlap.
        limit = 100. if s in ("p", "He") else 60.3
        last = np.searchsorted(t, n.kinetic(limit))
        grid = np.geomspace(t[:last], t[1:last+1], 17, axis=1).ravel()
        tg = np.unique(np.r_[grid, t[:last+1], n.kinetic(c.lo[c.lo <= limit]), n.kinetic(limit)])
        tg = tg[np.r_[True, np.diff(np.log(tg)) > 1e-13]]
        jg = m.sample(s, t=tg)
        csv(fine / f"{s}.csv", dict(Z=n.z, A=n.a, T_GeV_n=tg, R_GV=n.rigidity(tg),
            flux_nuclei_m2_sr_s_GeVn=jg, eq_alpha_weight_A_over_4=coeff, flux_eq_alpha=jg*coeff))
        around = m.sample(s, t=edge*np.exp(np.arange(-2, 3)*1e-7))
        local = np.diff(np.log(around))/1e-7
        # Extrapolate the one-sided log slopes back to the edge independently.
        left, right = around[1]**2/around[0], around[3]**2/around[4]
        rows.append(dict(species=s, Z=n.z, A=n.a, atomic_mass_u=n.atomic_u, m_GeV_n=n.m,
                         R_min_GV=c.lo[0], R_max_GV=c.hi[-1], T_min_GeV_n=edge,
                         low_nodes=(t < edge).sum(), phi_low_GV=m.phi[s], edge_flux=right,
                         edge_relative_error=max(abs(left/right-1), abs(around[2]/right-1)),
                         slope_below=local[0], slope_above=local[-1], eq_alpha_weight=coeff))
    summed = sum(elem.values())
    check = dict(i=INDEX, T_GeV_n=m.grid("He"), **elem, sum_eq_alpha=summed,
                 alph_raw=m.raw["alpha"], alph_final=final["alpha"],
                 abs_residual=abs(summed-m.raw["alpha"]), sum_1to1_control=sum(counts.values()),
                 honda_log_weight=weight(*BLENDS["alpha"]), final_budget_sum=sum(budget.values()),
                 budget_rel_error=abs(sum(budget.values())/final["alpha"]-1))
    table = csv(out / "alph_component_sum_check.csv", check)
    info = csv(folder / "component_parameters.csv", rows)
    return table, info


def roundtrip(folder, m):
    result = []
    proton = np.loadtxt(folder / FILES["proton"])
    for s in LIGHT:
        n, c = NUC[s], m.curves[s]
        path = folder / "components"
        d = read(path / f"{s}.csv")
        fine = read(path / "dense" / f"{s}.csv")
        t = d.T_GeV_n.to_numpy()
        raw = d.flux_nuclei_m2_sr_s_GeVn.to_numpy()
        if s == "p":
            np.testing.assert_array_equal(proton[:, 0], t)
        for i, (a, b, source) in enumerate(zip(c.lo, c.hi, c.source)):
            if source not in ("AMS_daily_joint", "AMS_Bartels_calendar"):
                continue
            l, h = n.kinetic(a), n.kinetic(b)
            observed = c.mean[i]*(b-a)
            integral = integrate(t, raw, l, h)
            dense = integrate(fine.T_GeV_n.to_numpy(), fine.flux_nuclei_m2_sr_s_GeVn.to_numpy(), l, h)
            exported = integrate(*proton.T, l, h) if s == "p" else integral
            continuous = (b-a)*(c(a+(b-a)*X) @ W)
            regime = "pure_AMS_2014"
            if i == 0:
                regime = "low_edge_interpolation"
            elif s == "p" and h > t[BLENDS["proton"][0]]:
                regime = "proton_transition"
            result.append(dict(species=s, bin=i+1, R_min_GV=a, R_max_GV=b,
                 T_min_GeV_n=l, T_max_GeV_n=h, source=source, regime=regime, integral_JR=observed,
                 integral_dense=dense, dense_error_pct=100*(dense/observed-1),
                 integral_131=exported, relative_error_pct=100*(exported/observed-1),
                 raw_131_error_pct=100*(integral/observed-1),
                 continuous_error_pct=100*(continuous/observed-1)))
    return csv(folder / "bin_roundtrip_check.csv", result)


def overlap(m):
    rows = []
    for ch, (start, stop) in BLENDS.items():
        _, t, old = m.bases[ch]
        ix = np.arange(start, stop+1)
        s = "p" if ch == "proton" else "He"
        r = NUC[s].rigidity(t[ix])
        c17 = m.control[s]
        same = m.nodes[s][ix]/(c17(r)*NUC[s].jacobian(t[ix]))
        for label, f in [("P+", m.raw[ch])] if ch == "proton" else [
                ("ALPH_A4", m.raw[ch]), ("ALPH_1to1", m.counts)]:
            rat = f[ix]/old[ix]
            x = np.log(t[ix])
            delta = np.polyfit(x, np.log(rat), 1)[0]
            slope = np.gradient(np.log(rat), x)
            for j, i in enumerate(ix):
                rows.append(dict(channel=label, i=i, T_GeV_n=t[i], R_GV=r[j],
                                 unblended=f[i], f2017=old[i], ratio=rat[j],
                                 mean_bias_pct=100*(rat.mean()-1), local_slope_difference=slope[j],
                                 log_slope_difference=delta, AMS_species=s,
                                 AMS_2014_over_2017=same[j],
                                 both_annual_measurements=bool(r[j] < 100)))
    return pd.DataFrame(rows)


def shape_check(m):
    rows = []
    for s in HEAVY:
        c, ref = m.curves[s], m.oref[s]
        edges = np.unique(np.r_[c.lo, ref.lo, 60.3])
        edges = edges[(edges >= c.lo[0]) & (edges <= 60.3)]
        for l, h in zip(edges[:-1], edges[1:]):
            r = np.sqrt(l*h)
            # Finite slopes over the same interval avoid derivative ambiguity at knots.
            ratio = c(r)/ref(r)
            delta = np.log((c(h)/c(l))/(ref(h)/ref(l)))/np.log(h/l)
            rows.append(dict(species=s, R_min_GV=l, R_max_GV=h, R_GV=r,
                             element_avg_over_O_ref=ratio, delta_log_slope=delta,
                             O_2014_over_ref=m.oxygen_ratio(s, r) if s in O_GROUP else np.nan,
                             self_FFA_2014_over_avg=m.factor(s, r, "self"),
                             local_delta_log_slope=c.slope(r)-ref.slope(r)))
    return pd.DataFrame(rows)


def low_sensitivity(m):
    records = []
    cases = [(f"phi_{v:+.2f}", {s: m.sample(s, low_shift=v) for s in NUC}) for v in (-.1, .1)]
    cases.append(("Bisschoff_refit", {s: m.sample(s, analytic=True) for s in ANALYTIC}))
    cases.append(("O_group_individual_fit", {s: m.sample(s, low_shift=m.scaled_phi[s]-m.phi[s])
                                            for s in O_GROUP}))
    for name, variants in cases:
        for ch, s in (("proton", "p"), ("alpha", "He")):
            t = m.grid(s)
            keep = t <= 1.
            changed = {**m.nodes, **variants}
            flux = changed["p"] if ch == "proton" else sum_alpha(changed)
            delta = 100*(flux[keep]/m.raw[ch][keep]-1)
            records.extend(dict(scenario=name, channel=ch, i=i, T_GeV_n=t[i],
                                base=m.raw[ch][i], alternative=flux[i], change_pct=delta[i],
                                max_abs_pct=max(abs(delta))) for i in INDEX[keep])
    return pd.DataFrame(records)


def oxygen_sensitivity(m):
    _, t, old = m.bases["alpha"]
    stop = BLENDS["alpha"][1]
    raw = m.raw["alpha"]
    baseline = blend(raw, old, BLENDS["alpha"])
    records = []
    variants = {s: m.sample(s, method="self" if s in O_GROUP else "O") for s in HEAVY}
    cases = [(s, "self_FFA" if s in O_GROUP else "O_for_Fe_control", {s: variants[s]}) for s in HEAVY]
    cases += [("all_AZ2", "self_FFA", {s: variants[s] for s in O_GROUP})]
    cases.extend(("Fe", f"phi2014_{shift:+.2f}", {"Fe": m.sample("Fe", epoch_shift=shift)})
                 for shift in (-.1, .1))
    for s, label, changes in cases:
        alt = sum_alpha({**m.nodes, **changes})
        matched = blend(alt, old, BLENDS["alpha"])
        # For the simultaneous switch the component metric is the A/4 group subtotal.
        before = sum(m.nodes[k]*NUC[k].a/4 for k in changes)
        after = sum(v*NUC[k].a/4 for k, v in changes.items())
        individual = 100*(after[:stop+1]/before[:stop+1]-1)
        impact = 100*(matched[:stop+1]/baseline[:stop+1]-1)
        # A sensitivity is a difference between two 2014 estimates. Keep the
        # actual seasonal factors relative to the multi-year flux separate.
        # Below threshold the factor belongs to the shared anchor, not to
        # an unobserved value of the multi-year spectrum.
        if s in HEAVY:
            r = NUC[s].rigidity(t[:stop+1])
            edge = m.curves[s].lo[0]
            eff = np.maximum(r, edge)
            shift = float(label.split("_")[1]) if label.startswith("phi2014_") else 0.
            own = m.factor(s, eff, "self", shift)
            via_o = m.oxygen_ratio(s, eff)
        for i in range(stop+1):
            relative = {}
            if s in HEAVY:
                relative = dict(R_GV=r[i], factor_R_GV=eff[i], edge_anchor=bool(r[i] < edge),
                                self_FFA_2014_over_avg=own[i], O_2014_over_ref=via_o[i],
                                self_FFA_vs_avg_pct=100*(own[i]-1), O_vs_ref_pct=100*(via_o[i]-1))
            records.append(dict(species=s, alternative=label, i=i, T_GeV_n=t[i],
                                **relative, component_change_pct=individual[i], ALPH_change_pct=impact[i],
                                unblended_ALPH_change_pct=100*(alt[i]/raw[i]-1),
                                max_component_abs_pct=max(abs(individual)),
                                max_ALPH_abs_pct=max(abs(impact))))
    return pd.DataFrame(records)


def integrated_alpha(m, l, h):
    # The reference interval is defined by He rigidity. All species are
    # independently integrated in their own rigidity using identical T/n limits.
    total = 0.
    for s in ALPHA:
        n, c = NUC[s], m.curves[s]
        a, b = n.rigidity(l), n.rigidity(h)
        cuts = np.unique(np.r_[a, b, c.hi, m.curves["O"].hi, 60.3, 100.])
        edges = cuts[(cuts >= a) & (cuts <= b)]
        r = edges[:-1, None]+np.diff(edges)[:, None]*X
        total += n.a/4*(np.diff(edges) @ ((c(r)*m.factor(s, r)) @ W))
    return total


def matching(m):
    rows = []
    for ch, (start, end) in BLENDS.items():
        _, t, old = m.bases[ch]
        raw = m.raw[ch]
        base = blend(raw, old, (start, end))
        s = "p" if ch == "proton" else "He"
        c, n = m.curves[s], NUC[s]
        bins = []
        for a, b, mean in zip(c.lo, c.hi, c.mean):
            if b <= 60 or b > 100:
                continue
            l, h = n.kinetic(a), n.kinetic(b)
            truth = (b-a)*mean if ch == "proton" else integrated_alpha(m, l, h)
            bins.append((a, b, l, h, truth, mean*(b-a)))
        for kind, begin in (("60-100", start), ("80-100", end-2), ("hard", end-1)):
            flux = blend(raw, old, (begin, end))
            slopes = np.diff(np.log(flux))/np.diff(np.log(t))
            change = 100*(flux[start:end+1]/base[start:end+1]-1)
            for a, b, l, h, truth, measured in bins:
                value = integrate(t, flux, l, h)
                # Helium is only observable separately before the aggregate join.
                # As a diagnostic, allocate the matched nodes proportionally.
                diagnostic = flux if s == "p" else final_allocation(m, "He", flux)
                rows.append(dict(channel=ch, scheme=kind, i_start=begin, i_stop=end,
                    max_change_vs_nominal_pct=max(abs(change)), slope_left=slopes[end-1],
                    slope_right=slopes[end], slope_jump=slopes[end]-slopes[end-1],
                    max_abs_delta_slope=max(abs(np.diff(slopes[start-1:end+1]))),
                    R_min_GV=a, R_max_GV=b, bin_reference="AMS_p" if s == "p" else "ALPH_continuous",
                    reference_integral=truth, table_integral=value,
                    bin_error_pct=100*(value/truth-1), AMS_species=s,
                    AMS_bin_error_pct=100*(integrate(t, diagnostic, l, h)/measured-1),
                    AMS_comparison="direct" if s == "p" else "He_budget_only"))
    return pd.DataFrame(rows)
