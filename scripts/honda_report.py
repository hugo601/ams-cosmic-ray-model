"""Figures and Chinese hand-off notes for the Honda solar-maximum primary model."""
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from honda_solar import (ALPHA, BLENDS, END_DAY, FIRST_DAY, HEAVY, LIGHT, NUC,
                         blend, read)

INK, TEAL, RUST, PURPLE, GOLD, GREY = "#162f46", "#007874", "#c05228", "#6455a2", "#bd8114", "#61758a"
COLORS = (TEAL, RUST, PURPLE, GOLD, "#3474ad", "#b34072", INK)


def figures(folder, m, final, rt, low, oxygen, joins):
    # The plots have an English fallback on machines without CJK fonts.
    available = {f.name for f in font_manager.fontManager.ttflist}
    zh = next((x for x in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC")
               if x in available), None)

    def tr(cn, en):
        return cn if zh else en

    style = {"font.family": [zh, "DejaVu Sans"] if zh else ["DejaVu Sans"],
             "axes.spines.right": False, "axes.spines.top": False,
             "axes.edgecolor": "#c6d0d6", "axes.labelcolor": INK, "axes.labelsize": 10,
             "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlepad": 11,
             "axes.unicode_minus": False, "axes.titlesize": 12, "text.color": INK,
             "xtick.color": GREY, "ytick.color": GREY, "legend.frameon": False,
             "legend.fontsize": 9, "lines.linewidth": 2., "font.size": 10}

    def layout(title, subtitle, number, *, three_top=False):
        fig = plt.figure(figsize=(15.6 if three_top else 12.8, 8.5))
        grid = fig.add_gridspec(2, 1, left=.07 if three_top else .084, right=.97,
                                bottom=.086, top=.812, hspace=.48)
        top = grid[0].subgridspec(1, 3 if three_top else 2, wspace=.34 if three_top else .26)
        bottom = grid[1].subgridspec(1, 2, wspace=.26)
        axs = [fig.add_subplot(cell) for row in (top, bottom) for cell in row]
        fig.text(.06, .924, title, fontsize=20, weight="bold", color=INK)
        fig.text(.06, .873, subtitle, fontsize=10.5, color=GREY)
        fig.text(.963, .935, "AMS-02    /    HONDA       "+number, color=TEAL,
                 fontsize=9.5, weight="bold", ha="right")
        for ax in axs:
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dce5e9", lw=.7)
            ax.tick_params(labelsize=9)
        return fig, axs

    def save(fig, name):
        fig.savefig(folder / name, dpi=165, facecolor="white")
        plt.close(fig)

    with mpl.rc_context(style):
        energy = tr("动能 T [GeV] 或每核子动能 Tₙ [GeV/n]", "Kinetic energy [GeV or GeV/n]")
        fig, (spec, ratio, join, bins) = layout(
            tr("2014 年太阳活动高年原初宇宙线谱", "2014 solar-maximum primary spectra"),
            tr("ALPH 按 A/4 合并十种成分，表示等效氦-4 核数微分通量。阴影标出各通道的过渡区。",
               "Ten components enter ALPH with A/4 weights. Shading marks each transition."), "01")
        for k, label, color in (("proton", "P+", TEAL), ("alpha", "ALPH", RUST)):
            _, t, old = m.bases[k]
            a, b = BLENDS[k]
            spec.loglog(t, t**2.7*old, "--", color=color, alpha=.55, lw=1.5, label=label+"  f2017")
            spec.loglog(t, t**2.7*final[k], color=color, label=label+"  2014")
            ratio.semilogx(t, final[k]/old, color=color, label=label)
            ratio.axvspan(t[a], t[b], color=color, alpha=.11)
            ss = slice(a, b+1)
            r = NUC["p" if k == "proton" else "He"].rigidity(t[ss])
            join.plot(r, m.raw[k][ss]/old[ss], "o-", color=color, ms=4, label=label)
        _, ta, oa = m.bases["alpha"]
        join.plot(NUC["He"].rigidity(ta[39:45]), m.counts[39:45]/oa[39:45], "s--",
                  color=GREY, ms=4, label=tr("1∶1 数值对照", "1:1 diagnostic"))
        for ax in (join, ratio):
            ax.axhline(1., color=INK, alpha=.45, lw=1., ls=":")
        spec.set(xlim=(.3, 1e6), xlabel=energy, ylabel=r"$T^{2.7} J(T)$")
        spec.set_title(tr("两通道全能区谱形", "Full energy range"), loc="left")
        spec.legend(ncols=2, loc="lower right")
        ratio.set(xlim=(.3, 200), ylim=(.15, 1.05), xlabel=energy, ylabel=tr("2014 / 原表", "2014 / f2017"))
        ratio.set_title(tr("太阳调制与高能衔接", "Modulation and matching"), loc="left")
        ratio.legend(loc="lower right")
        join.set(xlabel=tr("刚度 [GV]，ALPH 按氦核换算", "Rigidity [GV], He for ALPH"),
                 ylabel=tr("未混合谱 / 原表", "Unblended / f2017"), ylim=(.685, 1.045))
        join.set_title(tr("衔接前的归一化差异", "Normalization before matching"), loc="left")
        join.legend(loc="center", ncols=3, handlelength=1.6, columnspacing=1.1)
        symbols = list(LIGHT)
        values = [rt[rt.species == s] for s in symbols]
        coarse = [d.loc[d.regime == "pure_AMS_2014", "relative_error_pct"].abs().max() for d in values]
        fine = [d.dense_error_pct.abs().max() for d in values]
        x = np.arange(len(symbols))
        bins.bar(x-.17, coarse, .34, color=GREY, label=tr("131 点纯实测箱", "131 nodes, pure bins"))
        bins.bar(x+.17, fine, .34, color=TEAL, label=tr("加密表全部实测箱", "Dense, all bins"))
        bins.axhline(.25, color=RUST, ls="--", lw=1.3, label="0.25%")
        bins.set(yscale="log", ylim=(1e-4, 20.), ylabel=tr("最大绝对偏差 [%]", "Max. absolute error [%]"))
        bins.set_xticks(x, symbols)
        bins.set_title(tr("按原始刚度箱回算通量积分", "Bin integrals against AMS"), loc="left")
        bins.legend(loc="upper left", fontsize=8, ncols=3, columnspacing=1.1, handlelength=1.7)
        save(fig, "diagnostics_solar_max_primary.png")

        fig, (a, b, physical, c, d) = layout(
            tr("低能补全、重核调制与高能衔接的敏感性", "Sensitivity of the primary spectra"),
            tr("左上和中上图比较替代方法与主计算。右上图比较 2014 年与各自参考期，图例给出 2.15 GV 处的变化。",
               "Left and center: changes vs nominal. Right: changes vs each reference period, with values at 2.15 GV."),
            "02", three_top=True)
        for ch, color, label in (("proton", TEAL, "P+"), ("alpha", RUST, "ALPH")):
            for scen, ls in (("phi_-0.10", "--"), ("phi_+0.10", "-")):
                z = low[(low.channel == ch) & (low.scenario == scen)]
                a.plot(z.T_GeV_n, z.change_pct, ls, marker="o", ms=3.3, color=color,
                       label=label+"  "+scen[4:]+" GV")
        a.axhline(0, lw=.7, color=GREY)
        a.set(xlabel=tr("动能 [GeV 或 GeV/n]", "Energy [GeV or GeV/n]"), ylabel=tr("通量变化 [%]", "Flux change [%]"), xlim=(.3, .72))
        a.set_title(tr("低能调制势变化 ±0.10 GV", "Low-energy shift of ±0.10 GV"), loc="left")
        a.legend(loc="upper right", fontsize=8.5)
        for col, s in zip(COLORS, (*HEAVY, "all_AZ2")):
            z = oxygen[(oxygen.species == s) & oxygen.alternative.isin(["self_FFA", "O_for_Fe_control"])]
            label = {"all_AZ2": tr("五核合计", "Five together"), "Fe": tr("Fe 氧比对照", "Fe via O")}.get(s, s)
            b.semilogx(z.T_GeV_n, z.ALPH_change_pct, color=col,
                       ls="--" if s == "Fe" else "-", lw=2.2 if s == "all_AZ2" else 1.35, label=label)
        b.set(xlabel=tr("每核子动能 [GeV/n]", "Kinetic energy [GeV/n]"),
              ylabel=tr("ALPH 变化 [%]", "ALPH change [%]"), xlim=(.30, 55), ylim=(-.32, 1.03))
        b.set_title(tr("重核方法对 ALPH 的影响", "Method change in ALPH"), loc="left")
        b.legend(ncols=2, loc="upper right", fontsize=8, columnspacing=1.)
        # Compare each estimate with its own multi-year reference, with no
        # clipping or replacement of measured oxygen data above unity.
        r = np.geomspace(2.15, 60.3, 401)
        for color, s in ((TEAL, "S"), (RUST, "Ca")):
            for method, ls in (("self", "-"), ("O", "--")):
                pct = 100*(m.factor(s, r, method)-1.)
                name = "FFA" if method == "self" else tr("氧比", "via O")
                physical.semilogx(r, pct, ls, color=color, lw=1.9,
                                 label=f"{s}  {name}    {pct[0]:+.2f}%")
                physical.plot(r[0], pct[0], "o", ms=4, color=color)
        physical.axhline(0, lw=.8, ls=":", color=GREY, zorder=0)
        physical.set(xlim=(2., 64.), xlabel=tr("刚度 [GV]", "Rigidity [GV]"),
                     ylabel=tr("相对参考期的变化 [%]", "Change vs reference [%]"))
        physical.set_xticks([2.15, 5., 10., 20., 40., 60.3], ["2.15", "5", "10", "20", "40", "60.3"])
        physical.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        physical.set_title(tr("S、Ca 相对多年平均的变化", "S and Ca vs multi-year means"), loc="left")
        physical.legend(loc="lower right", fontsize=8.5)
        for ax, ch, label, s in ((c, "proton", "P+", "p"), (d, "alpha", "ALPH", "He")):
            start, stop = BLENDS[ch]
            _, t, old = m.bases[ch]
            r = NUC[s].rigidity(t)
            for color, kind in ((TEAL, "60-100"), (RUST, "80-100"), (PURPLE, "hard")):
                row = joins[(joins.channel == ch) & (joins.scheme == kind)].iloc[0]
                f = blend(m.raw[ch], old, (row.i_start, stop))
                sl = np.diff(np.log(f))/np.diff(np.log(t))
                name = tr("直接衔接", "Hard join") if kind == "hard" else kind+" GV"
                ix = slice(start-2, stop+3)
                ax.plot(np.sqrt(r[:-1]*r[1:])[ix], sl[ix], "o-", ms=3.8, color=color,
                        label=name+f"   Δ={row.slope_jump:+.3f}")
            ax.axvline(r[stop], color=GREY, lw=1., ls=":")
            ax.set(xlabel=tr("相邻节点的几何平均刚度 [GV]", "Geometric mean rigidity [GV]"),
                   ylabel=r"$\mathrm{d}\ln J/\mathrm{d}\ln T$")
            ax.set_title(label+tr(" 接点两侧的谱斜率", "   Slopes at the join"), loc="left")
            ax.legend(loc="upper left", fontsize=8, handlelength=1.5)
        save(fig, "diagnostics_sensitivity.png")


def report(folder, m, info, fits, ov, rt, shape, low, oxygen, joins, checks):
    config = """f1ry= P+   fams02-solar-max-proton.d
f1ry= ALPH fams02-solar-max-alpha.d"""
    hashes = (folder / "SHA256SUMS").read_text(encoding="ascii").strip()
    legacy = read(folder / "previous_band_comparison.csv")
    precision = read(folder / "grid_precision.csv").groupby("channel").relative_error_vs_ideal
    daily = m.exposure[m.exposure.cadence == "daily_joint"]
    br = m.oxygen_bins.iloc[0]
    diag = read(folder / "components/alph_component_sum_check.csv")
    example = diag.loc[diag.i == 10].iloc[0]
    example_rows = [f"| {s} | {m.nodes[s][10]:.6g} | {NUC[s].a/4:g} | {example[s]:.6g} |"
                    for s in ALPHA]
    ratios = ov.groupby("channel", sort=False).mean_bias_pct.first()
    calc = {s: g for s, g in rt.groupby("species")}
    primary = fits[(fits.LIS == "Boschini2020") & (fits.target == "2014")]
    average = fits[fits.target == "average"].set_index("species")
    fe_old = fits[fits.target == "Fe_2020_control"].iloc[0]
    fit_rows = [
        f"| {r.species} | {r.fit_bins} | {r.phi_GV:.4f} | {r.norm:.0f} | {r.high_R_obs_over_FFA:.4f} | "
        f"{r.rms_to_30GV_pct:.3f} | {r.max_abs_pct:.3f} |" for r in primary.itertuples()]
    anchor_rows = [
        f"| {s} | {r.fit_bins} | {r.anchor_bins} | {r.norm:.5f} | {r.phi_GV:.5f} | "
        f"{r.rms_to_30GV_pct:.3f} | {r.max_abs_pct:.3f} | {r.anchor_iters} |"
        for s, r in average.iterrows()]
    windows = m.oxygen_bins.drop_duplicates("species").set_index("species")
    window_rows = [
        f"| {s} | {r.reference_start} | {r.reference_end} | {r.measurement_end} | "
        f"{r.BR_reference} | {r.days_reference} | {r.missing_end_days} | "
        f"{'仅作对照' if s == 'Fe' else '年度估算'} |" for s, r in windows.iterrows()]
    edge_rows = []
    for s in ("S", "Ca"):
        row = oxygen[(oxygen.species == s) & oxygen.edge_anchor].iloc[0]
        edge_rows.append(f"| {s} | {row.factor_R_GV:g} | {row.self_FFA_vs_avg_pct:+.3f}% | "
                         f"{row.O_vs_ref_pct:+.3f}% | {row.component_change_pct:+.3f}% |")
    low_rows = []
    for r in info.itertuples():
        table = "2021 表 5" if r.species == "Fe" else f"2020 表 C{2*r.Z}"
        low_rows.append(f"| {r.species} | {r.Z} | {r.A} | {r.R_min_GV:g} | {r.T_min_GeV_n:.5f} | "
                        f"{r.low_nodes} | {r.phi_low_GV:.4f} | {r.eq_alpha_weight:g} | {table} |")
    bin_rows = []
    for s in LIGHT:
        d = calc[s]
        pure = d[d.regime == "pure_AMS_2014"]
        worst = d.loc[d.dense_error_pct.abs().idxmax()]
        bin_rows.append(f"| {s} | {len(d)} | {d.dense_error_pct.abs().max():.5f}% | "
                        f"{worst.R_min_GV:g}–{worst.R_max_GV:g} | {len(pure)} | "
                        f"{pure.relative_error_pct.abs().max():.5f}% |")
    overlap_rows = []
    for name, g in ov.groupby("channel", sort=False):
        overlap_rows.append(f"| {name} | {g.i.min()}–{g.i.max()} | {g.R_GV.min():.2f}–{g.R_GV.max():.2f} | "
                            f"{g.ratio.min():.5f}–{g.ratio.max():.5f} | {ratios[name]:+.3f}% | "
                            f"{g.log_slope_difference.iloc[0]:+.4f} |")
    matching_rows = []
    for (ch, kind), g in joins.groupby(["channel", "scheme"], sort=False):
        row = g.iloc[0]
        label = "硬接" if kind == "hard" else kind+" GV"
        matching_rows.append(f"| {ch} | {label} | {row.max_change_vs_nominal_pct:.3f}% | "
                             f"{row.slope_jump:+.4f} | {g.bin_error_pct.abs().max():.3f}% |")
    heavy_rows = []
    for s in HEAVY:
        t = shape[shape.species == s]
        alt = oxygen[(oxygen.species == s) & oxygen.alternative.isin(["self_FFA", "O_for_Fe_control"])].iloc[0]
        heavy_rows.append(f"| {s} | {END_DAY[s]} | {m.average_phi[s]:.4f} | "
                          f"{t.element_avg_over_O_ref.min():.4f}–{t.element_avg_over_O_ref.max():.4f} | "
                          f"{t.delta_log_slope.min():+.3f} 至 {t.delta_log_slope.max():+.3f} | "
                          f"{alt.max_component_abs_pct:.2f}% | {alt.max_ALPH_abs_pct:.3f}% |")
    low_p = low[low.scenario.str.startswith("phi_")].groupby("channel").max_abs_pct.max()
    alt_p = low[low.scenario == "Bisschoff_refit"].groupby("channel").max_abs_pct.max()
    z_change = oxygen[oxygen.species == "all_AZ2"].max_ALPH_abs_pct.max()
    fe_change = oxygen[oxygen.alternative.str.startswith("phi2014")].max_ALPH_abs_pct.max()
    text = f"""# Honda 大气级联输入谱 · 2014 太阳活动高年

## 接入与审核

根目录只有两张 `.d` 输入表。P+ 为质子微分通量，ALPH 为**等效氦-4 核数微分通量**。在同一每核子动能下，各核素的核数通量乘 A/4 后相加。He、C、N、O、Ne、Mg、Si、S、Ca、Fe 的权重依次为 1、3、3.5、4、5、6、7、8、10、14。1∶1 未加权和仅在检查表中作数值对照。

在此目录运行 `sha256sum -c SHA256SUMS`，将两张表复制到 `pref= ./data` 指向的目录，替换 `.atmnc3` 中这两行。调制已包含在输入谱内。

```text
{config}
```

主版通过本次 {len(checks)} 项文件和数值检查。每表 131 行、两列无表头，所有通量均为正有限值。P+ 首列为质子动能 T（GeV），次列单位为 m⁻² sr⁻¹ s⁻¹ GeV⁻¹。ALPH 首列为每核子动能 Tₙ（GeV/n），次列单位为 m⁻² sr⁻¹ s⁻¹ (GeV/n)⁻¹。检查到输入文件为止，尚未在老师的 atmnc3 环境中执行地磁传播或级联。

| 审核要点 | 结果 |
|---|---|
| 未混合重叠区相对 Honda 的平均差 | P+ {ratios["P+"]:+.2f}%，ALPH 按 A/4 为 {ratios["ALPH_A4"]:+.2f}%，按 1∶1 为 {ratios["ALPH_1to1"]:+.2f}% |
| 加密独立谱回算 | {len(rt)} 个实测箱最大绝对偏差 {rt.dense_error_pct.abs().max():.5f}%，低于 0.25% |
| 旧版 ALPH 渐近区标准 | **未满足**。15–30 GeV/n 的 {len(legacy)} 个点为 {legacy.ratio.min():.6f}–{legacy.ratio.max():.6f}，均低于旧区间 [0.99, 1.005]。详见 `previous_band_comparison.csv` |
| 新版主调制区 | 质子 T ≤ 30 GeV、ALPH Tₙ < 15 GeV/n，主版与 Honda 原表之比均小于 1 且逐点上升。过渡后比值为 1 |

旧版比较采用的元素清单较长。本次按任务书选取成分，保留实测归一化。主调制区之外的逐点变化见 `node_provenance.csv`。主版与 Honda 的差异同时包含成分清单、参考期和重构方式的影响，不能全部归因于太阳活动。

![原初谱、调制、合并和分箱复核](diagnostics_solar_max_primary.png)

## 成分与测量范围

[第 24 太阳活动周](https://www.sidc.be/SILSO/cyclesmm)在 2014 年 4 月达到极大。取 2014 自然年，沿用项目逐箱平均。每个元素用一个代表同位素做运动学换元，AMS 元素总谱包含测量中的各同位素与次级来源。按任务书不单列次级成分，也未从纳入的元素总谱中扣除次级贡献。清单未另加 Li、Be、B、F、Na、Al、P、Cl、Ar、K、Sc–Mn、Co、Ni 等成分。

| 成分 | Z | A | 起测 GV | 起测 GeV/n | 补点数 | 低能 φ [GV] | ALPH 权重 | LIS 表 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
{chr(10).join(low_rows)}

- [p 日谱](https://ams02.space/publications/202105/)从 1 GV、[He 日谱](https://ams02.space/publications/202201/)从 1.71 GV 到 100 GV，每箱 {daily.min_effective_observation_dates_per_bin.min():g}–{daily.max_effective_observation_dates_per_bin.max():g} 个共同有效日。质子在 He 起测点以下使用共同日期中的质子数据。
- [C、N、O 周期谱](https://ams02.space/publications/202403/)覆盖 1.92–60.3 GV。按周期与自然年重叠天数加权，2014 年有 {int(br.BR_2014)} 个周期、{int(br.days_2014)} 个代表日，缺 BR 2472、2473。代表日不等同于探测器活时间。60.3 GV 起，C、O 接[时间平均宽谱](https://ams02.space/publications/202102/)，N 接项目的 N/O 趋势乘氧宽谱。p、He 在 100 GV 以外用于边界核查的点取自时间平均宽谱。
- [Ne、Mg、Si](https://ams02.space/publications/202001/)、[S](https://ams02.space/publications/202302/)、[Ca](https://ams02.space/publications/202601/) 和 [Fe](https://ams02.space/publications/202101/) 使用各自公开的多年平均刚度谱。它们的 2014 值由调制模型估算，采数期见下表。`input_SHA256SUMS` 固定了原始文件、年度分箱、日期日历和连续重构代码。
- `overlap_60_100GV_check.csv` 另列 AMS 2014 与 2017 同仪器 p 或 He 比值。`both_annual_measurements=False` 的点已进入共同宽谱。Honda `f2017` 单独作为高能参考。

## 从刚度到动能

按 [NIST 同位素质量](https://physics.nist.gov/cgi-bin/Compositions/stand_alone.pl?ele=&ascii=ascii2&isotype=all)减去 Z 个电子的静质量，忽略电子束缚能。以 m = M/A 表示每核子静质量。先用 `ContinuousBins` 在各刚度箱内连续保积分重构，再逐元素换元。

```text
R = (A/Z) sqrt[Tₙ(Tₙ+2m)]
dR/dTₙ = (A/Z)(Tₙ+m) / sqrt[Tₙ(Tₙ+2m)]
Jᵢ(Tₙ) = Jᵢ(R) × dR/dTₙ
J_ALPH,raw(Tₙ) = Σᵢ (Aᵢ/4) Jᵢ(Tₙ)       i ∈ He, C, N, O, Ne, Mg, Si, S, Ca, Fe
J_count(Tₙ) = Σᵢ Jᵢ(Tₙ)
```

A/4 保持同一 Tₙ 下的核子总数及总动能。一个 Fe-56 按 14 个等效氦-4 计，处理后电荷与中子占比、刚度会有差异。输入量仍为等效氦核数通量，未采用 MCEq 的当量质子、中子通量。直接按 1∶1 相加会低估重核的核子贡献。

可按以下顺序核对合并计算。

1. [成分参数](component_parameters.csv)列出质量数 A、核电荷 Z、实际质量、起测点和权重。p 只进入 P+，其 ALPH 权重为 0。
2. `components/*.csv` 中的各元素表逐点列出 A、核数通量 `flux_nuclei_m2_sr_s_GeVn`、权重 `eq_alpha_weight_A_over_4` 和等效贡献 `flux_eq_alpha`。
3. [逐点合并表](components/alph_component_sum_check.csv)列出十个加权分项、混合前后通量及未加权和 `sum_1to1_control`。[重叠区表](overlap_60_100GV_check.csv)中的 `ALPH_1to1` 给出相同对照。在共同支持区，重读各分项求和与原始合并谱的最大绝对差为 {diag.abs_residual.max():.3g}。独立谱超过数据上限后留空，并标记 `outside_component_support`，两张正式表全程有值。

以 i=10、Tₙ=1 GeV/n 为例，两种合并口径的通量单位均为 m⁻² sr⁻¹ s⁻¹ (GeV/n)⁻¹。下表仅为展示而舍入，验收使用未舍入值。

| 成分 | 核数通量 | A/4 | 等效 α 贡献 |
|---|---:|---:|---:|
{chr(10).join(example_rows)}
| 合计 | {example.sum_1to1_control:.6g} | | {example.sum_eq_alpha:.6g} |

**全网格求和检查**　i=0–39 直接加总 A/4 加权贡献。i=40–43 仅对合并通量做过渡，按该点混合前占比分摊最终值。i≥44 直接使用 Honda 合并表，为核对总额固定 i=44 混合前的各成分份额。`final_channel_budget` 仅用于检查 131 点总额，最大相对差 {diag.budget_rel_error.max():.3g}，不能据此推断 Honda 尾部的实际元素组成。高能分摊没有参与低能拟合。

## 低能补全与力场近似

Fe 采用 [Boschini 等（2021）表 5](https://arxiv.org/pdf/2101.12735v2#page=12)的铁局域星际谱（LIS）。其余核素采用 [Boschini 等（2020）](https://arxiv.org/abs/2006.01337v3)附录 C.2.2 的 I 情景动能表。各 LIS 在双对数坐标中插值。令 u = Tₙ + (Z/A)φ，采用[力场近似](https://doi.org/10.1086/149822)计算 J_FFA = J_LIS(u) × Tₙ(Tₙ+2m)/[u(u+2m)]。只在起测点以下使用 J_edge × J_FFA(Tₙ)/J_FFA(T_edge)，观测区沿用 AMS 重构。未给 Honda 旧表追加调制。

### 2014 年实测谱

用 96 点 Gauss–Legendre 求积将各箱的 FFA 动能积分与 AMS 给出的平均刚度谱乘箱宽比较。选择上边界 ≤30 GV 的全部实测箱，等权最小化各箱积分比的对数平方均值。p、He、C、N、O 和解析 LIS 对照均固定 norm=1，只拟合 φ。高刚度比为完整落在 20–50 GV 内的各箱观测积分与未缩放 FFA 积分之比的几何平均，仅供参考。

| 元素 | 拟合箱数 | φ [GV] | norm | 高刚度比 | RMS [%] | 最大绝对偏差 [%] |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(fit_rows)}

两张拟合表的 RMS 和最大绝对偏差均按拟合区内的相对残差 100 × (norm × 预测积分 / 观测积分 − 1) 计算。RMS 概括整体拟合质量，个别箱的偏差可更大。实测区继续用 AMS 数据，只有起测点以下的形状依赖低能外推。

### 多年平均重核谱

以 φ₀=0.55 GV 起算，在 20–50 GV 完整箱中用 norm = exp[mean(ln(观测积分 / FFA 积分))] 标定归一化。固定此值，用上边界 ≤30 GV 的全部箱拟合 φ，再更新归一化。两个区间有重叠，归一化与 φ 依次确定。采用割线法加速迭代，φ 的更新量小于 10⁻⁵ GV 且归一化的相对变化小于 10⁻⁵ 时停止。norm 仅用于标定力场模型，未乘到 AMS 实测谱上。

| 元素 | 拟合箱数 | 锚定箱数 | norm | 参考期 φ [GV] | RMS [%] | 最大绝对偏差 [%] | 迭代次数 |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(anchor_rows)}

He、C、O 三个 2014 年调制势的等权平均为 **{m.global_phi:.5f} GV**，高于全部六个参考期的拟合值。Ca 仅低 {m.global_phi-m.average_phi["Ca"]:.5f} GV，调制幅度对标定较敏感。

在相同分箱与归一化条件下，Fe 用 2020 年表 C52 得到参考期 φ={fe_old.phi_GV:.5f} GV、RMS={fe_old.rms_to_30GV_pct:.3f}%，参考期 φ 高于 2014 年。采用 2021 年表 5 后，φ={m.average_phi["Fe"]:.5f} GV、RMS={average.loc["Fe","rms_to_30GV_pct"]:.3f}%。两次结果分别保存在 [拟合参数](ffa_parameters.csv)和[逐箱残差](ffa_bin_residuals.csv)中。筛选 `species=Fe`，`target=average` 为 2021 年主计算，`target=Fe_2020_control` 仅供对照。各元素实际使用的补全参数和锚点两侧的斜率见 `component_parameters.csv`。

## 重核的年度近似

在相同刚度下，将 Ne、Mg、Si、S、Ca 的多年平均通量分别乘 O(2014) / O(对应参考期)。按氧 Bartels 周期与各时间窗的重叠天数加权，日期含首末日。分子与分母分别连续重构，自 60.3 GV 起使用同一宽谱，比值为 1。[氧参考表](oxygen_reference.csv)逐元素给出 40 个箱的均值、周期数、代表天数和时间窗。缺口列为目标核素采数末日与氧参考末日之间的日历天数。

| 元素 | 氧参考起日 | 氧参考末日 | 采数末日 | 周期数 | 代表天数 | 末端缺口 [天] | 氧比用途 |
|---|---|---|---|---:|---:|---:|---|
{chr(10).join(window_rows)}

Ca 的氧参考截止于 BR 2581 的最后一天 {windows.loc["Ca","reference_end"]}，距离 Ca 采数结束还有 {windows.loc["Ca","missing_end_days"]} 天。缺失时段包括 2023 年和 2024 年的相关数据。保留这一时间窗系统误差，未用其他年份填补。S 的氧参考已延伸至其采数末日。

五种 A/Z=2 重核在 2.15 GV 以下各用自身 LIS，取氧的 2014 年 φ={m.phi["O"]:.4f} GV，并在各自起测点连续锚定。`O_scaled` 情景固定对应元素的多年平均归一化，对经氧比修正后的完整低刚度区重新拟合，只用于估计低能外推的敏感性。

Fe 的 A/Z = 56/26。采用同一份 2021 年 Fe LIS，分别计算 2014 年和参考期的 FFA 通量，将两者在相同 Tₙ 下的比值乘到 Fe 多年平均谱上。60.3–100 GV 间按 ln R 将对数修正余弦衰减至 0。低于 2.65 GV 的六点按 Fe 的 2014 年 FFA 连续锚定。Fe 年度估算独立于氧调制比，氧比只用于敏感性对照。

## 约 100 GV 的衔接

逐行沿用原表能量文本。相对理想公式 10^(-0.5+0.05i)，原表舍入偏差最大为 P+ {precision.get_group("proton").abs().max():.3g}、ALPH {precision.get_group("alpha").abs().max():.3g}，见 `grid_precision.csv`。P+ 从 i=46 到 50、ALPH 从 i=39 到 44 过渡，两端为未混合值与原表值。区间内按索引 x=(i−起点)/(终点−起点)，以 w=(1−cos πx)/2 混合 ln J，原表权重为 w。P+ 自 i=50、ALPH 自 i=44 保留整行原始字节，包括换行。未引入额外高能模型。

| 通道 | i | 节点刚度 GV | 未混合谱 / 原表 | 平均偏差 | 对数斜率差 |
|---|---|---:|---:|---:|---:|
{chr(10).join(overlap_rows)}

ALPH 刚度按 He-4 代表核换算。区间包含靠近 60 和 100 GV 的端点，平均偏差取节点比值的算术平均减 1，斜率差由 ln(未混合谱/原表) 对 ln T 线性回归得到。原表首节点分别为 {m.grid("p")[0]:.9f} GeV 和 {m.grid("He")[0]:g} GeV/n。

## 分箱复核和质量检查

重新打开输出表，按 log–log 分段幂律解析积分回 AMS 原始刚度箱，比较 ∫J(Tₙ)dTₙ 与 J̄(R)ΔR。`components/dense/` 将每个相邻能量间隔按对数等分为 16 段，并插入 AMS 箱边界。两张输入表仍各为 131 点。

| 元素 | 实测箱数 | 加密表最大偏差 | 对应 GV | 131 点纯实测箱数 | 131 点纯实测箱最大偏差 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(bin_rows)}

0.25% 逐箱要求按加密独立表验收，同时检查 P+ 正式表与纯 He 独立表的纯实测箱。131 点核查中，首箱跨越起测点插值段，质子末两箱覆盖过渡段，另列于 `bin_roundtrip_check.csv`。质子第 29、30 箱的主版偏差分别为 {calc["p"].relative_error_pct.iloc[-2]:+.4f}%、{calc["p"].relative_error_pct.iloc[-1]:+.4f}%。合并 ALPH 中不能直接读出 He、C、N、O 的单独测量。加密表的精度不能当成 131 点 C、N、O 的精度。

`acceptance_checks.csv` 记录文件、网格、尾部、分项、低能接点、过渡、调制和回算结果。动能超过 0.6 GeV(/n) 后两条通道均严格递减。低能只允许一次从升到降的谱峰。高能接点两侧斜率差绝对值小于 0.15，低高能窗口均检查相邻斜率变化是否发生幅度同时超过 0.15 的反转。

## 三项敏感性检查

### 1. 低能调制

只改变起测点以下形状，保持观测锚点。各元素 φ 同向变化 ±0.10 GV 时，0.316–1.0 GeV(/n) 内 P+ 最大变化 {low_p["proton"]:.3f}%，ALPH 为 {low_p["alpha"]:.3f}%。改用 [Bisschoff 等（2019）](https://doi.org/10.3847/1538-4357/ab1e4a)的 He、C、O 解析式及 [Vos 与 Potgieter（2015）](https://doi.org/10.1088/0004-637X/815/2/119)的 p 解析式分别重拟合，相应结果为 {alt_p["proton"]:.3f}% 和 {alt_p["alpha"]:.3f}%。五种 A/Z=2 重核改用各自的 O_scaled 拟合结果补全低能时，ALPH 最多变化 {low.loc[low.scenario == "O_group_individual_fit","max_abs_pct"].max():.3f}%。详见 `sensitivity_lowE_modulation.csv`。

### 2. 氧调制比

各组采数均从 {FIRST_DAY} 起。以两套分箱边界的并集比较同刚度下的多年平均谱与参考氧谱，区间止于 60.3 GV，Fe 从 2.65 GV 开始。斜率差为 Δln(元素/O) / Δln R。前五种元素换成自身 LIS 的双时期 FFA 比，Fe 则用氧比作反向对照。末两列为在从最低补点到过渡终点的网格上，相对主版的最大绝对变化。

| 元素 | 采数截止 | 参考期 φ [GV] | 元素/O | 斜率差 | 元素变化 | ALPH 变化 |
|---|---|---:|---:|---:|---:|---:|
{chr(10).join(heavy_rows)}

**区分年度调制和方法差异。** 下表取 S、Ca 的观测起点。前两个百分数分别以对应的多年平均为分母，末列用氧比法给出的 2014 年估算作分母。两种方法都预示低刚度通量下降。自身 FFA 给出的降幅较小，因此末列为正。

| 元素 | 锚点 [GV] | 自身 FFA 相对多年平均 | 氧比相对参考期 | 自身 FFA 相对氧比法 |
|---|---:|---:|---:|---:|
{chr(10).join(edge_rows)}

`sensitivity_oxygen_ratio.csv` 的 `self_FFA_vs_avg_pct` 和 `O_vs_ref_pct` 对应前两项，`component_change_pct` 为替代方法相对主计算的变化。起测点以下通过 `edge_anchor=True` 标明沿用起测点的调制因子，`factor_R_GV` 给出取值刚度。图 02 右上图保留实测氧比在高刚度端接近 1 时的小幅波动。

五种 A/Z=2 重核同时改用自身 FFA 比时，ALPH 最多改变 {z_change:.3f}%。Fe 单独扫描 2014 调制势 ±0.10 GV 时，含观测区调制比在内的 ALPH 最大变化为 {fe_change:.3f}%。Ca 的单元素差异较大，反映低能拟合与参考期近似的敏感性。上述值表示不同估算方法之间的差异。详见 `oxygen_shape_check.csv` 与 `sensitivity_oxygen_ratio.csv`。

### 3. 高能衔接

| 通道 | 方案 | 相对主版最大差 | 接点右斜率减左斜率 | 两个高刚度箱最大积分偏差 |
|---|---|---:|---:|---:|
{chr(10).join(matching_rows)}

最后一列使用 48.5–69.7 和 69.7–100 GV 两箱。P+ 对照 AMS 质子，ALPH 按 He 刚度界限换到 Tₙ 后，对照十种成分混合前连续积分的 A/4 加权和。`sensitivity_100GV_matching.csv` 另外记录 He 分摊对照。宽过渡减小了接点斜率跳变，同时增大了最末箱的积分偏差。

![三项敏感性检查](diagnostics_sensitivity.png)

## 复现与校验

在仓库根目录或独立复算包的解压目录运行下列命令。发布版的参考环境为 Python 3.12.3、NumPy 2.5.4、SciPy 1.18.1、pandas 3.0.6、Matplotlib 3.11.2。复算直接读取冻结的 `data/raw/boschini2020_lis.json` 和 `data/raw/boschini2021_fe_lis.json`，无需联网。仅在重新提取时才需要 pypdf 和原始论文。将 arXiv:2006.01337v3 的 PDF 路径传给 `scripts/extract_boschini_lis.py`，提取 Fe 更新表时改传 arXiv:2101.12735v2 的 PDF 并加 `--iron-2021`。脚本会核对 PDF 哈希。

```bash
python scripts/test_honda_2014_primary.py -v
python scripts/build_honda_2014_primary.py
python scripts/build_honda_2014_primary.py --verify
```

生成器先校验 `scripts/honda_2014_inputs.sha256`，在临时目录完成计算和读回检查。验收失败则不替换现有文件。输出写入 `outputs/honda_2014_primary/`，同级的两个 ZIP 分别用于审核接入和离线复算。`--verify` 比较重新生成的全部数据和文本文件的 SHA256，要求两张 `.d`、所有 CSV、`SHA256SUMS`、`input_SHA256SUMS` 与 `README.md` 逐字节一致。两张 PNG 因系统字体差异只检查存在、非空及文件头，跨平台不比较图片字节。

两张正式输入表的 SHA256 校验码也保存在根目录的 `SHA256SUMS` 中。

```text
{hashes}
```
"""
    (folder / "README.md").write_text(text, encoding="utf-8", newline="\n")
