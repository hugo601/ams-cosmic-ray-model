"""Render the Phase A diagnostics from their full-precision CSV products."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CHANNELS = {"mu": "μ", "numu": "νμ", "nue": "νe"}
ELEMENTS = {"proton": "p", "helium": "He", "carbon": "C", "oxygen": "O",
            "lithium": "Li", "beryllium": "Be", "boron": "B", "nitrogen": "N"}


def peak(frame, column):
    return frame.loc[frame[column].abs().idxmax()]


def cutoff_floor(frame, threshold):
    """Lowest sampled kinetic energy above which every sampled year passes."""
    maxima = frame.groupby("kinetic_GeV").lowered_vs_default_pct.apply(lambda s: s.abs().max()).sort_index()
    tail_max = maxima.iloc[::-1].cummax().iloc[::-1]
    ok = tail_max[tail_max < threshold]
    return f"{ok.index[0]:.3f}" if not ok.empty else "超出已算网格"


def figure(tables):
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
    mass = tables[1]
    specs = [(tables[0], "internal_only_vs_independent_pct", "Smooth edges within each data source"),
             (tables[0], "continuous_vs_independent_pct", "Smooth all rigidity joins"),
             (tables[2], "lowered_vs_default_pct", "Lower primary cutoff from 3 to 1 GeV/n"),
             (mass.query("cutoff_GeV_n == 3"), "grid_vs_physical_pct", "Replace nuclear masses | 3 GeV/n"),
             (mass.query("cutoff_GeV_n == 3"), "kinetic_vs_total_aligned_pct", "Align at equal kinetic energy | 3 GeV/n"),
             (mass.query("cutoff_GeV_n == 1"), "kinetic_vs_total_aligned_pct", "Align at equal kinetic energy | 1 GeV/n")]
    for axis, (table, field, title) in zip(axes.flat, specs):
        for channel, color, label in zip(CHANNELS, ["#315fa6", "#c45e24", "#317c62"],
                                         [r"$\mu^+ + \mu^-$",r"$\nu_\mu+\bar\nu_\mu$",r"$\nu_e+\bar\nu_e$"]):
            group = table.loc[table.channel.eq(channel)]
            annual = group.pivot(index="kinetic_GeV",columns="year",values=field).sort_index()
            axis.plot(annual.index, annual[2017], label=label, color=color, lw=1.6)
            axis.fill_between(annual.index, annual.min(axis=1), annual.max(axis=1), color=color, alpha=.15)
        axis.axhline(0, color=".5", lw=.7)
        axis.set(xscale="log", xlabel="Secondary kinetic energy (GeV)", ylabel="Flux difference (%)", title=title)
        axis.legend(fontsize=8)
    fig.suptitle("p + He + C + O | Lines: 2017; bands: 2011–2019 range")
    fig.savefig(HERE / "figures/secondary_method_sensitivities.png", dpi=180)
    plt.close(fig)


def diagnostic_report():
    def read(name):
        return pd.read_csv(RESULTS / (name + ".csv"),float_precision="round_trip")

    m = read("midpoint_decomposition").query("bin == 28").set_index("coordinate")
    e, r = m.loc["total_energy_GeV"], m.loc["rigidity_GV"]
    edges = read("edge_audit")
    areas = read("bin_area_checks")
    reconstruction, mass, cutoff = (read(name) for name in
                                    ("reconstruction_flux","mass_sensitivity","cutoff_sensitivity"))
    tables = [frame.loc[frame.composition.eq("p_he_co")] for frame in (reconstruction,mass,cutoff)]
    reconstruction, mass, cutoff = tables
    for frame in tables:
        if set(frame.year) != set(range(2011,2020)) or set(frame.channel) != set(CHANNELS):
            raise ValueError("WP3 requires all nine years and three channels for p+He+C+O")
    figure(tables)
    row = peak(reconstruction, "continuous_vs_independent_pct")
    limited = edges.loc[edges.reconstruction.eq("independent")]
    worst = peak(limited.loc[limited.edge_kind.eq("internal_bin")],"relative_jump_pct")
    filters = limited.loc[limited.edge_kind.eq("source_join")]
    max_source = peak(filters,"relative_jump_pct")
    area_max = areas[["relative_area_error_R","relative_area_error_EN"]].abs().max().max()
    joined = edges.loc[edges.reconstruction.eq("continuous")]
    steep = joined[(joined.year == 2019) & joined.species.eq("beryllium") & np.isclose(joined.R_GV,60.3)].iloc[0]
    jump_after = joined.relative_jump_pct.abs().max()
    adopted = "连续保积分重构" if abs(row.continuous_vs_independent_pct) > .1 else "逐箱独立幂律"
    response = json.loads((RESULTS/"cascade_response_checks.json").read_text())
    with np.load(RESULTS/"phase_a_response.npz") as native:
        en_grid = native["total_energy_GeV_n"]
        cuts = [en_grid[np.argmin(abs(en_grid-x))] for x in (1., 3.)]
    from primary import NUCLEI
    mass_grid = response["native_grid_average_mass_GeV"]
    mass_deltas = "、".join(f"{ELEMENTS[name]} {1e3*(mass_grid-NUCLEI[name].mass/NUCLEI[name].A):.3f}"
                          for name in ("helium","carbon","oxygen"))
    low_mass = mass[mass.kinetic_GeV.between(.1,3.)]
    low_cutoff = cutoff[cutoff.kinetic_GeV.between(.1,3.)]
    signed = cutoff[(cutoff.channel == "mu") & cutoff.kinetic_GeV.between(1.1,14.2)]
    most_negative = signed.loc[signed.lowered_vs_default_pct.idxmin()]
    loss_control = read("cutoff_loss_control").query("channel == 'mu'")
    on_min = loss_control.on_lowered_pct.min()
    off_min = loss_control.off_lowered_pct.min()
    if (low_mass.empty or low_cutoff.empty or
            not all(np.isfinite(frame.select_dtypes("number")).all().all() for frame in tables)):
        raise ValueError("Missing numeric diagnostics in the low-energy window")

    lines = ["# Phase A 方法学与数值约定诊断", "",
             "三通道分别合计正负缪子、μ 味中微子与反中微子、电子味中微子与反中微子。级联取海平面、垂直、美国标准大气和 SIBYLL2.3D。以下百分比除特别标明外，以各实验自身的控制组为分母。", "",
             "## 1. 第 28 箱的 6.9242% 从哪里来", "",
             f"2017 年质子第 28 箱为 {r.lo:g}–{r.hi:g} GV。旧脚本在总能量 [{e.lo:.6f}, {e.hi:.6f}] GeV 的算术中点 {e.midpoint:.6f} GeV 拟合。样条中点 {e.spline_midpoint_value:.8f} 与表载每 GeV 的箱均值 {e['mean']:.8f} 相差 {e.spline_midpoint_error_pct:+.6f}%。我们用原结点 3、7、15、35 GeV 及相同无权对数最小二乘重拟合，复核了全部 30 箱。", "",
             "| 控制变量 | 总能量 E | 刚度 R |", "|---|---:|---:|",
             f"| 固定同一切线指数 γ | {e.gamma_negative_dlnJ_dlnx:.6f} | {r.gamma_negative_dlnJ_dlnx:.6f} |",
             f"| A 的积分相对 B（%） | {e.fixed_gamma_midpoint_bias_pp:+.6f} | {r.fixed_gamma_midpoint_bias_pp:+.6f} |",
             f"| 换回旧样条真实箱内形状的修正（百分点） | {e.spline_unit_midpoint_shape_minus_powerlaw_pp:+.6f} | {r.spline_unit_midpoint_shape_minus_powerlaw_pp:+.6f} |",
             f"| 保持旧样条形状，中点赋值导致的积分误差（百分点） | {e.exact_midpoint_assignment_pp:+.6f} | {r.exact_midpoint_assignment_pp:+.6f} |",
             f"| 旧样条中点拟合残差折算为积分误差（百分点） | {e.amplitude_residual_on_area_pp:+.6f} | {r.amplitude_residual_on_area_pp:+.6f} |",
             f"| 两项之和（%） | {e.original_spline_area_error_pct:+.6f} | {r.original_spline_area_error_pct:+.6f} |", "",
             "A 与 B 在相同箱内都取 (x/xₘ)⁻ᵞ，γ 取旧曲线在该坐标算术中点的对数切线指数。A 把中点强度设为箱均值，B 把积分设为箱宽乘以箱均值。实际样条为 S，定义 k=〈S〉/S(xₘ)，a=S(xₘ)/〈J〉。总误差为 ka−1=(k−1)+k(a−1)。表中最后两项按这个顺序归因。旧样条在刚度坐标按 Jᵣ=Jₑ·R/E 变换，两坐标给出同一物理面积。对凸谱，Jensen 不等式给出 〈J〉≥J(xₘ)，在整个箱内 J″>0 时严格大于。线性谱取等号，任意形状与拟合残差的符号需逐箱检查。", "",
             "[30 箱双坐标对照](results/midpoint_decomposition.csv) · [曲线和分解图](figures/midpoint_decomposition.png)", "",
             "## 2. 内部箱边、源拼接与连续重构", "",
             f"2011–2019 共验算 {len(areas)//3:,} 个年度成分箱。独立幂律、仅平滑同来源箱边、含源接缝的连续重构在刚度及总能量/核子的独立 96 点 Gauss 积分中，最大相对误差为 {area_max:.2e}。独立法最大内部跳变在 {worst.year} 年 {ELEMENTS[worst.species]} 第 {int(worst.left_bin)}/{int(worst.right_bin)} 箱交界（{worst.R_GV:g} GV），右侧相对左侧为 {worst.relative_jump_pct:+.4f}%。来源切换处最大跳变为 {max_source.year} 年 {ELEMENTS[max_source.species]} 的 {max_source.R_GV:g} GV，达到 {max_source.relative_jump_pct:+.4f}%。", "",
             "| 成分 | 最大内部跳变 %（边界 GV） | 最大源接缝跳变 %（边界 GV） |",
             "|---|---:|---:|"]
    for name in ELEMENTS:
        subset=limited[limited.species.eq(name)]
        inside=peak(subset[subset.edge_kind.eq("internal_bin")],"relative_jump_pct")
        join=peak(subset[subset.edge_kind.eq("source_join")],"relative_jump_pct")
        lines.append(f"| {ELEMENTS[name]} | {inside.relative_jump_pct:+.4f}（{inside.R_GV:g}） | {join.relative_jump_pct:+.4f}（{join.R_GV:g}） |")
    lines.extend(["",
        "连续法先固定所有内部箱边的共同强度，取原左右极限的几何均值。在数据来源切换处取右端高能参考的值。每个箱的幂律乘以一个正的平滑因子，其对数是箱内线性坐标的二次多项式。两端校正与箱内积分三个条件唯一确定该多项式。整段谱的最左和最右值固定，尾部沿用同一归一。仅平滑同来源箱边的控制保留来源转换处原有跳变。斜率在箱边允许有折点。", "",
        f"连续法全部边界最大绝对跳变为 {jump_after:.2e}%。表中 γ=−d ln Jᵣ/d ln R，CSV 包含每个 60.3、100 GV 检查点及末箱/尾部匹配。C/O 在 100 GV 两侧都使用时间平均宽谱。Ne–Si 和 Fe 直接采用模型群谱，不产生年度实测箱边。", "",
        f"连续值和箱积分同时受限时，较大的原始跳变会挤在很窄的箱内消化，产生极端局部斜率。例如 2019 年 Be 在 60.3 GV 左侧的 γ 为 {steep.gamma_left:.2f}，右侧为 {steep.gamma_right:.2f}。这是插值约束的代价，不能作为实测谱指数使用。", "",
        "| 通道 | 只平滑内部箱边的最大通量变化 % | 连同来源接缝的最大变化 % | 后者发生于年份／动能 GeV |",
        "|---|---:|---:|---|"])
    for ch, name in CHANNELS.items():
        sub=reconstruction[reconstruction.channel.eq(ch)]
        local=peak(sub,"internal_only_vs_independent_pct")
        full=peak(sub,"continuous_vs_independent_pct")
        lines.append(f"| {name} | {local.internal_only_vs_independent_pct:+.4f} | {full.continuous_vs_independent_pct:+.4f} | {full.year}／{full.kinetic_GeV:.3f} |")
    lines.extend(["", f"按预置 0.1% 阈值，在 {reconstruction.kinetic_GeV.min():.3f}–{reconstruction.kinetic_GeV.max():.3f} GeV 的原生网格、九年 p+He+C+O 级联上，正式结果采用**{adopted}**。对照只改变初级谱箱内形状。级联响应涵盖整个初级区间，单个次级能点不能定位到唯一初级箱。", "",
        "[全部箱积分](results/bin_area_checks.csv) · [所有边界、左右强度与斜率](results/edge_audit.csv) · [两模型群 10 TeV/n 的左右极限与斜率](results/group_tail_joins.csv) · [每年最差内部箱边](results/worst_internal_edges.csv) · [箱边跳变图](figures/internal_edge_jumps.png) · [次级对照](results/reconstruction_flux.csv)", "",
        "## 3. 核质量约定对低能端的影响", "",
        f"正式基线用物理裸核质量、按相同每核子总能量对齐。第一项控制将 He/C/O 的质量替换为 A×{mass_grid:.6f} GeV，重算刚度反变换、雅可比和尾匹配，质子质量沿用基线。按核子计的质量增量（MeV/n）为 {mass_deltas}。第二项保持各核物理质量，改为每核子动能对齐，查询 Eₙphys = E_MCEq − m_grid + M/A（包括质子），平移的能量微分雅可比等于 1。两项均固定原生级联网格与选入的初级节点。", "",
        "| 初级截断 GeV/n | 通道 | 网格换质量最大差 %（年／GeV） | 动能对齐相对总能量对齐最大差 %（年／GeV） |",
        "|---:|---|---:|---:|"])
    for threshold in (1., 3.):
        for ch, name in CHANNELS.items():
            control = low_mass[(low_mass.channel == ch) & (low_mass.cutoff_GeV_n == threshold)]
            a = peak(control, "grid_vs_physical_pct")
            b = peak(control, "kinetic_vs_total_aligned_pct")
            lines.append(f"| {threshold:g} | {name} | {a.grid_vs_physical_pct:+.5f}（{a.year}／{a.kinetic_GeV:.3f}） | {b.kinetic_vs_total_aligned_pct:+.5f}（{b.year}／{b.kinetic_GeV:.3f}） |")
    lines.extend(["","[质量约定逐点对照](results/mass_sensitivity.csv)","",
        "## 4. 最低初级能量的数值截断", "",
        f"MCEq 使用最接近指定总能量的原生核子点开始注入。3 和 1 GeV/n 的首节点分别为 {cuts[1]:.6f} 和 {cuts[0]:.6f} GeV/n。下调后只计入各核最低实测刚度以上的新增网格贡献。下表给出满足精度要求的最低次级原生动能。自该点至本次最高已算点，全部九年的截断差绝对值均小于给定容忍度。", "",
        "| 通道 | 0.1–3 GeV 最大差 % | 年／动能 GeV | <1% 持续满足的最低动能 GeV | <0.1% 的最低动能 GeV |",
        "|---|---:|---|---:|---:|"])
    for ch, name in CHANNELS.items():
        row=peak(low_cutoff[low_cutoff.channel.eq(ch)],"lowered_vs_default_pct")
        table=cutoff[cutoff.channel.eq(ch)]
        lines.append(f"| {name} | {row.lowered_vs_default_pct:+.5f} | {row.year}／{row.kinetic_GeV:.3f} | {cutoff_floor(table,1.)} | {cutoff_floor(table,.1)} |")
    lines.extend(["",
        "这组下限刻画固定输入覆盖、数值网格、强子模型与大气下的截断灵敏度。所选低能核子若位于某成分首个 AMS 箱以下，该成分没有实测约束。本试验只累计已有输入支持的差分，不能据此推出该能区完整物理误差。","",
        f"约 1.1–14 GeV 的缪子截断差出现微小负值，九年最小值为 {most_negative.lowered_vs_default_pct:+.5f}%（{most_negative.year} 年，{most_negative.kinetic_GeV:.3f} GeV）。2017 年直接前向求解复现 {on_min:+.5f}%，关闭连续能损算子后最小值为 {off_min:+.5g}%。MCEq 1.4.2 的连续能损算子使用带正负系数的高阶能量有限差分，由此产生离散色散，微小负值保留在原始输出中。", "",
        "[截断逐点对照](results/cutoff_sensitivity.csv) · [前向能损开关对照](results/cutoff_loss_control.csv) · [三通道九年敏感性曲线](figures/secondary_method_sensitivities.png)",""])
    (HERE/"diagnostics_summary.md").write_text("\n".join(lines),encoding="utf-8")
