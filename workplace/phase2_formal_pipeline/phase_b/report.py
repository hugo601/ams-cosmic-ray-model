"""Assemble the quantitative WP4/WP5 report and the conditional error budget."""
import json

import numpy as np
import pandas as pd

from cascade_study import FULL, Response
from primary import AUX, GROUPS, AnnualPrimary, write_table
from .ams_uncertainty import TOTAL_REL_COLUMNS
from .transport import FIG, OUT, POINTS, ROOT, YEAR

NAMES = {"mu":"μ", "numu":"νμ", "nue":"νe"}
SAMPLE_NAMES = {"representative_noon":"代表日正午", "daily_noon":"逐日平均正午",
                "daily_midnight":"逐日平均午夜","mean_3h_flux":"8 时次通量平均",
                "mean_3h_density":"8 时次剖面平均后求解"}


def read(name):
    return pd.read_csv(OUT/(name+".csv"),float_precision="round_trip")


def heavy_extrapolation(response):
    """Hold measured auxiliary bins fixed to avoid overlap with the AMS budget."""
    primary = AnnualPrimary(YEAR)
    reference = response.solve(lambda e:primary.nucleon_flux(e,FULL))

    def apply(en, scenario):
        output = np.array(primary.nucleon_flux(en,FULL))
        for name in (*AUX,*GROUPS):
            mask = (en >= primary.curves[name].nucleus.energy_per_nucleon(60.3) if name in AUX
                    else np.ones(len(en), dtype=bool))
            output[:,mask] += (np.array(primary.nucleon_flux(en[mask],name,scenario)) -
                                primary.nucleon_flux(en[mask],name))
        return output

    low,high = (response.solve(lambda en:apply(en,s)) for s in ("low","high"))
    return response.table(YEAR,{"heavy_low_rel_pct":100*(low/reference-1.),
                                "heavy_high_rel_pct":100*(high/reference-1.)})


def budget():
    response = Response()
    target = response.kinetic[[np.argmin(abs(response.kinetic-x)) for x in POINTS]]
    absolute = read("ams_flux_uncertainty").query("composition == 'full' and year == 2017")
    selection = (absolute[absolute.kinetic_GeV.isin(target)]
                 .merge(heavy_extrapolation(response),on=["year","channel","kinetic_GeV"],validate="one_to_one"))
    scenarios = selection[list(TOTAL_REL_COLUMNS)]
    selection["ams_lower_rel_pct"] = scenarios.min(axis=1)
    selection["ams_segment_correlated_rel_pct"] = selection.sigma_total_correlated_td_segment_correlated_rel_pct
    selection["ams_upper_rel_pct"] = scenarios.max(axis=1)
    hadronic = read("hadronic_key").query("composition == 'full'").pivot(
        index=["channel","kinetic_GeV"],columns="model",values="vs_sibyll_pct").reset_index()
    selection = selection.merge(hadronic[["channel","kinetic_GeV","EPOSLHC","QGSJETII04"]],
                                on=["channel","kinetic_GeV"],validate="one_to_one")
    sites = read("site_monthly_flux").query("theta_deg == 0").pivot(
        index=["site","month","channel","kinetic_GeV"],columns="method",values="flux")
    sampling = (100*(sites.max(axis=1)-sites.min(axis=1))/sites.mean_3h_flux).rename("atmosphere_sampling_max_pct")
    sampling = sampling.groupby(["channel","kinetic_GeV"]).max().reset_index()
    periods = read("site_sampling_key").query("theta_deg == 0 and method == 'mean_3h_flux'")
    seasonal = periods.groupby(["channel","kinetic_GeV"]).annual_range_pct.max().rename("climate_cycle_max_pct").reset_index()
    selection = selection.merge(sampling,on=["channel","kinetic_GeV"],validate="one_to_one").merge(
        seasonal,on=["channel","kinetic_GeV"],validate="one_to_one")
    era = json.loads((OUT/"era5_checks.json").read_text())
    selection["ERA5_vs_NRLMSISE_max_abs_pct"] = np.nan
    if era["status"] == "real_ERA5_compared":
        compare = read("era5_vs_msis").query("theta_deg == 0")
        series = compare.groupby(["channel","kinetic_GeV"]).era5_vs_msis_pct.apply(lambda s:s.abs().max())
        selection["ERA5_vs_NRLMSISE_max_abs_pct"] = [series.get((x.channel,x.kinetic_GeV),np.nan)
                                                   for x in selection.itertuples()]
    selection["Honda_high_primary_vs_AMS7yr_pct"] = np.nan
    library = OUT/"primary_catalog/honda_group"
    primary_checks = json.loads((OUT/"primary_checks.json").read_text())
    if primary_checks["honda_group"]["status"] == "external_configured":
        high = pd.read_csv(library/"cascade.csv",float_precision="round_trip").query("year == 2017 and composition == 'full'")
        honda = high.set_index(["channel","kinetic_GeV"]).vs_ams7yr_h3a_pct
        selection["Honda_high_primary_vs_AMS7yr_pct"] = [honda.loc[x.channel,x.kinetic_GeV] for x in selection.itertuples()]
    return selection.sort_values(["channel","kinetic_GeV"])


def fmt(number):
    return "待输入" if pd.isna(number) else f"{number:.3f}"


def main():
    sampling = read("site_sampling_key")
    seasonal = read("site_shape_column")
    budget_data = budget()
    write_table(budget_data,OUT/"error_budget.csv")
    ratios = read("ams_ratio_uncertainty").query("composition == 'full'")
    key_points = budget_data.kinetic_GeV.unique()
    ratio_key = ratios[ratios.kinetic_GeV.isin(key_points)].assign(
        change_pct=lambda table:100*(table.ratio-1.),
        sigma_change_correlated_td_pp=lambda table:100*table.sigma_total_correlated_td,
        abs_change_over_sigma_correlated_td=lambda table:abs(table.ratio-1.)/table.sigma_total_correlated_td)
    write_table(ratio_key,OUT/"ams_ratio_key.csv")
    low, mid = key_points[:2]
    target = sampling.query("site == 'JUNO' and theta_deg == 0 and channel == 'mu' and kinetic_GeV == @low")
    onset = target.set_index("method").july_vs_jan_pct
    noon, daymean = onset["representative_noon"],onset["mean_3h_flux"]
    stable = (np.sign(onset) == np.sign(noon)).all()
    timing = read("juno_month_start_audit").set_index(["month","sample"])
    january = timing.loc[1]
    july = timing.loc[7]
    jan_first,jan_mean = (january.loc[key] for key in ("month_name","monthly_mean_noon"))
    jul_first,jul_mean = (july.loc[key] for key in ("month_name","monthly_mean_noon"))
    january_column = january.loc["monthly_shape_at_day1_column"]
    ratio_january_column = 100*(jul_mean.flux/january_column.flux-1.)
    mu_ratio = ratio_key.query("year == 2014 and channel == 'mu'").sort_values("kinetic_GeV")
    mid_ratio = mu_ratio[mu_ratio.kinetic_GeV == mid].iloc[0]
    mid_flux = budget_data[(budget_data.kinetic_GeV == mid) & (budget_data.channel == "mu")].iloc[0]
    files = [json.loads((OUT/(name+"_checks.json")).read_text()) for name in ("site","hadronic","era5","honda")]
    site, hadron, era, honda = files
    archived = pd.read_csv(ROOT/"workplace/p_he_site_atmosphere/results/baseline_ratios.csv",float_precision="round_trip")
    old = archived[archived.secondary_kinetic_GeV >= 28.]
    small = old.p_he_change_vs_2017_pct.abs().max()
    lines = ["# Phase B · 大气采样、测量误差与高能输入", "",
        f"JUNO 垂直 {low:.3f} GeV 缪子的七月/一月差异，月初正午为 {noon:+.4f}%，逐日正午剖面平均为 {onset['daily_noon']:+.4f}%，8 时次通量平均为 {daymean:+.4f}%。"
        + ("所测试的采样策略给出同一符号。" if stable else "所测试的采样策略出现符号反转。")
        + f"五种策略跨越 {onset.min():+.4f}% 至 {onset.max():+.4f}%。这一对照使用固定空间天气的气候学大气。", "",
        "## WP4 · 两个站点的大气时间采样", "",
        "初级输入固定为 2017 年共同观测日 p+He，天顶角为 0°、30°、60°，观测高度为海平面。NRLMSISE-00 使用固定 F10.7/F10.7A=150 和 Ap=4。一种方法以原先每月代表日的正午剖面求解。逐日方案按本地日历日平均每个月的同一地方太阳时密度，分别用正午和午夜的月均剖面求解。8 时次通量方案对 0、3、6、9、12、15、18、21 时各自的月均剖面求解再平均通量。先平均八个密度剖面后再求解构成额外的非线性对照。", "",
        f"MCEq 1.4.2 的 MSIS00Atmosphere 在这里按月名映射到月初。一月和七月的 DOY 分别为 {jan_first.day_of_year:.0f} 和 {jul_first.day_of_year:.0f}。把月初采样画在对应的月平均位置时，采样比月中早约半个月，季节曲线看起来滞后。JUNO 一月正午柱深由 1 日的 {jan_first.column_g_cm2:.2f} 增至 15 日的 {january.loc['day_15','column_g_cm2']:.2f} 和月末的 {january.loc['last_day','column_g_cm2']:.2f} g/cm²。月均正午剖面为 {jan_mean.column_g_cm2:.2f} g/cm²，比 1 日厚 {-jan_first.column_minus_monthly_g_cm2:.2f} g/cm²。七月 1 日至月底只从 {jul_first.column_g_cm2:.2f} 变到 {july.loc['last_day','column_g_cm2']:.2f} g/cm²。", "",
        f"相对逐日正午平均剖面，月初采样把一月的 {low:.3f} GeV 缪子通量抬高 {jan_first.flux_vs_monthly_noon_pct:+.3f}%，七月只变 {jul_first.flux_vs_monthly_noon_pct:+.3f}%。把一月月均剖形固定，只将柱深改为一月 1 日的值，通量即增加 {january_column.flux_vs_monthly_noon_pct:.3f}%，并令七月月均相对一月的变化变为 {ratio_january_column:+.3f}%。这个柱深控制单独就能翻转符号。使用两个月的逐日正午均值时为 {onset['daily_noon']:+.4f}%。[代表日与柱深控制数表](juno_month_start_audit.csv)", "",
        "七月/一月通量比用一月作分母，全年峰谷幅以各方案的四月通量作分母。以下为垂直方向。三角度、三通道和全部能点保留在数表。", "",
        "| 站点和通道 | 次级动能 GeV | 策略 | 七月/一月 −1（%） | 年内峰谷幅（%） |",
        "|---|---:|---|---:|---:|"]
    view = sampling.query("theta_deg == 0 and channel == 'mu' and kinetic_GeV in [@low,@mid]")
    for row in view.sort_values(["site","kinetic_GeV","method"]).itertuples():
        lines.append(f"| {row.site} μ | {row.kinetic_GeV:.3f} | {SAMPLE_NAMES[row.method]} | {row.july_vs_jan_pct:+.4f} | {row.annual_range_pct:.4f} |")
    lines.extend(["", "将一月和七月逐日正午均值剖面分解为归一化密度分布与相应角度的地面斜柱深。形状控制统一到按天加权的全年平均斜柱深。柱深控制用同一全年归一化剖形，再分别缩放到该月柱深。三种方案都在自身的精确地面记录解。下表的独立份额以自然剖面一月通量作共同分母。", "",
        "| 站点 | 天顶角 | 0.891 GeV 缪子总变化 % | 剖形份额 pp | 柱深份额 pp | 残差 pp |",
        "|---|---:|---:|---:|---:|---:|"])
    for r in seasonal.query("kinetic_GeV == @low and channel == 'mu'").sort_values(["site","theta_deg"]).itertuples():
        lines.append(f"| {r.site} | {r.theta_deg:g}° | {r.both_july_vs_jan_pct:+.4f} | {r.shape_only_pp_of_unmodified_jan:+.4f} | {r.column_only_pp_of_unmodified_jan:+.4f} | {r.interaction_pp:+.4f} |")
    lines.extend(["", f"原代表日全部 {2*3*12*3*30:,} 行复现到最大相对差 {site['archived_replay_max_relative']:.2e}。地面斜柱深由当期密度积分得到，int_grid 只设定记录位置。这些结果属于气候学纯大气受控比较。地磁截止、实际海拔和地下覆盖层留待站点绝对通量模型。", "",
        f"ERA5 转换通过合成湿空气剖面和前向注入检验，柱深相对误差 {era['synthetic_column_relative_error']:.2e}。"
        + ("站点观测的气压层文件待提供。两站实际再分析对照待计算。"
           if era["status"] == "awaiting_observational_ERA5" else f"已对照 {era['timestamps']} 个站点-时间样本。"), "",
        "[全部月均通量](site_monthly_flux.csv) · [8 时次独立通量](site_solar_time_flux.csv) · [剖形和柱深拆解](site_shape_column.csv) · [两站采样图](../../figures/phase_b/site_atmosphere_sampling.png) · [ERA5 下载规格](../../phase_b/README.md#era5-下载规格)", "",
        "## WP5 · AMS 误差、强子模型和不确定度预算", "",
        "以原生级联响应传播测量箱归一误差。逐箱斜率固定，最后一箱的误差随尾部归一传播。日表的总系统已含 TD，先由原始误差列分解出 TI。较低刚度的 TI 和宽谱总系统均跨年共享，不同元素独立。所用 AMS 表提供逐箱误差，缺少本传播所需的箱间协方差矩阵，因此比较三种刚度相关情景。[AMS 日质子](https://doi.org/10.1103/PhysRevLett.127.271102) · [AMS 日氦](https://ams02.space/publications/202201/) · [AMS 七年宽谱](https://ams02.space/publications/202102/) · [AMS Bartels 多元素谱](https://ams02.space/publications/202403/)", "",
        "- **逐箱独立**。TI 和宽谱总系统在刚度箱之间独立。",
        "- **分段全相关**。同一元素的 TI 在其年度谱各箱同向变化，宽谱总系统在其宽谱各箱同向变化，两段分别扰动。",
        "- **全能区联合相关**。同一元素的年度谱 TI 和宽谱系统项共用同一个扰动。", "",
        "独立 TD 情景按源时段和刚度箱独立，保留相邻自然年共用同一 Bartels 旋转的源协方差。相关 TD 情景用每元素每年一个扰动，年内各源日期和刚度箱同向，跨年独立。年际比先对共享的 TI 与宽谱误差响应作差，再把各独立项平方相加。全组传播 p、He、C、O、Li、Be、B、N 的测量误差。辅助元素的高能代理和 Z>8 13 种 AMS 重元素（中间质量组 F–Ca 与铁组 Fe）的发表总误差包络另作重核情景控制。", "",
        f"强子对照固定美国标准大气、海平面垂直方向和 2017 初级。三种组成均实跑。在图中，实线用与预算一致的全组组成，阴影覆盖三种组成。组成选择使相对 SIBYLL 2.3d 的强子差最多改变 {hadron['model_change_composition_span_max_pp']:.3f} 个百分点。原生前向重复核对的最大相对误差为 {hadron['max_reduced_vs_native_forward_relative']:.2e}。", "",
        "下表的 AMS 下界和上界取三种刚度相关与两种 TD 组合的最小和最大值。在这四个能点，最小值来自逐箱独立、TD 独立，最大值来自全能区联合相关、年内相关 TD。中间列是分段全相关、年内相关 TD。全能区图也使用六种情景的实际包络，保留带符号级联响应引起的极小曲线交叉。重核项变动 Li/Be/B/N 的代理高能段和 13 种 AMS 重元素的统计+系统包络。大气采样和季节幅度用两站垂直 p+He 通量。各系统项按对应控制值归一。", "",
        "| 通道 | GeV | AMS 下界 / 分段 / 上界 % | 重核外推情景 % | EPOS / QGSJET % | 采样 / 季节 % | Honda 高能 % | ERA5 % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for r in budget_data.itertuples():
        lines.append(f"| {NAMES[r.channel]} | {r.kinetic_GeV:.3f} | {r.ams_lower_rel_pct:.3f} / "
                     f"{r.ams_segment_correlated_rel_pct:.3f} / {r.ams_upper_rel_pct:.3f} | {r.heavy_low_rel_pct:+.3f} 至 {r.heavy_high_rel_pct:+.3f} | "
                     f"{r.EPOSLHC:+.3f} / {r.QGSJETII04:+.3f} | {r.atmosphere_sampling_max_pct:.3f} / "
                     f"{r.climate_cycle_max_pct:.3f} | {fmt(r.Honda_high_primary_vs_AMS7yr_pct)} | {fmt(r.ERA5_vs_NRLMSISE_max_abs_pct)} |")
    lines.extend(["",
        f"单独比较刚度相关性的影响时，可固定 TD 为独立。2017 年 {mid:.3f} GeV 全组缪子的合成误差，在逐箱独立、分段全相关、全能区联合相关三种情景下依次为 {mid_flux.sigma_total_independent_td_rel_pct:.3f}%、{mid_flux.sigma_total_independent_td_segment_correlated_rel_pct:.3f}% 和 {mid_flux.sigma_total_independent_td_joint_correlated_rel_pct:.3f}%。", "",
        "### 2014/2017 全组缪子比值", "",
        "将比值的 1σ 乘以 100 得到变化量的百分点误差。此处固定 TI 和宽谱系统为逐箱独立，以显示 TD 时间相关假设的影响。", "",
        "| 缪子 GeV | 2014 相对 2017 的变化 % | 独立 TD 误差 pp | 年内相关 TD 误差 pp | 变化绝对值 / 年内相关 TD 情景的 1σ |",
        "|---:|---:|---:|---:|---:|"])
    for r in mu_ratio.itertuples():
        lines.append(f"| {r.kinetic_GeV:.3f} | {r.change_pct:+.4f} | {100*r.sigma_total_independent_td:.4f} | "
                     f"{r.sigma_change_correlated_td_pp:.4f} | {r.abs_change_over_sigma_correlated_td:.2f} |")
    lines.extend(["",
        f"8.913 GeV 的变化为 {mid_ratio.change_pct:+.3f}%，小于年内相关、跨年独立 TD 情景的合成误差 {mid_ratio.sigma_change_correlated_td_pp:.3f} 个百分点，幅度约为 {mid_ratio.abs_change_over_sigma_correlated_td:.2f}σ。旧 p+He 标准大气基线在 28 GeV 以上、对 2017 的最大年际差为 {small:.4f}%，依赖当前固定高能参考谱。绝对通量预算和年际变化检验使用各自的误差传播结果。", "",
        "[误差预算全列](error_budget.csv) · [绝对通量误差](ams_flux_uncertainty.csv) · [年际比误差](ams_ratio_key.csv) · [AMS 误差曲线](../../figures/phase_b/ams_uncertainty.png) · [强子模型曲线](../../figures/phase_b/hadronic_comparison.png)", "",
        "## WP2 与 Honda 基准的输入状态", "",
        "2011–2019 年 ams7yr_h3a 主档案已生成。五质量组和逐元素模式均经过合成表测试。高侧替换整个对应分区，输出逐组接缝与同网格对照。正式组内文件和原始文件规范需要随输入确认。", "",
        f"公开 HKKM2014 的两站 solmin/solmax 共 {len(honda['public_inputs_sha256'])} 份表已按方向、单位和能量范围对齐。组内同输入比对状态为"
        + ("待组内输出。" if honda["status"] == "awaiting_group_same_input_output" else f"已匹配 {honda['external_rows']} 行。"), "",
        "公开对照的低能端，MCEq 未施加地磁截止，低刚度初级保留了更多，是通量偏高的主要物理解释。两套计算的初级谱、地磁和模型设置同时有差别，截止的独立贡献待同输入控制。[HKKM 计算与地磁设置](https://doi.org/10.1103/PhysRevD.92.023004) · [公开对照图](../../figures/phase_b/hkkm2014_context.png)", "",
        "[年度谱库与元信息](primary_catalog/ams7yr_h3a/manifest.json) · [公开 HKKM2014 对照](hkkm2014_aligned.csv) · [复算与组内接口](../../phase_b/README.md)", ""])
    (OUT/"report.md").write_text("\n".join(lines),encoding="utf-8")


if __name__ == "__main__":
    main()
