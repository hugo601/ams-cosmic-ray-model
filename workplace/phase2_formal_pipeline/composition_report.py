"""Write the Phase A composition report from the generated tables."""

import json
from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
NAMES = {"mu": "μ⁺ + μ⁻", "numu": "νμ + 反νμ", "nue": "νe + 反νe"}


def write_report():
    def read(name):
        return pd.read_csv(RESULTS / (name + ".csv"), float_precision="round_trip")
    checks = json.loads((RESULTS / "cascade_checks.json").read_text())
    direct = json.loads((RESULTS / "endpoint_checks.json").read_text())
    method = checks["adopted_reconstruction"]
    keys = read("composition_key_2017")
    e = set(keys.kinetic_GeV)
    decomposition = read("composition_decomposition").query(
        "year == 2017 and channel == 'mu' and composition == 'full' and reconstruction == @method"
    )
    decomp_rows = decomposition[decomposition.kinetic_GeV.isin(e)].itertuples()
    contributions = read("heavy_flux_contributions").query("year == 2017 and channel == 'mu'")
    budgets = contributions[contributions.kinetic_GeV.isin(e)]
    endpoints = read("endpoint_key_2017")
    high = read("composition_flux").query("year == 2017 and reconstruction == @method and kinetic_GeV >= 100")
    high_effect = high.full_central_vs_h3a_pct.abs().max()
    mu = keys.query("channel == 'mu' and kinetic_GeV > 1").sort_values("kinetic_GeV")
    light = mu[["channel","kinetic_GeV"]].merge(read("light_spectrum_regions"), on=["channel","kinetic_GeV"])
    bounds = read("isotope_sensitivity").query("species == 'LiBeBN_mixture'")
    be7 = read("isotope_sensitivity").query("species == 'beryllium' and alternate_A == 7")
    isotope_rows = []
    for threshold, table in bounds.groupby("cutoff_GeV_n"):
        low = table.query("0.1 <= kinetic_GeV <= 3")
        interval = table[["lower_vs_default_pct","upper_vs_default_pct"]].abs().to_numpy().max()
        low_limit = low[["lower_vs_default_pct","upper_vs_default_pct"]].abs().to_numpy().max()
        be_limit = be7[be7.cutoff_GeV_n == threshold].upper_vs_default_pct.abs().max()
        isotope_rows.append(f"初级截断 {threshold:g} GeV/n 时，四元素组合对三通道总通量的最大影响为 {interval:.3f}%（全次级网格）和 {low_limit:.3f}%（0.1–3 GeV）。单独将 ⁹Be 全换为 ⁷Be 的全网格最大影响为 {be_limit:.3f}%。")
    primary_doc = HERE / "primary_spectra.md"
    before, rest = primary_doc.read_text(encoding="utf-8").split("<!-- isotope-estimates -->")
    _, after = rest.split("<!-- /isotope-estimates -->")
    primary_doc.write_text(before + "<!-- isotope-estimates -->\n" + "\n".join(isotope_rows) +
                           "\n<!-- /isotope-estimates -->" + after, encoding="utf-8")
    principal = read("published_group_crosscheck").query("subset == 'Ne+Mg+Si+Fe' and channel == 'mu' and kinetic_GeV > 1").sort_values("kinetic_GeV")
    parts = [
        "# 2017 年初级成分与标准大气中的次级轻子", "",
        f"次级动能超过 100 GeV 后，补齐重核的中心情景与 H3a 全成分几乎收敛，三个通道在已算节点上的最大绝对差为 {high_effect:.3f}%。8.913 和 28.184 GeV 的缪子偏差都受 H3a 在较低初级刚度下的 p/He 贡献偏低影响。按级联响应加权，AMS 与 H3a 的轻成分差中，100 GV 以下分别贡献 {light.iloc[0].below_100_GV_pp:+.3f}、{light.iloc[1].below_100_GV_pp:+.3f} 个百分点，100 GV 及以上分别贡献 {light.iloc[0].above_100_GV_pp:+.3f}、{light.iloc[1].above_100_GV_pp:+.3f} 个百分点。前一能点以低刚度差为主，后一能点的两段贡献接近。所有百分数以同能量、同通道的 H3a 全成分通量为分母。[初级轻成分分能区贡献](results/light_spectrum_regions.csv)",
        "",
        f"主方案已直接采用 13 种 AMS-02 官方发表重元素时间平均谱（F–Ca 归入中间质量组、Fe 归入铁组，低于 60.3 GV 按各年氧核调制比缩放，高于各自上限接匹配 H3a 尾形）替换历史 H3a 质量组。若在共同支持区间（原生初级能量上限 {principal.iloc[0].last_injected_GeV_n:.1f} GeV/n）内退回历史 H3a 质量组对照（以 Ne、Mg、Si、Fe 四主力元素计），两处缪子相对 H3a 的差异将变为 {principal.iloc[0].historical_group_2017_vs_unrestricted_h3a_pct:+.3f}% 和 {principal.iloc[1].historical_group_2017_vs_unrestricted_h3a_pct:+.3f}%。[四元素和十三元素相对历史质量组的共同支持对照](results/published_group_crosscheck.csv)",
        "", "## 三通道对照", "",
        "|次级|动能 (GeV)|仅 p (%)|p+He (%)|加 C、O (%)|全组中心 (%)|全组低至高情景 (%)|",
        "|---|---:|---:|---:|---:|---:|---:|"
    ]
    for r in keys.itertuples():
        parts.append(f"|{NAMES[r.channel]}|{r.kinetic_GeV:.3f}|{r.p_vs_h3a_pct:+.3f}|"
                     f"{r.p_he_vs_h3a_pct:+.3f}|{r.p_he_co_vs_h3a_pct:+.3f}|"
                     f"{r.full_central_vs_h3a_pct:+.3f}|{r.full_low_vs_h3a_pct:+.3f} 至 {r.full_high_vs_h3a_pct:+.3f}|")
    parts.extend(["", "![2017 年三个通道相对 H3a 的差异](figures/composition_2017.png)", "",
        "标准大气为 CORSIKA/BK_USStd，强子模型为 SIBYLL 2.3d，天顶角 0°、海拔 0 m。通量表以 cm⁻² s⁻¹ sr⁻¹ GeV⁻¹ 为单位，能量是次级粒子的动能。p、He 输入取该自然年二者的共同观测日。C、O 等较重核素取所属 Bartels 周期与自然年重叠的代表日，各成分的实际采样见年度覆盖表。全组低、高情景描述成分输入的条件范围，不能赋予统计覆盖概率。",
        "", "## 逐成分分解", "",
        "各项按 H3a 全成分通量归一，单位为百分点。将相同 p、He 成分的 AMS 与 H3a 通量相减，得到轻成分谱形差。再扣除 H3a 自身全部重核，加回实验方案中的 C、O 和其余组分，即得全组中心与 H3a 的差。", "",
        "|缪子动能 (GeV)|轻成分谱形差|扣除 H3a 重群|加回 C、O|加回其余组分|总差|",
        "|---:|---:|---:|---:|---:|---:|"])
    for r in decomp_rows:
        parts.append(f"|{r.kinetic_GeV:.3f}|{r.light_spectra_difference_pp:+.3f}|"
                     f"{r.h3a_heavy_reference_removed_pp:+.3f}|{r.added_co_pp:+.3f}|"
                     f"{r.added_extra_pp:+.3f}|{r.total_vs_h3a_pct:+.3f}|")
    parts.extend(["", "p、He 谱形差同时包含太阳调制、测量时间窗和高能参考谱的差别。H3a 重群用代表核编码，每项只保证在所定义的质量组中可加。两侧共用同一套级联矩阵，强子产额等物理模型误差及单独的太阳调制份额均无法由这组数据反演。", "",
        "### 其余组分的缪子贡献", "",
        "每格为该成分的中心值及低、高情景范围，单位为 H3a 全成分缪子通量的百分点。给定 O 谱的条件下，辅助轻核在 60.3 GV 以下采用各自年度表、以上按实测比值与替代延伸方案估计区间；中间质量组（AMS 12 元素 F–Ca）与铁组（AMS Fe）采用官方发表重元素谱加氧调制比，低、高情景为各自发表的统计与系统合成误差包络。", "",
        "|组分|0.891 GeV|8.913 GeV|28.184 GeV|", "|---|---:|---:|---:|"])
    for s, label in (("lithium","Li"),("beryllium","Be"),("boron","B"),("nitrogen","N"),
                     ("intermediate","中间质量组 (AMS F–Ca)"),("iron","铁组 (AMS Fe)")):
        cells = [f"{r.central_pp_of_h3a_all:.3f} [{r.low_pp_of_h3a_all:.3f}, {r.high_pp_of_h3a_all:.3f}]"
                 for r in budgets[budgets.species == s].sort_values("kinetic_GeV").itertuples()]
        parts.append("|" + "|".join([label, *cells]) + "|")
    parts.extend(["", "## 地面记录位置的独立前向控制", "",
        f"MCEq 默认最后一个欧拉步到达 {direct['recorded_depth_g_cm2']['default']:.6f} g/cm²。对四组相同输入各重做一次前向积分，设置 `int_grid=[max_X]` 并读出 `grid_idx=0`，记录位置为 {direct['recorded_depth_g_cm2']['exact']:.6f} g/cm²。两次运行使用同一个大气剖面与地面柱深。下表给出相对各自 H3a 的差值在改变记录位置后移动了多少个百分点。", "",
        "|次级|动能 (GeV)|p+He|加 C、O|全组中心|", "|---|---:|---:|---:|---:|"])
    for (channel, energy), g in endpoints.groupby(["channel", "kinetic_GeV"], sort=False):
        changes = g.set_index("composition").exact_minus_default_contrast_pp
        parts.append(f"|{NAMES[channel]}|{energy:.3f}|{changes['p_he']:+.6f}|"
                     f"{changes['p_he_co']:+.6f}|{changes['full']:+.6f}|")
    parts.extend(["", f"三个关键能点中，上述记录位置选择最多改变比较值 {direct['max_abs_contrast_change_key_points_pp']:.6f} 个百分点。逐项注入得到的最大叠加闭合残差是 {checks['max_decomposition_closure_pp']:.2e} 个百分点。前者检验一个具体数值约定，后者检验线性实现。其余输运模型的不确定度须另行比较。",
        "", "九年全部网格值见 [绝对通量与相对差](results/composition_flux.csv)、[组分分解](results/composition_decomposition.csv) 和 [逐组分贡献](results/heavy_flux_contributions.csv)。地面前向对照与正、伴随计算检查见 [端点对照](results/endpoint_control.csv) 和 [响应检查](results/cascade_response_checks.json)。"])
    target = HERE / "composition_report.md"
    tmp = target.with_suffix(".md.tmp")
    tmp.write_text("\n".join(parts) + "\n", encoding="utf-8")
    tmp.replace(target)


if __name__ == "__main__":
    write_report()
