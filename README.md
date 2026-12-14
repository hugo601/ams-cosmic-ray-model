# AMS-02 年度宇宙线谱与大气轻子通量

用 AMS-02 的日通量和 Bartels 轮转周期数据重建 2011–2019 年初级宇宙线谱，计算不同年份和核素组成下的海平面缪子、中微子通量。另有独立入口可生成 2014 年 Honda 模型的质子和等效氦输入。

**只需要现成的表**，可以直接打开 [年度初级谱分箱](workplace/phase2_formal_pipeline/results/primary_bins.csv)、[MCEq 核子输入](workplace/phase2_formal_pipeline/results/phase_b/primary_catalog/ams7yr_h3a/mceq_nucleon_input.csv)、[Honda 质子表](outputs/honda_2014_primary/fams02-solar-max-proton.d) 和 [等效氦表](outputs/honda_2014_primary/fams02-solar-max-alpha.d)。

## 在 Linux 服务器上开始

使用 CPython 3.12，原计算环境为 3.12.3。完整流程还用到 Bash 和 flock。以下命令均在仓库根目录执行。如果服务器使用 python3 指向 3.12，可将第一条 Python 命令中的 python3.12 替换为 python3。

```bash
git clone https://github.com/hugo601/ams-cosmic-ray-model.git
cd ams-cosmic-ray-model
sha256sum -c --quiet inputs.sha256
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirement.txt
.venv/bin/python -m pip check
bash run.sh spectra
```

校验命令成功时没有输出。首次重建应显示 `Primary spectra: 4545 bins; 4 conditional abundance fits`。安装用 [requirement.txt](requirement.txt) 的 9 个固定版本，pip 会补齐间接依赖。原环境的 requirements.lock.txt 只供 Phase A 核对历史文件指纹。

## 选择任务

| 命令 | 计算内容 | 需要 MCEq 数据库 |
| --- | --- | --- |
| `bash run.sh spectra` | 从已整理的 p+He 共同观测日分箱、重核年度表和宽能谱生成年度初级谱 | 否 |
| `bash run.sh honda` | 测试、生成并校验 2014 年 P+ 和按 A/4 合并的 ALPH 表 | 否 |
| `bash run.sh phe` | 从质子和氦核日表重算共同观测日输入，采样到 MCEq 网格 | 是 |
| `bash run.sh phase-a` | 重建初级谱，求解九年标准大气级联并做数值检验 | 是 |
| `bash run.sh phase-b` | 在已完成的 Phase A 上计算站点大气、AMS 误差、强子模型与年度谱库 | 是 |
| `bash run.sh all` | 依次运行 phe、phase-a、phase-b | 是 |

Honda 导出独立运行，生成的 .d 文件供外部 atmnc3 使用。仓库未附带 atmnc3。Honda 导出器对输入做逐文件校验，若修改了初级谱，应先核对差异和版本。

## 准备级联数据库

仓库不跟踪约 276 MiB 的 HDF5 数据库。联网节点只需下载一次，脚本按 [数据库清单](data/mceq_manifest.json) 检查大小和 SHA-256。

```bash
.venv/bin/python scripts/repository/fetch_mceq_database.py
.venv/bin/python scripts/repository/fetch_mceq_database.py --check-only
```

离线计算节点可以共享已准备好的目录，或把同一文件复制到 `data/mceq/mceq_db_lext_dpm193_v142.h5` 后只执行第二条命令。

## 提交计算与核验

在计算节点分配好资源后运行。下面按三个并行进程设置。强子模型对照固定并行三个模型，脚本会把数值库线程数限制为 1。

```bash
export PHASE2_RESPONSE_JOBS=3 PHASE_B_WORKERS=3
bash run.sh all
.venv/bin/python -B workplace/phase2_formal_pipeline/verify_all.py --phase-b
```

程序会写回固定的 results、figures 和部分报告文件。不同作业请使用独立的克隆目录。inputs.sha256 用于首次运行前检查仓库内的基准表，重算后使用上面的验收程序。查看 `git status --short` 可以区分重算改变的已跟踪文件。

| 位置 | 内容 |
| --- | --- |
| [data/raw](data/raw) 和 [data/processed](data/processed) | AMS 测量表、年度表、LIS 参数与 Honda 公开参考表 |
| [p_he_site_atmosphere](workplace/p_he_site_atmosphere) | p+He 年度合成和站点基线。单独重算可以执行 `bash workplace/p_he_site_atmosphere/run_all.sh` |
| [Phase A](workplace/phase2_formal_pipeline/README.md) | 年度谱和标准大气计算，主结果在该目录的 `results/composition_flux.csv` |
| [Phase B](workplace/phase2_formal_pipeline/phase_b/README.md) | 两站计算、误差传播和外部数据格式，报告写入 `workplace/phase2_formal_pipeline/results/phase_b/report.md` |
| [scripts](scripts) | Honda 导出、年度数据处理和数据库维护 |

专题文档中引用的部分图和大表在运行后生成。默认流程复用已整理的核素年度表和协方差。如需重新解析 [AMS 日期附表](references/AMS_nuclei_Bartels_tables.pdf) 并生成 ROOT 图，需另行配置 PyROOT 与 pypdf，再运行 `.venv/bin/python scripts/annual_nuclei_root.py`。该命令会重写年度表。

## 数据来源与计算范围

- [AMS 数据出处和校验值](data/ams_sources.json)记录日表、轮转周期表及 C/O 宽能谱来源。其余 13 种元素的表见 [数据目录](workplace/phase2_formal_pipeline/inputs) 和 [来源映射](workplace/phase2_formal_pipeline/published_tables.py)。
- 高能区采用共享的时间平均谱和模型延拓。各年高能尾部受同一假设约束。方法详见 [初级谱定义](workplace/phase2_formal_pipeline/primary_spectra.md)。
- Phase A 使用 MCEq 1.4.2、SIBYLL 2.3D、美国标准大气、天顶角 0° 和海拔 0 m。输出是地表通量，未计入地下输运、探测器响应或站点地磁截断。
- Phase B 的默认站点大气使用 NRLMSISE-00。实际 ERA5 剖面和组内 Honda 同输入级联结果需单独提供，配置方式见 [Phase B 说明](workplace/phase2_formal_pipeline/phase_b/README.md)。
