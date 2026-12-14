# Phase B 复算与外部输入

[Phase B 实跑报告](../results/phase_b/report.md) · [验收记录](../results/phase_b/verification.json) · [输入和输出 SHA-256](../results/phase_b/metadata.json)

在 WSL 仓库根目录执行 `bash workplace/phase2_formal_pipeline/phase_b/run.sh`。脚本先验收 Phase A，再计算两个站点、三种强子模型、测量误差和年度谱库。默认读取本地资料，MCEq 1.4.2 使用项目已锁定的数据库。结果写入 `results/phase_b/` 和 `figures/phase_b/`。

## 年度谱库和 100 GV 切换

默认产品位于 [ams7yr_h3a 谱库](../results/phase_b/primary_catalog/ams7yr_h3a/manifest.json)。主表 primary_catalog_master.csv 含成分、接管组、核质量、刚度与每核子总能量边界、两种微分通量箱均值及刚度箱积分。测量源保留统计误差、两种时间相关误差、时间无关或总系统误差及观测覆盖。各误差列和 mean_JR 单位相同。共享时间平均谱没有指定年度有效观测日。解析 H3a 尾也已按箱积分导出。mceq_nucleon_input.csv 保留级联实际使用的原生总能量网格、p/n 注入强度及低能截断标志。

将组内高能源适配成带表头 `component,coordinate,flux` 的 CSV 和 [主谱配置 JSON](honda_primary.schema.json)。执行 `bash workplace/phase2_formal_pipeline/phase_b/run.sh --honda-config /绝对路径/honda_primary.json`。也可放入 Phase A 目录下的 inputs/honda_primary.json，CSV 路径相对于 JSON。配置记录来源、版本、坐标轴、通量计数、面积单位及代表核。每个成分至少两个不同的正数能点和正通量，按 log–log 线性插值。微分通量按声明坐标定义。若通量按核子计数，先除 A，再进行雅可比换元与核子分解。

| 表示形式 | 成分标签 | 高低谱切换 |
|---|---|---|
| element_resolved | proton helium lithium beryllium boron carbon nitrogen oxygen intermediate iron | 按该成分的 100 GV 对应总能量切换。末两组覆盖其余中重核 |
| five_mass_groups | proton helium cno intermediate iron | 每组以代表核 100 GV 的总能量为界。高侧切换整组 |

五组模式将 Li、Be、B、C、N、O 纳入同一个 CNO 低能分区。由于各元素的 A/Z 不完全相同，按该组统一能量边界截断时，单个元素的有效最高刚度可略小于或大于 100 GV。高侧用一份 CNO 通量，程序拒绝分离 C、O 子集在高侧的通量请求。接入使用其他代表核或质量组定义的表时，应核对配置中的代表核和组成员。两种模式都保留高能表的绝对归一，并输出 group_splices.csv 的左右极限、斜率与跳变。

每组输入须覆盖至拼接点。缺少最高 MCEq 原生点时默认报错。显式设定 `"upper_end": "last_power_law"` 可按表中最后一段下降幂律延展，主表标明外推段。只更新谱库与级联时，在实验目录运行 `../../.venv/bin/python -B -m phase_b.primary_catalog --honda-config /绝对路径/honda_primary.json`。合成表用于验证维度、组所有权和失败分支。实际组内版本及绝对归一需随组内输入提供。

## ERA5 下载规格

全套季节复算使用 2017-01-01 至 2017-12-31 UTC 每个整点 00:00–23:00。先比较冬夏时可只下载 1 月和 7 月。JUNO 为 22.12°N、112.52°E，CDS 区域设 [22.25,112.50,22.00,112.75]。Kamioka 为 36.43°N、137.31°E，区域设 [36.50,137.25,36.25,137.50]。四值依次为北、西、南、东，按 0.25° 规则格点双线性插值至站点。两个数据产品的 UTC 时刻应相同。

| CDS 产品 | 变量 | 层次和格式 |
|---|---|---|
| reanalysis-era5-pressure-levels | temperature（K）、geopotential（m²/s²）、specific_humidity（kg/kg） | NetCDF4。气压层 hPa 为 1、2、3、5、7、10、20、30、50、70、100、125、150、175、200、225、250、300、350、400、450、500、550、600、650、700、750、775、800、825、850、875、900、925、950、975、1000 |
| reanalysis-era5-single-levels | surface_pressure（Pa）、geopotential（m²/s²） | NetCDF4，同站、同 UTC。短变量名 sp、z |

输入也可用 CSV，表头为 `site,time_utc,pressure_hPa,temperature_K,geopotential_m2_s2,specific_humidity,surface_pressure_Pa,surface_geopotential_m2_s2`。站点填 JUNO 或 Kamioka，时间用 ISO-8601 UTC，逐时逐层一行。用 `--era5-profiles /绝对路径/era5_profiles.csv` 或 `--era5-netcdf JUNO /路径/pressure.nc /路径/surface.nc` 传入。分站、分月的 NetCDF 可重复传参。默认 CSV 位置为 inputs/era5_profiles.csv。

转换用位势高度 H=z/g₀ 和几何高度 h=RₑH/(Rₑ−H)，湿空气密度用 ρ=p/(R_d T_v)。去除模型地表以下的气压层。海拔高于零的模式地表以最低层近似温度等温下延至实验统一的海平面。最高气压层上方连接同一时刻、同一站点的 NRLMSISE-00 并匹配密度。ERA5 和 NRLMSISE-00 在相同有效时刻上平均后送入三个角度的级联。[ERA5 等压面](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels) · [ERA5 单层](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels) · [ECMWF 高度说明](https://confluence.ecmwf.int/pages/viewpage.action?pageId=226496719)

## Honda 次级基准

公开 HKKM2014 表来自四个本地 20-01 文件。逐文件核对 20 个天顶余弦箱、方位角 0–360°、每箱 101 个能点和面积单位。公开对照选 cosθ 为 0.90–1.00 的下行箱。MCEq 用余弦上的四点 Gauss 平均，在共同能区插值到 HKKM 能量点，并统一每平方米、味道、粒子与反粒子。HKKM 的 solmin/solmax、原有初级谱、地磁截止及模型设置与本实验不同。[Honda 论文](https://doi.org/10.1103/PhysRevD.92.023004)

组内次级对照可用 `--honda-benchmark /绝对路径/honda_secondary.json`。配置使用 schema_version=1，并给出下列字段。

| 字段 | 内容 |
|---|---|
| primary_scheme、primary_nucleon_sha256、year | 同一谱方案、mceq_nucleon_input.csv 的 SHA-256 和所计算年份 |
| atmosphere、site | 标准大气用 CORSIKA/BK_USStd 和 standard。站点气候平均用 NRLMSISE00_2017_day_hour_density_mean，附站点名和 atmosphere_density_sha256 |
| observation_height_m、geomagnetic_cutoff | 0、false |
| cos_zenith_bounds、azimuth_deg | 下行余弦区间，方位角 [0,360] |
| energy_axis、flux_area、flux_definition | kinetic_GeV 或 total_GeV。m2 或 cm2。particle_plus_antiparticle_differential |
| table | 次级 CSV 相对路径。表头 channel,energy_GeV,flux，通道 mu、numu、nue，可提供其中一部分 |

缪子总能量输入会扣除静质量后对齐。合成回代用于核验能轴、单位和共同输入签名。
