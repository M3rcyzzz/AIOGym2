"""Static metadata catalog for Hflash Studio.

Provides rich bilingual (EN/ZH) labels, physical engineering unit hints, schematic routing,
controller profiles, declarative FaultSpec templates, and event taxonomy without compiling
any symbolic plant graphs at import time.
"""
from __future__ import annotations

from typing import Any

from hflash.bench.suites import SUITES as BENCH_SUITES
from hflash.core.types import FAULT_KINDS
from hflash.envs.single_env import ENV_ALIASES
from hflash.plants.contrib_suite import CONTRIB_META, LICENSE_NOTICE
from hflash.plants.modern_suite import MODERN_META
from hflash.plants.pretrain_suite import PRETRAIN_META
from hflash.plants.prior import EVENTS, FAMILIES, MIXTURES
from hflash.plants.registry import REGISTRY

_REVERSE_ALIASES: dict[str, str] = {plant_name: alias for alias, plant_name in ENV_ALIASES.items()}

# Dedicated ISA-101 custom schematic routing (all other plants use the Universal Process Topology view)
SCHEMATIC_MAP: dict[str, str] = {
    "fccu": "fccu",
    "qtank": "qtank",
    "interacting_tanks": "qtank",
    "ph": "ph",
    "dc_chiller": "dc_chiller",
    "pem_elec": "pem_elec",
    "excstr": "cstr",
    "heat_rxn": "cstr",
    "vdv": "cstr",
    "column": "column",
    "btcol": "column",
    "meoh": "column",
    "debut": "column",
    "multidelay_col": "column",
}

# Bilingual display names & concise one-sentence engineering summaries for all mechanistic plants
PLANT_COPY: dict[str, dict[str, str]] = {
    # modern_suite (8 MIT)
    "fccu": {
        "title": "Fluid Catalytic Cracking Unit",
        "title_zh": "流化催化裂化装置 (FCCU)",
        "summary": "Coupled riser cracking, regenerator coke combustion, CO afterburn & slide-valve dP recycle.",
        "summary_zh": "提升管裂化与再生器烧焦强热耦合循环，含旋风后燃与滑阀压差联锁。",
    },
    "dc_chiller": {
        "title": "Data Center CDU & Chiller",
        "title_zh": "数据中心液冷 CDU 与冷水机组",
        "summary": "Direct-to-chip liquid cooling with nonlinear Gordon-Ng COP and economizer boundary parking.",
        "summary_zh": "芯片直冷与自然冷旁通边界驻停，含非线性 COP 能效折中与结温跳车。",
    },
    "pem_elec": {
        "title": "50 kW PEM Water Electrolyzer",
        "title_zh": "50 kW 质子交换膜电解槽",
        "summary": "Fast cathode/anode pressure vs slow stack thermal inertia with membrane dP safety interlock.",
        "summary_zh": "快压慢温跨时间尺度电化学耦合，含质子膜压差安全联锁。",
    },
    "multidelay_col": {
        "title": "Multi-Delay Distillation Column",
        "title_zh": "多滞后强耦合精馏塔",
        "summary": "3x3 Ogunnaike-Ray column with unequal 5-47 step advection dead times and purity pinch.",
        "summary_zh": "3×3 不等长纯滞后精馏塔（5–47 步变滞后），高纯度非对称非线性。",
    },
    "fedbatch_bio": {
        "title": "Fed-Batch Aerobic Bioreactor",
        "title_zh": "补料分批好氧生物反应器",
        "summary": "Time-varying broth volume, Haldane substrate inhibition, dissolved oxygen & thermal jacket.",
        "summary_zh": "变容积补料发酵，含 Haldane 底物抑制增益反转与溶氧传质动态。",
    },
    "heat_rxn": {
        "title": "Heat-Integrated FEHE + CSTR",
        "title_zh": "进出料换热集成放热反应釜",
        "summary": "Positive thermal recycle feedback via FEHE bypass with consecutive-reaction yield reversal.",
        "summary_zh": "进出料换热正反馈回路，含副反应收率增益反转与热失控联锁。",
    },
    "headbox": {
        "title": "Pressurized Paper Headbox",
        "title_zh": "气垫式造纸机流浆箱",
        "summary": "Ultra-fast air-pad pressure, slow stock level, consistency & 21-step wire-to-reel delay.",
        "summary_zh": "极快气垫压力与慢液位耦合，含 21 步网部至卷取定量纯滞后。",
    },
    "interacting_tanks": {
        "title": "Interacting 4-Tank Hydraulic Net",
        "title_zh": "强耦合四水箱泵网系统",
        "summary": "Series-parallel hydraulic network with quadratic pump curves, header droop & mass conservation.",
        "summary_zh": "串并联非线性水箱网络，含泵特性曲线压降、双向连通管与质量守恒。",
    },
    # core_suite (24 MIT)
    "qtank": {
        "title": "Johansson Quadruple Tank",
        "title_zh": "Johansson 四容水箱",
        "summary": "Classic 2x2 MIMO hydraulic process switching between minimum- and non-minimum-phase RHP zeros.",
        "summary_zh": "经典 2×2 多变量四容水箱，可在最小相位与非最小相位（右半平面零点）间切换。",
    },
    "ph": {
        "title": "pH Neutralization Tank (DAE)",
        "title_zh": "强非线性 pH 中和釜（DAE）",
        "summary": "Algebraic charge-balance DAE with steep S-curve titration gain spanning 30x+ sensitivity.",
        "summary_zh": "含电荷平衡代数约束的 DAE 系统，陡峭滴定曲线带来 30 倍以上增益剧变。",
    },
    "vdv": {
        "title": "Van de Vusse Reactor",
        "title_zh": "Van de Vusse 连续反应器",
        "summary": "Consecutive-parallel reaction exhibiting inverse response (RHP zero) and steady-state gain reversal.",
        "summary_zh": "串并联反应动力学，兼具反向响应（右半平面零点）与稳态增益反转。",
    },
    "excstr": {
        "title": "Exothermic CSTR (Thermal Runaway)",
        "title_zh": "放热连续搅拌釜（热失控）",
        "summary": "Arrhenius exothermic kinetics with cooling jacket, multiple steady states & overtemperature trip.",
        "summary_zh": "Arrhenius 放热反应与夹套冷却，存在多稳态与超温安全联锁。",
    },
    "bio": {
        "title": "Continuous Bioreactor",
        "title_zh": "连续生物发酵罐",
        "summary": "Monod/Haldane cell growth and substrate balance with slow multi-hour time constants.",
        "summary_zh": "底物抑制型连续微生物发酵动力学，慢时间尺度非线性耦合。",
    },
    "evap": {
        "title": "Newell-Lee Evaporator",
        "title_zh": "Newell-Lee 强制循环蒸发器",
        "summary": "3x3 coupled evaporation with integrating separator level, liquor composition & pressure.",
        "summary_zh": "3×3 蒸发浓缩单元，含积分液位、出料浓度与操作压力强耦合。",
    },
    "furnace": {
        "title": "Multi-Pass Fired Furnace",
        "title_zh": "多支路管式加热炉",
        "summary": "Fast firebox thermal balance with multi-pass coil outlet temperature balancing.",
        "summary_zh": "快动态炉膛燃烧传热与多支路炉管出口温度均衡控制。",
    },
    "gasnet": {
        "title": "Compressible Gas Pipeline Net",
        "title_zh": "可压缩输气管网",
        "summary": "Nonlinear Weymouth gas network pressure regulation and linepack dynamics.",
        "summary_zh": "非线性可压缩气体管存与节点压力耦合调控。",
    },
    "hex": {
        "title": "Heat Exchanger Network",
        "title_zh": "分布式换热器网络",
        "summary": "18-state distributed counter-current heat exchanger network with bypass stream control.",
        "summary_zh": "18 状态分布式逆流换热器网络，含旁路分流与传热滞后。",
    },
    "column": {
        "title": "Skogestad Column A",
        "title_zh": "Skogestad A 精馏塔（41 块塔板）",
        "summary": "82-state binary distillation column with high RGA ill-conditioning and logarithmic purity nonlinearity.",
        "summary_zh": "82 状态二元精馏塔，高相对增益（RGA）病态耦合与对数高纯度非线性。",
    },
    "bldg": {
        "title": "Multi-Zone Building HVAC",
        "title_zh": "多区域建筑暖通空调",
        "summary": "13-state thermal mass building with solar/occupancy loads and multi-timescale zone comfort.",
        "summary_zh": "13 状态多热区建筑围护蓄热系统，含日照/负荷扰动与慢热惯性。",
    },
    "comp": {
        "title": "Centrifugal Compressor (Surge)",
        "title_zh": "离心压缩机（防喘振）",
        "summary": "Fast Moore-Greitzer compression dynamics with surge-line gain reversal & anti-surge trip.",
        "summary_zh": "快动态压缩机压比与流量控制，含喘振边界增益反转与防喘振联锁。",
    },
    "rsr": {
        "title": "Reactor-Separator-Recycle",
        "title_zh": "反应-分离-循环流程",
        "summary": "46-state plantwide recycle loop exhibiting snowball effect and integrating inventory drift.",
        "summary_zh": "46 状态反应-分离-物流循环流程，典型雪球效应与积分存量累积。",
    },
    "amm": {
        "title": "Ammonia Synthesis Converter",
        "title_zh": "合成氨多床反应器",
        "summary": "60-state autothermal multi-bed catalytic converter with quench thermal feedback & trip.",
        "summary_zh": "60 状态自热式多床催化合成塔，冷激温控正反馈与超温联锁。",
    },
    "heater": {
        "title": "Distributed Fired Heater",
        "title_zh": "70 状态分布式加热炉",
        "summary": "4-MV distributed radiant/convection heater with pass-balance and fuel-air ratio control.",
        "summary_zh": "70 状态 4 操纵变量大型加热炉，辐射/对流传热与支路温差均衡。",
    },
    "bsm1": {
        "title": "BSM1 Wastewater Plant",
        "title_zh": "BSM1 污水处理厂（145 状态）",
        "summary": "145-state ASM1 biological nitrogen removal with anoxic/aerobic basins & internal recycle.",
        "summary_zh": "145 状态 ASM1 活性污泥生物脱氮工艺，缺氧/好氧池与内回流多时间尺度耦合。",
    },
    "btcol": {
        "title": "Benzene-Toluene Distillation",
        "title_zh": "苯-甲苯精馏塔（67 状态）",
        "summary": "67-state industrial tray column with pressure, reflux & reboiler duty interlocks.",
        "summary_zh": "67 状态工业级苯-甲苯精馏塔，含回流/再沸热负荷耦合与安全联锁。",
    },
    "meoh": {
        "title": "Methanol-Water NRTL Column",
        "title_zh": "甲醇-水非理想精馏塔",
        "summary": "61-state non-ideal NRTL thermodynamic distillation column with strong composition nonlinearity.",
        "summary_zh": "61 状态 NRTL 非理想相平衡精馏塔，气液平衡强非线性。",
    },
    "debut": {
        "title": "Refinery Debutanizer Column",
        "title_zh": "炼厂脱丁烷塔（193 状态）",
        "summary": "193-state multicomponent C3-C6 refinery debutanizer with tray hydraulics & safety trips.",
        "summary_zh": "193 状态多组分炼厂脱丁烷塔，大状态维数与塔压/液位安全联锁。",
    },
    "boiler": {
        "title": "Astrom-Bell Drum Boiler",
        "title_zh": "Astrom-Bell 汽包锅炉",
        "summary": "Shrink-and-swell RHP zero drum level, steam pressure & firing rate with low/high level trip.",
        "summary_zh": "经典虚假水位（右半平面零点）汽包锅炉，含积分水位与高/低液位跳车联锁。",
    },
    "wo": {
        "title": "Williams-Otto Plant",
        "title_zh": "Williams-Otto 化工厂",
        "summary": "Classic 3-reaction reactor-decanter-recycle plantwide control benchmark.",
        "summary_zh": "经典三反应-分相-循环全厂过程控制基准装置。",
    },
    "mma": {
        "title": "MMA Polymerization CSTR",
        "title_zh": "甲基丙烯酸甲酯聚合釜",
        "summary": "Free-radical polymerization with Trommsdorff gel effect and molecular-weight grade control.",
        "summary_zh": "自由基聚合反应釜，含凝胶效应与分子量牌号敏感性。",
    },
    "cryst": {
        "title": "Cooling Crystallizer",
        "title_zh": "连续冷却结晶器",
        "summary": "Population-balance crystal size distribution dynamics with slow supersaturation kinetics.",
        "summary_zh": "粒数衡算晶体粒度分布控制，慢动态过饱和成核与生长非线性。",
    },
    "boiler2": {
        "title": "Two-Phase Drum Boiler v2",
        "title_zh": "双相汽包锅炉（4 状态）",
        "summary": "Extended steam-quality & void-fraction drum boiler with severe shrink-and-swell dynamics.",
        "summary_zh": "扩展空泡率与干度动态的汽包锅炉，显著虚假水位与联锁保护。",
    },
    # pretrain_suite (8 MIT multi-scale ODE plants)
    "plantwide_rxn_col": {
        "title": "Plantwide Reactor-Recycle-Column (8-MV)",
        "title_zh": "8 操纵变量反应-循环-精馏全厂流程",
        "summary": "8-MV exothermic reactor, high-pressure flash gas recycle/purge & product stripper column.",
        "summary_zh": "8-MV 放热反应釜、高压闪蒸气体循环/放空与产品精馏塔全厂强耦合装置。",
    },
    "semicon_rtp": {
        "title": "Semiconductor RTP Wafer Chamber (6-MV)",
        "title_zh": "半导体 300mm 晶圆快速热退火腔室 (RTP)",
        "summary": "6-MV T^4 Stefan-Boltzmann radiative chamber with 5-zone lamp view-factor coupling & slip trip.",
        "summary_zh": "6-MV 五区卤素灯 T^4 辐射加热晶圆腔室，含强光学耦合与径向温差滑移联锁。",
    },
    "hrsg_steam_net": {
        "title": "Dual-Pressure HRSG Steam Network (5-MV)",
        "title_zh": "双压余热锅炉与蒸汽管网 (HRSG)",
        "summary": "5-MV HP/LP steam drums with shrink-and-swell RHP zero, attemperator spray & letdown bypass.",
        "summary_zh": "5-MV 高低压汽包余热锅炉，含虚假水位反向响应、喷水减温过热器与减压旁路。",
    },
    "cryo_heatpump": {
        "title": "Cryogenic Brine Heat Pump (4-MV)",
        "title_zh": "工业低温载冷剂热泵/制冷机组",
        "summary": "4-MV vapor-compression brine chiller with nonlinear COP & suction superheat floodback trip.",
        "summary_zh": "4-MV 工业低温蒸气压缩机组，含非线性 COP 曲线与吸气过热度防液击联锁。",
    },
    "petlyuk_dwcol": {
        "title": "Petlyuk Dividing-Wall Column (5-MV)",
        "title_zh": "Petlyuk 三组分隔壁精馏塔 (DWC)",
        "summary": "5-MV thermally coupled ternary distillation column with high-RGA conditioning & purity pinch.",
        "summary_zh": "5-MV 热耦合三组分隔壁塔，含高 RGA 病态耦合、气液分配调节与高纯度非线性。",
    },
    "polymer_extruder": {
        "title": "Twin-Screw Reactive Extruder (4-MV)",
        "title_zh": "双螺杆反应式聚合物挤出机",
        "summary": "4-MV shear-thinning polymer extruder with viscous heating, chain scission & die pressure trip.",
        "summary_zh": "4-MV 剪切变稀聚合物反应挤出机，含粘性剪切生热、分子量调控与模头超压联锁。",
    },
    "rotary_kiln": {
        "title": "Counter-Current Rotary Kiln (4-MV)",
        "title_zh": "逆流回转煅烧窑炉",
        "summary": "4-MV calcining kiln with speed-modulated solid advection lag, flame radiation & O2 trip.",
        "summary_zh": "4-MV 逆流回转窑，含转速可调固体传质滞后、高温火焰辐射与尾气氧含量联锁。",
    },
    "microgrid_bess_hx": {
        "title": "Hybrid Microgrid BESS + CHP (5-MV)",
        "title_zh": "工业微电网储能与热电联产系统",
        "summary": "5-MV AC frequency inertia, integrating Li-ion BESS SOC, CHP turbine & district thermal bus.",
        "summary_zh": "5-MV 快交流频率惯量、积分锂电储能 SOC 与热电联产多能流耦合系统。",
    },
    "plantwide_rxn_utility": {
        "title": "Plantwide Reactor + Utility Header (12-MV)",
        "title_zh": "全厂反应精馏与公用工程管网 (12-MV)",
        "summary": "12-MV coupled reactor-separator-two-column complex sharing a site steam header and cooling-water basin.",
        "summary_zh": "12-MV 耦合反应-分离-双塔综合装置，共享全厂蒸汽母管与循环冷却水池。",
    },
    "plantwide_dual_train": {
        "title": "Plantwide Dual-Train Recycle Complex (16-MV)",
        "title_zh": "全厂双列气相循环石化联合装置 (16-MV)",
        "summary": "16-MV asymmetric dual-train petrochemical complex sharing gas-recycle header, finishing column & utilities.",
        "summary_zh": "16-MV 非对称双列石化联合装置，通过共享气体循环母管、共精制塔与蒸汽/冷却水岛强耦合。",
    },
    "exothermic_cstr_direct": {
        "title": "Direct-Actuated Exothermic CSTR (4-MV)",
        "title_zh": "直驱放热釜式反应器 (ExCSTR 4-MV)",
        "summary": "4-MV open-loop unstable Arrhenius CSTR actuated directly by jacket coolant flow with thermal runaway & level trips.",
        "summary_zh": "4-MV 开环不稳定阿伦尼乌斯放热釜，夹套冷却流直驱控制，含飞温/熄灭与液位联锁。",
    },
    "mixing_tank_cascade": {
        "title": "Header-Limited Mixing Tank Cascade (4-MV)",
        "title_zh": "母管限流混流反应槽级联 (4-MV)",
        "summary": "4-MV coupled thermal-concentration-inventory mixing tank with header-pressure-limited inner flow loops and level trips.",
        "summary_zh": "4-MV 温度-浓度-存量耦合混流槽，母管压力限制内环流量形成硬约束与跟踪冲突及液位跳停。",
    },
    "district_cooling_2z": {
        "title": "District Cooling Network (2-Zone, 7-MV)",
        "title_zh": "区域供冷管网（2 区，7-MV）",
        "summary": "7-MV 2-zone district cooling network with shared primary pump header, central TES thermal storage & pump trips.",
        "summary_zh": "7-MV 两区区域供冷管网，含共享一次泵母管、中央蓄冷罐耦合与水泵过载联锁。",
    },
    "district_cooling_4z": {
        "title": "District Cooling Network (4-Zone, 13-MV)",
        "title_zh": "区域供冷管网（4 区，13-MV）",
        "summary": "13-MV 4-zone district cooling network with shared hydraulic header bottleneck, central TES coupling & pump trips.",
        "summary_zh": "13-MV 四区区域供冷管网，含共享水力母管瓶颈、中央蓄冷罐热耦合与泵过载联锁。",
    },
    "district_cooling_6z": {
        "title": "District Cooling Network (6-Zone, 19-MV)",
        "title_zh": "区域供冷管网（6 区，19-MV）",
        "summary": "19-MV 6-zone large-scale district cooling network with shared supply/return headers, central TES & pump power limits.",
        "summary_zh": "19-MV 六区大规模区域供冷管网，共享供回水母管、中央蓄冷罐与泵功率约束。",
    },
    "transport_inventory_net": {
        "title": "Transport & Inventory Recycle Network (8-MV)",
        "title_zh": "多级平推流延迟与存量循环管网 (8-MV)",
        "summary": "8-MV multi-stage coupled transport, inventory, recycle & 3-stage plug-flow advection delay network with feed curtailment trips.",
        "summary_zh": "8-MV 多级耦合输运、存量、循环与三级平推流传输滞后管网，含上游进料限流与液位/质量跳停。",
    },
    # contrib_suite (6 attributed industrial benchmarks)
    "tep": {
        "title": "Tennessee Eastman Process (4-MV)",
        "title_zh": "田纳西-伊斯曼流程 (TEP 4-MV)",
        "summary": "60-state plantwide benchmark (reactor, condenser, separator, stripper, recycle) with shutdown trips.",
        "summary_zh": "60 状态全厂经典基准（反应/冷凝/分离/汽提/循环），含反应器超压超温联锁。",
    },
    "tep9": {
        "title": "Tennessee Eastman Process (9-MV)",
        "title_zh": "田纳西-伊斯曼流程 (TEP 9-MV)",
        "summary": "Expanded 9-MV plantwide supervisory control variant of the Tennessee Eastman Process.",
        "summary_zh": "9 操纵变量扩展版全厂 TEP 监督控制基准。",
    },
    "vam": {
        "title": "Vinyl Acetate Monomer Plant",
        "title_zh": "醋酸乙烯单体全厂流程 (VAM)",
        "summary": "312-state plantwide gas-recycle VAM process with 6 MVs and 22 CVs.",
        "summary_zh": "312 状态大型醋酸乙烯气体循环全厂流程（6 MV / 22 CV）。",
    },
    "gaslib": {
        "title": "GasLib-24 Transmission Network",
        "title_zh": "GasLib-24 输气干线网络",
        "summary": "186-state distributed compressible gas transmission network with compressor stations.",
        "summary_zh": "186 状态分布式可压缩天然气干线管网与压气站调度。",
    },
    "refrig": {
        "title": "Vapor-Compression Refrigeration (DAE)",
        "title_zh": "蒸气压缩制冷循环（DAE）",
        "summary": "IFAC 2018 two-phase refrigeration DAE benchmark with superheat & nonlinear COP coupling.",
        "summary_zh": "IFAC 2018 两相制冷 DAE 基准，过热度与非线性制冷系数耦合。",
    },
    "badgwell": {
        "title": "Badgwell Fired Heater",
        "title_zh": "Badgwell 多支路加热炉",
        "summary": "28-state MPC Workshop benchmark fired heater with radiant pass balance.",
        "summary_zh": "28 状态经典 MPC 研讨会多支路加热炉基准。",
    },
}

# Known physical engineering units by (plant_name, variable_name) or common variable prefix
VARIABLE_UNITS: dict[tuple[str, str], str] = {
    ("fccu", "Trx"): "K",
    ("fccu", "Treg"): "K",
    ("fccu", "dP"): "kPa",
    ("fccu", "Tcyc"): "K",
    ("fccu", "O2_pct"): "%",
    ("fccu", "F_oil"): "kg/s",
    ("fccu", "u_sv"): "frac",
    ("fccu", "F_air"): "kg/s",
    ("fccu", "u_fg"): "frac",
    ("qtank", "h1"): "cm",
    ("qtank", "h2"): "cm",
    ("qtank", "h3"): "cm",
    ("qtank", "h4"): "cm",
    ("qtank", "v1"): "V",
    ("qtank", "v2"): "V",
    ("ph", "pH"): "pH",
    ("ph", "h"): "cm",
    ("ph", "q3"): "mL/s",
    ("ph", "q1"): "mL/s",
    ("dc_chiller", "T_chip"): "°C",
    ("dc_chiller", "T_sup"): "°C",
    ("dc_chiller", "P_tot"): "kW",
    ("dc_chiller", "Q_it"): "kW",
    ("dc_chiller", "T_amb"): "°C",
    ("pem_elec", "I_stack"): "A",
    ("pem_elec", "T_stack"): "K",
    ("pem_elec", "P_H2"): "bar",
    ("pem_elec", "dP_mem"): "bar",
    ("excstr", "T"): "K",
    ("excstr", "cA"): "mol/L",
    ("excstr", "Tj"): "K",
    ("column", "xD"): "mol",
    ("column", "xB"): "mol",
    ("boiler", "P"): "MPa",
    ("boiler", "L"): "m",
    ("bsm1", "S_O5"): "mg/L",
    ("bsm1", "S_NO2"): "mg/L",
}


def infer_var_unit(plant_name: str, var_name: str, units_mode: str) -> str:
    if units_mode == "normalized":
        return "σ"
    hit = VARIABLE_UNITS.get((plant_name, var_name))
    if hit:
        return hit
    low = var_name.lower()
    if low.startswith(("t_", "trx", "treg", "tcyc", "tj")) or low == "t":
        return "K"
    if "dp" in low or low.startswith("p_"):
        return "kPa"
    if "ph" in low:
        return "pH"
    if "pct" in low or low.endswith("_pct"):
        return "%"
    if low.startswith("h") and len(low) <= 3 and low[1:].isdigit():
        return "cm"
    if low.startswith("f_"):
        return "flow"
    if low.startswith("u_"):
        return "frac"
    return ""


PRIOR_COPY: dict[str, dict[str, str]] = {
    "standard_v2": {
        "title": "Standard v2 (Conserving STOCK)",
        "title_zh": "标准通用场景 v2（守恒存量链）",
        "summary": "Conserving vessel-chain topologies, DOF-closed integrable zones, decoupled band/span & slot permutation.",
        "summary_zh": "质量守恒容器链拓扑、自由度闭合积分区、容差带与量程解耦及通道随机置换。",
    },
    "step_load_shock": {
        "title": "Step Load Shock",
        "title_zh": "纯大幅阶跃负荷冲击",
        "summary": "Pure large unmeasured step load shocks without setpoint warnings to stress disturbance rejection.",
        "summary_zh": "无预兆大幅不可测阶跃负荷冲击，专项考验闭环抗扰与快速纠偏能力。",
    },
    "boundary_park": {
        "title": "Boundary Parking & Economic Push",
        "title_zh": "阀门边界驻停与经济推靠",
        "summary": "True 0%/100% valve parking, one-sided zone limits & >=2 active/parked regime switches per window.",
        "summary_zh": "真实 0%/100% 阀门边界驻停、单边区间约束与单窗多次约束切换。",
    },
    "strong_nonlinear": {
        "title": "Strong Nonlinear & Gain Reversal",
        "title_zh": "强非线性与增益反转",
        "summary": "Asymmetric exponential (3-24x), non-monotonic fold gain reversal (gain_sign=0) & steep pH sigmoid.",
        "summary_zh": "非对称指数（3–24×）、非单调拐点增益反转与陡峭 pH S 曲线。",
    },
    "long_delay_rhp": {
        "title": "Long Delay & RHP Inverse Response",
        "title_zh": "大纯滞后与反向响应",
        "summary": "Stratified dead times 28-64 steps, strong RHP inverse response & throughput-dependent variable delay.",
        "summary_zh": "28–64 步长纯滞后、强右半平面反向响应与随负荷变化的动态滞后。",
    },
    "grade_transition": {
        "title": "Grade Transition & Drift",
        "title_zh": "跨牌号大斜坡与参数漂移",
        "summary": "15-45 band reachable grade ramps paired with synchronized 3-5x plant gain and time-constant drift.",
        "summary_zh": "15–45 带宽大跨度可达牌号斜坡切换，叠加 3–5 倍增益与时间常数漂移。",
    },
    "turndown": {
        "title": "Low-Load Turndown & Stiction",
        "title_zh": "低负荷降量与阀座静摩擦",
        "summary": "Low-flow operation (6-25% valve opening), 2-2.8x delay stretch & amplified valve seat stiction.",
        "summary_zh": "6%–25% 低开度运行、2–2.8 倍滞后拉长与显著阀座粘滞放大。",
    },
    "periodic_disturbance": {
        "title": "Periodic Multi-Harmonic Loads",
        "title_zh": "多谐波周期与脉冲扰动",
        "summary": "3-harmonic diurnal oscillations, smooth periodic pulses & slow OU drift with stroke clipping.",
        "summary_zh": "三谐波昼夜波动、平滑周期脉冲与慢漂移叠加扰动。",
    },
    "multi_fault_stress": {
        "title": "Concurrent Multi-Fault Stress",
        "title_zh": "并发多故障容错压力",
        "summary": "Declarative concurrent FaultSpec across up to 3 overlapping sensor & actuator faults.",
        "summary_zh": "最多 3 槽并发传感器与执行器复合故障（坏值/冻结/漂移/卡涩/降速/丢包）。",
    },
    "ill_conditioned_rga": {
        "title": "Ill-Conditioned High-RGA MIMO",
        "title_zh": "病态强耦合高 RGA 多变量",
        "summary": "High-purity separation directionality with strong off-diagonal RGA (4-14) and condition numbers 14-55.",
        "summary_zh": "高纯度精馏式方向性强耦合（RGA 4–14、条件数 14–55），考验多变量解耦控制。",
    },
    "split_range_cascade": {
        "title": "Split-Range & Cascade Final Elements",
        "title_zh": "分程阀与串级内环执行机构",
        "summary": "Asymmetric split-range valve curves, strong inner-loop cascade lags, stiction & heterogeneous slew.",
        "summary_zh": "非对称分程阀特性、强串级内环滞后、显著静摩擦与异构速率限制。",
    },
    "async_lab_fouling": {
        "title": "Async Lab Analyzers & Fouling",
        "title_zh": "异步化验分析仪与结垢漂移",
        "summary": "Multi-rate asynchronous lab analyzers (6-22 steps) combined with sensor drift/dropout faults.",
        "summary_zh": "多速率异步化验分析仪（6–22 步采样保持）叠加传感器漂移与丢包故障。",
    },
    "safety_trip_unstable": {
        "title": "Open-Loop Unstable & Safety Interlocks",
        "title_zh": "开环不稳定放热模态与安全跳停联锁",
        "summary": "Open-loop unstable positive-feedback modes (tracked and zone CVs) with hard safety trip interlocks.",
        "summary_zh": "含真实开环不稳定正反馈模态（覆盖跟踪与区间 CV）及硬安全跳停联锁。",
    },
    "constraint_conflict_cascade": {
        "title": "Hard-Constraint Conflict & Cascade Saturation",
        "title_zh": "硬约束冲突与串级内环饱和",
        "summary": "Coupled inventory/throughput conflicts under mid-episode supply curtailment, inner-loop saturation, and recovery.",
        "summary_zh": "含供给受限、内环饱和与恢复阶段的多变量硬约束优先级冲突（需主动让步跟踪目标以防跳停与积分饱和）。",
    },
}

CONTROLLER_CATALOG: list[dict[str, Any]] = [
    {
        "id": "static_mpc",
        "label": "Static-MPC",
        "label_zh": "静态模型 MPC",
        "tier": "public",
        "privileged": False,
        "arena_default": True,
        "description": "Zero-leakage commissioning DMC with offset-free disturbance observer & soft zone QP.",
        "description_zh": "零泄漏 t=0 标定模型 DMC，带无静差扰动观测器与软约束 QP。",
    },
    {
        "id": "adaptive_mpc",
        "label": "Adaptive-MPC",
        "label_zh": "自适应模型 MPC",
        "tier": "public",
        "privileged": False,
        "arena_default": True,
        "description": "Public-obs forgetting-factor RLS-DMC with covariance protection for drifting plants.",
        "description_zh": "纯公开观测遗忘因子递推最小二乘在线辨识 MPC，应对装置漂移。",
    },
    {
        "id": "step_test_mpc",
        "label": "StepTest-MPC",
        "label_zh": "阶跃测试 + 静态 MPC",
        "tier": "public",
        "privileged": False,
        "arena_default": False,
        "description": "Pure blind-start engineering baseline: runs GBN step test -> FIR identification -> DMC.",
        "description_zh": "盲启动工程基线：先做 GBN 阶跃测试辨识 FIR，再切入 DMC 控制。",
    },
    {
        "id": "hold",
        "label": "Hold (0-Anchor)",
        "label_zh": "MV 不动（0 分锚点）",
        "tier": "public",
        "privileged": False,
        "arena_default": True,
        "description": "Zero-move baseline defining the 0-point reference anchor of AIOGym Bench.",
        "description_zh": "操纵变量保持不动，定义 AIOGym Bench 的 0 分参照基线。",
    },
    {
        "id": "exact_linear_now",
        "label": "Exact-Linear Oracle",
        "label_zh": "实时线性 Oracle",
        "tier": "privileged",
        "privileged": True,
        "arena_default": False,
        "description": "Privileged causal linear MPC with exact current segment Jacobian & dead times (slower on stiff ODEs).",
        "description_zh": "特权因果参照：实时读取当前装置线性化模型与滞后（机理装置较慢）。",
    },
    {
        "id": "manual",
        "label": "Manual Operator",
        "label_zh": "人工操作员模式",
        "tier": "operator",
        "privileged": False,
        "arena_default": False,
        "description": "Direct hands-on valve manipulation via the actuator sliders (respecting physical slew limits).",
        "description_zh": "通过右侧滑块直接手操阀门开度（遵循物理速率限制与上下限）。",
    },
]

FAULT_CATALOG: list[dict[str, Any]] = [
    {
        "kind": "bad",
        "target": "cv",
        "label": "Bad Quality (Flagged)",
        "label_zh": "仪表坏值（带质量标志）",
        "default_dur": 30,
        "default_param": 0.0,
        "param_label": None,
        "description": "Holds last good reading and sets cv_known=0.",
        "description_zh": "保持上一有效值并将 cv_known 置 0。",
    },
    {
        "kind": "freeze",
        "target": "cv",
        "label": "Transmitter Freeze (Silent)",
        "label_zh": "变送器冻结（静默）",
        "default_dur": 30,
        "default_param": 0.0,
        "param_label": None,
        "description": "Freezes reading at pre-fault value with NO quality flag.",
        "description_zh": "读数卡死且无质量告警标志。",
    },
    {
        "kind": "drift",
        "target": "cv",
        "label": "Sensor Drift (Silent)",
        "label_zh": "传感器漂移（静默）",
        "default_dur": 40,
        "default_param": 0.12,
        "param_label": "End Offset",
        "description": "Linear bias drift over duration with NO quality flag.",
        "description_zh": "在持续时间内线性叠加静默零点漂移。",
    },
    {
        "kind": "dropout",
        "target": "cv",
        "label": "Packet Dropout",
        "label_zh": "通讯间歇丢包",
        "default_dur": 40,
        "default_param": 0.5,
        "param_label": "Drop Prob",
        "description": "Intermittent sample drops with probability p in [0, 1].",
        "description_zh": "按给定概率随机丢失采样包。",
    },
    {
        "kind": "stick",
        "target": "mv",
        "label": "Valve Sticking",
        "label_zh": "执行器阀门卡涩",
        "default_dur": 25,
        "default_param": 0.0,
        "param_label": None,
        "description": "Valve stem stuck at previous position regardless of command.",
        "description_zh": "阀杆完全卡死在当前位置，忽略控制指令。",
    },
    {
        "kind": "slew_degrade",
        "target": "mv",
        "label": "Actuator Slew Degrade",
        "label_zh": "执行器速率劣化",
        "default_dur": 40,
        "default_param": 0.2,
        "param_label": "Slew Scale",
        "description": "Actual valve speed scaled down while public mv_slew stays nominal.",
        "description_zh": "实际阀速按比例衰减，而公开速率限值不变。",
    },
]

EVENT_META: dict[int, dict[str, str]] = {
    0: {"key": "setpoint", "cat": "setpoint", "label": "Setpoint Change", "label_zh": "目标设定值阶跃"},
    1: {"key": "process", "cat": "process", "label": "Process Drift", "label_zh": "装置参数漂移"},
    2: {"key": "both", "cat": "process", "label": "Setpoint + Process", "label_zh": "设定值与工况同变"},
    3: {"key": "load", "cat": "disturbance", "label": "Unmeasured Load", "label_zh": "不可测负荷冲击"},
    4: {"key": "dv", "cat": "disturbance", "label": "Measured Disturbance", "label_zh": "可测扰动变化"},
    5: {"key": "limit", "cat": "limit", "label": "Constraint Change", "label_zh": "运行约束调整"},
    6: {"key": "priority", "cat": "limit", "label": "Priority Reweight", "label_zh": "目标权重重排"},
    7: {"key": "over_setpoint", "cat": "setpoint", "label": "Aggressive Setpoint", "label_zh": "越界目标探索"},
    8: {"key": "over_load", "cat": "disturbance", "label": "Heavy Load Excursion", "label_zh": "重度负荷冲击"},
    9: {"key": "mv_limit", "cat": "limit", "label": "MV Limit Tighten", "label_zh": "阀门限幅收紧"},
    10: {"key": "return", "cat": "setpoint", "label": "Return to Nominal", "label_zh": "恢复名义工况"},
    11: {"key": "zone_limit", "cat": "limit", "label": "Zone Limit Shift", "label_zh": "软约束区间变动"},
    12: {"key": "mv_out", "cat": "limit", "label": "MV Out-of-Range", "label_zh": "执行器约束受限"},
    13: {"key": "push", "cat": "limit", "label": "Economic Push", "label_zh": "经济边界推靠"},
    14: {"key": "grade", "cat": "setpoint", "label": "Grade Transition", "label_zh": "跨牌号斜坡切换"},
}


def build_catalog_payload() -> dict[str, Any]:
    """Build the complete static JSON catalog served by `GET /api/catalog`, backed by `catalog_snapshot()` (#532)."""
    from hflash.compose import catalog_snapshot

    snap = catalog_snapshot()
    plants = []
    for name, info in REGISTRY.items():
        copy = PLANT_COPY.get(name, {})
        alias = _REVERSE_ALIASES.get(name, name)
        modern = MODERN_META.get(name) or PRETRAIN_META.get(name)
        contrib = CONTRIB_META.get(name)
        plants.append(
            {
                "id": name,
                "alias": alias,
                "split": info.split,
                "scene_kind": "mech",
                "suite": info.suite,
                "domain": info.domain,
                "title": copy.get("title", alias),
                "title_zh": copy.get("title_zh", alias),
                "summary": copy.get("summary", modern["description"] if modern else ""),
                "summary_zh": copy.get("summary_zh", copy.get("summary", "")),
                "regime_tags": list(info.regime_tags),
                "license": info.license,
                "heldout": info.heldout,
                "has_trip": info.has_trip,
                "is_dae": info.is_dae,
                "nx": info.nx,
                "nmv": info.nmv,
                "ncv": info.ncv,
                "nd": info.nd,
                "nq": info.nq,
                "dt": info.dt,
                "schematic": SCHEMATIC_MAP.get(name, "universal"),
                "citation": contrib["citation"] if contrib else (",".join(modern["citations"]) if modern else None),
            }
        )

    priors = []
    for fam in snap["linear_families"]["names"]:
        copy = PRIOR_COPY.get(fam, {})
        priors.append(
            {
                "id": fam,
                "family_id": int(snap["linear_families"]["family_id_map"][fam]),
                "split": "train",
                "scene_kind": "gen",
                "title": copy.get("title", fam),
                "title_zh": copy.get("title_zh", fam),
                "summary": copy.get("summary", ""),
                "summary_zh": copy.get("summary_zh", ""),
            }
        )

    mixtures = [
        {
            "id": mname,
            "weights": {k: round(float(v), 4) for k, v in m_info["weights"].items()},
            "active_count": int(m_info["active_count"]),
            "unused_families": list(m_info["unused_families"]),
        }
        for mname, m_info in snap["mixtures"].items()
    ]

    suites = [spec.to_dict() for spec in BENCH_SUITES.values()]
    n_train_mech = int(snap["mech_plants"]["train_count"])
    n_eval_mech = int(snap["mech_plants"]["eval_count"])
    n_priors = int(snap["linear_families"]["count"])

    return {
        "schema": "hflash-studio-catalog/1.0",
        "catalog_schema": snap["schema"],
        "family_map_version": snap["linear_families"]["family_map_version"],
        "obs_profiles": snap["obs_profiles"],
        "leaderboard_suites": list(snap["bench_suites"]["leaderboard"]),
        "counts": {
            "train": n_train_mech + n_priors,
            "train_mech": n_train_mech,
            "train_gen": n_priors,
            "eval": n_eval_mech,
            "plants": int(snap["mech_plants"]["total"]),
            "priors": n_priors,
            "mixtures": len(mixtures),
            "suites": int(snap["bench_suites"]["registered_count"]),
        },
        "plants": plants,
        "priors": priors,
        "mixtures": mixtures,
        "suites": suites,
        "controllers": CONTROLLER_CATALOG,
        "faults": FAULT_CATALOG,
        "fault_kinds": list(FAULT_KINDS),
        "events": EVENT_META,
        "event_names": list(EVENTS),
        "contrib_notice": LICENSE_NOTICE,
    }
