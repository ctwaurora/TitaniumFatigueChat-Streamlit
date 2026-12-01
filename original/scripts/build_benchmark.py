"""
build_benchmark.py — 构建 TitaniumFatigueBench 基准评测集
"""
import csv, sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

questions = [
    # ── defect_fatigue_knowledge ──
    ("TFB_001", "defect_fatigue_knowledge", "defect-fatigue",
     "L-PBF Ti-6Al-4V 中孔隙尺寸（area）与疲劳极限 sigmaw 之间是否存在定量关系？",
     "area; fatigue_limit; HV",
     "Murakami area 模型：sigmaw = C*(HV+120)/(area)^{1/6}。疲劳极限随 area 增大而降低。",
     "Murakami area model",
     "micro-CT 测孔隙 + 升降法测疲劳极限 + SEM 确认起裂源",
     "medium", "Murakami (2002)", "draft"),

    ("TFB_002", "defect_fatigue_knowledge", "defect-fatigue",
     "近表面孔隙与内部孔隙对疲劳寿命 Nf 的影响有何不同？",
     "pore_location; distance_to_surface; Nf",
     "近表面孔隙（d<100um）由于与自由表面应力场叠加，比深部同等尺寸孔隙更危险。",
     "Kitagawa-Takahashi with position correction",
     "micro-CT 三维定位 + HCF + SEM fractography",
     "medium", "Benedetti (2021) IJP", "draft"),

    ("TFB_003", "defect_fatigue_knowledge", "defect-fatigue",
     "孔隙长宽比（aspect_ratio）如何影响 L-PBF Ti-6Al-4V 的疲劳性能？",
     "aspect_ratio; pore_size; Nf",
     "高长宽比孔隙（细长形）比等轴孔隙产生更严重的应力集中，更显著降低 Nf。",
     "Kt vs aspect_ratio relation",
     "micro-CT 形貌分析 + HCF + 断口 SEM",
     "hard", "Biswal (2019) Additive Manufacturing", "draft"),

    ("TFB_004", "defect_fatigue_knowledge", "defect-fatigue",
     "孔隙率（porosity）与最大孔隙尺寸（max_area）哪个对 Nf 影响更大？",
     "porosity; max_pore_size; Nf",
     "最大孔隙尺寸通常比整体孔隙率影响更显著，因为疲劳起裂由最大缺陷控制。",
     "Murakami area; weakest link theory",
     "micro-CT + Gumbel 极值统计 + HCF",
     "hard", "Romano (2018) Fatigue Fract Eng Mater Struct", "draft"),

    ("TFB_005", "defect_fatigue_knowledge", "defect-fatigue",
     "未熔合缺陷（LoF）与气孔（Gas Pore）对疲劳寿命的影响有何差异？",
     "defect_type; defect_morphology; Nf",
     "未熔合通常尺寸更大、形状更不规则（尖锐边缘），比球形气孔更危险。",
     "Murakami with shape correction",
     "micro-CT + SEM 断口确认 + HCF",
     "medium", "Gong (2015) Acta Materialia; Voisin (2018)", "draft"),

    # ── surface_state_effect ──
    ("TFB_006", "surface_state_effect", "surface-state",
     "as-built 表面粗糙度 Ra 对疲劳极限的影响能否用 Murakami area 模型预测？",
     "Ra; fatigue_limit; surface_state",
     "可将粗糙度 valleys 等效为表面缺陷 area_roughness approx 1.5*Rz，应用 Murakami 模型。",
     "Murakami with surface roughness equivalent",
     "3D profilometry + 升降法 + SEM fractography",
     "medium", "Chan (2010) Metall Mater Trans A", "draft"),

    ("TFB_007", "surface_state_effect", "surface-state",
     "抛光（polishing）能多大程度上消除表面粗糙度对疲劳寿命的影响？",
     "surface_state; Ra; Nf; crack_initiation_site",
     "Ra 从 10-20um 降至 <1um，Nf 在相同应力幅下可提升 2-10 倍，起裂源从表面转向内部孔隙。",
     "S-N curve comparison; Basquin fitting",
     "as-built vs polished vs machined + HCF + SEM 确认起裂源",
     "medium", "Kahlin (2020) IJF; Pegues (2020) Additive Manufacturing", "draft"),

    ("TFB_008", "surface_state_effect", "surface-state",
     "表面粗糙度与内部孔隙在疲劳起裂中是否存在竞争主导关系？",
     "Ra; pore_size; crack_initiation_site; Nf",
     "as-built 表面粗糙度高时表面缺口主导；表面改善后内部孔隙主导。存在临界 Ra 值（约 3-10um）。",
     "competitive failure boundary",
     "同一批材料不同表面状态 + micro-CT + HCF + SEM 断口对比",
     "hard", "Molaei (2021) Additive Manufacturing", "draft"),

    # ── fatigue_crack_growth ──
    ("TFB_009", "fatigue_crack_growth", "crack-growth",
     "Paris 参数 C 和 m 在 L-PBF Ti-6Al-4V 中受哪些因素影响？",
     "Paris_C; Paris_m; defect_state; stress_ratio_R; microstructure",
     "C 主要受缺陷状态（孔隙率）影响，m 主要受微观组织影响。高缺陷->C 增大；高 R 比->闭合效应减弱。",
     "Paris law: da/dN = C(DeltaK)^m; Walker model",
     "FCGR 试验 + 不同缺陷/组织/应力比条件",
     "medium", "Seifi (2017) Int J Fracture; Kumar (2019) Mater Sci Eng A", "draft"),

    ("TFB_010", "fatigue_crack_growth", "crack-growth",
     "应力比 R 如何影响 L-PBF Ti-6Al-4V 的疲劳裂纹扩展速率？",
     "stress_ratio_R; da_dN; Delta_K; crack_closure",
     "高 R 比降低裂纹闭合效应，提高有效 DeltaKeff，da/dN 增大。",
     "Walker: da/dN = C(DeltaK*(1-R)^{p-1})^m",
     "多 R 比 FCGR 试验（R=0.1, 0.3, 0.5, 0.7）",
     "medium", "Walker (1970) Eng Fracture Mechanics", "draft"),

    ("TFB_011", "fatigue_crack_growth", "crack-growth",
     "L-PBF Ti-6Al-4V 的 DeltaKth 与锻造 Ti-6Al-4V 有何差异？",
     "Delta_Kth; build_orientation; defect_state; residual_stress",
     "L-PBF 由于内部缺陷和残余应力，DeltaKth 通常低于锻件。",
     "DeltaKth testing; crack closure model",
     "DeltaK 降载法 + 不同应力比 + 不同组织状态",
     "hard", "Suryawanshi (2017) Additive Manufacturing; Edwards (2013)", "draft"),

    # ── characterization_method ──
    ("TFB_012", "characterization_method", "characterization",
     "micro-CT 在 L-PBF Ti-6Al-4V 疲劳研究中表征缺陷的关键参数有哪些？",
     "pore_size; area; distance_to_surface; aspect_ratio; porosity",
     "关键参数：缺陷等效直径/area、位置（距表面距离）、长宽比、孔隙率、空间分布。",
     "Gumbel 极值统计; Murakami area",
     "micro-CT 扫描 + 三维重建 + 特征提取 + 统计分析",
     "easy", "Tammas-Williams (2015) Scripta Materialia", "draft"),

    ("TFB_013", "characterization_method", "characterization",
     "SEM fractography 在疲劳失效分析中如何确认起裂源类型？",
     "crack_initiation_site; pore; facet; fracture_mode",
     "孔隙起裂->半椭圆形黑色区域+细粒区；表面起裂->放射状条纹；解理面->平整 facet。",
     "fracture mode classification",
     "SEM 断口全视场拼接 + EDS + EBSD（可选）",
     "easy", "ASM Handbook Vol.12", "draft"),

    # ── experimental_design ──
    ("TFB_014", "experimental_design", "experiment-design",
     "设计一个验证 Murakami area 模型在 L-PBF Ti-6Al-4V 中适用性的实验方案。",
     "area; HV; fatigue_limit; surface_state",
     "制备不同缺陷尺寸试样->micro-CT->升降法测疲劳极限->实测 vs Murakami 预测对比（偏差<20%可接受）。",
     "Murakami area: sigmaw = C*(HV+120)/(area)^{1/6}",
     "多组不同打印参数->micro-CT->升降法->SEM 确认起裂源->Murakami 验证",
     "medium", "Murakami (2002)", "draft"),

    ("TFB_015", "experimental_design", "experiment-design",
     "如何通过实验区分表面粗糙度和内部孔隙对 Nf 的影响？",
     "surface_state; Ra; pore_size; Nf; crack_initiation_site",
     "2x2 因子设计：(as-built vs polished) x (自然孔隙 vs HIP)。四组对比可分离独立和交互效应。",
     "2x2 factorial ANOVA with covariates",
     "A: as-built+SR / B: polished+SR / C: as-built+HIP / D: polished+HIP + HCF + SEM + micro-CT",
     "hard", "Benedetti (2021) IJP; Kahlin (2020) IJF", "draft"),

    ("TFB_016", "experimental_design", "experiment-design",
     "为什么 L-PBF Ti-6Al-4V 疲劳实验需要同时记录 micro-CT 和 SEM fractography？",
     "pore_size; pore_location; crack_initiation_site; correspondence",
     "micro-CT 提供起裂前三维缺陷分布，SEM 提供起裂后断口确认。两者对应才能确认哪个缺陷导致失效。",
     "spatial correlation analysis",
     "micro-CT 疲劳前扫描 + 疲劳试验 + SEM 断口定位 + CT-SEM 坐标对应",
     "easy", "Tammas-Williams (2015)", "draft"),

    ("TFB_017", "experimental_design", "experiment-design",
     "HIP 处理效果验证需要哪些表征手段？",
     "porosity; heat_treatment; Nf; crack_initiation_site; residual_stress",
     "HIP 前后：micro-CT 测孔隙闭合率->XRD 测残余应力->HCF->SEM 确认起裂源变化。",
     "paired comparison; Cohen's d",
     "同一批次 HIP 前后配对对比 + micro-CT + HCF + SEM + XRD",
     "medium", "Herzog (2016) Acta Materialia", "draft"),

    # ── hypothesis_reasoning ──
    ("TFB_018", "hypothesis_reasoning", "hypothesis",
     "提出一个关于 distance_to_surface 和 pore_size 对 Nf 协同效应的可验证假设。",
     "pore_size; distance_to_surface; Nf; interaction",
     "在 polished+SR 条件下，近表面大孔隙（area>50um, d<100um）的 Nf 降低效应大于线性叠加。",
     "interaction regression: Nf = b0 + b1*log(area) + b2*d + b3*log(area)*d",
     "2x2 因子设计（大/小 area x 近/远 d）+ ANCOVA",
     "hard", "综合推测，需实验验证", "draft"),

    ("TFB_019", "hypothesis_reasoning", "hypothesis",
     "提出一个关于表面粗糙度主导权向孔隙主导权转移的条件边界假设。",
     "Ra; pore_size; crack_initiation_site; boundary",
     "存在临界 Ra_critical，当 Ra<Ra_critical 时内部孔隙主导，当 Ra>Ra_critical 时表面缺口主导。",
     "竞争失效概率模型: P_surface = 1/(1+exp(b*(Ra-Ra_critical)))",
     "5 级以上不同 Ra + 固定缺陷分布 + HCF + 断口统计 + 逻辑回归拟合",
     "hard", "Molaei (2021); Chan (2010)", "draft"),

    ("TFB_020", "hypothesis_reasoning", "hypothesis",
     "as-built L-PBF Ti-6Al-4V 中同时存在表面粗糙度和内部大孔隙时哪个因素更可能主导起裂？",
     "Ra; pore_size; crack_initiation_site; competition",
     "as-built Ra 通常 10-20um(Kt~2-3)，通常主导疲劳起裂。仅当内部孔隙非常大（area>100um）时孔隙才可能竞争。",
     "Kt comparison: Kt_roughness vs Kt_pore",
     "as-built 试样 micro-CT + HCF + SEM 确认起裂源分布",
     "medium", "Pegues (2020) Additive Manufacturing", "draft"),
]

with open(str(DATA_DIR / "titanium_fatigue_bench.csv"), "w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["question_id", "question_type", "domain_category", "question",
                     "expected_variables", "expected_answer_key_points",
                     "expected_model", "expected_experiment",
                     "difficulty", "source_reference", "expert_label_status"])
    for q in questions:
        writer.writerow(list(q))

print(f"Created {len(questions)} questions in titanium_fatigue_bench.csv")

# Count stats
types = {}
diffs = {}
for q in questions:
    t = q[1]
    d = q[8]
    types[t] = types.get(t, 0) + 1
    diffs[d] = diffs.get(d, 0) + 1
print("Types:", dict(types))
print("Difficulty:", dict(diffs))
