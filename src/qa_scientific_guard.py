"""Reject identifiable contradictions of PDF-bound scientific assertions."""
from __future__ import annotations

import math
import re
import unicodedata

from src.qa_spatial_evidence import stress_values

_CENSORING = r"run[ -]?out|(?:右)?删失|未断(?:裂)?|未失效|censor(?:ed|ing)|unbroken"
_FREQUENCY_STOP = r"(?:共振)?频率下降|(?:resonan\w+\s+)?frequency drop"
_EXACT_EVENT = (r"(?<!未)(?<!不)(?<!未完全)(?<!未完整)(?:完全|完整|实际)?断裂(?:周次|寿命|点|终点)?"
                r"|精确(?:的)?(?:失效|寿命|疲劳寿命)"
                r"|(?:失效|萌生)寿命|(?:裂纹)?萌生周次|complete fracture|exact (?:failure|lifetime)")
_EVENT_LINK = (r"(?:等同(?:于)?|等于|视为|当(?:作|成)?|作为|属于|就是|算作|记(?:录)?为|计为|代表|意味着|是|为|即"
               r"|means|is(?:\s+an?)?|equals|counts as)")
_EVENT_NEGATION = re.compile(r"不能|不可|不得|不应|不确定|无法|未(?:能|给出|证明|证实|报道)|尚(?:未|无)|没有证据"
                             r"|不等(?:于|同)|并非|不是|不代表|不意味着|无从|\bnot\b", re.I)
_UNCERTAIN = re.compile(r"可能|也许|假设|推测|潜在|取决于|是否|待验证|\b(?:may|might|could)\b", re.I)
_SLOPE = re.compile(r"Basquin|S[–—-]N|斜率|slope|拟合指数", re.I)
_DIRECTION = re.compile(r"偏(?:陡|平|高|低|大|小)|[上下]偏|高估|低估|更[陡平大小]|变[陡平大小]"
                        r"|斜率.{0,8}(?:增加|减小|增大|降低|升高)|upward|downward|steeper|flatter", re.I)
_EXPONENT_DIGITS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
_STRESS_MPA = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*MPa", re.I)
_CYCLE_POWER = re.compile(r"(?:(?P<factor>\d+(?:\.\d+)?)\s*[×x*]\s*)?10\s*\^\s*\{?(?P<power>[0-9]{1,2})(?!\d)"
                          r"|(?P<decimal>\d+(?:\.\d+)?)\s*e\+?(?P<exponent>[0-9]{1,2})(?!\d)", re.I)
_CYCLE_COUNT = re.compile(r"(?<![\d.])(?P<count>\d{1,3}(?:,\d{3})+|\d{5,})\s*(?:周(?:次)?|cycles?)", re.I)
_CYCLE_PREFIX = re.compile(r"^\s*(?:[/=:：≥]|时在|条件下|下|在|达到|(?:的)?(?:断裂)?(?:寿命|周次)为|为)*\s*")
_LI_GROUP = re.compile(r"\b(?:HC|HU|DU)\b", re.I | re.ASCII)
_FRACTURE_OBSERVED = re.compile(r"(?:已经|实际|发生|最终|时|后)\s*断裂|(?<!未)断裂(?:寿命|周次|终点)(?:为|是|达)"
                                r"|\b(?:fractured|failed)\s+at\b", re.I)


def _li_runout_error(text, records):
    observations = {float(stress): cycles for item in records
                    if (item["experiment_id"], item.get("group_id"), item["conditions"]["endpoint_type"])
                    == ("frequency-geometry-fatigue", "HU", "RIGHT_CENSORED_RUNOUT")
                    for stress, cycles in item["fields"].get("observations", [])}
    if not observations:
        return ""
    notation = re.sub("[⁰¹²³⁴⁵⁶⁷⁸⁹]+", lambda m: ("" if m.start() and text[m.start()-1] == "^" else "^")
                      + m[0].translate(_EXPONENT_DIGITS), text)
    notation = unicodedata.normalize("NFKC", notation).replace(r"\times", "×")
    stresses = list(_STRESS_MPA.finditer(notation))
    group = None
    start = 0
    for index, hit in enumerate(stresses):
        left = notation[start:hit.start()]
        if groups := _LI_GROUP.findall(left):
            group = groups[-1].upper()
        start = hit.end()
        right = notation[start:stresses[index+1].start() if index+1 < len(stresses) else len(notation)]
        # A new named group belongs to the next measurement, not this one.
        fragment = _LI_GROUP.split(right, maxsplit=1)[0][:70]
        stress = float(hit[1])
        expected = observations.get(stress)
        if expected is None:
            continue
        censored = bool(re.search(_CENSORING, fragment, re.I))
        if group is None and not censored:
            continue
        cycle_start = _CYCLE_PREFIX.match(fragment).end()
        cycle = _CYCLE_POWER.match(fragment, cycle_start) or _CYCLE_COUNT.match(fragment, cycle_start)
        if not cycle:
            continue
        fields = cycle.groupdict()
        if fields.get("count"):
            cycles = int(fields["count"].replace(",", ""))
        else:
            first = fields.get("factor") or fields.get("decimal") or "1"
            cycles = float(first) * 10 ** int(fields.get("power") or fields["exponent"])
        if (group == "HU" and cycles == expected and _FRACTURE_OBSERVED.search(fragment)
                and not _EVENT_NEGATION.search(fragment)):
            return "RUNOUT_AS_OBSERVED_FRACTURE"
        if group not in {None, "HU"} and censored:
            return "RUNOUT_GROUP_MISMATCH"
        if group in {None, "HU"} and censored and cycles != expected:
            return "RUNOUT_STRESS_CYCLE_PAIR_MISMATCH"
    return ""


def _endpoint_error(text, records):
    endpoints = set()
    for record in records:
        value = record["conditions"]["endpoint_type"]
        endpoints.update(value if isinstance(value, list) else (value,))
    subjects = []
    if "RIGHT_CENSORED_RUNOUT" in endpoints:
        subjects.append(_CENSORING)
    if "RESONANCE_FREQUENCY_DROP" in endpoints:
        subjects.append(_FREQUENCY_STOP)
    if not subjects:
        return ""
    endpoint = "(?:" + "|".join(subjects) + ")"
    equivalence = re.compile(rf"(?:{endpoint}.{{0,18}}?{_EVENT_LINK}.{{0,16}}?(?:{_EXACT_EVENT})"
                             rf"|(?:{_EXACT_EVENT}).{{0,18}}?{_EVENT_LINK}.{{0,16}}?{endpoint})", re.I)
    context_contains_censoring = bool(re.search(_CENSORING, text, re.I))
    context_contains_fit = bool(_SLOPE.search(text))
    for clause in re.split(r"[，,。；;！？]|但是?|然而|不过", text):
        if _EVENT_NEGATION.search(clause):
            continue
        hypothetical_misuse = re.search(r"(?:若|如果|假如|一旦).{0,12}(?:把|将|视为|当作)", clause)
        if not hypothetical_misuse and equivalence.search(clause):
            return "ENDPOINT_EQUIVALENCE_UNSUPPORTED"
        if ("RIGHT_CENSORED_RUNOUT" in endpoints and context_contains_censoring and context_contains_fit
                and _DIRECTION.search(clause) and not _UNCERTAIN.search(clause)):
            return "UNPROVEN_CENSORING_BIAS_DIRECTION"
    return ""


def _typed_stress_conflict(text, records):
    pairs = {(item["fields"]["nominal_maximum_stress_MPa"], item["fields"]["stress_ratio"])
             for item in records if "nominal_maximum_stress_MPa" in item["fields"]
             and "stress_ratio" in item["fields"]}
    if len(pairs) != 1:
        return False
    maximum, ratio = next(iter(pairs))
    nominal = stress_values(maximum, unit="MPa", ratio=ratio)
    labels = {"σm": "mean", "平均应力": "mean", "σa": "amplitude", "应力幅": "amplitude",
              "σmin": "minimum", "最小应力": "minimum", "Δσ": "range", "应力范围": "range"}
    for match in re.finditer(r"(σmin|σm|σa|平均应力|应力幅|最小应力|Δσ|应力范围)"
                             r"\s*(?:[=:：≈]|为)\s*(\d+(?:\.\d+)?)\s*MPa", text):
        if not math.isclose(float(match[2]), nominal[labels[match[1]]], rel_tol=.005, abs_tol=.5):
            return True
    return False



def _reason(text, records):
    if _typed_stress_conflict(text, records):
        return "NOMINAL_STRESS_MATH_CONTRADICTS_BOUND_EXTREMA"
    features = {r.get("feature") for r in records}
    experiments = {r["experiment_id"] for r in records}
    alloys = {r["paper_id"]: r["fields"]["nominal_alloy"] for r in records
              if r["fields"].get("nominal_alloy")}
    if len(alloys) >= 2 and len(set(alloys.values())) == 1:
        if re.search(r"牌号[、，\w/()（）]{0,40}(?:均不同|不同|不相同)|不同(?:的)?(?:合金|材料)牌号", text):
            return "UNSUPPORTED_NOMINAL_ALLOY_GRADE_DIFFERENCE"
    if ("acquesta_table4" in features and re.search(r"250\s*[%％]", text) and
            re.search(r"约为|约是|约250\s*[%％]于|是.{0,20}的250\s*[%％]", text)
            and not re.search(r"高|长|提升|增加|增幅|greater|longer", text, re.I)):
        return "PERCENT_INCREASE_AS_RATIO_TO_BASELINE"
    if any(r.get("group_id") == "UHF" and r["fields"].get("test_temperature") == "UNKNOWN"
           for r in records):
        if re.search(r"\bUHF\b", text, re.I) and "室温" in text:
            if not re.search(r"未报告|未知|未确认|不能|比较组|对比组", text):
                return "AMBIENT_TEMPERATURE_TRANSFERRED_ACROSS_GROUPS"
    if "wire-preparation" in experiments and re.search(r"1193\s*K", text, re.I):
        if re.search(r"固溶|均匀化|solution treatment|homogeniz", text, re.I) and not re.search(r"未指明|未明确|未知", text):
            return "UNSUPPORTED_LABEL_FOR_WIRE_HEAT_TREATMENT"
    if "yi_figure139" in features and re.search(r"P[023]–P[123]|P[23]-(?:HIP|SR)|P2/P3", text, re.I):
        if "批次" in text and not re.search(r"未知|是否|未(?:提供|报告|确认|详述|召回)|无法|不能", text):
            return "UNVERIFIED_MEANING_OF_FIGURE_SERIES"
    if "frequency-geometry-fatigue" in experiments and re.search(r"630\s*MPa", text, re.I):
        if re.search(r"(?:未断|未失效|runout|右删失)", text, re.I):
            return "UNMARKED_HC_RECORD_MISLABELLED_AS_RUNOUT"
    if endpoint_error := _endpoint_error(text, records):
        return endpoint_error
    if runout_error := _li_runout_error(text, records):
        return runout_error
    negative = r"不能|并非|不等于|不同于|不可|不得|而非|不是|不适用|未(?:能|报告|观察|断裂|见)|\bnot\b"
    if re.search(negative, text, re.I):
        return ""
    if "han_table2" in features:
        for label, expected in ((r"\b[lℓ]_{?n}?|距表面|距离", 0), (r"sqrt\s*area|√\s*area|√面积", 96)):
            match = re.search(r"(?:" + label + r")\s*[*_{} ]*(?:[=:：]|为)\s*([0-9]+)\s*[µμu]m", text, re.I)
            if match and int(match[1]) != expected:
                return "SPECIMEN_121_TABLE_COLUMN_CONFLICT"
        if re.search(r"(?:micro[- ]?ct|勾选).{0,8}(?:√\s*1\s*[µμu]m|1\s*[µμu]m)", text, re.I):
            return "MICRO_CT_MARK_AS_LENGTH"
    if "yi_figure139" in features:
        if re.search(r"(?:(?:图|Fig\.?)\s*139|P[23]-(?:HIP|SR)|YZ-overload|ZY-constant)", text, re.I):
            if re.search(r"钛合金|Ti[-–]?6Al[-–]?4V|试件编号|S[-–]N\s*寿命", text, re.I) and not re.search(r"IN625|综述标签", text, re.I):
                return "REVIEW_FIGURE_MATERIAL_OR_ENDPOINT_CONFLICT"
    if "axial-HCF" in experiments:
        if re.search(r"\bHCF\b|高周疲劳", text, re.I) and not re.search(r"\bVHCF\b|130\s*Hz", text, re.I):
            if re.search(r"20(?:\s*[±+]\s*0\.5)?\s*kHz|20[ ,]?000\s*Hz", text, re.I):
                return "HCF_INHERITED_VHCF_FREQUENCY"
    if any(r["role"] == "CITED_PRIOR_EXPERIMENT" for r in records):
        if re.search(r"人工(?:内[部在])?缺陷|预制(?:内部)?缺陷|artificial defect", text, re.I):
            if re.search(r"(?:Han|Materialise|本研究).{0,18}(?:制备|制作|制造|使用)", text, re.I) and not re.search(r"Junet|前报|二手|引用|转引", text, re.I):
                return "CITED_SPECIMEN_REASSIGNED_TO_CURRENT_STUDY"
    if any(r.get("group_id") == "HCF-B" for r in records):
        if re.search(r"(?:中介|孔隙|残余应力|组织).{0,20}(?:是|属于|构成|混杂)", text, re.I) and "混杂" in text:
            return "TREATMENT_MEDIATOR_AS_BASELINE_CONFOUNDER"
        if re.search(r"(?:报告|观察到|表明).{0,20}(?:萌生|起裂)寿命更", text, re.I):
            return "TOTAL_LIFE_AS_INITIATION_LIFE"
    if "EP-fatigue" in experiments:
        if re.search(r"250\s*MPa", text, re.I) and re.search(r"实测|实验验证|试验观测", text) and not re.search(r"外推|预测|模型", text):
            return "MODEL_EXTRAPOLATION_AS_MEASURED_EVENT"
        if re.search(r"疲劳.{0,12}(?:温度|试验).{0,8}(?:室温|室内温度)", text) and not re.search(r"电解|抛光|未明确|未知", text):
            return "ELECTROLYTE_TEMPERATURE_AS_FATIGUE_CONDITION"
    return ""


def check_scientific_units(answer, rows):
    """Withdraw identifiable incompatible lines, retaining raw audit evidence."""
    records = [record for row in rows for record in row.get("structured_evidence", [])]
    if not records:
        return answer, []
    audit, retained = [], []
    for line in answer.splitlines(keepends=True):
        stripped = re.sub(r"\[\s*S\d+[^\]]*\]", "", line)
        reason = _reason(stripped, records)
        if reason:
            audit.append({"reason": reason, "withdrawn": line.strip()})
        else:
            retained.append(line)
    return "".join(retained), audit


def frequency_geometry_pairs(question, rows):
    """Report witnessed comparisons between the three groups of one experiment."""
    if not all(re.search(r"(?<![A-Za-z0-9])" + group + r"(?![A-Za-z0-9])", question, re.I)
               for group in ("HC", "HU", "DU")):
        return []
    required = {"geometry", "minimum_diameter_mm", "transition_radius_mm",
                "frequency_hz", "loading", "cooling", "surface", "stress_ratio"}
    for row in rows:
        if not row.get("structured_binding_verified"):
            continue
        groups = {record["group_id"]: record["fields"] for record in row.get("structured_evidence", [])
                  if record["experiment_id"] == "frequency-geometry-fatigue"
                  and record["role"] == "DIRECT_EXPERIMENT"
                  and record.get("group_id") in {"HC", "HU", "DU"}
                  and required <= record["fields"].keys()}
        if groups.keys() != {"HC", "HU", "DU"}:
            continue

        def geometry(fields):
            parallel = fields.get("parallel_length_mm")
            length = f"，等直段 {parallel:g} mm" if parallel is not None else ""
            return (f'{fields["geometry"]}（最小直径 {fields["minimum_diameter_mm"]:g} mm，'
                    f'过渡半径 {fields["transition_radius_mm"]:g} mm{length}）')

        def loading(fields):
            hz = fields["frequency_hz"]
            frequency = f"{hz:g} Hz" if hz < 1000 else f"{hz/1000:g} kHz"
            cooling = {"UNKNOWN": "所核方法段未说明冷却",
                       "compressed cold air": "使用压缩冷空气降温"}.get(fields["cooling"], fields["cooling"])
            return f'{frequency}、{fields["loading"]}，{cooling}'

        pairs = []
        for left_id, right_id in (("HC", "HU"), ("HC", "DU"), ("HU", "DU")):
            left, right = groups[left_id], groups[right_id]
            series = (f"同为 {loading(left)}"
                      if all(left[key] == right[key] for key in ("frequency_hz", "loading", "cooling"))
                      else f"{left_id} 为 {loading(left)}；{right_id} 为 {loading(right)}")
            pairs.append((row["citation_id"], f"{left_id}–{right_id}（原文方法／Fig. 3）：{series}；"
                          f"几何分别为 {geometry(left)} 与 {geometry(right)}。"))
        pairs.append((row["citation_id"], "三组同为 Ti-6Al-2Sn-2Zr-3Mo-X、R=−1、试验段磨抛、室温。"
                      "组对条件可作定性比较；低频与超声对比的观测差异不足以单独归因于频率。"))
        return pairs
    return []


def verified_source_notes(question, rows):
    """Display local observations and typed calculations from checked cells."""
    result = frequency_geometry_pairs(question, rows)
    same_alloy = {}
    for row in rows:
        for record in row.get("structured_evidence", []):
            feature = record.get("feature")
            fields = record.get("fields", {})
            text = record["summary"]
            if fields.get("nominal_alloy"):
                same_alloy.setdefault(record["paper_id"], (fields["nominal_alloy"], row["citation_id"]))
            if feature == "han_table2":
                if not re.search(r"\b121\b|Table\s*2", question, re.I):
                    continue
                layout = record["layout"]
                cells = {cell["field"]: cell["value"] for cell in layout["cells"]}
                text += (f' 原文名义 σmax={cells["nominal_maximum_stress"]} MPa、'
                         f'R={cells["nominal_stress_ratio"]}、断裂 {cells["cycles_to_failure"]:,} 周。')
                if re.search(r"最大应力|应力幅|FEM|平均应力|应力定义", question, re.I):
                    nominal = layout["stress_calculations"]["nominal_MPa_computed"]
                    local = layout["stress_calculations"]["FEM_local_MPa_computed"]
                    text += (f' 系统计算：名义应力幅 {nominal["amplitude"]:g} MPa、平均 {nominal["mean"]:g} MPa；'
                             f'FEM 局部范围 {local["range"]:g} MPa、幅 {local["amplitude"]:g} MPa、'
                             f'平均 {local["mean"]:g} MPa、局部 R≈{local["ratio"]:.4f}。')
            if (record["experiment_id"] == "EP-fatigue" and "nominal_maximum_stress_MPa" in fields
                    and re.search(r"最大应力|应力幅|平均应力", question)):
                values = stress_values(fields["nominal_maximum_stress_MPa"], unit="MPa",
                                       ratio=fields["stress_ratio"])
                text += (f' 系统计算：名义应力幅 {values["amplitude"]:g} MPa、'
                         f'平均应力 {values["mean"]:g} MPa。')
            if feature == "acquesta_table4":
                cycles_by_specimen = fields["cycles_by_specimen"]
                text += " " + "；".join(f"{key} {cycles:,} 周" for key, cycles in cycles_by_specimen.items()) + "。"
                treated = sum(n for key, n in cycles_by_specimen.items() if key.endswith("_EP"))
                untreated = sum(n for key, n in cycles_by_specimen.items() if key.endswith("_as-built"))
                ratio = treated / untreated
                text += f" 系统按原表两组各四件计算，EP 均值约为 as-built 的 {ratio:.2f} 倍，约高 {(ratio-1)*100:.0f}%。"
            if record["role"] in {"CITED_PRIOR_EXPERIMENT", "REANALYSIS_OF_PRIOR_SPECIMENS", "REVIEW_CITATION"}:
                text = "来源谱系：" + text
            elif record["role"] in {"AUTHOR_INTERPRETATION", "AUTHOR_MODEL"}:
                text = "作者解释／模型：" + text
            result.append((row["citation_id"], text))
    if len(same_alloy) == 2 and len({alloy for alloy, _ in same_alloy.values()}) == 1:
        (alloy, first), (_, second) = same_alloy.values()
        result.insert(0, (first, f"两篇原文均为 {alloy} 名义合金；丝材与粉末、制造及后处理条件各自核对。 [{second}]"))
    return result
