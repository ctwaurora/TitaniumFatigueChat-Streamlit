"""Typed cells for the two PDF-backed fatigue comparison tables."""
from __future__ import annotations

import re
from decimal import Decimal
import unicodedata

from src.qa_citation_support import CITATION

_ZANG = "PAPER_3576570D39051039"
_LI = "PAPER_447C966034120E72"
_HAN = "PAPER_078957D521602C16"
_NUMBER = r"\d+(?:\.\d+)?"


def groups(label):
    names = re.findall(r"(?<![A-Za-z0-9-])(?:HCF-[A-E]|FCG-[A-E]|HC|HU|DU|AM-machined)(?![A-Za-z0-9-])",
                      label, re.I)
    if shorthand := re.search(r"(HCF|FCG)-([A-E])/([A-E])\b", label, re.I):
        names.append(f"{shorthand[1]}-{shorthand[3]}")
    return tuple(dict.fromkeys("AM-machined" if x.lower() == "am-machined" else x.upper() for x in names))


def verified_group_records(rows, named):
    for row in rows:
        if row.get("structured_binding_verified"):
            for record in row.get("structured_evidence", []):
                if (record.get("group_id") in named and record.get("role") == "DIRECT_EXPERIMENT"
                        and record.get("paper_id") == row.get("paper_id")
                        and record.get("pdf_sha256") == row.get("file_hash_sha256")
                        and record.get("physical_page") == row.get("page_number")):
                    yield row, record


def _zang_match(text, header, record):
    layout = record.get("layout") or {}
    if layout.get("label") != "Table 1":
        return None
    values = {c["column_id"]: c["raw"] for c in layout["cells"]}
    fields = record["fields"]
    if "制造" in header or "热处理" in header or "缺陷" in header:
        parts = re.split(r"[·、，,/+；;]+", text)
        for item in parts:
            item = item.strip().lower()
            simple = {"slm": values["manufacturing"] == "SLM",
                      "wrought": values["manufacturing"] == "Wrought",
                      "锻造": values["manufacturing"] == "Wrought", "锻件": values["manufacturing"] == "Wrought",
                      "退火": values["annealed"] == "Yes", "喷丸": values["shot_peened"] == "Yes",
                      "hip": values["hip"] == "Yes", "hip 有": values["hip"] == "Yes",
                      "hip 无": values["hip"] == "No", "无hip": values["hip"] == "No",
                      "无缺陷": values["prefabricated_defect"] == "None",
                      "无预置缺陷": values["prefabricated_defect"] == "None"}
            if item in simple:
                if not simple[item]:
                    return False
            elif item in {"x", "z"}:
                # An X/Z composite is validated by the caller against ordered groups.
                if item.upper() != values["orientation"]:
                    return False
            elif size := re.fullmatch(rf"(?:预置\s*({_NUMBER})\s*mm|({_NUMBER})\s*mm\s*(?:预置)?(?:球形?|球状)?缺陷)", item):
                if values["prefabricated_defect"] == "None" or float(size[1] or size[2]) != float(values["prefabricated_defect"]):
                    return False
            else:
                return None
        return bool(parts)
    if "加载" in header or "频率" in header:
        hz = re.search(rf"({_NUMBER})\s*Hz\b", text, re.I)
        ratio = re.search(rf"R\s*=\s*([−-]?{_NUMBER})", text)
        stress = re.search(rf"σ\s*max\s*({_NUMBER}(?:\s*/\s*{_NUMBER})*)\s*MPa", text, re.I)
        waveform = re.search(r"力控(?:恒幅)?正弦|载荷控制(?:恒幅)?正弦", text)
        if not (hz or ratio or stress or waveform):
            return None
        residual = text
        for match in (hz, ratio, stress, waveform):
            if match:
                residual = residual.replace(match[0], "", 1)
        if re.sub(r"[\s,，、·；;。]+", "", residual):
            return None
        return ((not hz or float(hz[1]) == fields.get("frequency_hz"))
                and (not ratio or float(ratio[1].replace("−", "-")) == fields.get("stress_ratio"))
                and (not waveform or fields.get("loading_control") == "force controlled constant amplitude sinusoidal")
                and (not stress or set(map(float, stress[1].split("/"))) <= set(fields.get("nominal_maximum_stresses_MPa", []))))
    return None


def _li_match(text, header, record):
    fields = record["fields"]
    layout = record.get("layout") or {}
    if "应力定义" in header and text == "σa":
        return True if fields.get("stress_quantity") == "stress amplitude" else None
    if layout.get("label") != "Figure 3":
        return None
    if "几何" in header:
        parts = re.split(r"[，,、；;]+", text)
        keys = {"d": "minimum_diameter_mm", "最小直径": "minimum_diameter_mm",
                "r": "transition_radius_mm", "过渡半径": "transition_radius_mm", "等直段": "parallel_length_mm"}
        for item in map(str.strip, parts):
            if item.casefold() in {"hourglass", "dogbone", "沙漏形", "狗骨形"}:
                if {"沙漏形": "hourglass", "狗骨形": "dogbone"}.get(item, item.casefold()) != fields["geometry"]:
                    return False
            elif value := re.fullmatch(rf"(d|r|最小直径|过渡半径|等直段)\s*[=:：]?\s*({_NUMBER})\s*(\w+)", item, re.I):
                if value[3].casefold() != "mm" or float(value[2]) != fields.get(keys[value[1].lower()]):
                    return False
            else:
                return None
        return bool(parts)
    if "材料" in header:
        return text.upper() == "TI-6AL-2SN-2ZR-3MO-X"
    if "冷却" in header:
        return text == "压缩冷空气" and fields.get("cooling") == "compressed cold air"
    if "环境" in header or "温度" in header:
        if text in {"室温", "室温空气", "室温，空气"}:
            return fields.get("temperature") == "room temperature" and ("空气" not in text or fields.get("environment") == "air")
    if "载荷" in header or "加载" in header or "控制" in header or "频率" in header:
        hz = re.search(rf"({_NUMBER})\s*(k?)Hz", text, re.I)
        equipment = re.search(r"MTS Landmark|USF-2000", text, re.I)
        continuous = re.search(r"连续|无间歇", text)
        residual = text
        for match in (hz, equipment, continuous):
            if match:
                residual = residual.replace(match[0], "", 1)
        if not (hz or equipment or continuous) or re.sub(r"[\s,，、·；;。]+", "", residual):
            return None
        return ((not hz or float(hz[1]) * (1000 if hz[2] else 1) == fields["frequency_hz"])
                and (not equipment or equipment[0].casefold() in fields["loading"].casefold())
                and (not continuous or fields.get("continuous") is True))
    return None


def typed_cell(text, header, named, rows):
    records = list(verified_group_records(rows, named))
    matched = {}
    for row, record in records:
        paper = row["paper_id"]
        value = text
        if paper == _ZANG and len(named) == 2 and re.search(r"\bX/Z\b", text):
            value = text.replace("X/Z", "XZ"[named.index(record["group_id"])], 1)
        match = (_zang_match(value, header, record) if paper == _ZANG
                 else _li_match(value, header, record) if paper == _LI
                 else _han_match(value, header, record) if paper == _HAN else None)
        if match is False:
            return "TYPED_GROUP_CELL_CONTRADICTION", []
        if match:
            matched[record["group_id"]] = (row, record)
    return ("", list(matched.values())) if named and set(named) <= matched.keys() else (None, [])


def _han_match(text, header, record):
    if "应力定义" in header and text in {"名义σmax与FEM局部σmax/σmin分列", "名义σmax、FEM局部σmax/σmin"}:
        layout = record.get("layout") or {}
        columns = {c.get("field") for c in layout.get("cells", [])}
        return True if {"nominal_maximum_stress", "fem_local_maximum_stress",
                        "fem_local_minimum_stress"} <= columns else None
    return None


_STRESS_WORDS = {"最大应力": "maximum", "最小应力": "minimum", "应力范围": "range",
                 "应力幅": "amplitude", "平均应力": "mean", "应力比": "ratio"}
_STRESS_SYMBOLS = {"σmax": "maximum", "σmin": "minimum", "δσ": "range",
                   "σa": "amplitude", "σm": "mean", "r": "ratio"}
_STRESS_SCOPE = r"(?:fem局部|fem|局部|local|名义|nom(?:inal)?)"
_STRESS_SYMBOL = "|".join(_STRESS_SYMBOLS)
_STRESS_NUMBER = r"[+−-]?\d+(?:\.\d+)?"
_STRESS_VALUE = re.compile(
    rf"(?<![a-z0-9])(?:(?P<prefix>{_STRESS_SCOPE})(?P<label>{'|'.join(_STRESS_WORDS)}|{_STRESS_SYMBOL})"
    rf"|(?P<symbol>{_STRESS_SYMBOL}),?(?P<suffix>{_STRESS_SCOPE}))"
    rf"(?:约为|等于|为|是|≈|=|:)?(?P<value>{_STRESS_NUMBER})"
    rf"(?:/(?P<divisor>{_STRESS_NUMBER}))?(?:[=≈](?P<result>{_STRESS_NUMBER}))?"
    r"(?P<unit>[a-zµμ]+|%)?(?![\d.a-z/])",
)
_STRESS_SPECIMEN = re.compile(r"(?:试件|试样|样品|specimen|sample)(?:编号|号|id)?[:#]?(\d+)|(\d+)(?:号|#)(?:试件|试样|样品)")
_STRESS_PREFIX = re.compile(r"^(?:据|按|由|根据)?(?:原文|表2|table2)*(?:直接)?(?:报告|给出|列出)?[:：]?[的中，,:]*")


def _han_record(rows):
    return next((item for row, item in verified_group_records(rows, {"AM-machined"})
                 if row["paper_id"] == _HAN and item.get("specimen_id") == "121"
                 and (item.get("layout") or {}).get("label") == "Table 2"), None)


def _stress_text(claim):
    return re.sub(r"[\s*$`_{}\\]", "", unicodedata.normalize("NFKC", claim).lower())


_HAN_REPORTED_FIELDS = {
    "试件号": "specimen_id", "试件编号": "specimen_id",
    "σmax,nom": "nominal_maximum_stress", "名义σmax": "nominal_maximum_stress",
    "r": "nominal_stress_ratio", "r(名义)": "nominal_stress_ratio",
    "nf": "cycles_to_failure", "ln": "distance_to_surface", "√area": "sqrt_area",
    "σmax,fem": "fem_local_maximum_stress", "σmin,fem": "fem_local_minimum_stress",
}
_HAN_CALCULATIONS = {
    "σmin,nom": ("σmin,nom", "nominal"),
    "σa,nom": ("σa,nom", "nominal"),
    "σm,nom": ("σm,nom", "nominal"),
    "δσ,nom": ("δσ,nom", "nominal"),
    "σa,fem": ("σa,fem", "fem"),
    "σm,fem": ("σm,fem", "fem"),
    "δσ,fem": ("δσ,fem", "fem"),
    "rfem": ("r,fem", "fem"),
    "r,fem": ("r,fem", "fem"),
    "局部r": ("r,fem", "fem"),
    "局部σa": ("σa,fem", "fem"),
    "局部σm": ("σm,fem", "fem"),
    "fem局部r": ("r,fem", "fem"),
    "fem局部σa": ("σa,fem", "fem"),
    "fem局部σm": ("σm,fem", "fem"),
}
_HAN_OPERANDS = {
    "nominal": ("nominal_maximum_stress", "nominal_stress_ratio"),
    "fem": ("fem_local_maximum_stress", "fem_local_minimum_stress"),
}


def han_table_field(label):
    """Resolve labels used in scalar rows without interpreting free prose."""
    stem = _stress_text(label)
    reported = _HAN_REPORTED_FIELDS.get(stem)
    if reported:
        return reported, (), label
    stem, assigned, expression = stem.partition("=")
    if assigned and not re.fullmatch(r"[\d.,+−\-×*/()]+", expression):
        return None, (), label
    calculation = _HAN_CALCULATIONS.get(stem)
    return ((calculation[0], _HAN_OPERANDS[calculation[1]], label.split("=", 1)[0].split("＝", 1)[0])
            if calculation else (None, (), label))


def han_table_scalar(text, field, calculated, rows):
    record = _han_record(rows)
    if not record:
        return "STRESS_TABLE_ROW_NOT_BOUND", None
    compact = _stress_text(text)
    if calculated:
        if not re.fullmatch(rf"≈?{_STRESS_NUMBER}(?:gpa|mpa|kpa|pa)?", compact):
            return "HAN_REPORTED_CELL_MISMATCH", None
        error, kind = han_stress_check(f"试件121的{field}={compact.removeprefix('≈')}", rows)
        if error is None or not error and kind != "MACHINE_CALCULATION":
            return "HAN_REPORTED_CELL_MISMATCH", None
        return error, record
    cell = next((item for item in record["layout"].get("cells", []) if item["field"] == field), None)
    if not cell:
        return "STRESS_TABLE_ROW_NOT_BOUND", None
    value = re.fullmatch(r"(?P<number>[+−-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?P<unit>[a-zµμ]+|周(?:次)?)?", compact)
    if not value:
        return "HAN_REPORTED_CELL_MISMATCH", None
    unit = value["unit"]
    unit = {"周": "cycles", "周次": "cycles", "cycle": "cycles", "µm": "μm"}.get(unit, unit)
    expected_unit = cell.get("unit")
    if expected_unit:
        expected_unit = expected_unit.lower()
    number = Decimal(value["number"].replace(",", "").replace("−", "-"))
    error = "" if unit == expected_unit and number == Decimal(str(cell["value"])) else "HAN_REPORTED_CELL_MISMATCH"
    return error, record


def han_stress_check(claim, rows):
    """Validate scalar nominal/FEM stress assertions against the exact Table 2 row."""
    if not any(row.get("paper_id") == _HAN for row in rows):
        return None, None
    compact = _stress_text(claim)
    matches = tuple(_STRESS_VALUE.finditer(compact))
    specimens = {first or second for first, second in _STRESS_SPECIMEN.findall(compact)}
    if not matches or (specimens and "121" not in specimens):
        return None, None
    if specimens != {"121"}:
        return "STRESS_SPECIMEN_SCOPE_UNRESOLVED", None
    record = _han_record(rows)
    if not record:
        return "STRESS_TABLE_ROW_NOT_BOUND", None
    calculations = record["layout"].get("stress_calculations", {})
    kinds = set()
    for match in matches:
        scope = match["prefix"] or match["suffix"]
        label = match["label"] or match["symbol"]
        role = _STRESS_WORDS.get(label) or _STRESS_SYMBOLS[label]
        nominal = scope.startswith(("名义", "nom"))
        scoped_stress = calculations.get("nominal_MPa_computed" if nominal else "FEM_local_MPa_computed", {})
        expected = scoped_stress.get(role)
        if expected is None:
            return "STRESS_TABLE_ROW_NOT_BOUND", None
        target = Decimal(str(expected))
        value = Decimal(match["value"].replace("−", "-"))
        unit = match["unit"]
        if role == "ratio":
            if unit:
                return "STRESS_VALUE_OR_UNIT_MISMATCH", None
            if match["divisor"]:
                divisor = Decimal(match["divisor"].replace("−", "-"))
                if value != scoped_stress.get("minimum") or divisor != scoped_stress.get("maximum"):
                    return "STRESS_VALUE_OR_UNIT_MISMATCH", None
            declared_values = ([] if match["divisor"] else [value])
            if match["result"]:
                declared_values.append(Decimal(match["result"].replace("−", "-")))
            for declared in declared_values:
                places = min(max(-declared.as_tuple().exponent, 2), 6)
                if abs(declared - target) > Decimal(5).scaleb(-places - 1):
                    return "STRESS_VALUE_OR_UNIT_MISMATCH", None
        else:
            scale = {"gpa": 1000, "mpa": 1, "kpa": Decimal("0.001"), "pa": Decimal("0.000001")}.get(unit)
            if scale is None or match["divisor"] or match["result"] or value * scale != target:
                return "STRESS_VALUE_OR_UNIT_MISMATCH", None
        reported = role in ({"maximum", "ratio"} if nominal else {"maximum", "minimum"})
        kinds.add("ORIGINAL_OBSERVATION" if reported else "MACHINE_CALCULATION")
    if "MACHINE_CALCULATION" in kinds and re.search(r"(?:原文|表2)(?:直接)?(?:报告|给出|列出)", compact):
        return "STRESS_CALCULATION_ATTRIBUTED_TO_PAPER", None
    remainder = _STRESS_SPECIMEN.sub("", _STRESS_VALUE.sub("", compact))
    remainder = _STRESS_PREFIX.sub("", remainder)
    if not re.fullmatch(r"(?:的|其|计算(?:得|值)?|系统计算|据此|按定义|[，,、。.():：])*", remainder):
        return None, None
    return "", kinds.pop() if len(kinds) == 1 else "REPORTED_AND_CALCULATED"


def han_reported_quantities(claim, rows):
    """Recognize reported cells omitted by flat PDF text's mathematical fonts."""
    if not any(row.get("paper_id") == _HAN for row in rows):
        return "", set()
    compact = _stress_text(claim)
    if {first or second for first, second in _STRESS_SPECIMEN.findall(compact)} != {"121"}:
        return "", set()
    record = _han_record(rows)
    if not record:
        return "", set()
    cells = {cell["field"]: cell["value"] for cell in record["layout"].get("cells", [])}
    if not cells:
        return "", set()
    quantities = set()
    for label, fields, unit in (
        (r"名义σmax", ("nominal_maximum_stress",), "mpa"),
        (r"(?:^|[、,，:(])r", ("nominal_stress_ratio",), ""),
        (r"(?:fem局部|fem|局部)σmax/σmin", ("fem_local_maximum_stress", "fem_local_minimum_stress"), "mpa"),
        (r"ln", ("distance_to_surface",), r"[µμ]m"),
        (r"√area", ("sqrt_area",), r"[µμ]m"),
    ):
        values = "/".join(f"({_STRESS_NUMBER})" for _ in fields)
        for match in re.finditer(rf"{label}[:=为]{values}{unit}(?![a-z\d.])", compact):
            numbers = tuple(float(value.replace("−", "-")) for value in match.groups())
            if numbers != tuple(cells.get(field) for field in fields):
                return "HAN_REPORTED_CELL_MISMATCH", set()
            if unit == "mpa":
                quantities.update((value, "mpa") for value in numbers)
            else:
                quantities.add((numbers[0], "μm" if unit else "R"))
    return "", quantities


def _absence_keys(text, header):
    scope = text if re.search(r"控制|频率|冷却|环境|温度|热处理", text) else header
    return {key for pattern, key in (("控制", "loading_control"), ("频率", "frequency_hz"),
            ("冷却", "cooling"), ("环境|温度", "temperature"), ("热处理|工艺", "manufacturing_schedule"))
            if re.search(pattern, scope)}


def scoped_unknown(text, header, named, rows):
    method = r"(?:频率|(?:加载|载荷)?控制(?:变量|方式|类型)?|冷却方式|环境|热处理)"
    if not re.fullmatch(r"(?:所核|已核)?(?:对)?(?:方法段|物理第\d+页)?(?:的)?"
                        rf"(?:{method}(?:[/、，]{method})*)?(?:未知|未报告|未说明|未确认|未召回)[。]?", text):
        return None
    keys = _absence_keys(text, header)
    for row, record in verified_group_records(rows, named):
        fields = record["fields"]
        scoped = set(fields.get("not_stated_in_page_method", []) + fields.get("not_stated_in_method_step_ii", []))
        if keys and keys <= scoped:
            return row, record
    return None


def _zang_records(rows, role):
    for row in rows:
        if row.get("paper_id") != _ZANG or not row.get("structured_binding_verified"):
            continue
        for record in row.get("structured_evidence", ()):
            if (record.get("paper_id") == _ZANG and record.get("physical_page") == row.get("page_number")
                    and record.get("pdf_sha256") == row.get("file_hash_sha256") and record.get("role") == role):
                yield record


def zang_reliability_error(text, rows):
    """Keep the two reliability judgments separate from mean life and growth resistance."""
    if not any(row.get("paper_id") == _ZANG for row in rows):
        return None
    if re.fullmatch(r"[\s，。]*(?:平均)?(?:疲劳)?寿命(?:的)?(?:提高|改善|提升)"
                    r"(?:并)?(?:不等于|不代表)(?:疲劳)?可靠性(?:的)?(?:提高|改善|提升)[\s，。]*", text):
        return None
    variability = r"(?:离散性?|分散性?|变异性?|散布)"
    if not re.search(r"可靠性|" + variability, text):
        return None
    growth = bool(re.search(r"\bFCG\b|裂纹扩展|da/dN", text, re.I))
    record = next((entry for entry in _zang_records(rows, "AUTHOR_INTERPRETATION" if growth else "DIRECT_EXPERIMENT")
                   if entry["experiment_id"] == ("FCG" if growth else "HCF")
                   and entry["fields"].get("reliability_qualification")
                   == ("variability_suggests_no_improvement" if growth else "not_obviously_enhanced")), None)
    if not record:
        return "ZANG_RELIABILITY_RESULT_NOT_BOUND"
    if re.search(r"(?:通过|经(?:过)?|做了|开展了|实施了|进行了)[^，。；;]{0,8}(?:显著性|统计|假设)检验"
                 r"|\bp\s*[<≤=]\s*0?\.\d+", text, re.I):
        return "ZANG_RELIABILITY_STATISTICAL_TEST_NOT_SUPPORTED"
    improve = r"(?:改善|提升|提高|增强|升高|增加)"
    negation = (r"未(?:见|得到)?(?:明显)?" if growth else r"(?:未(?:见|得到)?明显|没有明显)")
    negative = rf"可靠性[^，。；;、]{{0,6}}{negation}{improve}"
    remainder, supported_negative = re.subn(negative, "", text)
    if re.search(rf"可靠性[^，。；;、]{{0,9}}{improve}|{improve}(?:了)?\s*(?:(?:HCF|FCG)\s*)?(?:疲劳|裂纹扩展)?可靠性"
                 rf"|(?:消除|归零)[^，。；;、]{{0,8}}{variability}|{variability}[^，。；;、]{{0,6}}(?:为零|消失|归零)",
                 remainder, re.I):
        return "ZANG_RELIABILITY_DIRECTION_OR_QUALIFIER_MISMATCH"
    if re.search(r"锻件|锻材|锻造|wrought", text, re.I):
        if (growth and record["fields"].get("wrought_reliability_comparison") == "not_comparable"
                and re.search(r"作者|提示", text)
                and re.search(r"(?:锻件|锻材|锻造)[^，。；;、]{0,6}(?:不可比|不能相比)|(?:不可比|无法相比|不能相比于)(?:传统)?(?:锻件|锻材)", text)
                and not re.search(r"优于|好于|超过|高于|领先", text)):
            return ""
        return "ZANG_RELIABILITY_COMPARATOR_NOT_BOUND"
    if supported_negative:
        if growth and not re.search(r"作者|提示|变异|离散|可能", text):
            return "ZANG_RELIABILITY_QUALIFIER_NOT_ESTABLISHED"
        return ""
    if record["fields"]["reported_life_variability"] == "large" and re.search(rf"{variability}(?:较|很|偏)?大", text):
        return ""
    return "ZANG_RELIABILITY_QUALIFIER_NOT_ESTABLISHED"


def zang_ratio_error(text, rows, *, group_ids=(), stress_context="", earlier_table_groups=()):
    """Check the reported HIP/control quotient against the exact results page."""
    signed = rf"[-−]?{_NUMBER}"
    ratio = re.search(rf"(?<![\d.])(?P<first>{signed})(?:\s*倍?\s*[/、与和及]\s*(?P<second>{signed}))?\s*倍", text)
    if not ratio or not re.search(r"寿命", text):
        return None
    named = set(groups(text)) | set(group_ids)
    baseline_and_hip = {"HCF-A", "HCF-B"}
    actual = [float(value.replace("−", "-")) for value in ratio.groups() if value]
    mentions_hip_ratios = any(abs(value) in {7.92, 6.96} for value in actual)
    if not mentions_hip_ratios and not (named & baseline_and_hip or "HIP" in text.upper()):
        return None
    if not mentions_hip_ratios and (re.search(r"锻件|锻造|wrought", text, re.I) or "HCF-E" in named):
        return None
    if not any(row.get("paper_id") == _ZANG for row in rows):
        return None
    for record in _zang_records(rows, "DIRECT_EXPERIMENT"):
        fields = record["fields"]
        if "reported_mean_life_ratios" in fields:
            baseline, treated = fields["comparison_groups"]
            prefix = text[:ratio.start()]
            if re.search(r"(?:萌生|起裂|短裂纹|扩展|中位)(?:疲劳|裂纹|阶段|的){0,3}寿命|寿命中位数", prefix):
                return "ZANG_HCF_RATIO_ENDPOINT_MISMATCH"
            # The result is a quotient, and the reference must be its denominator.
            denominator = re.search(r"(?<![\w-])(HCF-[A-E]|[A-E])\s*(?:组)?\s*的\s*$", prefix)
            if denominator:
                subjects = groups(prefix[:denominator.start()])
            else:
                denominator = re.search(r"(?:相较|较|与)\s*(HCF-[A-E])\s*(?:组)?\s*(?:相比|比较)", prefix)
                subjects = groups(prefix[denominator.end():]) if denominator else ()
            denominator_name = denominator[1] if denominator else None
            comparison_groups = named
            if denominator_name and len(denominator_name) == 1 and group_ids == (treated,):
                matches = {group for group in earlier_table_groups if group.rsplit("-", 1)[-1] == denominator_name}
                if matches == {baseline}:
                    denominator_name = baseline
                    comparison_groups = named | {baseline}
            if (denominator_name != baseline or comparison_groups != {baseline, treated}
                    or (subjects and subjects != (treated,))
                    or re.search(r"(?:提高|增加|增长|延长)了|高出|低于|减少", prefix)):
                return "ZANG_HCF_RATIO_GROUP_DIRECTION_MISMATCH"
            # Stress units must be explicit in the claim or in a verified loading cell
            # of this same row. A PDF mentioning both levels cannot infer the mapping.
            stresses = re.compile(rf"(?<![\d.−-])({_NUMBER})(?:\s*[/、与和及]\s*({_NUMBER}))?\s*MPa(?![a-z])",
                                  re.I)
            levels = stresses.findall(text) or stresses.findall(stress_context)
            values = [float(v) for pair in levels for v in pair if v]
            expected = dict(zip(fields["nominal_maximum_stresses_MPa"], fields["reported_mean_life_ratios"]))
            if (re.search(r"应力幅|stress amplitude|σ[_ ]?a(?![A-Za-z])", text, re.I)
                    or len(values) != len(actual) or len(values) != len(set(values))
                    or actual != [expected.get(v) for v in values]):
                return "ZANG_HCF_RATIO_STRESS_MISMATCH"
            return ""
    return "ZANG_HCF_RATIO_RESULT_NOT_BOUND"


def plain(text):
    return CITATION.sub("", text).strip().strip("* ").rstrip("。;；").strip()
