"""Checks for the Li fatigue experiment's PDF-bound tables and Figure 5."""
from decimal import Decimal
import re
import unicodedata

from src.qa_citation_support import CITATION, normalize_citations
from src.qa_table_binding import verified_group_records

PAPER = "PAPER_447C966034120E72"
PDF_SHA = "d9ccd911483f5a79d3287f044174f6c18c446a8059501d56cd4209cbfec3d684"
_STAR = "the specimen remained unbroken"
_ARROW = "the arrow denotes the specimen unbroken"
_KT = "stress concentration factor 1.05 was incorporated in the stress amplitude for the HC specimen"
_CURVES = ("the solid line denotes the median S-N curve obtained from the data from the HC specimen "
           "and the dashed line denotes the median S-N curve obtained from the data of both the HU specimen and DU specimen")
_STRESS_DEPENDENCE = "the effect of ultrasonic frequency on the fatigue life was related to the stress amplitude"
_STRESS_DEPENDENCE_DISCUSSION = "the effect of ultrasonic frequency on the fatigue life is related to the stress amplitude"
_EXPONENT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
_GROUP_MEASUREMENT = (
    r"(?P<group>HC|HU|DU)(?:组)?\s+(?P<stress>\d+(?:\.\d+)?)\s*MPa\s*[/／]\s*"
    r"(?:(?P<factor>\d+(?:\.\d+)?)\s*[×x*]\s*)?10\s*\^\{?(?P<power>[0-9]{1,2})\}?"
)
_RUNOUT_ROW = re.compile(_GROUP_MEASUREMENT + r"\s*\*", re.I | re.ASCII)
_FRACTURE_ROW = re.compile(_GROUP_MEASUREMENT, re.I | re.ASCII)
_FIGURE7 = "Figure 7. SEM observations of fracture surfaces for HU specimens."
_TABLE1 = "Table 1. Original experimental data from the specimens shown in Figure 5."
_FRACTURE_PANELS = {
    ("HU", 635, 29_100_000): (
        "surface", "635 2.91 × 107", "(a) Crack initiates from specimen surface, σa = 635 MPa, Nf = 2.91 × 107",
    ),
    ("HU", 600, 465_000_000): (
        "interior", "600 4.65 × 108", "(b) Crack initiates from the interior of specimen, σa = 600 MPa, Nf = 4.65 × 108",
    ),
}
_RESULT_ROWS = {"星号含义": (5, _STAR, "作者表注"), "图5箭头": (4, _ARROW, "作者图注"),
                "HC应力幅含Kt=1.05": (4, _KT, "作者方法说明"), "中值S-N曲线": (4, _CURVES, "作者拟合")}
_CONTRAST = re.compile(r"[，,、。；;]|但是?|然而|不过")
_COLD_AIR = re.compile(r"(?:压缩冷空气|compress(?:ed|ive) cold air)", re.I)
_NEGATION = re.compile(r"不得|不能|不(?:应|宜|可|是|用|足以)|勿|无[需须法]|不要|未知|未(?:报告|说明|确认|给出)|\bnot\b")
_FIT_MARKER = re.compile(r"虚线|实线|dashed line|solid line", re.I)
_HC = r"(?<![A-Za-z0-9])HC(?:组)?(?![A-Za-z0-9])"
_ULTRASONIC = r"(?<![A-Za-z0-9])(?:HU|DU)(?:组)?(?![A-Za-z0-9])"
_JOINT_COOLING = re.compile(
    rf"(?:{_HC}\s*(?:以及|和|与|及|、|/|\+)\s*{_ULTRASONIC}|"
    rf"{_ULTRASONIC}\s*(?:以及|和|与|及|、|/|\+)\s*{_HC})"
    rf"\s*[^，,。；;]{{0,32}}?{_COLD_AIR.pattern}", re.I,
)
_STAR_STATUS = re.compile(r"星号|星标|带星|标星|asterisk", re.I)
_OBSERVED_FAILURE = re.compile(r"精确(?:的)?(?:失效|断裂)(?:寿命|周次)|实测断裂|实际断裂|已(?:经)?断裂|"
                               r"(?:是|为|等于)(?:已断|断裂寿命)", re.I)
_LIFE_GAIN = re.compile(
    r"超声[^，,。；;]{0,22}?(?:寿命[^，,。；;]{0,10}?(?:更长|较长|更高|提高|改善|增加|延长)|"
    r"(?:延长|提高|改善|提升|增加)[^，,。；;]{0,12}?寿命)"
    r"|(?:ultrasonic|ultrasound)[^,.;]{0,28}(?:longer (?:fatigue )?life|improves? (?:the )?fatigue life)",
    re.I,
)
_LOW_STRESS = re.compile(r"(?:(?:相对)?较低|偏低|低)\s*应力(?:幅|水平|区间|区)?|\blower stress (?:amplitude|level)", re.I)
_ALL_STRESSES = re.compile(r"无论应力|不受应力|与应力(?:幅|水平)?无关|(?:所有|任何|全部|各个)\s*应力|"
                           r"各应力(?:幅|水平)均|\ball stress (?:levels|amplitudes)", re.I)


def _plain(text):
    return unicodedata.normalize("NFKC", text).strip().strip("*“”\" ").strip()


def _is_li_row(row, page, *, structured=True):
    return (row["paper_id"] == PAPER and row["file_hash_sha256"] == PDF_SHA
            and row["page_number"] == page and (not structured or row.get("structured_binding_verified")))


def _has_quote(row, page, quote, *, structured=True):
    return (_is_li_row(row, page, structured=structured)
            and quote.lower() in " ".join(row.get("context_excerpt", "").lower().split()))


def _methods(rows, group):
    return next((record for row, record in verified_group_records(rows, {group})
                 if _is_li_row(row, 3) and (record.get("layout") or {}).get("label") == "Figure 3"), None)


def li_table_row_type(title):
    label = _plain(title)
    if re.match(r"^(?:HC|HU|DU)(?:组)?\s+\d+\s*MPa", label, re.I):
        return "runout"
    if label in _RESULT_ROWS:
        return "result"
    if re.fullmatch(r"(?:HC|HU|DU)条件", label):
        return "method"
    if re.search(r"自热.{0,24}可忽略", label) and (
            not re.search(r"可能|或可|might", label, re.I)
            or re.search(r"(?:≤|<=|不超过|及以下)\s*550", label)):
        return "self_heating_overclaim"
    return None


def _inline_observation_header(headers):
    if len(headers) >= 2 and _plain(headers[0]) in {"组/条件", "实验组/条件"}:
        return _plain(headers[1])
    return ""


def li_inline_runout_row(headers, title):
    observation = _inline_observation_header(headers)
    if observation == "原始观察(直接)":
        return bool(_runout_pair(title))
    return observation in {"原始观察(表内原值)", "原始观察", "原文观察"} and li_table_row_type(title) == "runout"


def _measurement_pair(title, pattern):
    notation = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹]+", lambda m: "^" + m[0].translate(_EXPONENT), title.strip())
    match = pattern.fullmatch(notation)
    if match:
        return (match["group"].upper(), Decimal(match["stress"]),
                Decimal(match["factor"] or "1") * 10 ** int(match["power"]))
    return None


def _runout_pair(title):
    return _measurement_pair(title, _RUNOUT_ROW)


def li_inline_fracture_row(headers, title, content):
    return (_inline_observation_header(headers) in {"原始观察(直接)", "原始观察(表内原值)", "原始观察", "原文观察"}
            and li_table_row_type(title) == "runout" and not _runout_pair(title)
            and bool(re.search(r"(?:表面|内部|内表面|内部缺陷)起裂|从(?:表面|内部)起裂", content)))


def check_li_inline_fracture(title, content, rows):
    value = _plain(CITATION.sub("", normalize_citations(content.replace("［", "[").replace("］", "]"))))
    parts = re.fullmatch(r"(?:已断(?:裂)?[,、]\s*)?(?:从)?(表面|内部)起裂", value)
    point = _FRACTURE_PANELS.get(_measurement_pair(title, _FRACTURE_ROW))
    if not (parts and point) or {"表面": "surface", "内部": "interior"}[parts[1]] != point[0]:
        return "LI_FIGURE7_SPECIMEN_MISMATCH", None
    if any(_has_quote(row, 6, _FIGURE7, structured=False)
           and _has_quote(row, 6, point[2], structured=False) for row in rows):
        return "", None
    if any(_has_quote(row, 5, _TABLE1) and _has_quote(row, 5, point[1]) for row in rows):
        return "LI_FRACTURE_ROW_VALUES_ONLY", None
    return "LI_FIGURE7_PANEL_MISSING", None


def check_li_inline_runout(title, raw_cell, rows):
    # Retain the literal star for endpoint classification, regardless of Markdown styling.
    value = CITATION.sub("", normalize_citations(raw_cell.replace("［", "[").replace("］", "]"))).strip()
    match = re.fullmatch(r"N\s*_?f\s*=\s*(.+?)\s*[,，]\s*带\s*\*", value, re.I)
    if match and re.fullmatch(r"(?:HC|HU|DU)\s+\d+(?:\.\d+)?\s*MPa", title, re.I):
        return check_li_table(f"{title}/{match[1]}*", "表内原值，星号", "原始观察", rows)
    repeated = re.fullmatch(r"表\s*1\s*(HC|HU|DU)列记\s*(\d+)\s*\*\s*[,，、]\s*(.+)", value, re.I)
    label_pair = _runout_pair(title)
    if label_pair and _plain(value) in {"星号=未断", "星号表示未断", "星号=未断试样"}:
        return check_li_table(title, "表内原值，星号", "原始观察", rows)
    if repeated and label_pair and label_pair == _runout_pair(
            f"{repeated[1]} {repeated[2]} MPa/{repeated[3]}*"):
        return check_li_table(title, "表内原值，星号", "原始观察", rows)
    return "LI_TABLE_ROW_MISMATCH", None


def li_runout_annotation(header, text):
    """Recognize table notes and inferences supported by one checked observation."""
    value = _plain(text)
    if header == "作者解释" and (value in {_STAR, "未断", "试样未断"} or re.fullmatch(
            rf'(?:脚注)?["“]?\s*\*?\s*(?:It denotes )?{_STAR}[.!]?\s*["”]?', value, re.I)):
        return "AUTHOR_INTERPRETATION_OR_REPORT", "表注的星号表示试样在停试时未断"
    if header == "机器推断" and re.fullmatch(r"右删失下界(?:[,，、]\s*(?:非|不是)断裂寿命)?", value):
        return "MACHINE_SCOPE_INFERENCE", "右删失下界，非精确断裂寿命"
    if header == "未知" and re.fullmatch(r"(?:该试样)?实际断裂(?:循环数|周次)", value):
        return "MACHINE_SCOPE_INFERENCE", "该未断记录未给出实际断裂周次"
    return None


def _check_method(text, fields):
    for part in re.split(r"[、,;]", _plain(text)):
        part = part.strip()
        if frequency := re.fullmatch(r"(\d+)\s*(k?)Hz", part, re.I):
            ok = int(frequency[1]) * (1000 if frequency[2] else 1) == fields["frequency_hz"]
        elif ratio := re.fullmatch(r"R\s*=\s*([−-]?\d+(?:\.\d+)?)", part, re.I):
            ok = Decimal(ratio[1].replace("−", "-")) == Decimal(str(fields["stress_ratio"]))
        elif part in {"室温", "室温空气"}:
            ok = fields["temperature"] == "room temperature" and (part == "室温" or fields.get("environment") == "air")
        elif part in {"压缩冷空气", "压缩冷空气降温"}:
            ok = fields["cooling"] == "compressed cold air"
        elif part == "磨抛":
            ok = fields["surface"] == "ground and polished"
        elif part in {"MTS", "MTS Landmark", "USF-2000"}:
            ok = fields["loading"].startswith(part + " ")
        else:
            ok = False
        if not ok:
            return False
    return True


def check_li_table(title, text, provenance, rows):
    """Validate a recognized row as one assertion over its subject and content."""
    label = _plain(title)
    kind = li_table_row_type(title)
    if kind == "runout":
        label_pair = _runout_pair(title)
        if not label_pair or label_pair[0] != "HU":
            return "LI_TABLE_ROW_MISMATCH", None
        if _plain(provenance) not in {"直接观察", "原始观察", "原文", "直接观察(表+脚注)"} or _plain(text) not in {
                "表内原值,星号", "未断右删失下界", "未断,右删失下界", "未断", "星号"}:
            return "LI_TABLE_ROW_MISMATCH", None
        pair = label_pair[1:]
        for row, record in verified_group_records(rows, {"HU"}):
            if (_has_quote(row, 5, _STAR) and record["conditions"]["endpoint_type"] == "RIGHT_CENSORED_RUNOUT"
                    and any(pair == tuple(observation) for observation in record["fields"]["observations"])):
                return "", record
    elif kind == "self_heating_overclaim":
        if any(row.get("paper_id") == PAPER and row.get("page_number") == 7 for row in rows):
            return "LI_SELF_HEATING_SCOPE_OVERCLAIM", None
    elif kind == "method":
        record = _methods(rows, label[:2])
        if record and provenance in {"直接观察", "原始观察", "方法"} and _check_method(text, record["fields"]):
            return "", record
    elif kind == "result":
        page, quote, expected = _RESULT_ROWS[label]
        forms = {"星号含义": {_STAR, "specimen remained unbroken", "未断试样", "表示未断试样"},
                 "图5箭头": {"表示未断试样", "未断试样"},
                 "HC应力幅含Kt=1.05": {"incorporated in the stress amplitude for the HC specimen", "已计入"},
                 "中值S-N曲线": {"HC实线;HU+DU虚线", "HC实线,HU+DU虚线"}}
        if (provenance == expected and _plain(text) in forms[label]
                and any(_has_quote(row, page, quote) for row in rows)):
            return "", None
    return "LI_TABLE_ROW_MISMATCH", None


def li_prose_error(claim, rows):
    if not any(row.get("paper_id") == PAPER for row in rows):
        return ""
    cold_hc = bool(_methods(rows, "HC"))
    kt_reported = any(_has_quote(row, 4, _KT) for row in rows)
    fit_reported = any(_has_quote(row, 4, _CURVES) for row in rows)
    # The discussion page has exact prose but no separate structured method overlay.
    trend_reported = any(_has_quote(row, 4, _STRESS_DEPENDENCE)
                         or _has_quote(row, 7, _STRESS_DEPENDENCE_DISCUSSION, structured=False)
                         for row in rows)
    if (trend_reported and any(_LIFE_GAIN.search(clause) and not _NEGATION.search(clause)
                               for clause in _CONTRAST.split(claim))
            and (not _LOW_STRESS.search(claim) or _ALL_STRESSES.search(claim))):
        return "LI_LIFE_TREND_REQUIRES_STRESS_SCOPE"
    if cold_hc and any(not _NEGATION.search(match[0]) and not re.search(
            rf"(?:仅|只有|只限)(?:{_ULTRASONIC}|后者|超声(?:组|试验))", match[0], re.I)
            for match in _JOINT_COOLING.finditer(claim)):
        return "LI_HC_COOLING_NOT_REPORTED"
    runout_reported = any(_has_quote(row, 5, _STAR) for row in rows)
    if runout_reported and _STAR_STATUS.search(claim):
        if any(_STAR_STATUS.search(clause) and _OBSERVED_FAILURE.search(clause) and not _NEGATION.search(clause)
               and not re.search(r"未(?:标星|加星|带星)|无星号", clause)
               for clause in _CONTRAST.split(claim)):
            return "LI_STAR_AS_EXACT_FAILURE"
    for clause in _CONTRAST.split(claim):
        hc = re.search(_HC, clause, re.I)
        ultrasonic = re.search(_ULTRASONIC, clause, re.I)
        if cold_hc and hc and not ultrasonic and _COLD_AIR.search(clause) and not _NEGATION.search(clause):
            return "LI_HC_COOLING_NOT_REPORTED"
        if kt_reported and re.search(r"K\s*[_ ]?t\s*(?:=\s*)?1\.05|应力(?:幅)?", clause, re.I):
            omitted = re.search(r"(?:尚未|没有|未曾|未)\s*(?:计入|纳入|乘入)", clause)
            repeated = re.search(r"(?:应|需|必须|还要|建议|可以|因此)\s*(?:当|要)?\s*再?\s*乘(?:以)?\s*1\.05", clause)
            if omitted or (repeated and not _NEGATION.search(clause)):
                return "LI_KT_ALREADY_APPLIED"
        if fit_reported and _FIT_MARKER.search(clause) and not _NEGATION.search(clause):
            if ((hc and not ultrasonic and re.search(r"虚线|dashed line", clause, re.I))
                    or (ultrasonic and not hc and re.search(r"实线|solid line", clause, re.I))):
                return "LI_FIGURE5_CURVE_ROLE_MISMATCH"
            if re.search(r"(?:HC\s*(?:组)?(?:为|是)?\s*虚线|(?:HU|DU)(?:\s*[+/和与]\s*(?:HU|DU))?"
                         r"\s*(?:组)?(?:为|是)?\s*实线)", clause, re.I):
                return "LI_FIGURE5_CURVE_ROLE_MISMATCH"
    return ""
