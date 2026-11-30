"""Identify literal loading-method mentions without assigning experiment groups."""
from __future__ import annotations

import re


METHODS = (
    ("FOUR_POINT_BENDING", r"(?<!\w)(?:four|4)[-\s]*(?:point|pt)[-\s]*bend(?:ing)?\b|四点弯曲|[４4]点曲げ"),
    ("THREE_POINT_BENDING", r"(?<!\w)(?:three|3)[-\s]*(?:point|pt)[-\s]*bend(?:ing)?\b|三点弯曲|[３3]点曲げ"),
    ("AXIAL_LOADING", r"(?<![\w-])(?:uniaxial|axial)[-\s]+(?:fatigue|load(?:ing)?|test(?:s|ing)?)\b|轴向(?:加载|疲劳|试验)|軸(?:方向)?(?:荷重|疲労試験)"),
    ("STRESS_CONTROL", r"\bstress[-\s]*control(?:led)?\b|应力控制|応力制御"),
    ("STRAIN_CONTROL", r"\bstrain[-\s]*control(?:led)?\b|应变控制|ひずみ制御"),
)
PATTERNS = [(kind, re.compile(pattern, re.I)) for kind, pattern in METHODS]
R_PATTERN = re.compile(r"(?<![\w])R\s*[=:：]\s*([−–\-+]?\s*\d+(?:\.\d+)?)", re.I)
R_TYPE = re.compile(r"(?:stress|strain|load)\s+ratio|应力比|应变比|応力比|ひずみ比", re.I)


def loading_mentions(text: str) -> list[dict]:
    rows = [(match.start(), {"kind": kind, "phrase": match.group(0),
                              "start": match.start(), "end": match.end(),
                              "status": "SOURCE_LOCAL_MENTION_NOT_GROUP_VERIFIED"})
            for kind, pattern in PATTERNS for match in pattern.finditer(text or "")]
    return [row for _, row in sorted(rows, key=lambda pair: pair[0])]


def ratio_mentions(text: str) -> list[dict]:
    rows = []
    for match in R_PATTERN.finditer(text or ""):
        prefix = text[max(0, match.start()-35):match.start()]
        # A type counts only when it directly introduces this R expression.
        label = next((m.group(0) for m in reversed(list(R_TYPE.finditer(prefix)))
                      if not prefix[m.end():].strip(" ,:：=\t\n")), None)
        if label:
            low = label.casefold()
            kind = ("STRAIN_RATIO" if "strain" in low or "应变" in low or "ひずみ" in low
                    else "STRESS_RATIO" if "stress" in low or "应力" in low or "応力" in low
                    else "LOAD_RATIO")
        else:
            kind = "UNSPECIFIED_R"
        try:
            value = f'{float(match.group(1).replace("−", "-").replace("–", "-").replace(" ", "")):g}'
        except ValueError:
            continue
        rows.append({"value": value, "kind": kind, "phrase": (label + " " if label else "") + match.group(0),
                     "status": "SOURCE_LOCAL_MENTION_NOT_GROUP_VERIFIED"})
    return rows
