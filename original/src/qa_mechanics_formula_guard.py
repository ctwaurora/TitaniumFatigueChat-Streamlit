"""Withdraw explicit known-invalid stress-amplitude equations, not infer data.

This is a small deterministic guard for conventional stress symbols, not a CAS,
scientific accuracy estimator, or source certification. No replacement numerical
value is generated. Raw paragraph and its offsets are retained in the audit.
"""
from __future__ import annotations

import hashlib
import math
import re
import unicodedata

VERSION = 'stress-definition-consistency-2'


def _canonical(text):
    value = unicodedata.normalize('NFKC', text).lower()
    value = re.sub(r'\\(?:left|right|mathrm|text|operatorname|mathbf|mathit)\b', '', value)
    value = value.replace('\\sigma', 'σ').replace('\\max', 'max').replace('\\min', 'min')
    value = re.sub(r'\\(?:cdot|times)\b|[·×]', '*', value)
    value = re.sub(r'\s|[{}_`$]|\\[,;! ]', '', value)
    value = value.replace('（', '(').replace('）', ')')
    return value


_WRONG = re.compile(
    r'(?<![A-Za-z0-9σ])(?:σmax=σa\*?\(1\+r\)|σmax=\(1\+r\)\*?σa|'
    r'σa\*?\(1\+r\)=σmax|\(1\+r\)\*?σa=σmax)(?![A-Za-z0-9σ/+*^−-]|\((?!r=))')
_REJECTION = re.compile(r'错误|误写|误用|不正确|不成立|不能使用|不可使用|并非|不是|wrong|incorrect|invalid|donotuse')

# Deliberately narrow grammar: no arbitrary expression evaluation and no
# inheritance from nominal stress, strain, another specimen or an unknown unit.
_NUMBER = r'[+−-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+−-]?\d+)?'
_UNIT = r'(?:gpa|mpa|kpa|pa)'
_SCOPE = r'(?:fem|local|局部)'
_ASSIGN = r'(?:≈|=|:|约为|约|为|is)?'
_EXTREME = re.compile(
    rf'(?:σ(?P<symbol>max|min),?(?P<symbol_scope>{_SCOPE})|'
    rf'(?P<word_scope>fem(?:局部)?|local|局部)(?P<word>最大|最小)应力)'
    rf'{_ASSIGN}\|?(?P<value>{_NUMBER})(?P<unit>{_UNIT})(?![a-z])')
_PAIR = re.compile(
    rf'(?P<scope>fem(?:局部)?|local|局部)最大/最小应力{_ASSIGN}\(?'
    rf'(?P<maximum>{_NUMBER})/(?P<minimum>{_NUMBER})(?P<unit>{_UNIT})')
_RATIO_LABEL = rf'(?:r,?{_SCOPE}|(?:fem|local|局部)应力比)'
_AMPLITUDE_LABEL = rf'(?:σa,?{_SCOPE}|(?:fem|local|局部)应力幅(?:δσ,?{_SCOPE})?)'
_RANGE_LABEL = rf'(?:δσ,?{_SCOPE}|(?:fem|local|局部)应力(?:范围|极差))'
_QUANTITY = re.compile(
    rf'(?P<label>{_RATIO_LABEL}|{_AMPLITUDE_LABEL}|{_RANGE_LABEL})'
    rf'{_ASSIGN}\|?(?:≈|=)?(?P<first>{_NUMBER})'
    rf'(?:/(?P<denominator>{_NUMBER}))?(?:(?:≈|=)(?P<last>{_NUMBER}))?'
    rf'(?P<unit>{_UNIT})?(?![\d.a-z/+*^−-])')
_SYMBOLIC = re.compile(
    rf'(?P<label>{_RATIO_LABEL}|{_AMPLITUDE_LABEL}|{_RANGE_LABEL})='
    rf'(?P<formula>(?:σ(?:max|min),?{_SCOPE}/σ(?:max|min),?{_SCOPE})|'
    rf'(?:\\fracσ(?:max|min),?{_SCOPE}σ(?:max|min),?{_SCOPE})|'
    rf'(?:\(?σmax,?{_SCOPE}[−-]σmin,?{_SCOPE}\)?(?:/2)?))'
    r'(?![A-Za-z0-9σ/+*^−-])')


def _numeric_canonical(text):
    return _canonical(text).replace('\\delta', 'δ').replace('\\approx', '≈').replace('\\simeq', '≈')


def _scope(text):
    return 'fem' if 'fem' in text else 'local'


def _kind(label):
    if label.startswith('r') or '应力比' in label:
        return 'ratio'
    if label.startswith('σa') or '应力幅' in label:
        return 'amplitude'
    return 'range'


def _float(value):
    return float(value.replace('−', '-'))


def _mpa(value, unit):
    return value * {'gpa': 1000, 'mpa': 1, 'kpa': .001, 'pa': .000001}[unit]


def _specimen_labels(text):
    # If more than one explicitly named specimen/group is discussed, do not
    # join declarations across the answer. This guard has no group resolver.
    return {label.lower() for label in re.findall(
        r'(?:试件|试样|实验组|specimen|sample|group)(?:编号|标签|号)?\s*(?:为|[:：|#])?\s*'
        r'([A-Za-z]*\d+[A-Za-z0-9-]*|[A-Z](?![A-Za-z]))', text, re.I)}


def _explicit_pairs(paragraphs, answer):
    if len(_specimen_labels(answer)) > 1:
        return {}
    facts = {}
    for paragraph in paragraphs:
        compact = _numeric_canonical(paragraph[0])
        for match in _EXTREME.finditer(compact):
            scope = _scope(match['symbol_scope'] or match['word_scope'])
            extreme = match['symbol'] or ('max' if match['word'] == '最大' else 'min')
            facts.setdefault(scope, {}).setdefault(extreme, set()).add(
                _mpa(_float(match['value']), match['unit']))
        for match in _PAIR.finditer(compact):
            scope = _scope(match['scope'])
            for extreme, field in [('max', 'maximum'), ('min', 'minimum')]:
                facts.setdefault(scope, {}).setdefault(extreme, set()).add(
                    _mpa(_float(match[field]), match['unit']))
    pairs = {}
    for scope, values in facts.items():
        if len(values.get('max', set())) != 1 or len(values.get('min', set())) != 1:
            continue
        maximum, minimum = next(iter(values['max'])), next(iter(values['min']))
        if maximum > minimum and maximum != 0:
            pairs[scope] = (maximum, minimum)
    # A conflicting/incomplete second local description makes a generic local
    # alias unsafe. Never silently discard that ambiguity to improve coverage.
    return pairs if len(facts) == len(pairs) else {}


def _resolve_pair(label, pairs):
    scope = _scope(label)
    if scope in pairs:
        return scope, pairs[scope]
    if scope == 'local' and set(pairs) == {'fem'}:
        return 'fem', pairs['fem']  # A single explicitly FEM local field only.
    return None


def _numeric_conflicts(compact, pairs):
    for match in _QUANTITY.finditer(compact):
        resolved = _resolve_pair(match['label'], pairs)
        if not resolved:
            continue
        scope, (maximum, minimum) = resolved
        kind = _kind(match['label'])
        if kind != 'ratio' and not match['unit']:
            continue
        denominator = _float(match['denominator']) if match['denominator'] else None
        if denominator == 0:
            continue
        value = _float(match['last'] or match['first'])
        if denominator is not None and not match['last']:
            value /= denominator
        if kind != 'ratio':
            value = _mpa(value, match['unit'])
        expected = minimum / maximum if kind == 'ratio' else (maximum - minimum) / (2 if kind == 'amplitude' else 1)
        # Allow ordinary prose rounding. Only unmistakable inconsistencies are
        # withdrawn; this is not a decimal-precision or numerical-error metric.
        if not math.isclose(value, expected, rel_tol=.025, abs_tol=.01 if kind == 'ratio' else .5):
            yield match, dict(rule='LOCAL_STRESS_NUMERIC_DEFINITION_INCONSISTENT',
                quantity=kind, stress_scope=scope, given_maximum_mpa=maximum,
                given_minimum_mpa=minimum, asserted_value=value,
                asserted_unit='dimensionless' if kind == 'ratio' else 'MPa',
                expected_definition={'ratio':'sigma_min / sigma_max',
                    'amplitude':'(sigma_max - sigma_min) / 2',
                    'range':'sigma_max - sigma_min'}[kind])


def _symbolic_conflicts(compact):
    for match in _SYMBOLIC.finditer(compact):
        formula = match['formula']
        terms = re.findall(r'σ(max|min),?(fem|local|局部)', formula)
        if len(terms) != 2 or terms[0][1] != terms[1][1]:
            continue  # Never combine nominal/local or two distinct fields.
        if _scope(match['label']) != _scope(terms[0][1]) and not (
                _scope(match['label']) == 'local' and terms[0][1] == 'fem'):
            continue
        kind = _kind(match['label'])
        is_ratio = '/' in formula and not formula.endswith('/2') or formula.startswith('\\frac')
        invalid = (kind == 'ratio' and is_ratio and [v[0] for v in terms] == ['max','min'] or
                   kind == 'amplitude' and not is_ratio and not formula.endswith('/2') or
                   kind == 'range' and not is_ratio and formula.endswith('/2'))
        if invalid:
            yield match, dict(rule='LOCAL_STRESS_SYMBOLIC_DEFINITION_INCONSISTENT',
                              quantity=kind, stress_scope=_scope(terms[0][1]))


def guard_stress_amplitude_formula(answer):
    """Return safe remaining text plus the exact withdrawn paragraphs.

    ``failure`` records a detected error even if safe remaining text exists.
    Callers may run remaining text through their normal citation/method guards;
    this helper alone never declares the remainder scientifically valid.
    """
    audit, operations = [], []
    paragraphs = list(re.finditer(r'\S.*?(?=\n\s*\n|\Z)', answer, re.S))
    pairs = _explicit_pairs(paragraphs, answer)
    for paragraph in paragraphs:
        raw = paragraph[0]
        compact = _canonical(raw)
        for match in _WRONG.finditer(compact):
            # Explicit discussions rejecting the equation are not assertions.
            local = compact[max(0, match.start() - 24):min(len(compact), match.end() + 24)]
            rejected = bool(_REJECTION.search(local))
            record = dict(rule='SIGMA_MAX_EQUALS_SIGMA_A_TIMES_ONE_PLUS_R',
                          normalized_formula=match[0], paragraph=raw,
                          answer_offset=[paragraph.start(), paragraph.end()],
                          paragraph_sha256=hashlib.sha256(raw.encode()).hexdigest(),
                          status='EXPLICITLY_REJECTED_FORMULA_NOT_ASSERTED' if rejected else 'WITHDRAWN_INVALID_STRESS_FORMULA',
                          numerical_replacement_generated=False,
                          independent_scientific_certification=False)
            audit.append(record)
            if not rejected:
                operations.append((paragraph.start(), paragraph.end()))
        numeric_compact = _numeric_canonical(raw)
        for match, details in [*_numeric_conflicts(numeric_compact, pairs),
                               *_symbolic_conflicts(numeric_compact)]:
            local = numeric_compact[max(0,match.start()-24):min(len(numeric_compact),match.end()+24)]
            rejected = bool(_REJECTION.search(local))
            audit.append(dict(details, normalized_formula=match[0], paragraph=raw,
                answer_offset=[paragraph.start(),paragraph.end()],
                paragraph_sha256=hashlib.sha256(raw.encode()).hexdigest(),
                status='EXPLICITLY_REJECTED_FORMULA_NOT_ASSERTED' if rejected else 'WITHDRAWN_INVALID_STRESS_FORMULA',
                numerical_replacement_generated=False, independent_scientific_certification=False))
            if not rejected:
                operations.append((paragraph.start(),paragraph.end()))
    cleaned = answer
    for start, end in sorted(set(operations), reverse=True):
        cleaned = cleaned[:start] + '〔本段含已识别的应力定义或换算冲突，已撤下；未生成替代数值。〕' + cleaned[end:]
    return dict(version=VERSION, failure='MECHANICS_FORMULA_INVALID' if operations else '',
                public_answer=cleaned, audit=audit, removed_paragraphs=len(set(operations)),
                remainder_requires_normal_validation=bool(operations),
                raw_answer_sha256=hashlib.sha256(answer.encode()).hexdigest())
