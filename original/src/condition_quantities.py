"""Exact unit conversion without conflating process pressure and fatigue stress.

Conversions establish equality of reported point quantities, never equivalence
of experimental procedures. Ranges, missing units and unknown types stay unresolved.
"""
from decimal import Decimal, InvalidOperation
from itertools import combinations
import re

KINDS = {'hip_pressure', 'stress_amplitude', 'maximum_stress'}
FACTORS_TO_MPA = {'Pa': '0.000001', 'kPa': '0.001', 'MPa': '1',
                  'GPa': '1000', 'bar': '0.1', 'mbar': '0.0001'}
NUMBER = r'[+−-]?\d+(?:\.\d+)?'
UNITS = r'(?:mbar|bar|GPa|MPa|kPa|Pa)'


def point_quantity(kind, value, unit, relation='='):
    result = dict(kind=kind, original_value=value, original_unit=unit, relation=relation,
                  status='UNRESOLVED', scientific_certification='NOT_EXPERT_VERIFIED')
    if kind not in KINDS:
        return dict(result, reason='UNSUPPORTED_QUANTITY_TYPE')
    if relation != '=':
        return dict(result, reason='NONPOINT_RELATION')
    if unit not in FACTORS_TO_MPA:
        return dict(result, reason='MISSING_OR_UNSUPPORTED_UNIT')
    if isinstance(value, bool) or not re.fullmatch(NUMBER, str(value)):
        return dict(result, reason='NONPOINT_OR_INVALID_VALUE')
    try:
        number = Decimal(str(value).replace('−', '-'))
    except InvalidOperation:
        return dict(result, reason='INVALID_DECIMAL')
    if not number.is_finite() or (kind in {'hip_pressure', 'stress_amplitude'} and number < 0):
        return dict(result, reason='INVALID_QUANTITY')
    canonical = number * Decimal(FACTORS_TO_MPA[unit])
    return dict(result, status='NORMALIZED_POINT', canonical_value=format(canonical, 'f'),
                canonical_unit='MPa', conversion_factor=FACTORS_TO_MPA[unit],
                conversion_basis='EXACT_DECIMAL_SI_SCALE', reason=None)


def compare_quantities(left, right):
    # Recompute canonical values from the originals; do not trust cached values.
    items = [point_quantity(x.get('kind'), x.get('original_value', x.get('value')),
                            x.get('original_unit', x.get('unit')), x.get('relation', '='))
             for x in (left, right)]
    base = dict(left=items[0], right=items[1], numeric_pooling_allowed=False,
                independent_scientific_verification=False)
    if left.get('kind') != right.get('kind'):
        return dict(base, status='INCOMPATIBLE_QUANTITY_TYPES')
    if any(x['status'] != 'NORMALIZED_POINT' for x in items):
        return dict(base, status='INSUFFICIENT_QUANTITY_EVIDENCE')
    equal = Decimal(items[0]['canonical_value']) == Decimal(items[1]['canonical_value'])
    return dict(base, status='EQUIVALENT_REPORTED_POINT' if equal else 'DIFFERENT_REPORTED_POINT')


def is_compound_unit_tail(tail):
    return bool(re.match(r'\s*(?:[/·*√^⁻⁺⁰¹²³⁴⁵⁶⁷⁸⁹]|per\b|sqrt\b|m\b|m[⁰¹²³⁴⁵⁶⁷⁸⁹]|s\s*(?:\^|[-−]|⁻)|\(\s*(?:s\s*\^|m\b|/))', tail))


def extract_hip_pressures(source):
    """Conservative explicit HIP-treatment clauses; no table or anaphora guessing.

Offsets are relative to the supplied original excerpt, not the PDF page text.
The caller must perform the independent PDF/span-binding gate first.
"""
    if (not source.get('paper_id') or not source.get('source_id') or
            not re.fullmatch('[0-9a-f]{64}', str(source.get('pdf_sha256', ''))) or
            type(source.get('physical_page')) is not int or source['physical_page'] < 1):
        return []
    quote = source['quote']
    quantities = []
    # Split sentences without splitting decimal numbers; preserve source offsets.
    sentence_spans = list(re.finditer(r'.+?(?:(?<=[.!?])(?=\s+[A-Z])|$)', quote, re.S))
    for sentence in sentence_spans:
        text = sentence[0]
        if re.search(r'\b(?:not|never|no|non|without|hypothetical|proposed|previous|literature|et\s+al|would|could|may|might|if|rated|capacity|calibration|gauge|absolute)\b|\[\d+(?:[ ,–-]\d+)*\]', text, re.I):
            continue
        if re.search(r'\b(?:about|approximately|between|above|below|up to|at least|at most)\b|[±≥≤<>~≈]', text, re.I):
            continue
        process = re.search(r'(?<![\w-])HIP(?:\s+treatment)?\s+(?:(?:was|is)\s+)?'
                            r'(?:conducted|performed|carried\s+out)\b', text, re.I)
        if process is None:
            continue
        local = text[process.start():]
        # An explicit treatment clause ends before a new experimental stage or
        # contrast. A later pressure is not inherited merely from the HIP word.
        boundary = re.search(r';|\b(?:whereas|while|but|fatigue|tensile|compression|subsequent|group)\b', local, re.I)
        if boundary:
            local = local[:boundary.start()]
        # Reject an explicitly named second group in the same sentence.
        if len(re.findall(r'(?<![\w-])HIP(?:-\w+)?\b', local, re.I)) != 1:
            continue
        matches=[]
        for pattern in (rf'\bpressure\s+of\s+(?P<value>{NUMBER})\s*(?P<unit>{UNITS})(?!\w)',
                        rf'(?<![\w.±−+-])(?P<value>{NUMBER})\s*(?P<unit>{UNITS})\s+(?:of\s+)?pressure\b'):
            matches.extend(re.finditer(pattern, local))
        if len(matches) != 1:
            continue
        match=matches[0]
        if is_compound_unit_tail(local[match.end('unit'):]):
            continue
        if re.match(r'\s*,?\s*(?:[-–—]|to|and|or)\s*\d', local[match.end('unit'):], re.I):
            continue
        # A lower endpoint must not silently disappear from a pressure interval.
        prefix=local[max(0,match.start('value')-16):match.start('value')]
        if re.search(r'\d\s*(?:[-–—]|to)\s*$', prefix):
            continue
        quantity=point_quantity('hip_pressure',match['value'],match['unit'])
        if quantity['status']!='NORMALIZED_POINT':
            continue
        start=sentence.start()+process.start()
        end=start+len(local)
        quantities.append(dict(quantity, paper_id=source['paper_id'], pdf_sha256=source['pdf_sha256'],
            source_id=source['source_id'], physical_page=source['physical_page'],
            group_label='HIP', experiment_role='HOT_ISOSTATIC_PRESSING_PROCESS',
            source_quote_start=start, source_quote_end=end, scope_quote=quote[start:end],
            pressure_tolerance='UNKNOWN', pressure_history='UNKNOWN',
            pressure_reference='NOT_REPORTED_IN_CLAUSE',
            group_scope_status='AUTOMATIC_CLAUSE_SCOPE_NOT_CONFIRMED_SPECIMEN_IDENTITY',
            group_scope='EXPLICIT_HIP_TREATMENT_CLAUSE_NOT_FATIGUE_LOADING'))
    return quantities


def compare_process_pressures(quantities):
    rows=[]
    for left,right in combinations(quantities,2):
        # Cross-paper comparison is intentional, but never merge PDF versions.
        if (not left.get('paper_id') or not right.get('paper_id') or
                not re.fullmatch('[0-9a-f]{64}', str(left.get('pdf_sha256', ''))) or
                not re.fullmatch('[0-9a-f]{64}', str(right.get('pdf_sha256', ''))) or
                left['paper_id']==right['paper_id'] or left['pdf_sha256']==right['pdf_sha256']):
            continue
        comparison=compare_quantities(left,right)
        if comparison['status']=='EQUIVALENT_REPORTED_POINT':
            equality=f"{left['original_value']} {left['original_unit']} = {right['original_value']} {right['original_unit']}"
        else:
            equality=None
        rows.append(dict(comparison, left_source_id=left['source_id'], right_source_id=right['source_id'],
            left_paper_id=left['paper_id'], right_paper_id=right['paper_id'], equality_statement=equality,
            scope='REPORTED_NOMINAL_HIP_PRESSURE_ONLY', complete_process_equivalence='NOT_ESTABLISHED',
            interpretation='Pressure equality does not establish matching temperature, duration tolerance, surface, pressure history, or fatigue conditions.'))
    return rows
