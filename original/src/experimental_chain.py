"""Replayable experiment chains on top of existing PDF and pairing modules.

This is a candidate validator, not a scientific certifier. Cross-page protocol
links require a separate quoted scope statement; shared paper IDs alone never
establish a link. Original statements and rejected proposals are retained.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path
import re

from src.evidence_state import locate_quote, validate_table_cell
from src.qa_method_result_pair_candidate import pair_method_result

VERSION = 'experimental-chain-1'
FATIGUE = re.compile(r'\bfatigue\b|\bcyclic\s+(?:test|load)', re.I)
PRECONDITION = re.compile(r'\btensile\b|\bprecondition|\bstabili[sz](?:ation|ed|ing)', re.I)
METHOD = re.compile(r'\b(?:test(?:s|ing|ed)?|conducted|performed|carried out)\b', re.I)
UNASSERTED = re.compile(r'\b(?:hypothetical|proposed|predicted|might|could|previous stud|et al)\b', re.I)
FIELD_MARKERS = {
    'stress_amplitude': r'stress\s+amplitude|σ\s*[_a]|sigma_a',
    'maximum_stress': r'maximum\s+(?:bending\s+)?stress|max(?:imum)?\s+stress|σ\s*max',
    'stress_ratio': r'(?:stress|load)\s+ratio|R\s*=\s*(?:σ|F)\s*min',
    'strain_ratio': r'strain\s+ratio|R\s*=\s*[εϵ]\s*min',
    'strain_amplitude': r'(?:total\s+)?strain\s+amplitude|[εϵ]\s*a',
    'frequency': r'frequenc(?:y|ies)|\bHz\b|\bkHz\b',
    'strain_rate': r'strain\s+rate',
    'test_temperature': r'(?:tests?|testing)\b.*?(?:temperature|\bat\b)|room temperature',
    'heat_treatment_temperature': r'heat[ -]treat|anneal|stress[ -]relie|HIP|solution',
    'hip_pressure': r'(?<![\w-])HIP\b.*?\bpressure\b',
}
RESULT_KINDS = {'measured_failure_life', 'runout_lower_bound', 'runout_criterion',
                'fitted_relation', 'group_summary', 'qualitative_observation'}


def _hash(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def _token(label, text):
    return bool(label and re.search(r'(?<![\w-])' + re.escape(label) + r'(?![\w-])', text, re.I))


def _literal_in(literal, text):
    if re.fullmatch(r'[-−+]?\d+(?:\.\d+)?', literal):
        return bool(re.search(r'(?<![\w.−+-])' + re.escape(literal) + r'(?![\w.])', text))
    return literal in text


class PDFPageLoader:
    """Read only registered PDFs; check byte identity before reading a page."""
    def __init__(self, paths):
        self.paths = {sha: Path(path) for sha, path in paths.items()}
        self.checked = {}
        self.pages = {}

    def __call__(self, sha, page):
        path = self.paths.get(sha)
        if path is None or type(page) is not int or page < 1:
            return None
        stat = path.stat()
        stamp = (stat.st_size, stat.st_mtime_ns)
        if self.checked.get(sha) != stamp:
            with path.open('rb') as stream:
                actual = hashlib.file_digest(stream, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else None
            if actual is None:
                digest = hashlib.sha256()
                with path.open('rb') as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b''):
                        digest.update(block)
                actual = digest.hexdigest()
            if actual != sha:
                return None
            self.checked[sha] = stamp
            self.pages = {key: value for key, value in self.pages.items() if key[0] != sha}
        key = (sha, page)
        if key not in self.pages:
            import fitz
            with fitz.open(path) as document:
                if page > len(document):
                    return None
                self.pages[key] = document[page - 1].get_text()
            if len(self.pages) > 64:
                oldest = next(iter(self.pages))
                if oldest != key:
                    self.pages.pop(oldest)
        return self.pages[key]


def bind_evidence(record, identity, loader):
    record = deepcopy(record)
    if any(record.get(key) != identity.get(key) for key in ('paper_id', 'pdf_sha256')):
        return dict(record=record, status='UNRESOLVED', reason='PAPER_OR_VERSION_MISMATCH')
    page = loader(record['pdf_sha256'], record.get('physical_page'))
    if not isinstance(page, str):
        return dict(record=record, status='UNRESOLVED', reason='PDF_OR_PAGE_UNAVAILABLE')
    quote = record.get('quote') or ''
    if 'start' in record or 'end' in record:
        start, end = record.get('start'), record.get('end')
        if (not quote.strip() or type(start) is not int or type(end) is not int or
                start < 0 or end != start + len(quote) or page[start:end] != quote):
            return dict(record=record, status='UNRESOLVED', reason='QUOTE_OFFSET_MISMATCH')
        location = dict(status='VERIFIED', start=start, end=end, match_mode='EXACT_EXPLICIT_OFFSET',
                        verbatim_page_slice=quote, quote_sha256=_hash(quote),
                        slice_sha256=_hash(quote), page_text_sha256=_hash(page))
    else:
        location = locate_quote(page, quote)
    return dict(record=record, status=location['status'], location=location)


def check_field(field, bound, group, loader=None):
    result = dict(proposal=deepcopy(field), status='UNRESOLVED', independently_verified=False)
    evidence = bound.get(field.get('evidence_id'))
    if not evidence or evidence['status'] != 'VERIFIED':
        return dict(result, reason='FIELD_SOURCE_NOT_BOUND')
    quote = evidence['record']['quote']
    table_like = bool(evidence['record'].get('role') == 'TABLE' or re.search(r'\bTable\s+\d+|[|\t]', quote, re.I))
    table_result = None
    if table_like:
        binding = field.get('table_binding')
        if not binding or loader is None or binding.get('group_label') != group['label']:
            return dict(result, reason='TABLE_REQUIRES_ROW_COLUMN_BINDING')
        page = loader(evidence['record']['pdf_sha256'], evidence['record']['physical_page'])
        table_result = validate_table_cell(page, binding, group['id'])
        if table_result['status'] != 'STRUCTURALLY_BOUND_AUTOMATIC':
            return dict(result, reason='TABLE_BINDING_FAILED', table_binding=table_result)
        if field.get('literal') != binding['value']['text']:
            return dict(result, reason='TABLE_VALUE_MISMATCH')
        quote = ' '.join(binding[key]['text'] for key in ('row_header', 'column_header', 'unit', 'value'))
    elif field.get('scope_quote'):
        local = field['scope_quote']
        if quote.count(local) != 1:
            return dict(result, reason='FIELD_LOCAL_SCOPE_NOT_UNIQUE')
        quote = local
    literal = field.get('literal')
    if not isinstance(literal, str) or not literal or not _literal_in(literal, quote):
        return dict(result, reason='LITERAL_NOT_IN_QUOTE')
    if field.get('group_id') not in (None, group['id']):
        return dict(result, reason='OTHER_GROUP_FIELD')
    name = field['name']
    if name not in FIELD_MARKERS:
        return dict(result, reason='UNSUPPORTED_FIELD_TYPE')
    clauses = re.split(r';|[。；]|(?<=[.!?])\s+(?=[A-Z])', quote)
    if table_result is None:
        candidates = [clause for clause in clauses if _literal_in(literal, clause)]
        if field.get('unit'):
            adjacent = re.compile(r'(?<![\w.−+-])' + re.escape(literal) + r'\s*' + re.escape(field['unit']) + r'(?!\w)')
            candidates = [clause for clause in candidates if adjacent.search(clause)]
        if len(candidates) != 1:
            return dict(result, reason='VALUE_UNIT_CLAUSE_MISSING_OR_AMBIGUOUS')
        quote = candidates[0]
    if re.search(r'\b(?:not|never)\b[^.;]*\b(?:tested|conducted|performed|used)\b', quote, re.I):
        return dict(result, reason='NEGATED_FIELD_STATEMENT')
    marker = FIELD_MARKERS.get(name)
    if marker and not re.search(marker, quote, re.I | re.S):
        return dict(result, reason='FIELD_TYPE_NOT_EXPLICIT')
    if name in ('stress_amplitude', 'maximum_stress'):
        from src.condition_quantities import point_quantity, is_compound_unit_tail
        quantity = point_quantity(name, literal, field.get('unit'), field.get('relation', '='))
        if quantity['status'] != 'NORMALIZED_POINT':
            return dict(result, reason='UNRESOLVED_TYPED_STRESS_QUANTITY')
        matches = list(re.finditer(re.escape(literal) + r'\s*' + re.escape(field['unit']) + r'(?!\w)', quote))
        if len(matches) != 1 or is_compound_unit_tail(quote[matches[0].end():]):
            return dict(result, reason='STRESS_UNIT_COMPOSITE_OR_AMBIGUOUS')
        if re.match(r'\s*(?:[-–—]|to|and|or)\s*\d', quote[matches[0].end():], re.I):
            return dict(result, reason='STRESS_INTERVAL_IS_NOT_POINT')
    if name == 'hip_pressure':
        from src.condition_quantities import extract_hip_pressures
        records = extract_hip_pressures(dict(evidence['record'], source_id=field['evidence_id'], quote=quote))
        if not any(x['original_value']==literal and x['original_unit']==field.get('unit') for x in records):
            return dict(result, reason='HIP_PROCESS_PRESSURE_NOT_EXPLICIT')
    if name == 'frequency' and (not FATIGUE.search(quote) or
                                not re.search(r'(?<!\w)(?:k?Hz)\b', field.get('unit', ''), re.I)):
        return dict(result, reason='FATIGUE_FREQUENCY_NOT_ESTABLISHED')
    if name == 'strain_rate' and not re.search(r'(?:s\s*(?:\^?\s*[-−]\s*1|⁻¹)|/\s*s)', field.get('unit', '')):
        return dict(result, reason='STRAIN_RATE_UNIT_NOT_INVERSE_TIME')
    if field.get('unit') and field['unit'] not in quote:
        return dict(result, reason='UNIT_NOT_IN_QUOTE')
    if name in ('stress_amplitude', 'maximum_stress') and re.search(
            FIELD_MARKERS['maximum_stress' if name == 'stress_amplitude' else 'stress_amplitude'], quote, re.I):
        return dict(result, reason='MULTIPLE_STRESS_DEFINITIONS_NEED_LOCAL_SPAN')
    clauses = re.split(r';|[。；]|(?<=[.!?])\s+(?=[A-Z])', quote)
    aliases = [group['label'], *group.get('aliases', [])]
    scoped = [clause for clause in clauses if _literal_in(literal, clause)
              and any(_token(name, clause) for name in aliases)]
    competitors = group.get('competing_labels', [])
    group_local = (table_result is not None or (len(scoped) == 1 and
                   not any(_token(name, scoped[0]) for name in competitors)))
    return dict(result, status='SCOPED_FIELD_CANDIDATE' if group_local else 'TYPED_MENTION_AUTOMATIC',
                evidence_id=field['evidence_id'], group_binding='AUTOMATIC_LOCAL_CANDIDATE' if group_local else 'UNRESOLVED',
                reason=None if group_local else 'TYPE_LOCATED_BUT_GROUP_NOT_BOUND')


def classify_outcome(quote, requested):
    if requested not in RESULT_KINDS:
        return 'UNKNOWN_OUTCOME_KIND'
    if PRECONDITION.search(quote):
        return 'TENSILE_OR_PRECONDITIONING_OUTCOME'
    fit = re.search(r'fit(?:ted)?|regression|Basquin|Coffin|Manson', quote, re.I)
    cutoff = re.search(r'run.?out.*(?:defin|criterion|limit)|(?:defin|criterion|limit).*run.?out', quote, re.I)
    if requested == 'measured_failure_life':
        if re.search(r'\b(?:more than|less than|at least|up to|between|about|approximately|around)\b|[<>≈~]|\d\s*(?:to|[–—-])\s*\d', quote, re.I):
            return 'RANGE_OR_BOUND_IS_NOT_POINT_FAILURE'
        if fit or cutoff or re.search(r'run.?out|without fail|surviv', quote, re.I):
            return 'FIT_OR_CENSORING_IS_NOT_MEASURED_FAILURE'
        if not re.search(r'fail(?:ed|ure)|fractur(?:ed|e)', quote, re.I) or not re.search(r'\d[\d.,eE+−-]*\s*cycles?', quote, re.I):
            return 'POINT_FAILURE_NOT_EXPLICIT'
    if requested == 'runout_lower_bound' and (cutoff or not re.search(r'(?:surviv|without fail|non.?failure)', quote, re.I)):
        return 'RUNOUT_DEFINITION_IS_NOT_OBSERVATION'
    if requested == 'fitted_relation' and not fit:
        return 'FIT_NOT_EXPLICIT'
    if requested == 'runout_criterion' and not cutoff:
        return 'RUNOUT_CRITERION_NOT_EXPLICIT'
    return None


def pair_with_scope(method, outcome, bridges, group, kind):
    """Quoted protocol-scope extension; never infer scope from paper co-occurrence."""
    rejection = dict(status='UNRESOLVED', independently_verified=False, numeric_pooling_allowed=False)
    if method.get('role') != 'METHOD' or outcome.get('role') != 'RESULT':
        return dict(rejection, reason='NON_METHOD_RESULT_ROLE')
    mq, oq = method['quote'], outcome['quote']
    if re.search(r'\b(?:not|never|no)\b[^.;]*\b(?:fatigue|tested|performed|conducted)\b', mq, re.I):
        return dict(rejection, reason='NEGATED_METHOD')
    if re.search(r'\b(?:not|never)\s+(?:\w+\s+){0,3}(?:failed|fractured)\b', oq, re.I):
        return dict(rejection, reason='NEGATED_RESULT')
    if (method.get('role') == 'TABLE' or outcome.get('layout_role') == 'table' or
            re.search(r'\bTable\s+\d+|[|\t]', mq + oq, re.I)):
        return dict(rejection, reason='TABLE_PAIR_REQUIRES_EXPLICIT_CELL_RELATION')
    if not FATIGUE.search(mq) or not METHOD.search(mq) or PRECONDITION.search(mq):
        return dict(rejection, reason='FATIGUE_METHOD_NOT_ESTABLISHED')
    if UNASSERTED.search(mq) or UNASSERTED.search(oq):
        return dict(rejection, reason='UNASSERTED_OR_OTHER_STUDY')
    error = classify_outcome(oq, kind)
    if error:
        return dict(rejection, reason=error)
    aliases = [group['label'], *group.get('aliases', [])]
    specimen = group.get('specimen_scope')
    if specimen and specimen.upper() not in ('UNKNOWN', 'UNRESOLVED', 'NOT_REPORTED'):
        if not _token(specimen, mq) or not _token(specimen, oq):
            return dict(rejection, reason='SPECIMEN_SCOPE_NOT_SHARED_BY_METHOD_AND_RESULT')
    outcome_names = [name for name in aliases if _token(name, oq)]
    if not outcome_names:
        return dict(rejection, reason='RESULT_GROUP_NOT_EXPLICIT')
    if any(_token(name, oq) for name in group.get('competing_labels', [])):
        return dict(rejection, reason='MULTIGROUP_RESULT_NEEDS_ROW_OR_CLAUSE_BINDING')
    method_names = [name for name in aliases if _token(name, mq)]
    if method_names:
        basis = 'EXPLICIT_GROUP_IN_BOTH_STATEMENTS'
    else:
        scopes = [b for b in bridges if b.get('role') == 'PROTOCOL_SCOPE'
                  and FATIGUE.search(b['quote']) and METHOD.search(b['quote'])
                  and not PRECONDITION.search(b['quote'])
                  and not UNASSERTED.search(b['quote'])
                  and not re.search(r'\b(?:not|never|no)\b', b['quote'], re.I)
                  and any(_token(name, b['quote']) for name in aliases)
                  and b.get('applies_to_method') == method['id']]
        if len(scopes) != 1:
            return dict(rejection, reason='MISSING_OR_AMBIGUOUS_QUOTED_PROTOCOL_SCOPE')
        # The bridge is a candidate annotation. Exact location does not prove
        # the annotator's semantic relation; it remains for domain review.
        basis = 'QUOTED_PROTOCOL_SCOPE_PROPOSAL'
    return dict(rejection, status='PAIRED_AUTOMATIC_CANDIDATE', reason=None,
                association_basis=basis, outcome_kind=kind, outcome_statement=oq,
                specimen_scope=group.get('specimen_scope') or 'UNKNOWN',
                specimen_identity_confirmed=False)


def build_chain(packet, loader):
    """Validate a machine-preannotated packet without changing its source data."""
    packet = deepcopy(packet)
    group = packet['group']
    evidence = packet.get('evidence', [])
    ids = [record['id'] for record in evidence]
    if len(ids) != len(set(ids)):
        raise ValueError('DUPLICATE_EVIDENCE_ID')
    bound = {record['id']: bind_evidence(record, packet, loader) for record in evidence}
    fields = [check_field(field, bound, group, loader) for field in packet.get('fields', [])]
    pairs = []
    for proposal in packet.get('links', []):
        references = [proposal.get('method_id'), proposal.get('outcome_id'), *proposal.get('bridge_ids', [])]
        if any(ref not in bound or bound[ref]['status'] != 'VERIFIED' for ref in references):
            pairs.append(dict(proposal=proposal, status='UNRESOLVED', reason='LINK_SOURCE_NOT_BOUND'))
            continue
        method, outcome = (bound[ref]['record'] for ref in references[:2])
        bridges = [bound[ref]['record'] for ref in references[2:]]
        legacy_records = []
        for record, role in ((method, 'FATIGUE_METHOD'), (outcome, 'FATIGUE_OUTCOME')):
            legacy_records.append(dict(paper_id=record['paper_id'], pdf_sha=record['pdf_sha256'],
                source_id=record['id'], physical_page=record['physical_page'], quote=record['quote'],
                experiment_group_id=group['id'], specimen_scope_id=group.get('specimen_scope') or 'UNKNOWN',
                test_role=role, outcome_kind=proposal.get('outcome_kind')))
        registry = dict(paper_id=packet['paper_id'], pdf_sha=packet['pdf_sha256'],
                        experiment_group_id=group['id'], label=group['label'],
                        aliases=group.get('aliases', []), specimen_scope_label=group.get('specimen_scope') or 'UNKNOWN')
        legacy = pair_method_result(*legacy_records, registry, loader)
        result = pair_with_scope(method, outcome, bridges, group, proposal.get('outcome_kind'))
        pairs.append(dict(result, proposal=proposal, round62_result=legacy))
    requested = packet.get('required_fields', ['material', 'manufacturing_process', 'heat_treatment',
                                              'surface_state', 'loading_control', 'stress_ratio',
                                              'frequency', 'test_temperature'])
    present = {field['proposal']['name'] for field in fields if field['status'] == 'SCOPED_FIELD_CANDIDATE'}
    return dict(schema=VERSION, paper_id=packet['paper_id'], pdf_sha256=packet['pdf_sha256'],
                group=group, evidence=bound, fields=fields, pairs=pairs,
                unknown_fields=[name for name in requested if name not in present],
                status='MACHINE_PREANNOTATION_REVIEW_REQUIRED', independently_verified=False,
                numeric_pooling_allowed=False, original_packet=packet)


def extract_caption_panels(record):
    """Split explicit caption panel mappings; retain unnormalised Nf notation.

    A text layer may flatten superscripts (10^5 becomes 105). Numeric conversion
    of such values is deliberately deferred to a layout-backed normalisation.
    """
    quote = record.get('quote', '')
    if (not re.search(r'\bFig(?:ure)?\.?\s*\d+', quote, re.I) or
            not re.search(r'fracture|fatigue', quote, re.I) or
            re.search(r'\bfitted\b|\bregression\b', quote, re.I)):
        return []
    markers = list(re.finditer(r'\(([a-z])\)\s*', quote))
    panels = []
    for index, marker in enumerate(markers):
        stop = markers[index + 1].start() if index + 1 < len(markers) else len(quote)
        text = quote[marker.end():stop]
        match = re.match(r'(?P<label>[^()]+?)\s*\(\s*(?:σ\s*a|stress amplitude)\s*=\s*'
                         r'(?P<amplitude>\d+(?:\.\d+)?)\s*(?P<stress_unit>MPa|GPa)\s*,\s*'
                         r'N\s*f\s*=\s*(?P<life>[^)]+)\)', text, re.I)
        if not match:
            continue
        begin, end = marker.start(), marker.end() + match.end()
        panels.append(dict(panel=marker[1], group_label=match['label'].strip(),
                           source_id=record.get('id') or record.get('evidence_id'),
                           start=begin, end=end, quote=quote[begin:end],
                           stress_amplitude_literal=match['amplitude'], stress_unit=match['stress_unit'],
                           life_literal=match['life'].strip(), result_variable='Nf',
                           numeric_life=None, normalisation='LAYOUT_CHECK_REQUIRED',
                           independently_verified=False))
    return panels


def compare_chain_conditions(left, right, required_fields):
    """Check task-specified conditions; missing values are never equality."""
    unknown = {'', 'UNKNOWN', 'UNRESOLVED', 'NOT_REPORTED', 'UNVERIFIED'}
    from src.condition_quantities import KINDS, compare_quantities
    missing, conflicts, quantity_checks = [], [], {}
    for key in required_fields:
        a, b = left.get(key), right.get(key)
        if a is None or b is None or str(a).upper() in unknown or str(b).upper() in unknown:
            missing.append(key)
        elif key in KINDS:
            def typed(row, value):
                if isinstance(value, dict):
                    return value
                unit=row.get(key+'_unit')
                if unit is None and key in ('stress_amplitude','maximum_stress'):
                    unit=row.get('stress_unit')
                return dict(kind=key,value=value,unit=unit)
            qa,qb=typed(left,a),typed(right,b)
            if qa.get('kind')!=key or qb.get('kind')!=key:
                missing.append(key)
                quantity_checks[key]={'status':'FIELD_QUANTITY_TYPE_MISMATCH'}
                continue
            check=compare_quantities(qa,qb);quantity_checks[key]=check
            if check['status']=='DIFFERENT_REPORTED_POINT':conflicts.append(key)
            elif check['status']!='EQUIVALENT_REPORTED_POINT':missing.append(key)
        elif a != b:
            conflicts.append(key)
    return dict(status=('INCOMPATIBLE_CONDITIONS' if conflicts else
                        'INSUFFICIENT_EVIDENCE' if missing else 'MATCHED_REPORTED_CONDITIONS'),
                missing=missing, conflicts=conflicts, independently_verified=False,
                quantity_checks=quantity_checks,
                numeric_pooling_allowed=False)


def pairing_counts(expected, observed, *, closed_world_reference=True):
    """Development diagnostics only; independent scientific Gold is separate."""
    counts = dict(correct_pair=0, wrong_pair=0, missed_pair=0, correct_rejection=0,
                  false_rejection=0, indeterminate=0, reference_level='MACHINE_CURATED_DEVELOPMENT')
    if any(value not in ('PAIR', 'REJECT', 'UNKNOWN') for value in observed.values()):
        raise ValueError('UNKNOWN_PREDICTION_STATUS')
    counts['out_of_reference_positive'] = sum(value == 'PAIR' for key, value in observed.items() if key not in expected)
    counts['closed_world_reference'] = closed_world_reference
    if closed_world_reference:
        counts['wrong_pair'] += counts['out_of_reference_positive']
    for key, truth in expected.items():
        prediction = observed.get(key)
        if truth not in ('PAIR', 'REJECT'):
            counts['indeterminate'] += 1
        elif prediction is None or prediction == 'UNKNOWN':
            counts['missed_pair' if truth == 'PAIR' else 'indeterminate'] += 1
        elif truth == 'PAIR':
            counts['correct_pair' if prediction == 'PAIR' else 'false_rejection'] += 1
        else:
            counts['correct_rejection' if prediction == 'REJECT' else 'wrong_pair'] += 1
    tp, fp = counts['correct_pair'], counts['wrong_pair']
    fn = counts['missed_pair'] + counts['false_rejection']
    counts['precision'] = tp / (tp + fp) if tp + fp else None
    counts['recall'] = tp / (tp + fn) if tp + fn else None
    counts['f1'] = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    return counts


def normalise_pdf_power(page, literal, *, allowed_boxes=None):
    """Use glyph size and vertical position to disambiguate flattened exponents."""
    expression = re.fullmatch(r'\s*(\d+(?:\.\d+)?)\s*[×x]\s*10\s*([−-]?\d+)\s*', literal)
    if not expression:
        return dict(status='UNRESOLVED', reason='UNSUPPORTED_NUMBER_NOTATION', literal=literal)
    target = re.sub(r'\s+', '', literal)
    candidates = []
    for block in page.get_text('rawdict')['blocks']:
        for line in block.get('lines', []):
            glyphs = []
            for span in line['spans']:
                for char in span['chars']:
                    if char['c'].isspace():
                        continue
                    glyphs.append(dict(char, size=span['size']))
            joined = ''.join(c['c'] for c in glyphs)
            for hit in re.finditer(re.escape(target), joined):
                selected = glyphs[hit.start():hit.end()]
                if allowed_boxes and not all(any(box[0] - 1 <= c['bbox'][0] <= box[2] + 1
                    and box[1] - 1 <= c['bbox'][1] <= box[3] + 1 for box in allowed_boxes) for c in selected):
                    continue
                exponent = expression[2]
                base_glyph = selected[-len(exponent)-1]
                superscript = selected[-len(exponent):]
                if not all(c['size'] < base_glyph['size'] * .9 and
                           c['origin'][1] < base_glyph['origin'][1] - base_glyph['size'] * .1 for c in superscript):
                    continue
                candidates.append(dict(value=float(expression[1]) * 10 ** int(exponent.replace('−', '-')),
                                       literal=literal, mantissa=expression[1], exponent=exponent,
                                       base_glyph=base_glyph, exponent_glyphs=superscript))
    if len(candidates) != 1:
        return dict(status='UNRESOLVED', reason='SUPERSCRIPT_MISSING_OR_AMBIGUOUS', literal=literal)
    return dict(candidates[0], status='TYPOGRAPHY_VERIFIED_AUTOMATIC', independently_verified=False)
