"""Replay machine-preannotated result proposals against existing PDF evidence.

Supports explicit fracture-caption panel maps, observed runout/bounded failures,
and explicitly named group percentage summaries. It does not digitize curves or
turn external author comparisons into measured specimen results.
"""
from __future__ import annotations

from copy import deepcopy
import re

from src.experimental_chain import (PDFPageLoader, bind_evidence, extract_caption_panels,
                                    normalise_pdf_power, _token)

VERSION = 'reported-chain-replay-2'


def normalized(text):
    text = text.replace('\xad', '')
    text = re.sub(r'(?<=[a-z])-\s*\n\s*(?=[a-z])', '', text)
    return re.sub(r'\s+', ' ', text).strip()


def affirmative_clause(text, start):
    """Exclude explicit denial or hypothetical scope before a matched claim."""
    prefix = re.split(r'[.!?;]\s+', text[:start])[-1]
    return not re.search(r'\b(?:not true|not established|no evidence|did not|never|if|hypothetical)\b', prefix, re.I)


def process_label_present(label, text):
    if _token(label, text):
        return True
    # Limited morphological variants of process labels, not material or scope
    # inheritance. Every accepted variant must occur in the preparation quote.
    variants = {'hiped': r'\bHIP(?:ed|ped)?\b',
                'electropolished': r'\belectro[ -]?polish(?:ed|ing)?\b'}
    return bool(label.casefold() in variants and re.search(variants[label.casefold()], text, re.I))


def validate_reported_chain(chain, evidence, loader=None):
    """Validate a proposal, preserving unknown scope and independent-review status."""
    chain = deepcopy(chain)
    paper = chain['paper']
    identity = {key: paper[key] for key in ('paper_id', 'pdf_sha256')}
    loader = loader or PDFPageLoader({paper['pdf_sha256']: paper['pdf_path']})
    refs = set(chain['method_evidence_ids'] + chain['result_evidence_ids'])
    for key in ('group_binding_evidence', 'scope_binding_evidence', 'caption_context_evidence'):
        refs.update(chain.get('association_basis', {}).get(key, []))
    for field in chain.get('typed_fields', []):
        refs.update(field.get('evidence_ids', []))
    receipts = {}
    result = dict(chain_id=chain['chain_id'], paper_id=paper['paper_id'],
                  canonical_paper_id=paper.get('canonical_paper_id', paper['paper_id']),
                  group=chain['group_label'], status='UNRESOLVED', independently_verified=False,
                  numeric_pooling_allowed=False, unknown_fields=chain.get('unknown_fields', []),
                  evidence_receipts=receipts, method_version=VERSION, original_proposal=chain)
    prefixes = {paper['paper_id'], paper.get('canonical_paper_id', paper['paper_id'])}
    if chain.get('experiment_group_id') not in {prefix + '::' + chain['group_label'] for prefix in prefixes}:
        return dict(result, reason='GROUP_ID_LABEL_CONFLICT')
    scope_label = chain.get('specimen_label')
    if scope_label and chain.get('specimen_scope_id') not in {prefix + '::' + scope_label for prefix in prefixes}:
        return dict(result, reason='SPECIMEN_ID_LABEL_CONFLICT')
    for field_type in {item['type'] for item in chain.get('typed_fields', [])}:
        values = {(str(item.get('value')), str(item.get('unit'))) for item in chain['typed_fields'] if item['type'] == field_type}
        if len(values) > 1:
            return dict(result, reason='CONFLICTING_SAME_TYPE_FIELDS', conflicting_field=field_type)
    for ref in sorted(refs):
        row = evidence.get(ref)
        if not row:
            return dict(result, reason='EVIDENCE_NOT_REGISTERED')
        record = dict(row, id=ref, start=row.get('quote_start'), end=row.get('quote_end'))
        receipts[ref] = bind_evidence(record, identity, loader)
        if receipts[ref]['status'] != 'VERIFIED':
            return dict(result, reason='EVIDENCE_REPLAY_FAILED')
    methods = [evidence[ref] for ref in chain['method_evidence_ids']]
    outcomes = [evidence[ref] for ref in chain['result_evidence_ids']]
    method_text = ' '.join(normalized(row['quote']) for row in methods)
    if chain.get('test_role') != 'FATIGUE' or not re.search(r'fatigue tests?', method_text, re.I):
        return dict(result, reason='FATIGUE_METHOD_NOT_ESTABLISHED')
    group = chain['group_label']
    kind = chain['result']['kind']
    proposed = chain['result']
    if kind == 'runout_lower_bound' and (proposed.get('relation') != '>=' or
            proposed.get('exact_failure_life') is not None or proposed.get('is_censored') is not True):
        return dict(result, reason='RUNOUT_RESULT_SCHEMA_CONFLICT')
    if kind == 'group_failure_before_runout' and (proposed.get('relation') != '<' or
            proposed.get('exact_failure_life') is not None or proposed.get('is_censored') is not False):
        return dict(result, reason='BOUNDED_FAILURE_SCHEMA_CONFLICT')
    if kind == 'measured_failure_life' and (proposed.get('is_fitted') is not False or proposed.get('is_censored') is not False):
        return dict(result, reason='POINT_FAILURE_SCHEMA_CONFLICT')
    observed = None
    basis = None
    if kind == 'measured_failure_life':
        captions = [row for row in evidence.values() if row['paper_id'] == paper['paper_id']
                    and row['pdf_sha256'] == paper['pdf_sha256']
                    and row['evidence_id'] in receipts
                    and receipts[row['evidence_id']]['status'] == 'VERIFIED']
        matches = []
        specimen = re.search(r'Fig\s*(\d+)_([a-z])$', chain.get('specimen_label', ''), re.I)
        for row in captions:
            for panel in extract_caption_panels(row):
                if (_token(group, panel['group_label']) and specimen and panel['panel'] == specimen[2]
                        and re.search(r'Fig(?:ure)?\.?\s*' + specimen[1] + r'\b', row['quote'], re.I)):
                    matches.append((row, panel))
        if len(matches) != 1:
            return dict(result, reason='CAPTION_PANEL_NOT_UNIQUE')
        row, panel = matches[0]
        # Exact named caption mapping plus explicit universal fatigue protocol.
        scope = re.search(r'stress ratio\s+R\s*=\s*([−-]?\d+(?:\.\d+)?)\)?\s*fatigue tests'
                          r'.{0,100}all the conditions', method_text, re.I)
        if not scope or not re.search(r'All the samples are tested under reversed axial tests', row['quote'], re.I):
            return dict(result, reason='UNIVERSAL_FATIGUE_PROTOCOL_NOT_EXPLICIT')
        if not any(process_label_present(group, normalized(item['quote'])) for item in methods):
            return dict(result, reason='GROUP_NOT_IN_PREPARATION_RECORD')
        import fitz
        with fitz.open(paper['pdf_path']) as document:
            number = normalise_pdf_power(document[row['physical_page'] - 1], panel['life_literal'],
                                         allowed_boxes=row.get('bounding_boxes'))
        if number['status'] != 'TYPOGRAPHY_VERIFIED_AUTOMATIC':
            return dict(result, reason='LIFE_EXPONENT_NOT_VERIFIED', number=number)
        observed = dict(kind=kind, value=number['value'], unit='cycles', relation='=',
                        stress_amplitude=float(panel['stress_amplitude_literal']),
                        stress_unit=panel['stress_unit'], ratio_literal=scope[1],
                        panel=panel, typography=number)
        basis = 'CAPTION_PANEL_AND_QUOTED_ALL_CONDITIONS_PROTOCOL'
    elif kind in ('runout_lower_bound', 'group_failure_before_runout'):
        cutoff = re.findall(r'run-?out life set at\s*(\d+(?:\.\d+)?)\s+million cycles', method_text, re.I)
        if len(cutoff) != 1:
            return dict(result, reason='RUNOUT_THRESHOLD_NOT_UNIQUE')
        clauses = [clause for row in outcomes for clause in re.split(r'(?<=[.!?])\s+(?=[A-Z])', normalized(row['quote']))]
        matching = [clause for clause in clauses if _token(group, clause)
                    and affirmative_clause(clause, len(clause))]
        if kind == 'runout_lower_bound':
            matches = [clause for clause in matching if re.search(r'achieving runouts? in all trials', clause, re.I)]
        else:
            matches = [clause for clause in matching if re.search(r'failed to meet the runout condition', clause, re.I)]
        if len(matches) != 1:
            return dict(result, reason='GROUP_BOUND_OUTCOME_NOT_EXPLICIT')
        # Each selected condition is tested at the stated higher stress; the
        # initial HIP-only stress is not inherited by heat-treatment groups.
        applied = re.findall(r'stress amplitude was raised to\s*(\d+(?:\.\d+)?)\s*MPa for each selected condition', method_text, re.I)
        if len(applied) != 1:
            return dict(result, reason='COMMON_STRESS_PROTOCOL_NOT_EXPLICIT')
        observed = dict(kind=kind, value=float(cutoff[0]) * 1_000_000, unit='cycles',
                        relation='>=' if kind == 'runout_lower_bound' else '<',
                        exact_failure_life=None, scope_quote=matches[0],
                        stress_amplitude=float(applied[0]), stress_unit='MPa')
        basis = 'GROUP_OUTCOME_CLAUSE_AND_EXPLICIT_RUNOUT_THRESHOLD'
    elif kind == 'reported_group_fatigue_strength_increase':
        matches = []
        for row in outcomes:
            quote = normalized(row['quote'])
            pattern = re.escape(group) + r'\s+showed[^.;]*fatigue strength[^.;]*\(\+?(\d+(?:\.\d+)?)%\)'
            matches.extend(re.finditer(pattern, quote, re.I))
        if len(matches) != 1:
            return dict(result, reason='GROUP_PERCENTAGE_NOT_EXPLICIT')
        # Literal ratio definition remains unresolved rather than corrected.
        observed = dict(kind=kind, value=float(matches[0][1]), unit='percent',
                        scope_quote=matches[0][0], ratio_definition_status='REVIEW_REQUIRED')
        basis = 'EXPLICIT_NAMED_GROUP_PERCENTAGE_STATEMENT'
    else:
        return dict(result, reason='AUTHOR_COMPARISON_OR_UNSUPPORTED_RESULT_NOT_PRIMARY_MEASUREMENT')
    if observed['value'] != chain['result'].get('value') or observed['unit'] != chain['result'].get('unit'):
        return dict(result, reason='PROPOSED_RESULT_DIFFERS_FROM_SOURCE', observed_result=observed)
    proposed_stress = [item['value'] for item in chain['typed_fields'] if item['type'] == 'stress_amplitude']
    if proposed_stress and observed.get('stress_amplitude') not in proposed_stress:
        return dict(result, reason='PROPOSED_STRESS_DIFFERS_FROM_RESULT_SCOPE', observed_result=observed)
    from src.processing_scope import extract_processing_scope
    processing = []
    for method in methods:
        source = dict(method, source_id=method['evidence_id'])
        scoped = extract_processing_scope(source)
        for claim in scoped['claims']:
            named = claim['scope_kind'] in ('DEFINED_MATERIAL_STATE', 'PROCESS_ROUTE')
            if named and not process_label_present(group, claim['scope_label']):
                continue
            if not named and claim['scope_kind'] != 'ALL_STUDY_SPECIMENS':
                continue  # A treatment set is not automatically the specimen set.
            processing.append(dict(claim, target_group=group,
                target_scope='GROUP_PROCESSING_CONTEXT_NOT_INDIVIDUAL_MEASUREMENT',
                result_link_basis=basis, source_location_status='VERIFIED',
                allocation_basis='EXPLICIT_GROUP_LABEL' if named else 'ALL_STUDY_SPECIMENS_AND_VERIFIED_RESULT_LINK'))
    return dict(result, status='REPLAYED_MACHINE_CANDIDATE', reason=None,
                observed_result=observed, association_basis=basis,
                processing_context=processing,
                conditions_status='SOURCE_PREANNOTATION_REQUIRES_DOMAIN_REVIEW',
                completeness='COMPLETE_FOR_DECLARED_RESULT_LINK_NOT_ALL_EXPERIMENT_FIELDS')
