"""Executable, bounded candidate modules for fixed-evidence development pilots.

Inputs are original source excerpts, not benchmark reference answers. This
grammar covers caption panels and explicitly named runout clauses; it makes no
claim of general experimental coreference or independent scientific validity.
"""
from itertools import combinations
import re

from src.experimental_chain import (PDFPageLoader, bind_evidence, extract_caption_panels,
                                    normalise_pdf_power, compare_chain_conditions)
from src.experimental_chain_replay import normalized, affirmative_clause
from src.condition_quantities import extract_hip_pressures, compare_process_pressures
from src.processing_scope import extract_processing_scope

VERSION = 'submission-method-fixed-evidence-4-scope-opt-in'


def make_modules(pdf_paths, *, processing_scope=False):
    """Keep unsuccessful scope prompt enrichment opt-in for reproduction.

    The measured development pilot at 9c9cdca did not resolve scope errors and
    substantially increased input tokens. Offline source-bound chain context is
    retained separately; it is not evidence of improved generated answers.
    """
    loader = PDFPageLoader(pdf_paths)

    def sources_allowed(ctx):
        receipts = ctx['analyses'].get('evidence_receipts')
        if receipts is None:
            return ctx['sources']
        accepted = {row['source_id'] for row in receipts['sources'] if row['status'] == 'VERIFIED'}
        return [row for row in ctx['sources'] if row['source_id'] in accepted]

    def evidence_receipts(ctx):
        checks = []
        for row in ctx['sources']:
            proof = bind_evidence(dict(row, id=row['source_id']), row, loader)
            checks.append(dict(source_id=row['source_id'], status=proof['status'],
                               reason=proof.get('reason'), physical_page=row['physical_page'],
                               quote_sha256=proof.get('location', {}).get('quote_sha256')))
        return dict(sources=checks, scientific_certification='NOT_EXPERT_VERIFIED')

    def group_binding(ctx):
        groups = []
        for row in sources_allowed(ctx):
            panels = extract_caption_panels(row)
            for panel in panels:
                groups.append(dict(group_label=panel['group_label'], paper_id=row['paper_id'],
                                   pdf_sha256=row['pdf_sha256'],
                                   source_id=row['source_id'], specimen='caption_panel_' + panel['panel'],
                                   evidence_kind='EXPLICIT_CAPTION_PANEL', panel=panel))
            quote = normalized(row['quote'])
            label = r'[A-Z0-9]+(?:/[A-Z0-9]+)?'
            for match in re.finditer(r'\b(' + label + r')\s+exhibited[^.]*achieving runouts in all trials', quote):
                if not affirmative_clause(quote, match.start()):
                    continue
                groups.append(dict(group_label=match[1], paper_id=row['paper_id'], source_id=row['source_id'],
                                   pdf_sha256=row['pdf_sha256'],
                                   specimen='GROUP_ONLY', evidence_kind='OBSERVED_GROUP_RUNOUT',
                                   scope_quote=match[0]))
            for match in re.finditer(r'\b(' + label + r'(?: and ' + label + r')+) were[^.]*failed to meet the runout condition', quote):
                if not affirmative_clause(quote, match.start()):
                    continue
                for name in match[1].split(' and '):
                    groups.append(dict(group_label=name, paper_id=row['paper_id'], source_id=row['source_id'],
                                       pdf_sha256=row['pdf_sha256'],
                                       specimen='GROUP_ONLY', evidence_kind='GROUP_FAILED_BEFORE_RUNOUT',
                                       scope_quote=match[0]))
        result = dict(groups=groups, status='AUTOMATIC_LOCAL_GROUPS_NOT_EXPERT_VERIFIED')
        if processing_scope:
            result['processing_scopes'] = [extract_processing_scope(row) for row in sources_allowed(ctx)]
        return result

    def typed_fields(ctx):
        fields = []
        by_id = {row['source_id']: row for row in sources_allowed(ctx)}
        for group in ctx['analyses'].get('group_binding', {}).get('groups', []):
            row = by_id.get(group['source_id'])
            if row is None:
                continue
            panel = group.get('panel')
            if panel:
                import fitz
                with fitz.open(pdf_paths[row['pdf_sha256']]) as document:
                    number = normalise_pdf_power(document[row['physical_page'] - 1], panel['life_literal'])
                fields.append(dict(source_id=row['source_id'], group_label=group['group_label'],
                    specimen=group['specimen'], stress_amplitude=float(panel['stress_amplitude_literal']),
                    stress_unit=panel['stress_unit'], result_variable='Nf', raw_life=panel['life_literal'],
                    life_value=number.get('value'), life_status=number['status']))
        protocols = []
        for row in sources_allowed(ctx):
            text = normalized(row['quote'])
            if not re.search(r'fatigue tests?', text, re.I):
                continue
            conditions = dict(paper_id=row['paper_id'], source_id=row['source_id'])
            control = re.findall(r'(load|stress|strain)[ -]control(?:led)?', text, re.I)
            conditions['loading_control_mentions'] = list(dict.fromkeys(s.lower() for s in control))
            conditions['ratio_mentions'] = [dict(type=kind.lower() + '_ratio', literal=value)
                for kind, value in re.findall(r'(stress|strain) ratio\s+R\s*=\s*([−-]?\d+(?:\.\d+)?)', text, re.I)]
            conditions['frequency_mentions'] = [m[0] for m in re.finditer(r'\d+(?:\.\d+)?(?:\s*[–~−-]\s*\d+(?:\.\d+)?)?\s*(?:k?Hz)\b', text)]
            conditions['scope'] = 'UNALLOCATED_PROTOCOL_MENTIONS'
            protocols.append(conditions)
        process_pressures=[item for row in sources_allowed(ctx) for item in extract_hip_pressures(row)]
        result = dict(group_fields=fields, protocols=protocols, process_pressures=process_pressures,
                      disabled_group_binding='group_binding' not in ctx['analyses'])
        if processing_scope:
            result['processing_fields'] = [claim for scope in ctx['analyses'].get('group_binding', {}).get('processing_scopes', [])
                                           for claim in scope['claims'] if claim['source_id'] in by_id]
        return result

    def method_outcome_links(ctx):
        sources = sources_allowed(ctx)
        groups = ctx['analyses'].get('group_binding', {}).get('groups', [])
        types = ctx['analyses'].get('typed_fields')
        if types is None:
            return dict(links=[], status='TYPES_DISABLED_NO_TYPED_PAIRING')
        links = []
        for group in groups:
            same_paper = [row for row in sources if row['paper_id'] == group['paper_id']
                          and row['pdf_sha256'] == group['pdf_sha256']]
            if group['evidence_kind'] == 'EXPLICIT_CAPTION_PANEL':
                result_row = next(row for row in same_paper if row['source_id'] == group['source_id'])
                if not re.search(r'All the samples are tested under reversed axial tests',
                                 normalized(result_row['quote']), re.I):
                    continue
                protocols = []
                for row in same_paper:
                    text = normalized(row['quote'])
                    scope = re.search(r'stress ratio\s+R\s*=\s*[−-]?\d+(?:\.\d+)?\)?\s*fatigue tests.{0,100}all the conditions', text, re.I)
                    if (scope and affirmative_clause(text, scope.start())
                            and not re.search(r'\b(?:no|not|never)\b', scope[0], re.I)):
                        protocols.append(row)
                values = [field for field in types['group_fields'] if field['source_id'] == group['source_id']
                          and field['group_label'] == group['group_label'] and field['specimen'] == group['specimen']]
                if len(protocols) == len(values) == 1 and values[0]['life_value'] is not None:
                    values = dict(values[0])
                    typed_protocols = [item for item in types['protocols']
                                       if item['source_id'] == protocols[0]['source_id']]
                    # This bridge is supported by BOTH the universal protocol
                    # and the reversed-axial caption, within one PDF version.
                    # It does not license paper-wide condition inheritance.
                    if len(typed_protocols) == 1:
                        protocol = typed_protocols[0]
                        controls = protocol['loading_control_mentions']
                        ratios = protocol['ratio_mentions']
                        if len(controls) == 1 and controls[0] in ('load', 'stress'):
                            values['loading_control'] = controls[0] + '_control'
                        if len(ratios) == 1 and ratios[0]['type'] == 'stress_ratio':
                            values['stress_ratio'] = float(ratios[0]['literal'].replace('−', '-'))
                    values['condition_binding_basis'] = 'EXPLICIT_ALL_CONDITIONS_PROTOCOL_AND_REVERSED_AXIAL_CAPTION'
                    values['condition_source_id'] = protocols[0]['source_id']
                    links.append(dict(paper_id=group['paper_id'], group_label=group['group_label'],
                        specimen=group['specimen'], method_source=protocols[0]['source_id'],
                        result_source=group['source_id'], result_kind='CAPTION_REPORTED_FRACTURE_LIFE',
                        values=values, status='CANDIDATE_REVIEW_REQUIRED'))
            else:
                protocols = [(row, re.search(r'run-?out life set at\s*(\d+(?:\.\d+)?)\s+million cycles', normalized(row['quote']), re.I)) for row in same_paper]
                protocols = [(row, match) for row, match in protocols if match]
                if len(protocols) == 1:
                    row, match = protocols[0]
                    links.append(dict(paper_id=group['paper_id'], group_label=group['group_label'],
                        specimen='GROUP_ONLY', method_source=row['source_id'], result_source=group['source_id'],
                        result_kind=group['evidence_kind'], threshold_cycles=float(match[1]) * 1_000_000,
                        relation='>=' if group['evidence_kind'] == 'OBSERVED_GROUP_RUNOUT' else '<',
                        exact_failure_life=None, status='CANDIDATE_REVIEW_REQUIRED'))
        return dict(links=links, independent_scientific_verification=False)

    def comparability(ctx):
        links = ctx['analyses'].get('method_outcome_links', {}).get('links', [])
        results = []
        for left, right in list(combinations(links, 2))[:8]:
            a, b = left.get('values', {}), right.get('values', {})
            comparison = compare_chain_conditions(a, b, ['stress_amplitude', 'loading_control', 'stress_ratio', 'test_temperature'])
            results.append(dict(left=[left['paper_id'], left['group_label'], left['specimen']],
                                right=[right['paper_id'], right['group_label'], right['specimen']], **comparison))
        return dict(comparisons=results, policy='UNKNOWN_NEVER_EQUAL_NO_NUMERIC_POOLING',
                    process_pressure_comparisons=compare_process_pressures(ctx['analyses'].get('typed_fields',{}).get('process_pressures',[])),
                    comparison_scope='PARTIAL_MACHINE_BOUND_FIELDS_NOT_COMPLETE_SCIENTIFIC_COMPARABILITY',
                    missing_field_semantics='NOT_BOUND_BY_THIS_MODULE; NOT_A_CLAIM_THAT_THE_PDF_DID_NOT_REPORT_IT',
                    missing_field_instruction='Check the supplied original sources. Distinguish unallocated machine fields from genuinely unreported conditions.',
                    possible_pairs=len(links) * (len(links) - 1) // 2,
                    evaluated_pairs=len(results),
                    remaining_pairs_not_evaluated=len(links) * (len(links) - 1) // 2 - len(results))

    return dict(evidence_receipts=evidence_receipts, group_binding=group_binding,
                typed_fields=typed_fields, method_outcome_links=method_outcome_links,
                comparability=comparability)
