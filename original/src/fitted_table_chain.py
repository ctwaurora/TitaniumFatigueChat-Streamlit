"""Source-bound, rectangular fitted-result tables; no curve digitization.

The caller supplies a development layout proposal, not values or answer labels.
Geometry and source identity are replayed from PDF bytes. The grammar handles
explicit shared LCF protocols only. Outputs remain machine candidates.
"""
from copy import deepcopy
from decimal import Decimal
import re
import unicodedata

from src.experimental_chain import PDFPageLoader, bind_evidence

VERSION = 'rectangular-fitted-table-1'
PARAMETERS = ('σ′f', 'b', 'ε′f', 'c')


def compact(text):
    return re.sub(r'\s+', '', unicodedata.normalize('NFKC', text)).replace('−', '-')


def prose(text):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', text)).strip()


def extract_grid(page, layout, *, text_bounds=None):
    """Infer rows/columns from unique PDF headers and row-label word positions.

    Bounded to single-line rows and unmerged columns. Ambiguous layouts fail
    visibly rather than returning caller-supplied row/column indices.
    """
    left, top, right, bottom = layout['bbox']
    header_bottom = layout['header_bottom']
    names = layout['headers']
    if not (left < right and top < header_bottom < bottom) or len(set(names)) != len(names):
        raise ValueError('INVALID_TABLE_LAYOUT')
    all_words = page.get_text('words')
    page_text = page.get_text()
    offsets = {}; cursor = 0
    for word in all_words:
        start = page_text.find(word[4], cursor)
        if start < 0:
            raise ValueError('WORD_TEXT_ORDER_NOT_REPLAYABLE')
        cursor = start + len(word[4]); offsets[tuple(word[:5])] = (start, cursor)
    words = [tuple(w[:5]) for w in all_words
             if left <= (w[0]+w[2])/2 <= right and top <= (w[1]+w[3])/2 <= bottom]
    if text_bounds and any(not (text_bounds[0] <= offsets[w][0] < offsets[w][1] <= text_bounds[1]) for w in words):
        raise ValueError('GEOMETRY_OUTSIDE_BOUND_QUOTE')
    header_words = [w for w in words if (w[1]+w[3])/2 < header_bottom]
    headers = []
    for name in names:
        found = [w for w in header_words if compact(w[4]) == compact(name)]
        if len(found) != 1:
            raise ValueError('HEADER_NOT_UNIQUE:' + name)
        headers.append(found[0])
    centers = [(w[0]+w[2])/2 for w in headers]
    if centers != sorted(centers) or len(set(centers)) != len(centers):
        raise ValueError('HEADER_ORDER_CONFLICT')
    cuts = [left] + [(a+b)/2 for a,b in zip(centers,centers[1:])] + [right]
    labels = sorted([w for w in words if w[1] >= header_bottom and
                     cuts[0] <= (w[0]+w[2])/2 < cuts[1]], key=lambda w:w[1])
    if not labels or len({w[4] for w in labels}) != len(labels):
        raise ValueError('ROW_LABEL_MISSING_OR_DUPLICATE')
    ys = [(w[1]+w[3])/2 for w in labels]
    row_cuts = [header_bottom] + [(a+b)/2 for a,b in zip(ys,ys[1:])] + [bottom]
    if text_bounds:
        table_body_start=min(offsets[w][0] for w in headers)
        uncovered=[w for w in all_words if table_body_start <= offsets[tuple(w[:5])][0]
                   and offsets[tuple(w[:5])][1] <= text_bounds[1] and tuple(w[:5]) not in words]
        if uncovered:
            raise ValueError('INCOMPLETE_TABLE_GEOMETRY')
    def cell(selected, bounds, *, single_row=False):
        # Row membership is already established. Sorting again by glyph y
        # moves superscript degree signs before the temperature they modify.
        ordered = sorted(selected, key=lambda w:w[0]) if single_row else selected
        return dict(text=' '.join(w[4] for w in ordered), bbox=list(bounds),
                    words=[dict(text=w[4], bbox=list(w[:4]),start=offsets[w][0],end=offsets[w][1]) for w in ordered])
    columns = {name: cell([w for w in header_words if cuts[i] <= (w[0]+w[2])/2 < cuts[i+1]],
                         (cuts[i],top,cuts[i+1],header_bottom)) for i,name in enumerate(names)}
    rows = []
    for row_index,label in enumerate(labels):
        cells = {}
        for col_index,name in enumerate(names):
            bounds=(cuts[col_index],row_cuts[row_index],cuts[col_index+1],row_cuts[row_index+1])
            selected=[w for w in words if bounds[0] <= (w[0]+w[2])/2 < bounds[2]
                      and bounds[1] <= (w[1]+w[3])/2 < bounds[3]]
            cells[name]=cell(selected,bounds,single_row=True)
        rows.append(dict(group=label[4], cells=cells))
    return dict(columns=columns,rows=rows,layout=deepcopy(layout))


def replay_fitted_table(spec, evidence, pdf_paths):
    """Return one group-level parameter chain per eligible table row.

    Explicit type/source guards prevent tensile cells, ISO minima, missing
    units and reversal axes from becoming measured fatigue life records.
    """
    result=dict(status='UNRESOLVED',reason=None,chains=[],excluded_rows=[],unpaired_rows=[],
                independently_verified=False,method_version=VERSION)
    refs={key:evidence.get(spec.get(key)) for key in ('table','definition','method','preparation')}
    if any(not r for r in refs.values()):
        return dict(result,reason='SOURCE_MISSING')
    identity={key:refs['table'][key] for key in ('paper_id','pdf_sha256')}
    loader=PDFPageLoader(pdf_paths)
    receipts={}
    for key,row in refs.items():
        record=dict(row,id=row.get('source_id') or row.get('evidence_id'))
        if 'quote_start' in row:
            record.update(start=row['quote_start'],end=row['quote_end'])
        receipts[key]=bind_evidence(record,identity,loader)
        if receipts[key]['status']!='VERIFIED':
            return dict(result,reason='SOURCE_BINDING_FAILED:'+key,receipts=receipts)
    table_text=prose(refs['table']['quote'])
    definition=prose(refs['definition']['quote'])
    table_number=re.match(r'Table\s+(\d+)\.',table_text)
    if (not table_number or not re.search(r'\bfatigue\b',table_text,re.I)
            or not re.search(r'\bTable\s+'+table_number[1]+r'\b',definition)
            or not re.search(r'Coffin.{0,3}Manson.{0,3}Basquin',definition,re.I)):
        return dict(result,reason='FITTED_TABLE_DEFINITION_NOT_BOUND')
    # All four symbols require a fatigue-parameter definition, not just a table
    # number nearby. Unitless in the table remains unknown, even for exponents.
    if not all(compact(symbol) in compact(definition) for symbol in PARAMETERS) or not re.search(
            r'fatigue strength coefficients.*exponents.*fatigue ductility coefficients',definition,re.I):
        return dict(result,reason='FATIGUE_PARAMETER_TYPES_NOT_DEFINED')
    method=prose(refs['method']['quote'])
    sample_scope=re.search(r'At least (\w+) specimens per condition were tested with both monotonic and cyclic tests for each strain amplitude',method,re.I)
    if (not re.search(r'LCF tests were strain-controlled',method,re.I)
        or not sample_scope
        or re.search(r'\b(?:not|never|hypothetical|planned)\b',method,re.I)):
        return dict(result,reason='SHARED_LCF_PROTOCOL_NOT_EXPLICIT')
    amplitudes=re.search(r'total strain amplitudes.*?of (.*?)?, with a R-ratio of ([−-]?\d+(?:\.\d+)?)',method,re.I)
    rate=re.search(r'strain rate of (\d+(?:\.\d+)?) × 10([−-]\d+) s[−-]1',method,re.I)
    if not amplitudes or not rate:
        return dict(result,reason='TYPED_LCF_FIELDS_NOT_EXPLICIT')
    amp_values=re.findall(r'(\d+(?:\.\d+)?)%',amplitudes[1])
    if len(amp_values)<1 or re.sub(r'\d+(?:\.\d+)?%|,|\band\b|\s','',amplitudes[1]):
        return dict(result,reason='STRAIN_AMPLITUDE_LIST_AMBIGUOUS')
    strain_rate=str(Decimal(rate[1])*(Decimal(10)**int(rate[2].replace('−','-'))))
    try:
        import fitz
        with fitz.open(pdf_paths[identity['pdf_sha256']]) as doc:
            location=receipts['table']['location']
            grid=extract_grid(doc[refs['table']['physical_page']-1],spec['layout'],
                              text_bounds=(location['start'],location['end']))
    except (ValueError,IndexError,KeyError) as exc:
        return dict(result,reason='TABLE_GEOMETRY_FAILED',detail=str(exc))
    # Require selected glyphs to belong to the quoted table, not another nearby
    # result on the same page. Geometry also supplies positions for replay.
    if any(compact(word['text']) not in compact(refs['table']['quote'])
           for row in grid['rows'] for c in row['cells'].values() for word in c['words']):
        return dict(result,reason='TABLE_GEOMETRY_OUTSIDE_SOURCE_QUOTE')
    prep=prose(refs['preparation']['quote'])
    exclusion_pattern=r'\b([A-Z][A-Z0-9_-]*) was excluded from (?:cyclic|LCF|fatigue) tests\.'
    exclusions={m[1].casefold() for m in re.finditer(exclusion_pattern,method)}
    remaining_method=re.sub(exclusion_pattern,'',method)
    if re.search(r'\b(?:except|excluding|excluded|only)\b|\b(?:different|separate)\s+(?:LCF|fatigue|cyclic)?\s*(?:tests|protocol)',remaining_method,re.I):
        return dict(result,reason='COMMON_PROTOCOL_SCOPE_EXCEPTION_UNRESOLVED',grid=grid,
                    unpaired_rows=[dict(group=r['group'],reason='METHOD_SCOPE_UNKNOWN',cells=r['cells']) for r in grid['rows']])
    for row in grid['rows']:
        label=row['group'];cells=row['cells']
        if label.upper()=='ISO' or compact(cells.get('Condition',{}).get('text','')) in ('','-'):
            result['excluded_rows'].append(dict(group=label,reason='REFERENCE_OR_UNRESOLVED_CONDITION_ROW'))
            continue
        condition=cells['Condition']['text']
        if label.casefold() in exclusions:
            result['unpaired_rows'].append(dict(group=label,reason='EXPLICITLY_EXCLUDED_FROM_CYCLIC_TESTS',cells=cells))
            continue
        named=(re.search(r'(?<!\w)'+re.escape(label)+r'(?!\w)',prep) or
               (condition=='as-built' and 'as-built' in table_text))
        if not named:
            result['unpaired_rows'].append(dict(group=label,reason='GROUP_NOT_IN_PREPARATION',cells=cells))
            continue
        parameters=[]
        for symbol in PARAMETERS:
            if symbol not in cells or symbol not in grid['columns']:
                return dict(result,chains=[],reason='FITTED_PARAMETER_COLUMN_MISSING')
            value=cells[symbol]['text'];header=grid['columns'][symbol]['text']
            if compact(header)!=compact(symbol):
                return dict(result,chains=[],reason='PARAMETER_UNIT_OR_HEADER_REQUIRES_REVIEW')
            if not re.fullmatch(r'[−-]?\d+(?:\.\d+)?',value):
                return dict(result,chains=[],reason='NON_SCALAR_OR_MISSING_FIT_VALUE')
            parameters.append(dict(symbol=symbol,raw_value=value,value=str(Decimal(value.replace('−','-'))),
                unit=None,unit_status='NOT_REPORTED_IN_COLUMN',column=grid['columns'][symbol],cell=cells[symbol]))
        result['chains'].append(dict(paper_id=identity['paper_id'],pdf_sha256=identity['pdf_sha256'],
            group=label,condition_literal=condition,specimen_scope='GROUP_FIT_NO_INDIVIDUAL_SPECIMEN',
            result_kind='reported_fitted_parameter_set',is_fitted=True,individual_measured_life=None,
            parameters=parameters,method=dict(loading_control='strain_control',strain_amplitudes=amp_values,
                strain_amplitude_unit='percent',strain_rate=strain_rate,strain_rate_unit='s^-1',frequency=None,
                reported_ratio=amplitudes[2].replace('−','-'),ratio_type='UNKNOWN',fatigue_surface='UNKNOWN',
                sample_size_scope=sample_scope[0],sample_size_lower_bound_literal=sample_scope[1]),
            source_ids={k:v.get('source_id') or v.get('evidence_id') for k,v in refs.items()},
            physical_pages={k:v['physical_page'] for k,v in refs.items()},row_header=cells[spec['layout']['headers'][0]],
            condition_cell=cells['Condition'],association='TABLE_ROW_AND_EXPLICIT_COMMON_LCF_PROTOCOL',
            state='SOURCE_BOUND_MACHINE_CANDIDATE',independently_verified=False,numeric_pooling_allowed=False,
            unknown_fields=['parameter_units_and_scaling','fatigue_surface','ratio_type','individual_specimen_ids',
                            'individual_measured_life','frequency'],
            interpretation_limits=['No strain-life interpolation','2Nf reversals must not become Nf cycles',
                                   'Tensile and TEM surface treatments are not fatigue preparation']))
    return dict(result,status='PARTIAL_FITTED_TABLE_CANDIDATES' if result['unpaired_rows'] else 'REPLAYED_FITTED_TABLE_CANDIDATES',grid=grid,receipts=receipts)


def validate_proposed_chain(proposal, replay):
    """Compare an offered group/result/condition record with source-derived data."""
    matches=[row for row in replay.get('chains',[]) if row['group']==proposal.get('group')]
    if len(matches)!=1 or proposal!=matches[0]:
        return dict(status='UNRESOLVED',reason='PROPOSAL_DIFFERS_FROM_SOURCE_BOUND_CHAIN')
    return dict(status='REPLAYED_MACHINE_CANDIDATE',independently_verified=False)


def with_table_pairing(modules, specs, pdf_paths):
    """Research-only real pairing callable; defaults and production unchanged."""
    modules=dict(modules);base=modules['method_outcome_links']
    def method_outcome_links(ctx):
        output=base(ctx)
        allowed={r['source_id'] for r in ctx['analyses'].get('evidence_receipts',{}).get('sources',[])
                 if r['status']=='VERIFIED'}
        sources={r['source_id']:r for r in ctx['sources'] if r['source_id'] in allowed}
        reports=[replay_fitted_table(spec,sources,pdf_paths) for spec in specs]
        output['fitted_table_results']=[dict(group=c['group'],condition_literal=c['condition_literal'],
             parameters=[{k:p[k] for k in ('symbol','raw_value','unit','unit_status')} for p in c['parameters']],
             method=c['method'],source_ids=c['source_ids'],physical_pages=c['physical_pages'],
             result_kind=c['result_kind'],is_fitted=True,individual_measured_life=None,
             independently_verified=False,interpretation_limits=c['interpretation_limits']) for r in reports for c in r['chains']]
        output['fitted_table_status']=[dict(status=r['status'],reason=r['reason']) for r in reports]
        return output
    modules['method_outcome_links']=method_outcome_links
    return modules
