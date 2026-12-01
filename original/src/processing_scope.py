"""Source-local processing statements with explicit scope and bridge provenance.

These are automatic semantic candidates, never expert certification. A direct
universal statement and the inference that a named process belongs to its class
are separate records. No values are inherited across source IDs or PDF versions.
"""
import hashlib
import re
import unicodedata

VERSION = 'processing-scope-1'
UNASSERTED = re.compile(r'\b(?:previous|literature|hypothetical|proposed|could|would|might|may|except|excluding|unless|only)\b|\[\d+\]', re.I)


def _view(raw):
    # locate_quote's whitespace-free map is for identity checking. This parsing
    # view retains word boundaries and expands PDF ligatures, with original spans.
    chars, offsets = [], []
    for i, char in enumerate(raw):
        for unit in unicodedata.normalize('NFKC', char):
            if unit.isspace():
                if chars and chars[-1] == ' ':
                    offsets[-1] = (offsets[-1][0], i + 1)
                    continue
                unit = ' '
            chars.append(unit)
            offsets.append((i, i + 1))
    return ''.join(chars), offsets


def extract_processing_scope(source):
    """Parse bounded affirmative forms; caller must independently bind the source.

Returns unsupported/ambiguous membership as unresolved, without interpreting an
empty result as proof that the paper never reported the corresponding field.
"""
    empty = dict(version=VERSION, nodes=[], claims=[], unresolved=[],
                 scientific_certification='NOT_EXPERT_VERIFIED')
    if (not source.get('paper_id') or not source.get('source_id') or
            not re.fullmatch('[0-9a-f]{64}', str(source.get('pdf_sha256', ''))) or
            type(source.get('physical_page')) is not int or source['physical_page'] < 1):
        return dict(empty, status='INVALID_SOURCE_IDENTITY')
    raw = source.get('quote', '')
    text, offsets = _view(raw)
    base = {k: source[k] for k in ('paper_id', 'source_id', 'pdf_sha256', 'physical_page')}
    # The sentence matcher is used for boundaries only; decimal quantities
    # remain in evidence spans through original offsets, and are not re-extracted.
    sentences = list(re.finditer(r'.+?(?:(?<=[.!?])(?=\s+[A-Z])|$)', text, re.S))
    nodes, claims, unresolved = [], [], []

    def span(start, end):
        first, last = offsets[start][0], offsets[end - 1][1]
        quote = raw[first:last]
        return dict(source_quote_start=first, source_quote_end=last, quote=quote,
                    quote_sha256=hashlib.sha256(quote.encode()).hexdigest())

    def node(kind, label, start, end):
        evidence = span(start, end)
        key = '|'.join(str(x) for x in (*base.values(), kind, label, start, end))
        item = dict(base, id='PS_' + hashlib.sha256(key.encode()).hexdigest()[:20],
                    kind=kind, label=label, evidence=evidence)
        nodes.append(item)
        return item

    def claim(target, field, value, start, end, basis, *, bridge=None, certainty='TEXT_SCOPE_AUTOMATIC'):
        claims.append(dict(base, scope_id=target['id'], scope_kind=target['kind'], scope_label=target['label'],
            field=field, value=value, evidence=span(start, end), binding_basis=basis,
            binding_status=certainty, bridge=bridge,
            independently_verified=False, numeric_measurement=None))

    # Explicit naming clauses restrict preceding surface/cooling descriptions
    # to the material state being defined; they do not describe every later group.
    definition = re.compile(r'(?:Specimens|Samples) in this condition (?:will be|are) (?:referred to|designated) as '
                            r'[“"\'](?P<label>[^”"\']+)[”"\']', re.I)
    for i, sentence in enumerate(sentences):
        match = definition.search(sentence[0])
        if not match or i == 0 or UNASSERTED.search(sentence[0]):
            continue
        previous = sentences[i - 1]
        if re.search(r'\b(?:or|whereas|while|either|but)\b', previous[0], re.I):
            unresolved.append(dict(reason='AMBIGUOUS_STATE_ANTECEDENT', evidence=span(previous.start(), sentence.end())))
            continue
        start = previous.start()
        if i >= 2 and re.search(r'heat[- ]treated', sentences[i-2][0], re.I):
            start = sentences[i-2].start()
        state = node('DEFINED_MATERIAL_STATE', match['label'], start, sentence.end())
        if re.fullmatch(r'\s*Surface finish is not altered by post[- ]+processing treatments\.\s*', previous[0], re.I):
            claim(state, 'surface_change_at_state_definition', 'NOT_ALTERED', previous.start(), previous.end(),
                  'ADJACENT_EXPLICIT_STATE_DEFINITION', bridge=state['evidence'])
        if (re.search(r'furnace[- ]cooled', previous[0], re.I) and
                not re.search(r'\b(?:not|never|no)\b', previous[0], re.I) and not UNASSERTED.search(previous[0])):
            claim(state, 'cooling_mode', 'FURNACE_COOLING', previous.start(), previous.end(),
                  'ADJACENT_EXPLICIT_STATE_DEFINITION', bridge=state['evidence'])

    # Preserve a named process and pretreatment sequence; "to improve" is a
    # stated purpose and is never promoted to a measured roughness improvement.
    process_rows = []
    for i, sentence in enumerate(sentences):
        local = sentence[0].strip()
        if re.fullmatch(r'HIP(?: treatment)? (?:was|is) (?:conducted|performed|carried out)\b[^.!?]*[.!?]?', local, re.I):
            if not UNASSERTED.search(local) and not re.search(r'\b(?:not|never|no)\b', local, re.I):
                process_rows.append((i, node('PROCESS_ROUTE', 'HIP', sentence.start(), sentence.end())))
        prior = re.search(r'\b(?:Prior to|Before) (?P<label>[A-Za-z][A-Za-z0-9/-]*)[, ]+ '
                          r'(?:the )?(?:samples|specimens) (?:receive|received|underwent) '
                          r'(?:a )?(?P<treatment>tribofinishing|polishing|machining|grinding|shot[- ]peening) treatment\b', local, re.I)
        if prior and not UNASSERTED.search(local) and not re.search(r'\b(?:not|never|no)\b', local, re.I):
            route = node('PROCESS_ROUTE', prior['label'], sentence.start(), sentence.end())
            claim(route, 'surface_treatment_before_process', prior['treatment'].lower(), sentence.start(), sentence.end(),
                  'EXPLICIT_BEFORE_NAMED_PROCESS', certainty='EXPLICIT_SEQUENCE_AUTOMATIC')

    # Universal specimen surface state is distinct from a material-state name.
    for i, sentence in enumerate(sentences):
        local = sentence[0].strip()
        surface = re.fullmatch(r'All (?:the )?(?:specimens|samples) in this study were tested with '
                              r'(?:the )?(?P<surface>as[- ]built|polished|machined|ground) surface[.]?', local, re.I)
        if surface:
            scope = node('ALL_STUDY_SPECIMENS', 'ALL_STUDY_SPECIMENS', sentence.start(), sentence.end())
            surrounding = ' '.join(s[0] for s in sentences[max(0, i-1):i+2])
            role_scope = re.search(r'\b(?:description|section|paragraph)\b[^.!?]*\b(?:tensile|monotonic)\b', surrounding, re.I)
            alternatives = re.findall(r'\b(?:fatigue|tensile) (?:specimens|samples) were tested with '
                                      r'(?:the )?([\w-]+) surface', surrounding, re.I)
            if UNASSERTED.search(surrounding) or role_scope or any(x.lower()!=surface['surface'].lower() for x in alternatives):
                unresolved.append(dict(scope_id=scope['id'], reason='SPECIMEN_SURFACE_EXCEPTION_OR_ROLE_CONFLICT',
                                       evidence=span(sentences[max(0,i-1)].start(),sentences[min(len(sentences)-1,i+1)].end())))
            else:
                claim(scope, 'surface_at_testing', surface['surface'].lower(), sentence.start(), sentence.end(),
                      'EXPLICIT_ALL_SPECIMENS_SURFACE_STATEMENT')

        universal = re.fullmatch(r'All (?:the )?post[- ]+processing heat treatments were conducted\b'
                                r'.*?followed by furnace cooling[.]?', local, re.I)
        if not universal:
            continue
        scope = node('ALL_POSTPROCESSING_HEAT_TREATMENTS', 'ALL_POSTPROCESSING_HEAT_TREATMENTS', sentence.start(), sentence.end())
        surrounding = ' '.join(s[0] for s in sentences[max(0, i-1):i+2])
        if UNASSERTED.search(surrounding) or re.search(r'\b(?:not|never|no)\b', local, re.I):
            unresolved.append(dict(scope_id=scope['id'], reason='EXCEPTION_OR_UNASSERTED_SCOPE', evidence=span(sentence.start(), sentence.end())))
            continue
        claim(scope, 'cooling_mode', 'FURNACE_COOLING', sentence.start(), sentence.end(),
              'EXPLICIT_UNIVERSAL_PROCESSING_STATEMENT')
        # This is deliberately a labelled semantic membership candidate, not a
        # fabricated direct "HIP was furnace cooled" quotation.
        candidates = [(index, p) for index, p in process_rows if index == i-1]
        if len(candidates) == 1:
            _, process = candidates[0]
            conflicting = re.search(r'\bHIP\b[^.!?]{0,80}\b(?:air|water|oil)[- ](?:cooled|quenched)\b', text, re.I)
            if conflicting:
                unresolved.append(dict(scope_id=scope['id'], reason='EXPLICIT_PROCESS_COOLING_CONFLICT',
                                       evidence=span(conflicting.start(), conflicting.end())))
                continue
            claim(process, 'cooling_mode', 'FURNACE_COOLING', sentence.start(), sentence.end(),
                  'ADJACENT_PROCESS_AND_UNIVERSAL_HEAT_TREATMENT_CLASS', bridge=process['evidence'],
                  certainty='CONTEXTUAL_MEMBERSHIP_CANDIDATE_REVIEW_REQUIRED')
        else:
            unresolved.append(dict(scope_id=scope['id'], reason='NAMED_PROCESS_MEMBERSHIP_NOT_BOUND',
                                   evidence=span(sentence.start(), sentence.end())))

    return dict(empty, nodes=nodes, claims=claims, unresolved=unresolved,
                status='AUTOMATIC_SCOPE_CANDIDATES',
                unknown_fields=['cooling_rate', 'pressure_release_sequence', 'final_surface_roughness'],
                interpretation='Direct scope statements and contextual class membership are separate. '
                    'As-built surface is not the same field as a named as-built material state. '
                    'A before-process surface treatment does not establish a measured final roughness. '
                    'No cross-source, cross-paper or cross-version inheritance.')
