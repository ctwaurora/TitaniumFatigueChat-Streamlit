"""Durable local state and evidence-limited acquisition diagnostics."""
import json
import os  # Compatibility for existing os.replace fault-injection tests.
import time  # Compatibility for existing retry-delay fault-injection tests.
from pathlib import Path
from collections import Counter, defaultdict
from urllib.parse import urlparse
from src.local_state_io import atomic_write_json, append_jsonl_record, read_jsonl_journal

PROVIDERS = ('OPENALEX','CROSSREF','UNPAYWALL','PUBLISHER_OA','CORE','OPENAIRE',
             'EUROPE_PMC','PMC','INSTITUTIONAL_REPOSITORY','ARXIV','OSTI',
             'NASA_NTRS','ZENODO','FIGSHARE')

def atomic_write(path, value, retries=5):
    """Compatibility entrypoint; the shared writer owns durable replacement."""
    atomic_write_json(Path(path), value, retries=retries)

def append_record(path, record):
    append_jsonl_record(Path(path), record)

def journal_rows(path):
    return read_jsonl_journal(Path(path))

def taxonomy(row):
    status=row['status']; attempts=row.get('attempts',[])
    codes={a.get('status') for a in attempts}
    if 'DUPLICATE' in status: return 'DUPLICATE'
    if status=='ACQUIRED_VALIDATED': return 'FINAL_VALID_UNIQUE_PDF'
    if status=='OUT_OF_SCOPE': return 'FULLTEXT_SCOPE_REJECTED'
    if status=='INVALID_PDF': return 'INVALID_PDF'
    if 'USER_VERIFICATION_OR_LOGIN_REQUIRED' in codes: return 'AUTH_OR_CAPTCHA_REQUIRED'
    if 'HTTP_429' in codes: return 'HTTP_429'
    if 'HTTP_403' in codes: return 'HTTP_403'
    if 'ConnectionError' in codes: return 'TEMPORARY_PROVIDER_FAILURE'
    if any(c and ('Timeout' in c or 'TIMEOUT' in c) for c in codes): return 'TIMEOUT'
    if any(c and c.startswith('HTTP_5') for c in codes): return 'HTTP_5XX'
    if 'RuntimeError' in codes: return 'PROVIDER_SUSPENDED_UNSPECIFIED_LEGACY'
    if 'OA_LANDING_WITHOUT_AUTHORIZED_PDF' in codes: return 'LANDING_PAGE_ONLY'
    if 'HTTP_406' in codes: return 'PUBLISHER_BLOCKED_AUTOMATION'
    if 'HTTP_404' in codes: return 'DIRECT_PDF_RESOLUTION_FAILED'
    if 'ValueError' in codes: return 'RESOLVER_FAILURE_UNSPECIFIED_LEGACY'
    if attempts: return 'DIRECT_PDF_RESOLUTION_FAILED'
    if not row.get('legal_locations'): return 'OA_LOCATION_NOT_FOUND'
    if not attempts and any(urlparse(r.get('pdf_url','')).scheme=='http' and
                            urlparse(r.get('landing_page_url','')).scheme=='https'
                            for r in row.get('legal_locations',[])):
        return 'RESOLVER_BUG'
    return 'OTHER'

def route_provider(route):
    host=urlparse(route.get('pdf_url') or route.get('landing_page_url') or '').hostname or ''
    for match,name in [('arxiv.org','ARXIV'),('osti.gov','OSTI'),('ntrs.nasa.gov','NASA_NTRS'),
                       ('zenodo.org','ZENODO'),('figshare','FIGSHARE'),('pmc.ncbi','PMC')]:
        if match in host: return name
    if route.get('host_type')=='repository': return 'INSTITUTIONAL_REPOSITORY'
    return 'PUBLISHER_OA'

def diagnose(rows,events=()):
    funnel=Counter(); reasons=Counter(); providers={p:Counter() for p in PROVIDERS}
    detail=[]; institution=[]
    for row in rows:
        reason=taxonomy(row); reasons[reason]+=1
        attempts=row.get('attempts',[]); routes=row.get('legal_locations',[])
        funnel['candidate']+=1
        if row.get('scope_status')=='PASS': funnel['metadata_scope_pass']+=1
        if reason!='DUPLICATE' or row['status']=='DUPLICATE_SHA': funnel['dedup_pass']+=1
        if routes: funnel['legal_route_found']+=1
        received=[a for a in attempts if a.get('status')=='PDF_RECEIVED']
        if received: funnel['pdf_received']+=1
        if any(a.get('validation',{}).get('pdf_parse_valid') for a in received): funnel['valid_pdf']+=1
        if any(a.get('validation',{}).get('valid') for a in received): funnel['valid_main_article']+=1
        if any(a.get('validation',{}).get('valid') and a['validation'].get('scope_pass') for a in received): funnel['fulltext_scope_pass']+=1
        if reason=='FINAL_VALID_UNIQUE_PDF': funnel['final_valid_unique_pdf']+=1
        direct=any(r.get('pdf_url') for r in routes) or bool(received)
        if direct: funnel['direct_pdf_resolved']+=1
        buckets=defaultdict(list)
        for route in routes:
            buckets[route.get('source','OPENALEX')].append(route)
            buckets[route_provider(route)].append(route)
        for provider,rs in buckets.items():
            if provider not in providers: providers[provider]=Counter()
            p=providers[provider]; p['legal_locations_found']+=1
            urls={r.get('pdf_url') or r.get('landing_page_url') for r in rs}
            pa=[a for a in attempts if a.get('url') in urls]
            if pa:p['candidates_attempted']+=1
            if any(r.get('pdf_url') for r in rs) or any(a.get('status')=='PDF_RECEIVED' for a in pa):p['direct_pdf_resolved']+=1
            if any(a.get('status')=='PDF_RECEIVED' for a in pa):p['pdf_response_received']+=1
            if any(a.get('validation',{}).get('pdf_parse_valid') for a in pa):p['valid_pdf']+=1
            if any(a.get('validation',{}).get('valid') for a in pa):p['valid_main_article']+=1
            if any(a.get('validation',{}).get('valid') and a['validation'].get('scope_pass') for a in pa):p['scope_pass']+=1
            if reason=='FINAL_VALID_UNIQUE_PDF' and any(a.get('SHA256')==row.get('SHA256') for a in pa):p['unique_final_pdf']+=1
            for key,code in [('http_403','HTTP_403'),('http_429','HTTP_429')]:p[key]+=int(any(a.get('status')==code for a in pa))
            p['timeouts']+=int(any('Timeout' in a.get('status','') for a in pa))
            p['resolver_failures']+=int(any(a.get('status')=='ValueError' for a in pa))
            p['provider_suspended']+=int(any(a.get('status')=='RuntimeError' for a in pa))
            p['manual_required']+=int(reason=='AUTH_OR_CAPTCHA_REQUIRED')
        suggestion=None
        if reason=='OA_LOCATION_NOT_FOUND' and row.get('oa_status')=='closed' and row.get('publisher_url') and row.get('DOI'):
            suggestion='USER_ASSISTED_INSTITUTION_ACCESS'
            institution.append({'candidate_id':row['candidate_id'],'title':row['canonical_title'],'DOI':row['DOI'],
                                'source_url':row['publisher_url'],'status':suggestion,'entitlement':'NOT_VERIFIED',
                                'failure_reason':reason,'next_action':'USER_CHECK_SCU_PUBLISHER_ENTITLEMENT'})
        detail.append({'candidate_id':row['candidate_id'],'failure_reason':reason,'institution_suggestion':suggestion,
                       'legal_locations':len(routes),'route_attempts':len(attempts),'previous_status':row['status']})
    for e in events:
        p=providers.setdefault(e.get('provider','UNKNOWN'),Counter())
        if e.get('candidate_id'):p['resolver_candidates_attempted']+=1
    return {'funnel':dict(funnel),'failure_reasons':dict(reasons),
            'providers':{p:{**dict(c),'status':'OBSERVED' if c else 'NOT_ATTEMPTED',
                'success_rate':c.get('unique_final_pdf',0)/c['candidates_attempted'] if c.get('candidates_attempted') else None} for p,c in providers.items()},
            'details':detail,'institution_queue':institution,
            'limitations':['Legacy resolver attempts per candidate not logged; absent provider counts mean NOT_ATTEMPTED, not zero success.',
                'OA location absent is not proof that no lawful full text exists.',
                'Institution queue counts potential access cases, not confirmed SCU entitlements.',
                'Provider origin and resolver credit overlap; do not sum provider rows.']}
