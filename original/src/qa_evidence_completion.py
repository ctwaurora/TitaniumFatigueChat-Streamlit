"""Bounded question-driven source completion; no model, cards or certification.

This candidate is opt-in: callers supply already located SHA-bound papers.
"""
from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path


def requirements(question):
    if not re.search(r'试验|实验|对照|条件|寿命|疲劳|取向|方向|比较|\b(?:fatigue|experiment|compare|specimen)\b', question, re.I):
        return set()
    if re.search(r'^(?:解释|定义).*Kt.*(?:ΔK|DeltaK)', question, re.I):
        return set()
    needs={'conditions', 'results'}
    if re.search(r'对照|组|HIP|pattern|布点|specimen|size|尺寸',question,re.I):needs.add('design')
    if re.search(r'所有|是否|不同|影响|比较|compare|effect|same|差别',question,re.I):needs.add('limits')
    return needs


def roles(text):
    r=set()
    if re.search(r'Table\s*\d|groups?\b|specimen types|two (?:sample|specimen)|实验组',text,re.I):r.add('design')
    if re.search(r'\b(?:stress|strain|load) ratio|\bR\s*=|\d\s*Hz|fatigue tests?\b|应变比|试验条件',text,re.I):r.add('conditions')
    if re.search(r'cycles before|fatigue life|fatigue strength|softening rate|specimens were broken|寿命',text,re.I):r.add('results')
    if re.search(r'does not improve|did not improve|no improvement|doesn.t have|not significant|same fatigue|however|whereas|unbroken|weren.t broken|in this region|并非|未断',text,re.I):r.add('limits')
    return r


def boundary_excerpt(text, limit=6500):
    """Return an exact prefix ending at a paragraph/sentence, never a word cut.

    Table-bearing pages are atomic. If too large, emit no partial table and
    explicitly report the missing context. No model-generated table repair.
    """
    if len(text)<=limit:return text,False
    if re.search(r'\bTable\s*\d',text,re.I):return '',True
    ends=[m.end() for m in re.finditer(r'\n\s*\n|[.!?。](?=\s+[A-Z]|\s*$)',text) if m.end()<=limit]
    return (text[:max(ends)],True) if ends else ('',True)


def complete_evidence(question, rows, *, base_dir, max_chars=22000, max_papers=1,
                      max_scan_pages=32, max_added_pages=3, max_page_chars=6500):
    """At most one read-only pass in already recalled papers, with hard caps."""
    import fitz
    started=time.perf_counter();needs=requirements(question)
    report={'passes':0,'needs':sorted(needs),'added_pages':[],'restored_pages':[],
            'missing':[],'removed':[],'scanned_pages':0,'max_chars':max_chars}
    if not needs:return list(rows),dict(report,seconds=time.perf_counter()-started)
    originals=[dict(r) for r in rows];anchors={}
    for row in originals:
        if row.get('source_pdf_path') and row.get('file_hash_sha256'):
            anchors.setdefault(row['paper_id'],row)
        if len(anchors)>=max_papers:break
    candidates=[];report['passes']=1
    for pid,ref in anchors.items():
        path=Path(ref['source_pdf_path'])
        if not path.is_absolute():path=Path(base_dir)/path
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if digest!=ref['file_hash_sha256']:
            report['missing'].append({'paper_id':pid,'reason':'SHA_MISMATCH'});continue
        with fitz.open(path) as pdf:
            pages=[pdf[i].get_text() for i in range(min(len(pdf),max_scan_pages))]
        report['scanned_pages']+=len(pages)
        existing={int(r['page_number']):r for r in originals if r['paper_id']==pid}
        covered=set().union(*(roles(str(r.get('context_excerpt') or r.get('original_text') or '')) for r in originals if r['paper_id']==pid))
        # Restore selected pages before looking for missing classes elsewhere.
        for n,row in existing.items():
            if not 1<=n<=len(pages):continue
            full=pages[n-1];body,truncated=boundary_excerpt(full,max_page_chars)
            if not body:
                report['missing'].append({'paper_id':pid,'page':n,'reason':'ATOMIC_PAGE_OVER_BUDGET'});continue
            updated=dict(row,original_text=full,text=full,context_excerpt=body,
                         context_truncated=truncated,context_excerpt_start=0,context_excerpt_end=len(body),
                         source_text_hash=hashlib.sha256(full.encode()).hexdigest(),source_pdf_path=str(path))
            score=4*len(roles(full)&needs)+2
            if 'conditions' in roles(full):score+=8
            candidates.append((score,updated))
            if body!=row.get('context_excerpt'):report['restored_pages'].append([pid,n])
        missing=needs-covered
        if 'design' in needs and not any(re.search(r'Table\s*\d',str(r.get('context_excerpt') or ''),re.I) and len(set(re.findall(r'\b[A-Z]{2,6}[-–][A-Z]\b',str(r.get('context_excerpt') or ''))))>=2 for r in originals if r['paper_id']==pid):
            missing.add('design')
        # A universal-effect question also needs an explicit limiting result,
        # not merely a page with generic "however" in an introduction.
        if 'limits' in needs and not any(re.search(r'does not improve|did not improve|doesn.t have|no improvement|unbroken|weren.t broken',str(r.get('context_excerpt') or ''),re.I) for r in originals if r['paper_id']==pid):missing.add('limits')
        additions=[]
        for n,full in enumerate(pages,1):
            if n in existing or not missing:continue
            if re.search(r'^\s*(?:References|Bibliography)\b',full,re.I):continue
            matches=roles(full)&missing
            if not matches:continue
            body,truncated=boundary_excerpt(full,max_page_chars)
            if not body:continue
            score=4*len(matches)
            if re.search(r'does not improve|did not improve|doesn.t have|no improvement|weren.t broken',full,re.I):score+=12
            if re.search(r'Table\s*\d[.\s]*(?:SLM|Test|Specimen|Description)|HCF[-–]|FCG[-–]',full,re.I):score+=8
            if 'design' in missing and re.search(r'Table\s*\d',full,re.I) and len(set(re.findall(r'\b[A-Z]{2,6}[-–][A-Z]\b',full)))>=3:score+=24
            if re.search(r'\b(?:Conclusions|Results|Mechanical Testing|Experimental Program)\b',full,re.I):score+=3
            if len(re.findall(r'\[\d+\]',full))>=6:score-=6
            row=dict(ref,page_number=n,doc_id=f'PDF_{digest[:20]}_{n:05d}',original_text=full,text=full,
                     context_excerpt=body,context_truncated=truncated,context_excerpt_start=0,
                     context_excerpt_end=len(body),source_text_hash=hashlib.sha256(full.encode()).hexdigest(),
                     source_pdf_path=str(path),supplementary_experiment_page=True,
                     scientific_fact_usable=False,experimental_conditions={})
            additions.append((score,row))
        for score,row in sorted(additions,key=lambda x:(-x[0],x[1]['page_number']))[:max_added_pages]:
            candidates.append((score,row));report['added_pages'].append([pid,row['page_number']])
    # Keep originals from other papers as lower-priority sources; remove exact
    # duplicate pages/text before spending the context budget.
    for row in originals:
        if row['paper_id'] not in anchors:candidates.append((1,row))
    selected=[];seen=set();used=0
    for _,row in sorted(candidates,key=lambda x:-x[0]):
        body=str(row.get('context_excerpt') or row.get('original_text') or '')
        key=(row['paper_id'],row.get('file_hash_sha256'),int(row['page_number']))
        if key in seen:continue
        seen.add(key)
        if used+len(body)>max_chars:
            report['removed'].append({'paper_id':key[0],'page':key[2],'reason':'CONTEXT_BUDGET','roles':sorted(roles(body))});continue
        selected.append(dict(row,citation_id='S'+str(len(selected)+1)));used+=len(body)
    present=set().union(*(roles(str(r.get('context_excerpt') or '')) for r in selected)) if selected else set()
    report.update(context_chars=used,missing_classes=sorted(needs-present),seconds=time.perf_counter()-started)
    return selected,report
