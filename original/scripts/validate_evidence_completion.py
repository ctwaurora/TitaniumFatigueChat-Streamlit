"""Offline replay against development records only. No network or model calls."""
import sys,json,time,hashlib,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.qa_evidence_completion import complete_evidence
from src.qa_generation import build_prompt
from src.qa_source_scope import evidence_matrix,compare_conditions

OUT=ROOT/'outputs/evidence_completion_20261110'
AUDIT=ROOT/'outputs/evidence_completeness_audit_20261110'

def normalize(chain):
    rows=[]
    for i,s in enumerate(chain['selected_sources'],1):
        r=dict(s);r['paper_id']=s.get('paper_id');r['page_number']=s.get('page_number',s.get('PDF_page',s.get('page')))
        r['file_hash_sha256']=s.get('file_hash_sha256') or s.get('PDF_sha256') or s.get('pdf_sha256')
        r['doc_id']=s.get('doc_id') or s.get('source_id') or f"SOURCE_{i}"
        r['context_excerpt']=s.get('context_excerpt') or s.get('text') or s.get('original_text') or s.get('excerpt','')
        r.setdefault('original_text',r['context_excerpt']);r.setdefault('text',r['original_text'])
        r.setdefault('context_truncated',False);r['citation_id']='S'+str(i)
        r.setdefault('comparability',compare_conditions({},{}))
        if r['paper_id']==chain['correct_paper']['paper_id']:r['source_pdf_path']=chain['correct_paper']['pdf_path']
        rows.append(r)
    return rows

def prompt(q,rows):return build_prompt(q,'scientific_analysis',rows,evidence_matrix(rows),'')

def main():
    OUT.mkdir(exist_ok=True,parents=True);cases=[]
    for n in [1,2,9,3,5,4,6]:
        c=json.loads((AUDIT/f'case_{n:02d}_chain.json').read_text(encoding='utf-8'))
        a=normalize(c);t=time.perf_counter();b,report=complete_evidence(c['question'],a,base_dir=ROOT)
        elapsed=time.perf_counter()-t;pa=prompt(c['question'],a);pb=prompt(c['question'],b)
        body='\n'.join(r['context_excerpt'] for r in b if r['paper_id']==c['correct_paper']['paper_id'])
        tests={1:[('HCF groups','HCF-A' in body and 'HCF-B' in body),('FCG groups','FCG-A' in body and 'FCG-D' in body)],
               2:[('negative result','does not improve the fatigue lives' in body),('machined condition','surface is machined' in body)],
               9:[('group means','130' in body and '142' in body),('grip and runout','near the grip' in body and 'weren’t broken' in body)],
               3:[('strain control','strain controlled' in body.lower()),('frequency','Hz' in body),('direction contrast','2x higher' in body)],
               5:[('same mechanism qualifier','same fatigue damage mechanism' in body)],
               4:[('known temperature retained','25 ℃' in body or '25℃' in body)],
               6:[('propagation observation retained','propagated on the surface' in body)]}[n]
        d={'audit_case':n,'question':c['question'],'A_rows':a,'B_rows':b,'A_prompt':pa,'B_prompt':pb,
           'coverage_checks':tests,'passed':all(v for _,v in tests),'report':report,'elapsed_seconds':elapsed,
           'A_input_token_estimate_utf8_upper':len(pa.encode()),'B_input_token_estimate_utf8_upper':len(pb.encode()),
           'baseline_origin':'saved isolated selection, NOT current live production retrieval',
           'omitted_necessary_evidence_requires_review':report['removed']}
        (OUT/f'offline_{n:02d}.json').write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8');cases.append(d)
        print(n,d['passed'],tests,report['added_pages'],report['missing_classes'],flush=True)
    # New development questions, not used in scoring/rule construction.
    new=[]
    for n,q in [(1,'对这篇材料的两类疲劳试验，如何分别确认对照和频率？'),(2,'同一处理在不同表面状态下是否都提升寿命，哪些观察限制外推？'),(5,'同一损伤机制下比较表面状态与尺寸，原文给出哪些限定？')]:
        baseline=next(c for c in cases if c['audit_case']==n)
        b,report=complete_evidence(q,baseline['A_rows'],base_dir=ROOT)
        new.append({'question':q,'rows':b,'report':report,'prompt':prompt(q,b),'development_only_not_independent_holdout':True})
    (OUT/'new_development_questions.json').write_text(json.dumps(new,ensure_ascii=False,indent=2),encoding='utf-8')
    summary={'five_primary_passed':sum(c['passed'] for c in cases[:5]),'generation_regressions_retained':all(c['passed'] for c in cases[5:]),'model_calls':0,'cases':[{k:v for k,v in c.items() if k not in ['A_rows','B_rows','A_prompt','B_prompt']} for c in cases]}
    (OUT/'offline_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':main()
