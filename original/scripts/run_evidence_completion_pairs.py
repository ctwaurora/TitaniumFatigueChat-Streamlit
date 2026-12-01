"""At most four paired development questions; same prompt policy, new evidence."""
import sys,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.research_http_budget import ResearchBudgetClient
from src.api_keys import get_deepseek_settings
from src.qa_generation import SYSTEM_MESSAGE,validate_citations
from src.qa_source_scope import evidence_matrix

OUT=ROOT/'outputs/evidence_completion_20261110'
summary=json.loads((OUT/'offline_summary.json').read_text(encoding='utf-8'))
assert summary['five_primary_passed']==5 and summary['generation_regressions_retained']
client=ResearchBudgetClient(OUT/'http_budget.json',get_deepseek_settings())
records=[]
for n in [1,2,3,9]:
    case=json.loads((OUT/f'offline_{n:02d}.json').read_text(encoding='utf-8'))
    for arm in ['A','B']:
        started=time.perf_counter();prompt=case[arm+'_prompt'];rows=case[arm+'_rows']
        r={'case':n,'arm':arm,'question':case['question'],'prompt':prompt,'rows':rows,
           'system':SYSTEM_MESSAGE,'parameters':{'temperature':.1,'max_tokens':1400},
           'retrieval_origin':'frozen development returned-source replay; no live ranking change'}
        try:
            r['raw_answer']=client.chat([{'role':'system','content':SYSTEM_MESSAGE},{'role':'user','content':prompt}],max_tokens=1400)
            r['metadata']=client.last_response_metadata;r['usage']=client.usage_snapshot();r['status']='COMPLETED'
            check=validate_citations(r['raw_answer'],rows,[s['scope'] for s in evidence_matrix(rows)['sources']])
            r['citation_errors']=check['errors']
        except Exception as e:r.update(status='FAILED',error=str(e)[:120])
        r['model_seconds']=time.perf_counter()-started
        r['context_organization_seconds']=case['elapsed_seconds'] if arm=='B' else 0
        r['end_to_end_replay_seconds']=r['model_seconds']+r['context_organization_seconds']
        records.append(r);(OUT/'paired_answers.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
        print(n,arm,r['status'],r.get('usage',{}).get('total_tokens'),r.get('citation_errors'),flush=True)
