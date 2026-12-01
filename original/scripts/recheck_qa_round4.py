"""Single bounded candidate pass, using saved evidence for reasoning cases."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--candidate-root',type=Path)
options=parser.parse_args()
if options.candidate_root:sys.path.insert(0,str(options.candidate_root))

import json
import time
from src import read_completed_context as qa
from src.qa_generation import build_prompt, validate_citations, SYSTEM_MESSAGE
from src.qa_source_scope import evidence_matrix
from scripts.run_qa_round4 import DEST, PARAMETERS, digest
if options.candidate_root:
    assert Path(qa.__file__).resolve().is_relative_to(options.candidate_root.resolve())
    import src.qa_generation as generation
    assert Path(generation.__file__).resolve().is_relative_to(options.candidate_root.resolve())
    assert '恒定残余应力在线弹性' in generation.SOURCE_CONTRACT
from src.deepseek_client import DeepSeekClient
from src.local_state_io import atomic_write_json
from src.outbound_evidence import validate_outbound_prompt

NEW = [
    '对同一批Ti-6Al-4V试样，若表面叠加恒定−150MPa残余应力、外载为50到500MPa，应力幅、平均应力和R分别如何变化？请区分名义量与裂纹闭合解释。',
    '请比较Ti-6Al-4V在实验室空气、干燥空气和盐水中疲劳裂纹扩展的直接证据，区分湿度效应和热处理效应，原文没有R值时不要补默认值。',
]


def main():
    if (DEST/'candidate_protocol.json').exists():raise RuntimeError('Refuse protocol overwrite')
    atomic_write_json(DEST/'candidate_protocol.json',dict(selected=[4,9,11,15],new_questions=NEW,
        parameters=PARAMETERS,production_code_modified=False,loaded_qa=str(qa.__file__),loaded_generation=str(__import__('src.qa_generation',fromlist=['x']).__file__),
        baseline_ids_and_pages_cases=[4,9,11],new_retrieval_case=15,
        note='B2/B3 identical context within each case. Index IDs/pages reused, but short passages expanded to verified PDF page context.'))
    cases=[]
    for i in [4,9,11,15]:
        saved=json.loads((DEST/f'evidence_{i:02}.json').read_text(encoding='utf8'))
        cases.append((f'paired_{i:02}',saved['question'],saved if i!=15 else None,['B2','B3']))
    cases += [(f'new_{i}',q,None,['B0','B2','B3']) for i,q in enumerate(NEW,1)]
    for label,question,saved,methods in cases:
        start=time.perf_counter()
        found=saved['found'] if saved else qa.retrieve_qa_sources(question,base_dir=ROOT,top_k=10)
        found=dict(found,results=qa.enrich_short_sources(found['results'],question,ROOT))
        rows=found['results'];matrix=evidence_matrix(rows)
        b3=build_prompt(question,qa.qa_intent(question),rows,matrix,qa._qa_mechanics_guidance(question))
        context=b3.split('本次检索原文：\n',1)[1]
        atomic_write_json(DEST/f'candidate_evidence_{label}.json',dict(question=question,found=found,matrix=matrix,
            context=context,context_sha256=digest(context),retrieval_seconds=time.perf_counter()-start,
            original_sources_reused=bool(saved)))
        for method in methods:
            target=DEST/f'candidate_{label}_{method}.json'
            if target.exists():raise RuntimeError('Refuse response overwrite')
            b2=(f'问题：{question}\n根据论文原文和通用力学知识回答，约600—900字。'
                '明确回答实际问题，逐项用[S1]引用提供的来源，缺少依据的实验数值不要编造。\n本次检索原文：\n'+context)
            b0=(f'问题：{question}\n请依据你已有的疲劳力学知识回答，约600—900字。'
                '本次没有提供项目私有论文库，不能声称已检索该库。无法核实的具体实验数值或文献身份请说明。')
            prompt={'B0':b0,'B2':b2,'B3':b3}[method]
            record=dict(question=question,method=method,prompt=prompt,parameters=PARAMETERS,
                        context_sha256=None if method=='B0' else digest(context))
            client=None;t=time.perf_counter()
            try:
                validate_outbound_prompt(prompt);client=DeepSeekClient()
                answer=client.chat([dict(role='system',content=SYSTEM_MESSAGE),dict(role='user',content=prompt)],**PARAMETERS)
                record.update(answer=answer,metadata=client.last_response_metadata,status='TRUNCATED' if client.last_response_metadata.get('finish_reason')=='length' else 'COMPLETED')
                if method!='B0':
                    check=validate_citations(answer,rows,[x['scope'] for x in matrix['sources']]);record['citation_check']={**check,'used':sorted(check['used'])}
                    if check['errors']:record['status']='CITATION_INVALID'
            except Exception as exc:record.update(status='FAILED',failure=type(exc).__name__+':'+str(exc)[:250])
            finally:
                record.update(model_seconds=time.perf_counter()-t,usage=client.usage_snapshot() if client else {})
                if client:client._direct_session.close()
            atomic_write_json(target,record)
            print(label,method,record['status'],round(record['model_seconds'],2),record['usage'].get('total_tokens',0),flush=True)


if __name__=='__main__':main()
