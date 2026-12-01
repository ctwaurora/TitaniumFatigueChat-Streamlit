"""Bounded development comparison. No production corpus or certification writes."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.deepseek_client import DeepSeekClient
from src.local_state_io import atomic_write_json
from src.outbound_evidence import validate_outbound_prompt
from src import read_completed_context as qa
from src.qa_generation import build_prompt, validate_citations, SYSTEM_MESSAGE
from src.qa_source_scope import evidence_matrix, supplement_comparison
from src.scientific_graph.literature import membership_snapshot

QUESTIONS = [
    '为什么Ti-6Al-4V在低周疲劳和高周疲劳中的主要损伤过程可能不同？请从循环塑性、裂纹萌生、微观组织及加载条件等角度分析，并结合实际论文证据。',
    '对于Ti-6Al-4V，当最大应力相同时，R=-1和R=0.1的疲劳寿命为什么可能不同？请解释平均应力、应力幅、应力范围以及相关力学机制。',
    '为什么不能直接用长裂纹的疲劳裂纹扩展门槛值，判断Ti-6Al-4V中所有短裂纹是否会扩展？请结合短裂纹效应、裂纹闭合和微观组织解释。',
    '请寻找Ti-6Al-4V激光冲击强化（LSP）的原始疲劳实验研究，分析残余压应力、表面状态、裂纹萌生和疲劳寿命的关系。是否所有试验都能证明LSP提高疲劳寿命？',
    '请从论文库中寻找DED或WAAM制造Ti-6Al-4V的疲劳原始研究，分析沉积方向、显微组织、缺陷及加载方向可能造成的影响。区分实际观测与理论解释。',
    '请寻找钛合金激光焊接接头的疲劳原始实验，比较焊缝、热影响区与母材可能出现的裂纹萌生位置和失效机制，并给出可核查的论文来源。',
    'L-PBF、EBM和锻造Ti-6Al-4V的疲劳性能是否存在普遍适用的优劣顺序？请结合原始论文中的制造状态、热处理、表面粗糙度、缺陷、应力比和加载条件分析。',
    '为什么同样是Ti-6Al-4V，一些研究发现缺陷主导疲劳失效，另一些研究却强调微观组织或表面状态？请结合多篇文献解释不同机制可能占主导的条件。',
    '热处理如何影响增材制造Ti-6Al-4V的疲劳性能？请区分制造时的基板预热、后续热处理和疲劳试验温度，分析微观组织、残余应力及缺陷的不同作用。',
    '请综合已有研究，讨论钛合金疲劳裂纹从表面萌生转向内部萌生可能受到哪些因素影响。请区分实验事实、力学理论和条件依赖的推断。',
    '激光冲击强化为什么可能延缓Ti-6Al-4V疲劳裂纹萌生，却不一定在所有试验条件下提高疲劳寿命？请结合DeepSeek的疲劳力学知识和原始论文解释，不要因为缺少同篇完全配对试验就拒绝所有定性分析。',
    '如果两篇论文的Ti-6Al-4V疲劳寿命不同，但其应力比、试样尺寸、表面处理与热处理条件也不同，能否认为寿命差异主要由制造工艺造成？请说明可比性限制和需要补充的信息。',
    '某篇论文报告Ti-6Al-4V经过800°C真空退火，随后在位移控制下进行疲劳试验。如果没有明确报告试验环境温度，能够推断疲劳测试温度是800°C吗？请解释为什么。',
    '假设一种DED Ti-6Al-4V试样经过激光焊接和激光冲击强化后，在含氯溶液中进行R=-1疲劳测试。能否直接根据现有论文给出疲劳寿命提高的精确百分比？如果不能，请分析可能机制并提出需要验证的实验假设。',
    '请根据当前钛合金疲劳研究中有关缺陷、残余应力、试验环境和裂纹萌生的证据，提出三个值得进一步验证的研究问题，说明对应的理论依据、已有文献支持及尚未解决的问题。',
]
DEST = ROOT / 'runs/20261108/qa_round4'
PARAMETERS = dict(temperature=.1, max_tokens=2400, timeout=90, connect_timeout=10, max_retries=0)


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    protocol = DEST / 'protocol.json'
    if protocol.exists():
        raise RuntimeError('Baseline already started; existing responses cannot be overwritten.')
    snapshot = membership_snapshot(ROOT)
    atomic_write_json(protocol, dict(commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        questions=QUESTIONS, parameters=PARAMETERS, corpus=snapshot['signature'], paper_ids=snapshot['paper_ids'],
        B2_B3_identical_context=True, baseline_method='B3 current production prompt; B2 plain source QA; B0 no private context',
        gold='NONE_AI_DEVELOPMENT_REVIEW_ONLY', method_order='rotate B0 B2 B3 per question',
        source_hashes={f:digest((ROOT/f).read_text(encoding='utf8')) for f in
                      ['src/read_completed_context.py','src/qa_generation.py','src/qa_source_scope.py']}))
    for index, question in enumerate(QUESTIONS, 1):
        started = time.perf_counter()
        found = qa.retrieve_qa_sources(question, base_dir=ROOT, top_k=10)
        intent = qa.qa_intent(question)
        supplement_seconds = 0
        if intent == 'comparison' and qa.requires_condition_lookup(question):
            extra = time.perf_counter()
            found = supplement_comparison(question, found, ROOT, 10)
            supplement_seconds = time.perf_counter() - extra
        rows = found['results']
        matrix = evidence_matrix(rows)
        retrieval_seconds = time.perf_counter() - started
        b3 = build_prompt(question, intent, rows, matrix, qa._qa_mechanics_guidance(question))
        context = b3.split('本次检索原文：\n', 1)[1]
        b2 = (f'问题：{question}\n根据论文原文和通用力学知识回答，约600—900字。'
              '明确回答实际问题，逐项用[S1]引用提供的来源，缺少依据的实验数值不要编造。\n本次检索原文：\n'+context)
        b0 = (f'问题：{question}\n请依据你已有的疲劳力学知识回答，约600—900字。'
              '本次没有提供项目私有论文库，不能声称已检索该库。无法核实的具体实验数值或文献身份请说明。')
        atomic_write_json(DEST/f'evidence_{index:02}.json', dict(question=question,found=found,matrix=matrix,
            context=context,context_sha256=digest(context),retrieval_seconds=retrieval_seconds,
            supplement_seconds=supplement_seconds,scope='CURRENT_PRODUCTION_1135_NOT_FROZEN_EXPERIMENT'))
        order = ['B0','B2','B3']
        order = order[(index-1)%3:] + order[:(index-1)%3]
        for method in order:
            target = DEST/f'baseline_{index:02}_{method}.json'
            client = None
            prompt = {'B0':b0,'B2':b2,'B3':b3}[method]
            record = dict(question=question,method=method,parameters=PARAMETERS,prompt=prompt,
                          system=SYSTEM_MESSAGE,corpus=snapshot['signature'],
                          context_sha256=None if method=='B0' else digest(context),
                          retrieval_seconds=0 if method=='B0' else retrieval_seconds)
            call_started = time.perf_counter()
            try:
                validate_outbound_prompt(prompt)
                client = DeepSeekClient()
                answer = client.chat([dict(role='system',content=SYSTEM_MESSAGE),dict(role='user',content=prompt)], **PARAMETERS)
                record.update(answer=answer,metadata=client.last_response_metadata,
                              status='TRUNCATED' if client.last_response_metadata.get('finish_reason')=='length' else 'COMPLETED')
                if method!='B0':
                    checked = validate_citations(answer,rows,[s['scope'] for s in matrix['sources']])
                    record['citation_check'] = {**checked,'used':sorted(checked['used'])}
                    if checked['errors']:record['status']='CITATION_INVALID'
            except Exception as exc:
                record.update(status='FAILED',failure=type(exc).__name__+':'+str(exc)[:250])
            finally:
                record.update(model_seconds=time.perf_counter()-call_started,
                              usage=client.usage_snapshot() if client else {})
                if client:client._direct_session.close()
            atomic_write_json(target,record)
            print(index,method,record['status'],round(record['model_seconds'],2),record['usage'].get('total_tokens',0),flush=True)
    assert membership_snapshot(ROOT)['signature']==snapshot['signature']


if __name__ == '__main__':
    main()
