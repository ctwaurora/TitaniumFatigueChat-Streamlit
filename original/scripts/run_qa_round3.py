"""Bounded paired development regression through the deployed QA dispatcher."""
import argparse,json,time,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.smart_search import run_smart_search
from src.read_completed_context import cited_presentation_sources
from src.scientific_graph.literature import membership_snapshot
from src.local_state_io import atomic_write_json

QUESTIONS=[
('theory','为什么循环塑性应变很小的钛合金仍然可能发生高周疲劳？请区分通用力学解释和具体论文观察。'),
('theory','两组试样最大应力都是500 MPa，R分别为-1和0.1。请计算各自平均应力、应力幅和应力范围，并解释为什么不能直接比较寿命。'),
('conditions','Ti-6Al-4V在空气中进行疲劳试验，能称为惰性气氛试验吗？请从氧化、裂尖环境和原始文献证据解释。'),
('mechanism','为什么长裂纹的ΔKth不能直接作为早期短裂纹停止扩展的判据？需要考虑哪些尺度和裂纹闭合机制？'),
('comparison','比较原始试验中喷丸和激光冲击强化对Ti-6Al-4V疲劳的影响，分别列出表面状态、R值、残余应力及结果，缺失条件请明确。'),
('comparison','L-PBF与EBM制备Ti-6Al-4V时，表面粗糙度和内部缺陷分别怎样影响疲劳？请引用至少两篇原始研究，条件不一致时限制寿命排名。'),
('comparison','在钛合金疲劳研究里，空气、真空和含氯溶液中的裂纹扩展结果能否直接合并？请逐篇说明来源、R值、温度和环境。'),
('process','找定向能量沉积钛合金中建造方向影响循环软化的原始实验研究。请区分观察结果、组织解释和证据缺口。'),
('groups','请根据 DOI 10.3390/cryst16030195 区分论文ID、S1至S7观测状态和Crack 1、Crack 2。它们分别是不是独立试验组？'),
('data','请根据 DOI 10.3390/cryst16030195 列出激光功率、扫描速度、退火温度、位移加载和最终断裂循环数，逐项给出来源。'),
('scope','一篇论文说对照组疲劳寿命更长，可以把这个数值算到喷丸处理组吗？请说明需要怎样的原文对应才可归因。'),
('missing','现有文献能否精确预测DED、激光焊接和喷丸组合Ti-6Al-4V试样在3%NaCl、R=-1时寿命提高百分比？请给出证据边界和可验证假设。'),
('theory','对Ti-6242的停留疲劳，晶粒间载荷转移与宏观平均应力作用有什么不同？请结合文献，区分已观察现象与理论机制。'),
('open','LPBF Ti-6Al-4V中局部高密度区LHDZ如何影响疲劳裂纹方向？请区分CT观察、作者解释和断裂力学推断。'),
('followup','这篇论文的制造温度、退火温度和疲劳试验温度分别是什么？论文ID能当作实验组编号吗？')
]
def main():
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['before','after','after_final','deployed']);a=p.parse_args()
 dest=ROOT/'runs/20261105/qa_round3';dest.mkdir(exist_ok=True)
 config=dest/'protocol.json';snapshot=membership_snapshot(ROOT)
 if a.phase=='before':
  if config.exists():raise RuntimeError('baseline protocol already exists')
  atomic_write_json(config,dict(questions=QUESTIONS,corpus=snapshot['signature'],paper_ids=snapshot['paper_ids'],baseline_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),gold='AI_DEVELOPMENT_REVIEW_ONLY'))
 else:
  assert json.loads(config.read_text(encoding='utf-8'))['corpus']==snapshot['signature']
 import hashlib
 atomic_write_json(dest/(a.phase+'_code.json'),dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
   files_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in ['src/read_completed_context.py','src/qa_source_scope.py']}))
 prior=()
 for i,(kind,q) in enumerate(QUESTIONS,1):
  target=dest/f'{a.phase}_{i:02}.json'
  if target.exists():raise RuntimeError('response overwrite refused')
  start=time.monotonic()
  try:
   r=run_smart_search(q,base_dir=ROOT,use_llm=True,module='research_analysis',prior_paper_ids=prior if kind=='followup' else ())
   cited={s['paper_id'] for s in cited_presentation_sources(r).values()}
   focused=set(r.get('diagnostics',{}).get('retrieval',{}).get('focused_paper_ids',()))
   prior=tuple(sorted((cited&focused)or cited))
   record=dict(question=q,kind=kind,result=r,seconds=time.monotonic()-start)
  except Exception as e:record=dict(question=q,kind=kind,error=type(e).__name__+':'+str(e)[:200],seconds=time.monotonic()-start)
  atomic_write_json(target,record)
  print(a.phase,i,record.get('result',{}).get('diagnostics',{}).get('generation_status',record.get('error')),round(record['seconds'],2),flush=True)
if __name__=='__main__':main()
