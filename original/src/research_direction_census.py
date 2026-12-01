"""Metadata screening of research directions, never an experimental-data certifier.

Rules use titles and bounded original abstracts. Counts are machine screening
candidates; neither keyword presence nor graph mentions prove usable data.
"""
from __future__ import annotations

import re
import unicodedata

VERSION = 'research-direction-screen-1'
TOPICS = {
 'HCF': ('高周疲劳', r'\bhigh[ -]?cycle fatigue\b|\bHCF\b|(?<!超)高周疲劳'),
 'LCF': ('低周疲劳', r'\blow[ -]?cycle fatigue\b|\bLCF\b|低周疲劳'),
 'VHCF': ('超高周疲劳', r'\bvery[ -]?high[ -]?cycle fatigue\b|\bVHCF\b|\bgiga[ -]?cycle\b|超高周疲劳'),
 'MULTIAXIAL': ('多轴疲劳', r'\bmultiaxial\b|\bmulti[ -]axial\b|\baxial[ -]torsional\b|\bbiaxial\b|多轴|双轴'),
 'LIFE_PREDICTION': ('疲劳寿命预测', r'fatigue life predict|predict.{0,35}fatigue life|life prediction|fatigue life model|疲劳寿命预测|寿命模型'),
 'INITIATION': ('疲劳裂纹萌生', r'crack (?:initiation|nucleation)|fatigue (?:initiation|nucleation)|裂纹萌生|裂纹起裂'),
 'PROPAGATION': ('疲劳裂纹扩展', r'(?:fatigue |short |small |long )?crack (?:growth|propagation)|da\s*/\s*d[nN]|裂纹扩展'),
 'FRACTURE': ('断裂力学', r'fracture mechanics|fracture toughness|stress intensity|\bJ[ -]integral|\bCTOD\b|断裂力学|断裂韧性|应力强度因子'),
 'DAMAGE': ('疲劳损伤', r'fatigue damage|damage (?:accumulation|evolution|mechanics)|continuum damage|疲劳损伤|损伤演化|损伤累积'),
 'DEFECT': ('缺陷与应力集中', r'\bdefects?\b|\bporosity\b|\bpores?\b|lack[ -]of[ -]fusion|stress concentration|\bnotch(?:es|ed)?\b|缺陷|孔隙|应力集中|缺口'),
 'MANUFACTURING': ('增材制造及传统制造', r'additive(?:ly)? manufactur|laser (?:powder|beam)|powder bed|\bLPBF\b|\bL-PBF\b|\bSLM\b|\bEBM\b|\bDED\b|\bforg(?:ed|ing)\b|\bcast(?:ing)?\b|\bwrought\b|\brolled\b|增材制造|锻造|铸造|轧制'),
 'HEAT_HIP': ('HIP与热处理', r'(?-i:\bHIP\b)(?!\s+(?:implant|joint|arthroplast|prosthe))|hot isostatic|heat[ -]treat|anneal|stress[ -]relie|solution treat|热处理|热等静压|退火|时效'),
 'SURFACE': ('表面处理与粗糙度', r'surface (?:treat|rough|finish|condition|integrity)|shot peen|shock peen|deep roll|electropolish|\bpolish|\broughness\b|表面处理|表面粗糙|喷丸|抛光'),
 'MICROSTRUCTURE': ('微观组织与力学性能', r'\bmicrostructur|\bgrain\b|\btexture\b|\bmartensit|\blamellar\b|微观组织|显微组织|晶粒|织构|马氏体'),
 'ENVIRONMENT': ('环境疲劳', r'corrosion fatigue|environment(?:al|ally)?(?: assisted)? fatigue|fatigue.{0,30}(?:environment|corrosion|hydrogen|elevated temperature|vacuum)|(?:environment|corrosion|hydrogen|elevated temperature|vacuum).{0,30}fatigue|fretting fatigue|环境疲劳|腐蚀疲劳|氢脆|微动疲劳'),
 'COMPUTATIONAL': ('有限元与计算力学', r'finite[ -]element|crystal plasticity|computational mechanics|numerical simulat|有限元|计算力学|晶体塑性|数值模拟'),
 'DATA_DRIVEN': ('数据驱动疲劳分析', r'machine learning|deep learning|neural network|data[ -]driven|random forest|Gaussian process|support vector|机器学习|深度学习|神经网络|数据驱动'),
}
CURVES={
 'SN':r'\bs\s*[-–−/]\s*n\s*(?:curve|data|diagram|relation|behavior|behaviour)|stress[ -]life|W[oö]hler|S[-–−]N曲线',
 'EN':r'(?:strain|epsilon|ε)\s*[-–−/]\s*(?:life|N)\b|\bCoffin[ -]Manson\b|应变寿命|ε[-–−]N',
 'CRACK_GROWTH':r'da\s*/\s*d[nN]|crack[ -]growth (?:rate|data|curve)|crack propagation rate|裂纹扩展速率',
}

def normalize(text):
    text=unicodedata.normalize('NFKC',str(text or '')).replace('\xad','')
    text=text.translate(str.maketrans({x:'-' for x in '‐‑‒–—−'}))
    text=re.sub(r'(?<=[a-z])-\s*\n\s*(?=[a-z])','',text)
    return re.sub(r'\s+',' ',text).strip()

def extract_abstract(pages):
    """Use first three cached physical pages only, never a full-text fallback."""
    selected=sorted((p for p in pages if isinstance(p.get('pdf_page'),int) and 1<=p['pdf_page']<=3),key=lambda p:p['pdf_page'])
    text='\n'.join(str(p.get('text','')) for p in selected)
    base=dict(text='',scanned_pages=[p['pdf_page'] for p in selected],source_segments=[])
    heads=list(re.finditer(r'(?im)(?:^|\n)[ \t]*(?:(?:Abstract|A[ \t]+B[ \t]+S[ \t]+T[ \t]+R[ \t]+A[ \t]+C[ \t]+T)(?!\w)|摘要)[ \t]*[:.\-]?[ \t]*(?:\r?\n|(?=[A-Z\u4e00-\u9fff]))',text))
    if not heads:return dict(base,status='NO_ABSTRACT_HEADING_IN_FIRST_THREE_CACHED_PAGES')
    if len(heads)>1:return dict(base,status='MULTIPLE_ABSTRACT_HEADINGS_REQUIRE_REVIEW')
    head=heads[0]
    remainder=text[head.end():]
    stop=re.search(r'(?im)(?:^|\n)\s*(?:(?:Key\s*words|Index terms|(?:1[.\s]*)?Introduction|Copyright)\b|引言|关键词|©)',remainder)
    if not stop:return dict(base,status='ABSTRACT_END_NOT_ESTABLISHED')
    value=normalize(remainder[:stop.start()])
    if not 120<=len(value)<=9000:return dict(base,status='ABSTRACT_LENGTH_OUTSIDE_BOUND')
    begin=head.end();end=begin+stop.start();offset=0;segments=[]
    for page in selected:
        raw=str(page.get('text',''));a=max(begin,offset);b=min(end,offset+len(raw))
        if a<b:segments.append(dict(pdf_page=page['pdf_page'],start_char=a-offset,end_char=b-offset))
        offset+=len(raw)+1
    return dict(text=value,status='BOUNDED_ORIGINAL_ABSTRACT_CANDIDATE',scanned_pages=base['scanned_pages'],source_segments=segments)


def topic_matches(topic,text):
    matches=list(re.finditer(TOPICS[topic][1],text,re.I))
    if topic=='HCF':
        very=list(re.finditer(TOPICS['VHCF'][1],text,re.I))
        matches=[m for m in matches if not any(v.start()<=m.start() and m.end()<=v.end() for v in very)]
    return list(dict.fromkeys(m[0].casefold() for m in matches))

def classify(title,abstract=''):
    title=normalize(title);abstract=normalize(abstract)
    hits={}
    for topic,(label,pattern) in TOPICS.items():
        th=topic_matches(topic,title);ah=topic_matches(topic,abstract)
        if th or ah:
            hits[topic]=dict(title_hits=th,abstract_hits=ah,score=4*bool(th)+bool(ah),label=label)
    ordered=sorted(hits,key=lambda k:(-hits[k]['score'],k))
    # Do not manufacture a single primary topic when title/abstract evidence ties.
    top=[k for k in ordered if hits[k]['score']==hits[ordered[0]]['score']] if ordered else []
    primary=top[0] if len(top)==1 else 'MULTIPLE_PRIMARY_CANDIDATES' if top else 'UNCLASSIFIED'
    return dict(primary=primary,primary_candidates=top,secondary=[k for k in ordered if k not in top],
        all_topics=ordered,evidence=hits,classification_status='MACHINE_METADATA_SCREEN_NOT_DOMAIN_GOLD')

def article_type(title,abstract=''):
    t=normalize(title);a=normalize(abstract)
    review=bool(re.search(r'\breview\b|state[ -]of[ -]the[ -]art|meta[ -]analysis|bibliometric|综述',t,re.I))
    experiment=bool(re.search(r'\b(?:experiments?|experimental|specimens?|fatigue tests?|tested|testing|measured)\b|实验|试验|试样',a,re.I))
    theoretical=bool(re.search(r'theoretical|analytical model|finite[ -]element|numerical simulat|crystal plasticity|computational|理论|数值模拟',t+' '+a,re.I))
    kind=('REVIEW_CANDIDATE' if review else 'EXPERIMENT_AND_THEORY_CANDIDATE' if experiment and theoretical else
          'ORIGINAL_EXPERIMENT_CANDIDATE' if experiment else 'THEORY_COMPUTATION_CANDIDATE' if theoretical else 'UNKNOWN')
    return dict(type=kind,experimental_language=experiment,theoretical_language=theoretical,review_title=review)

def curve_mentions(text):
    text=normalize(text)
    return {k:bool(re.search(p,text,re.I)) for k,p in CURVES.items()}
