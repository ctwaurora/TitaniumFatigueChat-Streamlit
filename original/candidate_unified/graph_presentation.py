"""Bounded views of one graph. Every visual bridge retains its source steps."""
from collections import Counter
from math import isqrt
import re

from src.mentor_rights import permits
from src.scientific_graph.workbench_adapter import KIND_LABELS, RELATION_LABELS, edge_id, stable


CATEGORIES = {
    'Material': ('材料', '#427ACD'), 'ManufacturingProcess': ('制造工艺', '#7C62C6'),
    'PostTreatment': ('热处理与后处理', '#E0924D'), 'Microstructure': ('显微组织', '#31998F'),
    'DefectMention': ('缺陷提及', '#DD686B'), 'SurfaceState': ('表面状态', '#548E57'),
    'ConditionMention': ('条件提及', '#BF8B30'), 'ConditionBundle': ('试验条件', '#BF8B30'),
    'FatigueRegime': ('疲劳类型', '#587DAE'), 'FatigueOutcome': ('疲劳结果', '#CA6DA2'),
    'Paper': ('文献', '#627C9B'), 'ExperimentGroup': ('实验组提及', '#BB7651'),
    'Evidence': ('来源证据', '#899AB5'), 'SourceGroup': ('来源证据', '#899AB5'),
    'ScientificClaim': ('原文报告', '#9B7299'), 'ReportGroup': ('原文报告', '#9B7299'),
    'ContentVersion': ('PDF版本', '#899AB5'),
}

TERMS = {
    'ti-6al-4v':'Ti-6Al-4V', 'tial':'TiAl', 'casting':'铸造', 'ded':'定向能量沉积（DED）',
    'ebm':'电子束熔融（EBM）', 'forging':'锻造', 'linearfrictionwelding':'线性摩擦焊',
    'lpbf':'激光粉末床熔融（LPBF）', 'machining':'机械加工', 'rolling':'轧制',
    'waam':'电弧增材（WAAM）', 'welding':'焊接', 'wrought':'变形加工',
    'aging':'时效', 'annealing':'退火', 'electropolishing':'电解抛光', 'heattreatment':'热处理',
    'hip':'热等静压（HIP）', 'lasershockpeening':'激光冲击强化', 'polishing':'抛光',
    'shotpeening':'喷丸强化', 'solutiontreatment':'固溶处理', 'stressrelief':'去应力处理',
    'machinedsurface':'机加工表面', 'polishedsurface':'抛光表面', 'roughsurface':'粗糙表面',
    'dwell':'保载疲劳', 'environmental':'环境条件', 'fcg':'疲劳裂纹扩展', 'fretting':'微动疲劳',
    'hcf':'高周疲劳（HCF）', 'hightemperature':'高温疲劳', 'lcf':'低周疲劳（LCF）',
    'multiaxial':'多轴疲劳', 'notch':'缺口', 'shortcrack':'短裂纹', 'tmf':'热机械疲劳（TMF）',
    'vacuumfatigue':'真空疲劳', 'vhcf':'超高周疲劳（VHCF）',
    'crackgrowthrate':'裂纹扩展速率', 'crackinitiationlife':'裂纹萌生寿命', 'failuremode':'失效模式',
    'fatiguelife':'疲劳寿命', 'fatiguestrength':'疲劳强度', 'fatiguethreshold':'疲劳阈值',
    'initiationsite':'裂纹萌生位置', 'basketweave':'篮织组织', 'bimodal':'双态组织',
    'equiaxed':'等轴组织', 'lamellar':'片层组织', 'martensite':'马氏体',
    'priorbetagrain':'原始 β 晶粒', 'texture':'织构',
    'as-built':'成形态', 'as fabricated':'成形态', 'as-received':'原始供应态',
}

QUERY_ALIASES = {
    '热等静压':'hip','hot isostatic pressing':'hip','激光粉末床熔融':'lpbf','l-pbf':'lpbf',
    '激光选区熔化':'lpbf','激光粉末床熔融（lpbf）':'lpbf','表面粗糙度':'roughsurface',
    'surface roughness':'roughsurface','粗糙表面':'roughsurface','疲劳寿命':'fatiguelife',
    'fatigue life':'fatiguelife','疲劳强度':'fatiguestrength','fatigue strength':'fatiguestrength',
    '裂纹扩展':'fcg','裂纹扩展速率':'crackgrowthrate','crack growth':'fcg',
    '高周疲劳':'hcf','超高周疲劳':'vhcf','低周疲劳':'lcf','内部孔隙':'孔隙','内部缺陷':'孔隙',
}
QUERY_ALIASES.update({label.casefold():key for key,label in TERMS.items()})
RELATIONS = {**RELATION_LABELS, 'SAME_SOURCE':'同一来源关联', 'SOURCE_WORD':'原文术语提及'}
RESEARCH_KINDS = {
    'Material','ManufacturingProcess','PostTreatment','Microstructure','SurfaceState',
    'FatigueRegime','FatigueOutcome','ConditionMention','ExperimentGroup','Paper',
}
DEFECT_TERMS = {
    '孔隙':re.compile(r'\b(?:pores?|porosity|porosities)\b|孔隙',re.I),
    '未熔合':re.compile(r'\b(?:lack[- ]of[- ]fusion|LOF)\b|未熔合',re.I),
    '缺陷':re.compile(r'\bdefects?\b|缺陷',re.I),
}


def canonical_query(query):
    query = query.strip().replace('–','-').replace('−','-').casefold()
    return QUERY_ALIASES.get(query,query)


def display_label(kind, raw, stable_id):
    value = str(raw or '').strip()
    folded = value.casefold()
    if folded in TERMS:
        return TERMS[folded]
    if kind == 'Material' and re.fullmatch(r'(?:tc|ti)[\w-]+',folded):
        return 'Ti'+folded[2:] if folded.startswith('ti') else folded.upper()
    if not value or folded in {kind.casefold(),'unknown','untitled','unreported'}:
        return f'{CATEGORIES.get(kind,(kind,""))[0]} · {stable_id[-6:]}'
    return value


def _matched(obj, query, focused):
    if obj['id'] in focused:
        return True
    if not query:
        return False
    if obj['kind']=='Paper':
        return query in {canonical_query(obj['id']),canonical_query(obj['label'])}
    return any(query in canonical_query(value) for value in
               (obj['id'],obj['label'],obj.get('original_label','')))


def decorate(graph, query='', focused=()):
    """Write localized labels and visual weights without changing stable identities."""
    folded = canonical_query(query)
    degree = Counter(endpoint for item in graph['edges'] for endpoint in (item['data']['source'],item['data']['target']))
    highlight = []
    for node in graph['nodes']:
        row = node['data']
        obj = graph['objects'][row['id']]
        original = obj.get('original_label',obj['label'])
        label = display_label(row['kind'],original,row['id'])
        obj.update(original_label=original,label=label)
        match = _matched(obj,folded,focused)
        if match:
            highlight.append(row['id'])
        family, color = CATEGORIES.get(row['kind'],(KIND_LABELS.get(row['kind'],row['kind']),'#899AB5'))
        supports = len(obj['evidence_ids'])
        kind_weight = 3 if row['kind']=='Material' else 0
        size = 17 + kind_weight + degree[row['id']]*2 + min(7,isqrt(supports)*2) + (10 if match else 0)
        row.update(label=label,full_label=label,display_kind=family,color=color,
                   match=match,weight=min(46,size),supporting_sources=supports)
    for edge in graph['edges']:
        row = edge['data']
        row['label'] = RELATIONS.get(row.get('relation_type'),row['label'])
        obj = graph['objects'][row['id']]
        obj['label'] = row['label']
        if folded and (folded==str(row.get('relation_type','')).casefold() or folded==row['label']):
            highlight.append(row['id'])
    graph['highlight_ids'] = highlight
    return graph


def project_research(adapter, result, loaded, *, query='', focused=(), node_types=(), relation_types=(),
                     max_nodes=36, max_edges=54):
    """Connect entities only through the same source span and retained published edges."""
    objects, links = {}, {}
    visible = set(node_types)
    focused = set(focused)
    folded = canonical_query(query)

    def node(nid, kind, name, evidence):
        if visible and kind not in visible:
            return None
        item = objects.setdefault(nid,{'id':nid,'kind':kind,'label':name,
            'original_label':name,'underlying_ids':set(),'evidence_ids':set()})
        if evidence:
            item['evidence_ids'].add(evidence)
        item['underlying_ids'].add(nid if kind!='DefectMention' else 'EVIDENCE:'+evidence)
        return item

    def connect(left, right, relation, evidence, paper, groups, steps):
        if relation_types and relation not in relation_types:
            return
        a,b = left['id'],right['id']
        if a==b:
            return
        if relation in {'SAME_SOURCE','SOURCE_WORD'} and a>b:
            a,b = b,a
        rid = 'DISPLAY:TOPIC:'+stable(a,b,relation)
        record = links.setdefault(rid,{'id':rid,'kind':'Relation','relation_type':relation,'source':a,'target':b,
            'label':RELATIONS.get(relation,relation),'underlying_ids':set(),'evidence_ids':set(),
            'paper_ids':set(),'group_ids':set(),'paths':[]})
        record['underlying_ids'].update(step['relation_id'] for step in steps if 'relation_id' in step)
        record['evidence_ids'].add(evidence)
        record['paper_ids'].add(paper)
        record['group_ids'].update(groups)
        record['paths'].append({'evidence_id':evidence,'paper_id':paper,'group_ids':sorted(groups),'steps':steps})

    eligible = set(result['pool'])
    for eid in dict.fromkeys(loaded):
        if eid not in eligible:
            continue
        source = adapter.sources[eid]
        pid,digest = source['paper_id'],source['file_hash_sha256']
        if not permits(pid,digest) or not adapter.source_is_bound(eid):
            continue
        evidence_node = 'EVIDENCE:'+eid
        neighbors = {}
        rows = adapter.by_evidence.get(eid,())
        groups = {step['target_id'] for step in rows if step['relation_type']=='HAS_GROUP_MENTION'
                  and step['source_id']==evidence_node}
        for raw in rows:
            left,right = raw['source_id'],raw['target_id']
            if evidence_node not in (left,right):
                continue
            other = right if left==evidence_node else left
            entity = adapter.graph.nodes[other]
            kind = entity['entity_type']
            if kind=='ContentVersion':
                # Both the record and source already bind this content version
                # to the paper. Preserve the version-level step in the inspector.
                if raw['relation_type']!='REPORTS':
                    continue
                other,kind,name = 'PAPER:'+pid,'Paper',source['title']
            elif kind in RESEARCH_KINDS:
                name=entity['canonical_name']
            else:
                continue
            item=node(other,kind,name,eid)
            if item:
                neighbors[other]=(item,{**raw,'relation_id':edge_id(raw)})
        for term, pattern in DEFECT_TERMS.items():
            if not pattern.search(source['original_text']):
                continue
            nid='DISPLAY:TERM:'+stable(term)
            item=node(nid,'DefectMention',term+'（原文提及）',eid)
            if item:
                neighbors[nid]=(item,{'source_id':evidence_node,'target_id':nid,'relation_type':'SOURCE_WORD',
                                       'evidence_id':eid,'matched_term':term})
        if len(neighbors)<2:
            continue
        def hub_rank(pair):
            item=pair[0]
            priority={'Material':0,'ManufacturingProcess':1,'PostTreatment':2,'FatigueOutcome':3,
                      'FatigueRegime':4,'Microstructure':5,'SurfaceState':6,'Paper':7}
            return (not _matched(item,folded,focused),priority.get(item['kind'],9),item['id'])
        hub, step = min(neighbors.values(),key=hub_rank)
        for peer, peer_step in neighbors.values():
            if peer['id']==hub['id']:
                continue
            if step['relation_type']==peer_step['relation_type']=='SOURCE_WORD':
                continue
            lexical = any(x['relation_type']=='SOURCE_WORD' for x in (step,peer_step))
            connect(hub,peer,'SOURCE_WORD' if lexical else 'SAME_SOURCE',eid,pid,groups,[step,peer_step])

    def rank(link):
        endpoints=[objects[link[key]] for key in ('source','target')]
        return (not any(_matched(item,folded,focused) for item in endpoints),
                not any(item['kind'] in {'Material','PostTreatment','ManufacturingProcess'} for item in endpoints),
                -len(link['evidence_ids']),link['id'])

    kept, edges = set(), []
    papers_kept = set()
    for link in sorted(links.values(),key=rank):
        both={link['source'],link['target']}
        papers = {nid for nid in both if objects[nid]['kind']=='Paper'}
        if len(papers_kept|papers)>4 and not any(_matched(objects[nid],folded,focused) for nid in papers):
            continue
        if len(kept|both)>max_nodes or len(edges)>=max_edges:
            continue
        kept.update(both)
        papers_kept.update(papers)
        edges.append({'data':{key:link[key] for key in ('id','source','target','label','relation_type') }|
            {'paper_count':len(link['paper_ids']),'group_count':len(link['group_ids']),
             'evidence_ids':sorted(link['evidence_ids']),'evidence_status':'展示聚合 · 同源证据',
             'indirect':True}})
    if not kept:
        for pid in result['papers'][:4]:
            if pid in adapter.papers:
                paper=node('PAPER:'+pid,'Paper',adapter.papers[pid]['title'],None)
                if paper:kept.add(paper['id'])
    used = {edge['data']['id'] for edge in edges}
    by_id={**objects,**links}
    retained = {key:{k:sorted(v) if isinstance(v,set) else v for k,v in by_id[key].items()}
                for key in kept|used}
    graph={'nodes':[{'data':{key:objects[nid][key] for key in ('id','kind','label')}|
                      {'evidence_status':'图谱实体或原文术语'}} for nid in sorted(kept)],
           'edges':edges,'objects':retained,'allowed_node_ids':sorted(kept),'view':'research',
           'omitted_nodes':len(objects)-len(kept),'omitted_edges':len(links)-len(edges),
           'version':adapter.version}
    return decorate(graph,query,focused)
