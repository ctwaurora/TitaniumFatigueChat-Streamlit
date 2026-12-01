"""Streamlit graph browser; no model calls and no graph/publication writes."""
from __future__ import annotations
from html import escape
import json
from pathlib import Path
from library_view import bound_group_conditions, public_fields
from urllib.parse import quote
from candidate_unified.graph_presentation import CATEGORIES, RELATIONS, decorate, project_research
from src.mentor_rights import permits

from src.scientific_graph.explorer import GraphExplorer, qa_evidence_context


PAGE_CSS = """<style>
.stApp:has(.tfc-graph-page) .stMainBlockContainer{max-width:1600px;padding:3.5rem 2rem 3rem}
.stApp:has(.tfc-graph-page) [data-testid="stSidebar"]{min-width:260px!important;max-width:260px!important}
.stApp:has(.tfc-graph-page) [data-testid="stSidebar"] h1{font-size:17px!important;letter-spacing:-.6px;white-space:nowrap}
.stApp:has(.tfc-graph-page) button[kind="primary"],.stApp:has(.tfc-graph-page) [data-testid="stBaseButton-primaryFormSubmit"]{background:var(--tfc-primary)!important;border-color:var(--tfc-primary)!important}
.stApp:has(.tfc-graph-page) [data-testid="stVerticalBlock"]{gap:.65rem}
.tfc-graph-page{display:flex;justify-content:space-between;align-items:center;gap:24px;margin:8px 0 22px}
.tfc-graph-page h1{font-size:30px!important;letter-spacing:-.8px;margin:3px 0;padding:0!important;color:#29364e}
.kg-eyebrow{font-size:11px;letter-spacing:2px;color:#56748b;font-weight:650}
.kg-subtitle{font-size:14px;color:#64748b;margin:8px 0 0}
.kg-stats{display:flex;gap:26px;white-space:nowrap;color:#64748b;font-size:12px}
.kg-stats strong{display:block;font-size:24px;color:#454b72;font-weight:600}
.kg-strip{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;font-size:12px;color:#63758a;margin:8px 0 12px}
.kg-badge{padding:4px 9px;border-radius:6px;background:#eaf2f8;color:#285687;font-weight:600}
.kg-badge.candidate{background:#fff4df;color:#825717}
.kg-empty{min-height:410px;border:1px solid #e0e8ef;border-radius:14px;background:radial-gradient(#ccd9e5 .7px,transparent .7px) 0 0/19px 19px,#f8fafc;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:32px}
.kg-empty h3{font-size:21px;color:#344f69;margin:18px 0 10px}.kg-empty p{font-size:14px;line-height:1.8;color:#64748b;max-width:420px}
.st-key-kg_inspector{border:1px solid #e0e8ef;border-radius:14px;padding:18px;background:#fff}
.st-key-kg_inspector h3{font-size:17px!important;line-height:1.6;overflow-wrap:anywhere}
.st-key-kg_inspector h4{font-size:16px!important}
.kg-quote{font-size:13px;line-height:1.8;background:#f5f8fb;border-left:3px solid #8aa7c0;padding:12px 14px;overflow-wrap:anywhere;color:#364d63;max-height:260px;overflow:auto}
@media(max-width:600px){.stApp:has(.tfc-graph-page) .stMainBlockContainer{padding:3.5rem 1rem 1rem}.tfc-graph-page{display:block}.kg-stats{margin-top:16px;gap:24px}.tfc-graph-page h1{font-size:26px!important}.kg-empty{min-height:320px}}
</style>"""

DEMO_CASES = {
    'ebm-hip': {
        'paper_id': 'PAPER_1BE74182C0B7A33D',
        'title': '案例一 · EBM Ti-6Al-4V 的 HIP 温度与疲劳寿命',
        'summary': '原始观察：EBM 试样的 HIP-780（780°C、120 MPa、2 h）与文中引用的 HIP-920（920°C、120 MPa、2 h）在约 624 MPa 最大应力下分别报告 1.5 ± 0.4 × 10⁶ 和 6.6 ± 3.2 × 10⁶ 次。HIP-920 数据来自作者此前研究，不能当作本论文同批随机对照。',
        'interpretation': '作者解释：缺陷减少可能改善寿命，同时 β 相与组织变化可能参与作用；这不是已隔离的单一因果效应。',
        'pages': (3, 12),
        'sha': 'a0f364e63fa44a0e00ecc81721a0edc6f40cff11dc56295554b7fa4bab5ea385',
    },
    'hip-temperature': {
        'paper_id': 'PAPER_862ECA75B23013E0',
        'title': '案例二 · 标准 HIP 与超 β HIP 的条件边界',
        'summary': '原始观察：AM Ti-6Al-4V 的 SH-M 与 SB-M 都采用 100 MPa、2 h；处理温度分别为 920°C 与 1050°C。轴向拉拉疲劳试验为 862 MPa、10 Hz、R=0.1。作者报告 SB-M 在本研究 HIP 组中寿命最差。',
        'interpretation': '作者解释：SB-M 的粗化组织与较差疲劳表现相关；控制特征尚未确定。机器不得推断“HIP 总能提高寿命”或跨论文效应量。',
        'pages': (4, 9),
        'sha': '863920237b6271123fd6a70af1ba9a4e9d34b86d79589685f6b84b61892afeef',
    },
}


def _open_case_page(st, case, page):
    _open_source_pdf(st, {'paper_id': case['paper_id'], 'page': page, 'pdf_sha256': case['sha']})


def render_pdf_source(st, *, paper_id, page, base_dir):
    try:
        from src.mentor_rights import enabled as mentor_enabled, permits, policy
        digest = st.session_state.get('graph_source_pdf_sha256')
        if mentor_enabled():
            paper = policy().get(paper_id, {})
            digest = digest or paper.get('pdf_sha256')
            if not permits(paper_id, digest, pdf=True):
                st.info(f'此版本提供出版方来源。证据定位为 PDF 物理第 {int(page)} 页。')
                if paper.get('source_url'):
                    st.link_button('打开出版方原文', paper['source_url'])
                return
        from paired_mount import mounted_manifest
        if mounted_manifest(Path(base_dir)):
            from disk_graph import get_adapter
            paper=get_adapter(base_dir).papers[paper_id]
            st.info(f"云端未分发此 PDF。来源物理第 {int(page)} 页。")
            if paper.get("doi"):st.link_button("打开出版商原文","https://doi.org/"+quote(paper["doi"],safe="/"))
            return
        from candidate_unified.library_view import published_pdf_path
        with st.spinner('正在核对 PDF 版本和物理页…'):
            path = published_pdf_path(base_dir, paper_id, digest)
        source_page = int(page)
        if source_page < 1:
            raise ValueError('PDF_PAGE_OUT_OF_RANGE')
        from candidate_unified.web_session import enabled
        from src.pdf_storage import _source_digest
        if not digest:
            info = path.stat()
            digest = _source_digest(str(path), info.st_mtime_ns, info.st_size)
        import fitz
        with fitz.open(path) as pdf:
            page_count = len(pdf)
            if source_page > page_count:
                raise ValueError('PDF_PAGE_OUT_OF_RANGE')
            source_key = (paper_id, digest, source_page)
            if st.session_state.get('graph_pdf_source_key') != source_key:
                st.session_state['graph_pdf_source_key'] = source_key
                st.session_state['graph_pdf_view_page'] = source_page
            current_page = int(st.session_state['graph_pdf_view_page'])
            if not 1 <= current_page <= page_count:
                current_page = source_page
            st.subheader('来源原文 PDF')
            if mentor_enabled():
                st.caption(paper['title'])
                if paper.get('source_url'):
                    st.link_button('出版方或机构原文', paper['source_url'])
                notices = {note.get('license_url') for note in paper['license_notices']}
                for notice in sorted(url for url in notices if url):
                    st.link_button('查看原文的使用许可', notice)
                if paper['rights_class'] == 'SHAREABLE_CONDITIONAL_PDF':
                    st.caption('此次访问提供未经更改的原始 PDF，使用时须遵守相应许可及署名要求。')
            st.caption(f'{paper_id} · 已核对 PDF SHA-256：{digest or "登记版本"} · 证据物理页 {source_page}/{page_count}（非论文印刷页码）')
            previous, position, following = st.columns([1, 2, 1])
            if previous.button('上一页', disabled=current_page == 1, key='graph_pdf_previous'):
                current_page -= 1
            if following.button('下一页', disabled=current_page == page_count, key='graph_pdf_next'):
                current_page += 1
            st.session_state['graph_pdf_view_page'] = current_page
            position.caption(f'当前物理页 {current_page}/{page_count} · 证据定位页 {source_page}')
            image = None if enabled() else pdf[current_page-1].get_pixmap(matrix=fitz.Matrix(1.4, 1.4), alpha=False).tobytes('png')
        from session_pdf import render_pdf_bytes
        render_pdf_bytes(st, image=image, path=path, paper_id=paper_id,
                         page=current_page, digest=digest)
    except (KeyError, ValueError, OSError, RuntimeError) as exc:
        st.warning(f'原文暂不可用，文件版本或页码未通过检查（{type(exc).__name__}）。')


def render_overlay_graph(st, member, links, facts, snapshot):
    from streamlit.components.v1 import declare_component

    paper_node = 'PAPER:' + member['paper_id']
    def node(key, kind, label, size):
        family, color = CATEGORIES[kind]
        return {'data': {'id': key, 'kind': kind, 'label': label, 'full_label': label,
                         'display_kind': family, 'weight': size, 'color': color}}

    nodes = [node(paper_node, 'Paper', member['title'], 43)]
    edges = []
    for link in links[:12]:
        page_node, page = link['page_source'], link['physical_page']
        nodes.append(node(page_node, 'Evidence', f'PDF 物理第 {page} 页', 26))
        edges.append({'data': {'id': page_node + ':link', 'source': paper_node, 'target': page_node,
                               'label': '来源物理页', 'relation_type': link['relation']}})
        for fact in facts.get(page, ())[:2]:
            fact_node = page_node + ':fact:' + str(fact['fact_id'])
            nodes.append(node(fact_node, 'ScientificClaim', fact['claim'], 17))
            edges.append({'data': {'id': fact_node + ':link', 'source': page_node, 'target': fact_node,
                                   'label': '原文报告', 'relation_type': 'PAGE_GROUNDED_REPORT'}})
    st.subheader('文献页级证据图谱')
    st.caption(f"{len(links)} 个已绑定物理页。图中显示前 {min(len(links), 12)} 页；下方可打开完整物理页清单。")
    component = declare_component('tfc_scientific_graph',
                                  path=str(Path(__file__).with_name('scientific_graph_component')))
    component(graph={'nodes': nodes, 'edges': edges, 'view': 'evidence', 'version': snapshot,
                     'context': paper_node, 'highlight_ids': [paper_node]}, selected_id='',
              key='kg_overlay_pages', default=None)


def question_graph_topic(question):
    import re
    for pattern in (r'(?<![A-Za-z])HIP(?![A-Za-z])', r'Ti[-–]6Al[-–]4V', r'(?<![A-Za-z])L[-–]?PBF(?![A-Za-z])'):
        match = re.search(pattern, question or '', re.I)
        if match:
            return match.group(0)
    return ''


def add_defect_mentions(graph, adapter):
    """Display source-bound lexical aggregates, never new scientific facts."""
    import re
    from src.scientific_graph.workbench_adapter import stable

    patterns = (
        ('孔隙原文提及', re.compile(r'\b(?:pores?|porosity|porosities)\b', re.I)),
        ('未熔合原文提及', re.compile(r'\b(?:lack[- ]of[- ]fusion|LOF)\b', re.I)),
        ('缺陷原文提及', re.compile(r'\bdefects?\b', re.I)),
    )
    source_nodes = [(nid, obj) for nid, obj in graph['objects'].items() if obj['kind'] == 'SourceGroup']
    for label, pattern in patterns:
        matches = []
        for nid, obj in source_nodes:
            for eid in obj['evidence_ids']:
                source = adapter.sources.get(eid)
                if source and permits(source['paper_id'],source['file_hash_sha256']) and pattern.search(source['original_text']):
                    matches.append((nid,eid))
        if not matches or len(graph['nodes']) >= 80:
            continue
        matches = matches[:3]
        defect_id = 'DISPLAY:DEFECT:' + stable(label, adapter.version)
        evidence_ids = sorted({eid for _, eid in matches})
        graph['nodes'].append({'data': {'id': defect_id, 'kind': 'DefectMention', 'label': label,
                                        'evidence_status': '原文关键词汇总／未独立认证', 'aggregate': True}})
        graph['objects'][defect_id] = {'id': defect_id, 'kind': 'DefectMention', 'label': label,
                                       'underlying_ids': ['EVIDENCE:' + eid for eid in evidence_ids],
                                       'evidence_ids': evidence_ids}
        graph['allowed_node_ids'].append(defect_id)
        for source_id, eid in matches:
            if len(graph['edges']) >= 150:
                break
            relation_id = 'DISPLAY:DEFECT_SOURCE:' + stable(defect_id, source_id, eid)
            graph['edges'].append({'data': {'id': relation_id, 'source': source_id, 'target': defect_id,
                                            'label': '来源提及汇总', 'relation_type': 'DISPLAY_SOURCE',
                                            'evidence_status': '展示汇总，非生产科学关系', 'evidence_ids': [eid]}})
            graph['objects'][relation_id] = {'id': relation_id, 'kind': 'Relation', 'label': '来源提及汇总',
                                              'underlying_ids': [], 'evidence_ids': [eid],
                                              'source': source_id, 'target': defect_id}
    return graph


def _question_evidence(adapter, rows):
    """Join current passages to published graph sources by paper, version and page."""
    from src.read_completed_rag import norm

    matched = set()
    for row in rows:
        passage = norm(row.get('context_excerpt') or row.get('original_text') or row.get('text') or '')
        for eid in adapter.by_paper.get(row.get('paper_id'), ()):
            source = adapter.sources[eid]
            if (source.get('file_hash_sha256'), source.get('page_number')) != (
                row.get('file_hash_sha256'), row.get('page_number')
            ):
                continue
            quote = norm(source.get('original_text') or '')
            if min(len(quote), len(passage)) >= 28 and (quote in passage or passage in quote):
                matched.add(eid)
    return matched


_GRAPH_INPUTS = ('kg_query','kg_material','kg_process','kg_paper_filter','kg_ratio','kg_temperature',
                 'kg_types','kg_relation_type','kg_graph_mode')


def _graph_back(st):
    history=st.session_state.get('kg_history',[])
    if history:
        previous=history.pop()
        st.session_state.update(previous)
        st.session_state['kg_history']=history
        st.session_state['kg_last_inputs']=previous
        st.session_state.pop('kg_relation_sources',None)


def _graph_clear(st):
    previous=st.session_state.get('kg_last_inputs')
    if previous:
        st.session_state['kg_history']=[*st.session_state.get('kg_history',[]),previous][-12:]
    for key in _GRAPH_INPUTS:
        if key!='kg_graph_mode':
            st.session_state.pop(key,None)
    for key in ('kg_last_inputs','kg_relation_sources','kg_graph_context'):
        st.session_state.pop(key,None)


def _show_evidence(st, evidence_ids):
    st.session_state['kg_graph_mode']='科研证据图谱'
    st.session_state['kg_relation_sources']=list(evidence_ids)


def _expand_node(st, adapter, result, graph, selected, depth):
    item=graph['objects'][selected]
    loaded=st.session_state['kg_loaded']
    unfolded=st.session_state.get('kg_unfolded',[])
    loaded,unfolded,_=adapter.expand(result,graph,selected,loaded,unfolded)
    if depth==2:
        adjacent={endpoint for edge in graph['edges'] if selected in (edge['data']['source'],edge['data']['target'])
                  for endpoint in (edge['data']['source'],edge['data']['target']) if endpoint!=selected}
        for neighbor in sorted(adjacent)[:5]:
            loaded,unfolded,_=adapter.expand(result,graph,neighbor,loaded,unfolded)
    if item['kind'] in {'SourceGroup','ReportGroup'}:
        st.session_state['kg_unfolded']=unfolded
    st.session_state['kg_loaded']=loaded
    st.session_state['kg_focus']=list(dict.fromkeys([selected,*st.session_state.get('kg_focus',[])]))[:8]


def render_scientific_graph_page(st, *, base_dir, compact=False):
    import time
    from src.scientific_graph.workbench_adapter import KIND_LABELS
    from disk_graph import get_adapter
    from src.scientific_graph.literature_view import current_literature_counts, literature_coverage_caption

    st.markdown(PAGE_CSS, unsafe_allow_html=True)
    from src.mentor_rights import permits
    cases = {slug: case for slug, case in DEMO_CASES.items() if permits(case['paper_id'], case['sha'])}
    st.session_state.pop('kg_open_qa', None)
    st.session_state.pop('kg_open_paper', None)
    selected = '统一生产知识图谱'
    question_mode = False
    try:
        with st.spinner('正在加载图谱…'):
            adapter = get_adapter(base_dir)
        explorer = adapter.explorer
        from paired_mount import mounted_manifest
        summary = json.loads((Path(base_dir) / 'data/system/unified_literature_summary.json').read_text(encoding='utf-8'))
        stats = ({**summary, 'library_papers': summary['production_papers'],
                  'deepseek_read_papers': summary['complete_read_papers']}
                 if mounted_manifest(Path(base_dir)) else current_literature_counts(base_dir))
        version = adapter.version
        if stats['graph_version'] != version or summary['graph_version'] != version or summary['current_production_snapshot'] != stats['current_production_snapshot']:
            raise ValueError('GRAPH_VERSION_CHANGED_DURING_QUERY_REFRESH_REQUIRED')
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        st.error(f'现有图谱快照暂时无法核对（{type(exc).__name__}）。请刷新后重试。')
        return
    kinds = sorted(set(KIND_LABELS) - {'ContentVersion'} | {'DefectMention'})
    header = st.empty()
    view = 'literature'
    papers = stats['graph_papers']
    case_id = st.query_params.get('case') if not compact else None
    if case_id in cases and st.session_state.get('kg_active_case') != case_id:
        st.session_state['kg_active_case'] = case_id
        st.session_state['kg_query'] = cases[case_id]['paper_id']
    st.caption(literature_coverage_caption(stats))
    st.caption(f"生产图谱 {summary['nodes']:,} 节点、{summary['edges']:,} 关系 · 版本 {version} · 快照 {stats['current_production_snapshot']}")
    if not question_mode:
        options = adapter.options()
        st.caption(f"聚合概览 · {papers:,} 篇论文 · {len(options['materials'])} 种材料 · "
                   f"{len(options['processes'])} 类工艺或表面状态 · {len(options['ratios'])} 个应力比 · "
                   f"{len(options['test_temperatures'])} 个试验温度")
    elif st.session_state.get('last_question'):
        st.caption(f"最近问答：{st.session_state['last_question']}。留空使用该回答实际引用的来源。")
    else:
        st.caption('输入研究问题进行只读证据检索。')
    # Drop only incompatible widget choices when switching published sources.
    for key,choices in [('kg_material',explorer.choices('Material')),('kg_process',explorer.choices('ManufacturingProcess'))]:
        if st.session_state.get(key) not in ['',None,*choices]:st.session_state.pop(key,None)
    if any(t not in kinds for t in st.session_state.get('kg_types',[])):st.session_state.pop('kg_types',None)
    controls, nav = st.columns([4,2],gap='small')
    mode = controls.radio('图谱视图',['科研知识图谱','科研证据图谱'],horizontal=True,key='kg_graph_mode',
                          label_visibility='collapsed')
    evidence_view = mode=='科研证据图谱'
    back,clear=nav.columns(2)
    back.button('返回上一步',key='kg_back',on_click=_graph_back,args=(st,),
                disabled=not st.session_state.get('kg_history'),use_container_width=True)
    clear.button('清除搜索',key='kg_clear',on_click=_graph_clear,args=(st,),use_container_width=True)
    if not compact and cases:
        with st.expander('可追溯科研案例', expanded=case_id in cases):
            for slug, case in cases.items():
                if st.button(case['title'], key='kg_case_'+slug):
                    st.query_params['case'] = slug
                    st.session_state['kg_active_case'] = slug
                    st.session_state['kg_query'] = case['paper_id']
                    st.rerun()
            if case_id in cases:
                case = cases[case_id]
                st.markdown(f"**{case['title']}**")
                st.write(case['summary'])
                st.caption(case['interpretation'])
                st.caption('机器推断：未认证；跨组或跨论文共同提及不代表因果。')
                page_columns = st.columns(len(case['pages']))
                for column, source_page in zip(page_columns, case['pages']):
                    column.button(f'查看原文物理页 {source_page}', key=f'kg_case_pdf_{case_id}_{source_page}',
                                  on_click=_open_case_page, args=(st, case, source_page))
    with st.form('graph_query_form',border=False):
        search,submit,filters=st.columns([6,1,1])
        query=search.text_input('输入研究问题' if question_mode else '搜索材料、工艺、论文或科学实体',
                                value='',
                                key='kg_question_query' if question_mode else 'kg_query', max_chars=300)
        submitted=submit.form_submit_button('搜索',type='primary',use_container_width=True)
        with filters.popover('筛选',use_container_width=True):
            material=st.selectbox('材料',['']+explorer.choices('Material'),key='kg_material')
            process=st.selectbox('制造工艺',['']+explorer.choices('ManufacturingProcess'),key='kg_process')
            paper_filter=st.text_input('文献ID筛选（可留空）',key='kg_paper_filter')
            ratio=st.text_input('应力比 R（可留空）',key='kg_ratio')
            temperature=st.text_input('温度 °C（可留空）',key='kg_temperature')
            types=st.multiselect('节点类型（空为全部）',kinds,key='kg_types',
                                 format_func=lambda key:CATEGORIES.get(key,(key,''))[0])
            relation_type=st.selectbox('关系类型',['','MENTIONS','MENTIONS_CONDITION','HAS_GROUP_MENTION',
                  'HAS_SOURCE_MENTION','REPORTS','SUPPORTS_SOURCE_REPORT'],
                  format_func=lambda key:RELATIONS.get(key,'全部关系'),key='kg_relation_type')
            st.caption('温度仅筛选原文提及，不能将工艺温度认作试验温度。实验组归属及缺失条件保留原状态。')
            filtered=st.form_submit_button('应用筛选',use_container_width=True)
    conditions={}
    try:
        if ratio.strip():conditions['R_ratio']=float(ratio)
        if temperature.strip():conditions['temperature']=float(temperature)
    except ValueError:st.error('应力比与温度请输入数值。');return
    if submitted or filtered:
        st.session_state.pop('kg_relation_sources',None)
    requested = st.session_state.get('kg_relation_sources') if evidence_view else None
    if question_mode:
        from src.read_completed_context import cited_presentation_sources, qa_query
        from src.scientific_graph.literature import query as query_sources
        import re

        qa = st.session_state.get('smart_search_result') or {}
        if query.strip():
            @st.cache_data(show_spinner=False, max_entries=24)
            def retrieve_question(question, root, graph_version, production_snapshot):
                expanded, _ = qa_query(question)
                stop = {'what', 'where', 'which', 'when', 'does', 'with', 'from', 'this', 'that',
                        'could', 'please', 'paper', 'papers', 'show', 'give', 'find', 'report', 'reported'}
                terms = {word for word in re.findall(r'[^\W\d_]{3,}', expanded.casefold()) if word not in stop}
                if not terms:
                    return []
                hits = query_sources(Path(root), ' '.join(sorted(terms)), limit=12)
                return [source['doc_id'] for source in hits if source['graph_retrieval_score'] >= min(2, len(terms))]

            found = retrieve_question(query.strip(), str(base_dir), version, stats['current_production_snapshot'])
            requested = set(found) & adapter.sources.keys()
            st.caption(f'问题检索匹配到 {len(requested)} 条已发布图谱来源。')
        else:
            cited = cited_presentation_sources(qa)
            requested = _question_evidence(adapter, cited.values())
            if not cited:
                legacy = qa_evidence_context(qa, st.session_state.get('answer') or '')
                requested = legacy['cited'] & adapter.sources.keys()
            st.caption(f'最近回答实际引用匹配到 {len(requested)} 条已发布图谱来源。')
    current_inputs={key:st.session_state.get(key) for key in _GRAPH_INPUTS if key in st.session_state}
    previous=st.session_state.get('kg_last_inputs')
    if previous is not None and previous!=current_inputs:
        st.session_state['kg_history']=[*st.session_state.get('kg_history',[]),previous][-12:]
    st.session_state['kg_last_inputs']=current_inputs
    effective_relation=relation_type or next((key for key,label in RELATIONS.items()
        if key not in {'SAME_SOURCE','SOURCE_WORD','DISPLAY_SOURCE'} and query.strip().casefold() in {key.casefold(),label}), '')
    relation_query=bool(effective_relation and query.strip().casefold() in {effective_relation.casefold(),RELATIONS[effective_relation]})
    fingerprint=json.dumps([query,version,material,process,paper_filter,conditions,types,mode,effective_relation,
                            sorted(requested) if requested is not None else None],sort_keys=True)
    if st.session_state.get('kg_filter_fingerprint')!=fingerprint:
        st.session_state['kg_focus']=[]
        for key in ['kg_selected','kg_selected_relation','kg_node_list','kg_relation_list','kg_last_event',
                    'kg_loaded','kg_unfolded','kg_inspector_selected']:
            st.session_state.pop(key,None)
        st.session_state['kg_filter_fingerprint']=fingerprint
    started=time.perf_counter()
    node_budget,edge_budget=(76,140) if evidence_view else (36,56)
    @st.cache_data(show_spinner=False, max_entries=4)
    def overview_sources(root, graph_version, production_snapshot, _adapter):
        return _adapter.overview_sources()

    @st.cache_data(show_spinner=False,max_entries=24)
    def query_sources(text, material, process, conditions, paper_id, evidence_ids, relation, root, graph_version, production_snapshot, _adapter):
        return _adapter.query_graph(text,material=material,process=process,conditions=conditions,paper_id=paper_id,
                                    evidence_ids=evidence_ids,relation=relation,max_sources=30)

    explicit = bool(query or paper_filter or material or process or conditions or relation_type or requested is not None)
    with st.spinner('正在查找图谱关系与来源…'):
        focus = (query_sources('' if relation_query or requested is not None else query,material,process,conditions,
                 paper_filter.strip(),tuple(sorted(requested)) if requested is not None else None,effective_relation,
                 str(base_dir),version,stats['current_production_snapshot'],adapter) if explicit else None)
        overview, defect_sources = ([],[]) if explicit else overview_sources(str(base_dir),version,stats['current_production_snapshot'],adapter)
    from src.library_page_overlay import candidate_members, candidate_page_facts, page_links
    snapshot = stats['current_production_snapshot']
    linked_paper = paper_filter.strip() or query.strip()
    linked_member = next((member for member in candidate_members(snapshot)
                          if linked_paper and linked_paper.casefold() in
                          {member['paper_id'].casefold(), member['doi'].casefold(), member['title'].casefold()}), None)
    if linked_member:
        linked_paper = linked_member['paper_id']
    local_links = page_links(linked_paper, snapshot) if linked_paper else []
    with st.container():
        if local_links:
            local_facts = candidate_page_facts(linked_paper, snapshot)
            if linked_member:
                render_overlay_graph(st, linked_member, local_links, local_facts, snapshot)
            with st.expander('来源 PDF 与物理页', expanded=bool(linked_member)):
                for link in local_links:
                    page = link['physical_page']
                    if local_facts.get(page):
                        st.caption(f'第 {page} 页 · ' + ' / '.join(fact['claim'] for fact in local_facts[page][:2]))
                    st.button(f'查看 PDF 物理第 {page} 页', key=link['page_source'],
                              on_click=_open_source_pdf, args=(st, {'paper_id':linked_paper,
                              'page':page, 'pdf_sha256':link['pdf_sha256']}))
        if query and focus and not focus['pool'] and not local_links:
            st.info('当前筛选下没有匹配的已发布来源，可清除搜索返回总览。')
    focus_ids=focus['initial_sources'] if focus else []
    loaded=list(dict.fromkeys([*focus_ids[:22],*overview,*defect_sources]))[:26]
    pool=list(dict.fromkeys([*(focus['pool'] if focus else []),*defect_sources,*overview]))
    result={'pool':pool,'initial_sources':loaded,'papers':list(dict.fromkeys(focus.get('papers',[]) if focus else
                [adapter.sources[eid]['paper_id'] for eid in loaded])),
            'rejected_source_count':focus['rejected_source_count'] if focus else 0}
    if 'kg_loaded' not in st.session_state:st.session_state['kg_loaded']=result['initial_sources']
    else:st.session_state['kg_loaded']=list(dict.fromkeys([*loaded,*st.session_state['kg_loaded']]))[:80]
    focus_nodes=[*st.session_state.get('kg_focus',[]),*(focus.get('matched_entities',[]) if focus else [])]
    if evidence_view:
        graph=adapter.project(result,st.session_state['kg_loaded'],st.session_state.get('kg_unfolded',[]),
            node_types=types,relation_types=(effective_relation,) if effective_relation else (),
            max_nodes=node_budget,max_edges=edge_budget)
        if (not types or 'DefectMention' in types) and not effective_relation:
            graph=add_defect_mentions(graph,adapter)
        graph['view']='evidence'
        decorate(graph,query,focus_nodes)
    else:
        graph=project_research(adapter,result,st.session_state['kg_loaded'],query=query,focused=focus_nodes,
                               node_types=types,max_nodes=node_budget,max_edges=edge_budget)
    graph['context']=fingerprint
    graph['query_ms']=round((time.perf_counter()-started)*1000,2)
    if requested is not None:
        papers = len({adapter.sources[eid]['paper_id'] for eid in result['pool']})
    if not compact:header.markdown(f'<header class="tfc-graph-page"><div><h1>科研知识图谱</h1><p class="kg-subtitle">从科研实体查看原文关联和实验组证据</p></div><div class="kg-stats"><span><strong>{stats["graph_papers"]:,}</strong>收录文献</span><span><strong>{len(graph["nodes"])}</strong>当前视图节点</span><span><strong>{len(graph["edges"])}</strong>当前视图关系</span></div></header>',unsafe_allow_html=True)
    scope='原始关系及原文位置' if evidence_view else '同一来源的展示关联 · 机器抽取待核实'
    with st.container():
        st.markdown(f'<div class="kg-strip" data-tfc-graph-query><span>{escape(query) if query else "全图概览"} · {mode}</span>'
                    f'<span>{scope} · {len(graph["nodes"])} 节点 · {len(graph["edges"])} 关系</span></div>',unsafe_allow_html=True)
        if requested and evidence_view:
            st.caption(f'显示所选关系关联的 {len(requested)} 条来源。可重新搜索或清除搜索返回。')
        if effective_relation and not evidence_view:
            st.caption('已按底层关系筛选来源。在科研证据图谱中可查看原始关系。')
        if result['rejected_source_count']:
            st.warning(f"{result['rejected_source_count']} 条匹配来源未通过身份、SHA 或定位绑定检查。")
        if types and not graph['edges'] and graph.get('node_type_filtered_edges',0):
            st.info(f"当前筛选隐藏了 {graph['node_type_filtered_edges']} 条关系的端点。清除筛选可恢复所选视图。")
    if not graph['nodes']:
        if linked_member and local_links:
            return
        st.markdown('<div class="kg-empty"><h3>当前条件下没有可安全展示的关系</h3><p>请调整查询或筛选；不会使用演示节点或其他来源模式填充。</p></div>',unsafe_allow_html=True)
        return
    canvas,inspector=st.columns([2.25,1],gap='medium')
    from streamlit.components.v1 import declare_component
    component=declare_component('tfc_scientific_graph',path=str(Path(__file__).with_name('scientific_graph_component')))
    with canvas:
        event=component(graph={k:v for k,v in graph.items() if k in {'nodes','edges','view','version','highlight_ids','context'}},
            selected_id=(st.session_state.get('kg_relation_list') or st.session_state.get('kg_node_list') or '')
            if st.session_state.get('kg_inspector_selected') else '',
            key='kg_canvas_source_query_v2',default=None)
        with st.expander('图谱版本与数据边界'):
            st.caption(f'版本 {version} · 当前显示预算 {node_budget} 个节点和 {edge_budget} 条关系。'
                       f'另有 {graph["omitted_nodes"]} 个节点和 {graph["omitted_edges"]} 条关系未显示。')
            st.download_button('下载当前子图JSON（仅当前视图）',json.dumps(public_fields({key:graph[key] for key in ('nodes','edges','version','view')}),ensure_ascii=False,indent=2),file_name='scientific_graph_subgraph.json',mime='application/json')
    with inspector.container(key='kg_inspector'):
        _render_inspector(st,explorer,graph,event,view,adapter=adapter,result=result)


def _literature_detail(adapter,graph,selected):
    obj=graph['objects'][selected];sources=[]
    for eid in obj['evidence_ids'][:12]:
        c=adapter.source_card(eid);raw=adapter.sources[eid]
        sources.append({'evidence_id':eid,'paper_id':c['paper_id'],'title':c['title'],'doi':c['doi'],'page':c['pdf_page'],
            'section':raw.get('section'),'pdf_sha256':c['pdf_sha256'],'source_text_hash':raw['source_text_hash'],'source_text':c['quote'],
            'l2_status':c['l2_status'],'evidence_state':c.get('evidence_state'),'l3_eligible':False,'source_status':c['source_status'],
            'conditions':{**c['conditions'],'entities':c['entities'],'group_binding_status':raw.get('experiment_binding_status','UNRESOLVED_UNLESS_IN_SOURCE'),
                'machine_proposals_unverified':raw.get('model_proposed_conditions_unverified',[]),'linked_condition_evidence':adapter.condition_records(eid)},
            'source_location':raw.get('source_location'),'extraction_source':raw.get('extraction_source'),'model_interpretation_unverified':raw.get('model_interpretation_unverified')})
    props={'underlying_ids':obj['underlying_ids'],'evidence_ids':obj['evidence_ids'],'source_count':len(obj['evidence_ids'])}
    for key in ('paths','paper_ids','group_ids','relation_type'):
        if key in obj:
            props[key]=obj[key]
    props['nodes']=[adapter.graph.nodes[nid] for nid in obj['underlying_ids'] if nid in adapter.graph.nodes]
    return {'id':selected,'kind':obj['kind'],'label':obj['label'],'properties':props,'sources':sources}


def _open_source_pdf(st, source):
    """Apply navigation before canvas events can request another rerun."""
    st.session_state.update(
        page='library', unified_literature_query=source['paper_id'],
        unified_selected=source['paper_id'], formal_library_search_query=source['paper_id'],
        formal_library_detail_id=source['paper_id'], formal_library_page=1,
        graph_source_paper_id=source['paper_id'], graph_source_pdf_page=int(source['page']),
        graph_source_pdf_sha256=source['pdf_sha256'])
    from candidate_unified.web_session import enabled
    if enabled():
        st.query_params.from_dict(dict(workspace='library', paper=source['paper_id'],
                                       physical_page=str(source['page']), pdf_sha=source['pdf_sha256']))
    else:
        st.query_params['workspace'] = 'library'


def _render_inspector(st,explorer,graph,event,view,*,adapter=None,result=None):
    st.markdown('### 节点与证据')
    ids=graph['allowed_node_ids'];nodes={n['data']['id']:n['data'] for n in graph['nodes']};edges={e['data']['id']:e['data'] for e in graph['edges']}
    if isinstance(event,dict) and event.get('event_seq')!=st.session_state.get('kg_last_event'):
        if event.get('node_id') in nodes:
            st.session_state['kg_node_list']=event['node_id'];st.session_state.pop('kg_selected_relation',None);st.session_state['kg_relation_list']=''
            st.session_state['kg_inspector_selected']=True
        if event.get('relation_id') in edges:
            st.session_state['kg_selected_relation']=event['relation_id'];st.session_state['kg_relation_list']=event['relation_id']
            st.session_state['kg_inspector_selected']=True
        st.session_state['kg_last_event']=event.get('event_seq')
        if adapter and event.get('expand_id') in nodes:
            _expand_node(st,adapter,result,graph,event['expand_id'],1)
            st.session_state['kg_node_list']=event['expand_id']
            st.session_state['kg_relation_list']=''
            st.rerun()
    if st.session_state.get('kg_node_list') not in nodes:st.session_state.pop('kg_node_list',None)
    initial = next((nid for nid in graph.get('highlight_ids',[]) if nid in nodes),ids[0])
    def select_node():
        st.session_state['kg_inspector_selected']=True
        st.session_state['kg_relation_list']=''
    def select_relation():
        st.session_state['kg_inspector_selected']=True
    selected=st.selectbox('节点列表（键盘／无画布替代）',ids,index=ids.index(initial),
                          format_func=lambda nid:f"{nodes[nid]['display_kind']} · {nodes[nid]['label']}",key='kg_node_list',
                          on_change=select_node)
    st.session_state['kg_selected']=selected
    if st.session_state.get('kg_relation_list') not in ['',*edges]:st.session_state.pop('kg_relation_list',None)
    relation=st.selectbox('关系详情（亦可点击连线）',['',*edges],
                         format_func=lambda eid:'选择关系' if not eid else
                         f"{edges[eid]['label']} · {nodes[edges[eid]['source']]['label'][:20]}"
                         f"{' ↔ ' if edges[eid].get('indirect') else ' → '}{nodes[edges[eid]['target']]['label'][:20]}",
                         key='kg_relation_list',on_change=select_relation)
    st.session_state['kg_selected_relation']=relation
    if adapter:
        for depth, column in enumerate(st.columns(2),1):
            if column.button(f'展开 {depth} 跳',key=f'kg_expand_{depth}',use_container_width=True):
                _expand_node(st,adapter,result,graph,selected,depth)
                st.rerun()
    selected_object=relation or selected
    if adapter:detail=_literature_detail(adapter,graph,selected_object)
    elif relation:
        e=edges[relation];detail=explorer.details(e['source'],view=view);detail={**detail,'id':relation,'kind':'Relation','label':e['label'],'sources':[s for s in detail['sources'] if s['evidence_id']==e['evidence_id']],'properties':e}
    else:detail=explorer.details(selected,view=view)
    st.subheader(detail['label'])
    item=graph['objects'][selected_object]
    st.caption(f"{CATEGORIES.get(detail['kind'],('关系',''))[0]} · {detail['id']}")
    if not relation and item.get('original_label') and item['original_label']!=detail['label']:
        st.caption('原登记名称 · '+item['original_label'])
    if relation:
        st.write(nodes[edges[relation]['source']]['label']+' → '+nodes[edges[relation]['target']]['label']
                 if not edges[relation].get('indirect') else nodes[edges[relation]['source']]['label']+' · '+nodes[edges[relation]['target']]['label'])
        if edges[relation].get('indirect'):
            st.caption(f'同一来源展示关联 · {edges[relation]["paper_count"]} 篇论文 · '
                       f'{edges[relation]["group_count"]} 个实验组提及。支持数量指当前加载来源。')
            st.caption('路径经过同一原文证据。组别提及仍需逐组核验。')
        else:
            st.caption('按底层登记的类型和方向显示。')
    if graph['view']=='research' and item['evidence_ids']:
        st.button('查看科研证据图谱',on_click=_show_evidence,args=(st,item['evidence_ids']),
                  key='kg_to_evidence',use_container_width=True)
    with st.expander('真实节点属性／底层关系ID'):st.json(public_fields(detail['properties']))
    st.markdown('#### 来源与原文证据')
    if not detail['sources']:
        st.info('该文献或节点当前没有匹配的可靠来源关系，保留文献身份，不补造结论。');return
    source_index=st.selectbox('来源记录',range(len(detail['sources'])),format_func=lambda i:f"{i+1}. PDF p.{detail['sources'][i]['page']} · {detail['sources'][i]['section']}",key='kg_source_index_'+selected_object)
    source=detail['sources'][source_index]
    st.markdown(f"**{source['title']}**")
    from src.mentor_rights import permits
    if not permits(source['paper_id'], source['pdf_sha256']):
        st.caption(f"{source['paper_id']} · PDF 物理第 {source['page']} 页")
        if source.get('doi'):
            st.link_button('打开出版方原文', 'https://doi.org/' + quote(source['doi'], safe='/'))
        return
    if detail['kind'] == 'ExperimentGroup':
        bound = bound_group_conditions(selected, source)
        if bound:
            st.caption('下列机器候选已匹配当前实验组、论文、PDF 版本和物理页，仍待科学核实。')
            st.json(bound)
        else:
            st.info('暂无可核实的结构化字段。下方保留来源中的条件提及，组别归属待核实。')
    st.caption(f"{source['paper_id']} · {source['evidence_id']} · PDF页序 {source['page']} · {source['section']}")
    st.caption(f"PDF版本／SHA：{source['pdf_sha256']}")
    from src.evidence_state import render_state, authoritative_state
    state=source.get('evidence_state') or authoritative_state({
        'doc_id':source['evidence_id'],'paper_id':source['paper_id'],
        'file_hash_sha256':source['pdf_sha256'],'page_number':source['page'],
        'original_text':source['source_text']})
    render_state(st,state)
    st.caption('历史抽取状态（保留审计）：'+str(source['l2_status'])+'；独立于当前原文定位与实验组状态。')
    st.caption('来源属于统一文献知识库。独立科学认证单独记录。')
    if source['doi']:st.link_button('DOI来源','https://doi.org/'+quote(source['doi'],safe='/'))
    st.markdown(f'<blockquote class="kg-quote">{escape(source["source_text"])}</blockquote>',unsafe_allow_html=True)
    with st.expander('试验条件与来源标识'):
        st.json(public_fields(source['conditions']));st.json(public_fields({k:source.get(k) for k in ('paper_id','evidence_id','pdf_sha256','source_text_hash','source_location','extraction_source','l2_status','l3_eligible')}))
        if adapter and not source['conditions'].get('linked_condition_evidence'):st.caption('未找到PDF SHA、页码及原文均一致的ConditionEvidence记录，未按论文ID强行归并实验组或数值。')
        if source.get('model_interpretation_unverified'):st.caption('既有模型解释（未独立认证）：'+str(source['model_interpretation_unverified']))
    st.button('在文献库打开来源PDF', key='kg_source_'+source['evidence_id'],
              on_click=_open_source_pdf, args=(st, source))
