"""Streamlit graph browser; no model calls and no graph/publication writes."""
from __future__ import annotations
import base64
from html import escape
import json
from pathlib import Path
from urllib.parse import quote

from src.scientific_graph.explorer import GraphExplorer, qa_evidence_context


PAGE_CSS = """<style>
.stApp:has(.tfc-graph-page) .stMainBlockContainer{max-width:1600px;padding:3.5rem 2rem 3rem}
.stApp:has(.tfc-graph-page) [data-testid="stSidebar"]{min-width:260px!important;max-width:260px!important}
.stApp:has(.tfc-graph-page) [data-testid="stSidebar"] h1{font-size:17px!important;letter-spacing:-.6px;white-space:nowrap}
.stApp:has(.tfc-graph-page) button[kind="primary"],.stApp:has(.tfc-graph-page) [data-testid="stBaseButton-primaryFormSubmit"]{background:#6154b6!important;border-color:#6154b6!important}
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


def render_pdf_source(st, *, paper_id, page, base_dir):
    try:
        from src.scientific_graph.literature_view import LiteratureExplorer
        try:path = LiteratureExplorer(base_dir,graph={},sources={}).pdf_source(paper_id,st.session_state.get('graph_source_pdf_sha256'))
        except (ValueError,OSError):
            if st.session_state.get('graph_source_pdf_sha256'):raise
            path = GraphExplorer(base_dir).pdf_source(paper_id)
        page = max(1, int(page))
        st.caption(f'原文：{paper_id} · PDF第{page}页；已校验来源PDF的SHA。')
        pdf_bytes = path.read_bytes()
        st.download_button('下载此来源PDF', data=pdf_bytes, file_name=path.name,
                           mime='application/pdf', key=f'graph_pdf_download_{paper_id}_{page}')
        preview_key=(paper_id,st.session_state.get('graph_source_pdf_sha256'),page)
        if st.button('在页面内打开原文PDF', key=f'graph_pdf_open_{paper_id}_{page}'):
            st.session_state['graph_pdf_preview']=preview_key
        if st.session_state.get('graph_pdf_preview')==preview_key:
            import fitz
            with fitz.open(path) as pdf:
                if page>len(pdf):raise ValueError('PDF_PAGE_OUT_OF_RANGE')
                image=pdf[page-1].get_pixmap(matrix=fitz.Matrix(1.25,1.25)).tobytes('png')
            st.image(image,output_format="PNG",caption=f'实际原文 · PDF页序 {page}（非论文印刷页码）',use_container_width=True)
            with st.expander('完整PDF查看器（第三方阅读器跳页能力可能不同）'):
                from streamlit.components.v1 import html
                encoded=base64.b64encode(pdf_bytes).decode('ascii')
                html(f'<iframe title="来源PDF第{page}页" src="data:application/pdf;base64,{encoded}#page={page}" width="100%" height="650" style="border:0"></iframe>',height=660)
    except (ValueError, OSError, RuntimeError) as exc:
        st.warning(f'原文暂不可用：{exc}。没有使用历史失效路径或替代PDF。')


GRAPH_MODES = ('全部知识图谱', '当前问题相关知识图谱')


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


def _mode_changed(st):
    st.session_state['_kg_saved_mode']=st.session_state['kg_graph_mode']
    st.session_state['kg_focus']=[]
    for key in ['kg_selected','kg_selected_relation','kg_node_list','kg_relation_list','kg_last_event','kg_filter_fingerprint']:
        st.session_state.pop(key,None)


def render_scientific_graph_page(st, *, base_dir):
    import time
    from src.scientific_graph.workbench_adapter import get_adapter, KIND_LABELS
    from src.scientific_graph.literature_view import current_literature_counts

    st.markdown(PAGE_CSS, unsafe_allow_html=True)
    if st.session_state.pop('kg_open_qa', False):
        st.session_state['kg_graph_mode'] = GRAPH_MODES[1]
        st.session_state.pop('kg_question_query', None)
        for key in ('kg_paper_filter', 'kg_material', 'kg_process', 'kg_ratio', 'kg_temperature', 'kg_types'):
            st.session_state.pop(key, None)
    elif st.session_state.pop('kg_open_paper', False):
        st.session_state['kg_graph_mode'] = GRAPH_MODES[0]
    elif st.session_state.get('kg_graph_mode') not in GRAPH_MODES:
        saved = st.session_state.get('_kg_saved_mode')
        st.session_state['kg_graph_mode'] = saved if saved in GRAPH_MODES else GRAPH_MODES[0]
    selected = st.radio('图谱范围', GRAPH_MODES, key='kg_graph_mode', horizontal=True,
                        on_change=_mode_changed, args=(st,))
    st.session_state['_kg_saved_mode'] = selected
    question_mode = selected == GRAPH_MODES[1]
    try:
        adapter = get_adapter(base_dir)
        explorer = adapter.explorer
        stats = current_literature_counts(base_dir)
        version = adapter.version
        if stats['graph_version'] != version:
            raise ValueError('GRAPH_VERSION_CHANGED_DURING_QUERY_REFRESH_REQUIRED')
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        st.error(f'现有图谱无法安全读取：{exc}')
        return
    kinds = sorted(set(KIND_LABELS) - {'ContentVersion'})
    header = st.empty()
    view = 'literature'
    papers = stats['graph_papers']
    st.caption(f"统一文献图谱版本 {version} · 生产快照 {stats['current_production_snapshot']} · 待同步文献 {stats['pending_graph_papers']}")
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
    with st.form('graph_query_form',border=False):
        search,submit,filters=st.columns([6,1,1])
        query=search.text_input('输入研究问题' if question_mode else '搜索材料、工艺、论文或科学实体',
                                value='' if question_mode else 'Ti-6Al-4V',
                                key='kg_question_query' if question_mode else 'kg_query', max_chars=300)
        submit.form_submit_button('搜索',type='primary',use_container_width=True)
        with filters.popover('筛选',use_container_width=True):
            material=st.selectbox('材料',['']+explorer.choices('Material'),key='kg_material')
            process=st.selectbox('制造工艺',['']+explorer.choices('ManufacturingProcess'),key='kg_process')
            paper_filter=st.text_input('文献ID筛选（可留空）',key='kg_paper_filter')
            ratio=st.text_input('应力比 R（可留空）',key='kg_ratio')
            temperature=st.text_input('温度 °C（可留空）',key='kg_temperature')
            types=st.multiselect('节点类型（空为全部）',kinds,key='kg_types')
            st.caption('温度仅筛选原文提及，不能将工艺温度认作试验温度。实验组归属及缺失条件保留原状态。')
            st.form_submit_button('应用筛选',use_container_width=True)
    conditions={}
    try:
        if ratio.strip():conditions['R_ratio']=float(ratio)
        if temperature.strip():conditions['temperature']=float(temperature)
    except ValueError:st.error('应力比与温度请输入数值。');return
    requested = None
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
    fingerprint=json.dumps([query,selected,version,material,process,paper_filter,conditions,types,
                            sorted(requested) if requested is not None else None],sort_keys=True)
    if st.session_state.get('kg_filter_fingerprint')!=fingerprint:
        st.session_state['kg_focus']=[]
        for key in ['kg_selected','kg_selected_relation','kg_node_list','kg_relation_list','kg_last_event','kg_loaded','kg_unfolded']:
            st.session_state.pop(key,None)
        st.session_state['kg_filter_fingerprint']=fingerprint
    started=time.perf_counter();node_budget=min(80,35+15*len(st.session_state.get('kg_focus',[])));edge_budget=min(150,node_budget*2)
    result=adapter.query_graph('' if requested is not None else query,material=material,process=process,conditions=conditions,paper_id=paper_filter.strip(),evidence_ids=requested,focus_ids=st.session_state.get('kg_focus',[]))
    if 'kg_loaded' not in st.session_state:st.session_state['kg_loaded']=result['initial_sources']
    graph=adapter.project(result,st.session_state['kg_loaded'],st.session_state.get('kg_unfolded',[]),node_types=types,max_nodes=node_budget,max_edges=edge_budget)
    graph['query_ms']=round((time.perf_counter()-started)*1000,2)
    if requested is not None:
        papers = len({adapter.sources[eid]['paper_id'] for eid in result['pool']})
    header.markdown(f'<header class="tfc-graph-page"><div><div class="kg-eyebrow">RESEARCH / EVIDENCE EXPLORER</div><h1>科研知识图谱</h1><p class="kg-subtitle">{escape(selected)} · 关联来自已登记原文，不代表因果证明。</p></div><div class="kg-stats"><span><strong>{papers:,}</strong>本模式来源论文</span><span><strong>{len(graph["nodes"])}</strong>当前子图节点</span><span><strong>{len(graph["edges"])}</strong>当前子图关系</span></div></header>',unsafe_allow_html=True)
    st.markdown(f'<div class="kg-strip"><span class="kg-badge candidate">机器抽取／未独立认证</span><span>{len(graph["nodes"])} 节点 · {len(graph["edges"])} 关系 / {graph["query_ms"]} ms</span></div>',unsafe_allow_html=True)
    st.caption(f"当前上限 {node_budget}节点／{edge_budget}关系；本批未显示 {graph['omitted_nodes']}节点、{graph['omitted_edges']}关系；另有 {graph['unloaded_sources']}条匹配来源尚未展开。展示聚合保留全部底层Evidence ID。")
    if result['rejected_source_count']:st.warning(f"{result['rejected_source_count']}条匹配来源因身份、SHA或定位绑定未通过而未用于本次关系展示。")
    if types and not graph['edges'] and graph.get('node_type_filtered_edges',0):st.warning(f"当前节点类型筛选移除了{graph['node_type_filtered_edges']}条关系的端点。清除节点类型筛选可查看有来源关联；不会补造连线。")
    if not graph['nodes']:
        st.markdown('<div class="kg-empty"><h3>当前条件下没有可安全展示的关系</h3><p>请调整查询或筛选；不会使用演示节点或其他来源模式填充。</p></div>',unsafe_allow_html=True)
        return
    canvas,inspector=st.columns([2.25,1],gap='medium')
    from streamlit.components.v1 import declare_component
    component=declare_component('tfc_scientific_graph',path=str(Path(__file__).with_name('scientific_graph_component')))
    with canvas:
        event=component(graph={k:v for k,v in graph.items() if k in {'nodes','edges','view','version'}},selected_id=st.session_state.get('kg_relation_list') or st.session_state.get('kg_node_list') or st.session_state.get('kg_selected',''),key='kg_canvas_source_query_v2',default=None)
        with st.expander('图谱版本与数据边界'):
            st.caption(f'当前来源模式：{selected}；版本 {version}。显示上限80节点／150关系；页码核对不等于科学认证。')
            st.download_button('下载当前子图JSON（仅当前视图）',json.dumps(graph,ensure_ascii=False,indent=2),file_name='scientific_graph_subgraph.json',mime='application/json')
    with inspector.container(key='kg_inspector'):
        _render_inspector(st,explorer,graph,event,view,adapter=adapter,result=result)


def _literature_detail(adapter,graph,selected):
    obj=graph['objects'][selected];sources=[]
    for eid in obj['evidence_ids'][:12]:
        c=adapter.source_card(eid);raw=adapter.sources[eid]
        sources.append({'evidence_id':eid,'paper_id':c['paper_id'],'title':c['title'],'doi':c['doi'],'page':c['pdf_page'],
            'section':raw.get('section'),'pdf_sha256':c['pdf_sha256'],'source_text_hash':raw['source_text_hash'],'source_text':c['quote'],
            'l2_status':c['l2_status'],'l3_eligible':False,'source_status':c['source_status'],
            'conditions':{**c['conditions'],'entities':c['entities'],'group_binding_status':raw.get('experiment_binding_status','UNRESOLVED_UNLESS_IN_SOURCE'),
                'machine_proposals_unverified':raw.get('model_proposed_conditions_unverified',[]),'linked_condition_evidence':adapter.condition_records(eid)},
            'source_location':raw.get('source_location'),'extraction_source':raw.get('extraction_source'),'model_interpretation_unverified':raw.get('model_interpretation_unverified')})
    props={'underlying_ids':obj['underlying_ids'],'evidence_ids':obj['evidence_ids'],'source_count':len(obj['evidence_ids'])}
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
    st.query_params['workspace'] = 'library'


def _render_inspector(st,explorer,graph,event,view,*,adapter=None,result=None):
    st.markdown('### 节点与证据')
    ids=graph['allowed_node_ids'];nodes={n['data']['id']:n['data'] for n in graph['nodes']};edges={e['data']['id']:e['data'] for e in graph['edges']}
    if isinstance(event,dict) and event.get('event_seq')!=st.session_state.get('kg_last_event'):
        if event.get('node_id') in nodes:
            st.session_state['kg_node_list']=event['node_id'];st.session_state.pop('kg_selected_relation',None);st.session_state['kg_relation_list']=''
        if event.get('relation_id') in edges:
            st.session_state['kg_selected_relation']=event['relation_id'];st.session_state['kg_relation_list']=event['relation_id']
        st.session_state['kg_last_event']=event.get('event_seq')
        if event.get('node_id') in nodes or event.get('relation_id') in edges:st.rerun()
    if st.session_state.get('kg_node_list') not in nodes:st.session_state.pop('kg_node_list',None)
    selected=st.selectbox('节点列表（键盘／无画布替代）',ids,index=ids.index(st.session_state['kg_selected']) if st.session_state.get('kg_selected') in ids else 0,format_func=lambda nid:f"{nodes[nid]['kind']} · {nodes[nid]['label']}",key='kg_node_list')
    st.session_state['kg_selected']=selected
    if st.session_state.get('kg_relation_list') not in ['',*edges]:st.session_state.pop('kg_relation_list',None)
    relation=st.selectbox('关系详情（亦可点击连线）',['',*edges],format_func=lambda eid:'选择关系' if not eid else f"{edges[eid]['label']} · {nodes[edges[eid]['source']]['label'][:22]} → {nodes[edges[eid]['target']]['label'][:22]}",key='kg_relation_list')
    st.session_state['kg_selected_relation']=relation
    if st.button('展开此节点邻域',disabled=len(st.session_state.get('kg_focus',[]))>=8):
        if adapter:
            loaded,unfolded,_=adapter.expand(result,graph,selected,st.session_state['kg_loaded'],st.session_state.get('kg_unfolded',[]))
            st.session_state.update(kg_loaded=loaded,kg_unfolded=unfolded)
        st.session_state['kg_focus']=list(dict.fromkeys(st.session_state.get('kg_focus',[])+[selected]));st.rerun()
    selected_object=relation or selected
    if adapter:detail=_literature_detail(adapter,graph,selected_object)
    elif relation:
        e=edges[relation];detail=explorer.details(e['source'],view=view);detail={**detail,'id':relation,'kind':'Relation','label':e['label'],'sources':[s for s in detail['sources'] if s['evidence_id']==e['evidence_id']],'properties':e}
    else:detail=explorer.details(selected,view=view)
    st.subheader(detail['label']);st.caption(f"{detail['kind']} · {detail['id']}")
    if relation:st.caption('关系含义按原登记类型显示；“提及／来源支持”不表示因果效应。')
    with st.expander('真实节点属性／底层关系ID'):st.json(detail['properties'])
    st.markdown('#### 来源与原文证据')
    if not detail['sources']:
        st.info('该文献或节点当前没有匹配的可靠来源关系，保留文献身份，不补造结论。');return
    source_index=st.selectbox('来源记录',range(len(detail['sources'])),format_func=lambda i:f"{i+1}. PDF p.{detail['sources'][i]['page']} · {detail['sources'][i]['section']}",key='kg_source_index_'+selected_object)
    source=detail['sources'][source_index]
    st.markdown(f"**{source['title']}**")
    st.caption(f"{source['paper_id']} · {source['evidence_id']} · PDF页序 {source['page']} · {source['section']}")
    st.caption(f"PDF版本／SHA：{source['pdf_sha256']}")
    if view!='verified':st.warning(f"机器抽取／未独立认证 · {source['l2_status']}。原文定位校验不等于科学认证。")
    if any(token in str(source) for token in ['UNRESOLVED','TABLE_REVIEW_REQUIRED']):st.warning('存在未解决的条件／实验组归属或表格问题。以下只展示原文，不将不确定数值归属作为已确认事实。')
    st.caption('来源属于统一文献知识库。独立科学认证单独记录。')
    if source['doi']:st.link_button('DOI来源','https://doi.org/'+quote(source['doi'],safe='/'))
    st.markdown(f'<blockquote class="kg-quote">{escape(source["source_text"])}</blockquote>',unsafe_allow_html=True)
    with st.expander('试验条件与来源标识'):
        st.json(source['conditions']);st.json({k:source.get(k) for k in ('paper_id','evidence_id','pdf_sha256','source_text_hash','source_location','extraction_source','l2_status','l3_eligible')})
        if adapter and not source['conditions'].get('linked_condition_evidence'):st.caption('未找到PDF SHA、页码及原文均一致的ConditionEvidence记录，未按论文ID强行归并实验组或数值。')
        if source.get('model_interpretation_unverified'):st.caption('既有模型解释（未独立认证）：'+str(source['model_interpretation_unverified']))
    st.button('在文献库打开来源PDF', key='kg_source_'+source['evidence_id'],
              on_click=_open_source_pdf, args=(st, source))
