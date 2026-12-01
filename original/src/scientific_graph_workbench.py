"""Streamlit research workbench. Rendering/search are read-only; QA is explicit."""
from __future__ import annotations
import hashlib
import json
import re
import time
from datetime import datetime
from html import escape
from pathlib import Path

from src.scientific_graph.workbench_adapter import get_adapter,KIND_LABELS,RELATION_LABELS,MAX_NODES,MAX_EDGES

COMPONENT_DIR=Path(__file__).with_name('scientific_graph_component')
EXAMPLE='Ti-6Al-4V不同表面处理下的疲劳结果，在应力比和试验温度不同的情况下能否直接比较？'
INPUT_KEYS=['wb_question','wb_raw_nodes','wb_only_answer','wb_node_types','wb_relation_types']+[
    'wb_filter_'+k for k in ['material','process','fatigue','ratio','test_temperature','heat_temperature','year','paper_id','scope']]
LOGO='<svg width="24" height="24" viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M12 3v5M5 15v-4h14v4M12 11v4" stroke="currentColor" stroke-width="1.6"/><rect x="9" y="2" width="6" height="5" rx="1.5" stroke="currentColor" stroke-width="1.6"/><rect x="2" y="16" width="6" height="5" rx="1.5" stroke="currentColor" stroke-width="1.6"/><rect x="9" y="16" width="6" height="5" rx="1.5" stroke="currentColor" stroke-width="1.6"/><rect x="16" y="16" width="6" height="5" rx="1.5" stroke="currentColor" stroke-width="1.6"/></svg>'

def chip(text,kind=''):return f'<span class="wb-chip {kind}">{escape(str(text))}</span>'
def signature(question,ids,version):return hashlib.sha256(json.dumps([question,sorted(ids),version],ensure_ascii=False).encode()).hexdigest()

def reset(st):
    for k in list(st.session_state):
        if k.startswith('wb_'):st.session_state.pop(k,None)
    for k in ['kg_query','kg_paper_filter']:st.session_state.pop(k,None)
    st.session_state['wb_reset_generation']=str(time.time_ns())
    for key in ['graph_q','graph_f','graph_s','graph_e']:st.query_params.pop(key,None)

def clear_filters(st):
    for name in ['material','process','fatigue','ratio','test_temperature','heat_temperature','year','paper_id']:
        st.session_state['wb_filter_'+name]=''
    st.session_state['wb_filter_scope']='Formal与扩展'
    st.session_state.pop('kg_paper_filter',None);st.session_state.pop('wb_inherited_paper',None)

def _select_step(st,index):
    st.session_state['wb_step']=index
    st.session_state['wb_scroll_nonce']=time.time_ns()

def _request_search(st):
    st.session_state['wb_search_requested']=True
    st.session_state['wb_only_answer']=False
    st.session_state.pop('kg_paper_filter',None);st.session_state.pop('wb_inherited_paper',None)

def _go_library(st):
    st.session_state['page']='library';st.query_params['workspace']='library'

def _go_classic(st):
    st.session_state['wb_classic']=True

def _graph_changed(st,widget_key,display,query_key,version):
    event=st.session_state.get(widget_key)
    if not isinstance(event,dict) or st.session_state.get('wb_active_query_key')!=query_key:return
    if event.get('graph_version')!=version or event.get('query_key')!=query_key:return
    st.session_state['wb_graph_ready']=bool(event.get('graph_ready'))
    if event.get('event_seq')==st.session_state.get('wb_last_event'):return
    st.session_state['wb_last_event']=event.get('event_seq')
    if event.get('clear_selection'):
        st.session_state.update(wb_selected='',wb_details_open=False)
        st.query_params.pop('graph_s',None);st.query_params.pop('graph_e',None)
        return
    selected=event.get('node_id') or event.get('edge_id')
    if selected in display['objects']:
        st.session_state.update(wb_selected=selected,wb_details_open=True)
        st.query_params['graph_s']=selected
        st.query_params['graph_e']=','.join(display['objects'][selected]['evidence_ids'][:4])

def _source_chips(card):
    parts=[chip(card['source_status'],'purple' if card['source_status']!='Formal' else ''),chip('机器抽取／未独立认证','warn')]
    if card['l2_status']=='UNRESOLVED':parts.append(chip('UNRESOLVED · 待核','error'))
    for kind in ['Material','ManufacturingProcess','PostTreatment','SurfaceState','FatigueRegime']:
        for value in sorted(card['entities'].get(kind,[]))[:3]:parts.append(chip(value))
    c=card['conditions'];parts.append(chip('R提及：'+(' / '.join(c['R提及']) or '未报告')))
    parts.append(chip('试验温度：'+(' / '.join(c['试验温度']) or '未报告／角色未知')))
    return ''.join(parts)

def _show_pdf(st,adapter,eid):
    card=adapter.source_card(eid)
    @st.dialog('原文与PDF页序',width='large')
    def dialog():
        st.markdown('**'+card['title']+'**')
        try:
            path=adapter.explorer.pdf_source(card['paper_id'],card['pdf_sha256'])
            import fitz
            with fitz.open(path) as doc:
                total=len(doc);page=int(card['pdf_page'])
                if not 1<=page<=total:raise ValueError('来源页序超出当前PDF范围')
                st.caption(f'PDF页序 {page} / {total} · 印刷页码未核实 · 来源定位已核对，非科学认证')
                st.download_button('打开／下载完整PDF',path.read_bytes(),file_name=path.name,mime='application/pdf',key='wb_dialog_download')
                st.image(doc[page-1].get_pixmap(matrix=fitz.Matrix(1.3,1.3)).tobytes('png'),caption=f'实际PDF第{page}页原文预览',width='stretch')
                st.caption('这里直接渲染所标PDF页；下载后的阅读器请按上方PDF页序定位，不保证第三方阅读器自动跳页。')
        except (OSError,ValueError,RuntimeError,KeyError) as exc:st.error('原文暂不可访问：'+str(exc))
    dialog()

def _show_reading(st,adapter,eid):
    card=adapter.source_card(eid)
    @st.dialog('已有阅读成果',width='large')
    def dialog():
        st.markdown('**'+card['title']+'**');st.caption('阅读状态：'+card['reading_status'])
        found=False
        for label,key in [('Paper Card','paper_cards'),('DeepRead记录','deepread')]:
            for i,name in enumerate(dict.fromkeys(card[key])):
                path=Path(name)
                if not path.is_file():continue
                found=True
                st.download_button(label,path.read_bytes(),file_name=path.name,key=f'wb_read_{key}_{i}')
                if path.suffix=='.md':
                    with st.expander('查看'+label,expanded=label=='Paper Card'):st.markdown(path.read_text(encoding='utf-8-sig'),unsafe_allow_html=False)
        if not found:st.warning('当前登记未提供可访问的独立阅读成果文件。不会重新调用全文阅读。')
    dialog()

def _details(st,adapter,display):
    selected=st.session_state.get('wb_selected','');obj=display['objects'].get(selected)
    if not obj:return
    with st.container(key='wb-inspector'):
        with st.expander('节点／关系详情',expanded=st.session_state.get('wb_details_open',True)):
            st.markdown('### '+KIND_LABELS.get(obj['kind'],'关系' if obj['kind']=='Relation' else obj['kind']))
            st.markdown('**'+obj['label']+'**',unsafe_allow_html=False);st.caption('稳定展示ID：'+obj['id'])
            st.markdown(chip('机器抽取／未独立认证','warn'),unsafe_allow_html=True)
            if obj['kind']=='Relation':
                st.write('关系含义：'+obj['label']+'；只表示底层登记的关系，不表示已证明因果。')
                st.caption('原始关系类型：'+obj['relation_type'])
            if obj['kind'] in {'SourceGroup','ReportGroup'}:
                st.info(f'这是展示聚合，保留 {len(obj["evidence_ids"])} 个底层Evidence ID；可点击“展开关联”查看细节，不构成新科学结论。')
            with st.expander('全部底层实体／关系ID及Evidence ID'):
                st.json({'underlying_ids':obj['underlying_ids'],'evidence_ids':obj['evidence_ids']})
            if not obj['evidence_ids']:st.caption('此文献／实体节点暂无当前筛选下的来源片段；不补造关系。')
            for eid in obj['evidence_ids'][:4]:
                card=adapter.source_card(eid)
                st.markdown(f'**{card["title"]}**',unsafe_allow_html=False)
                st.markdown(_source_chips(card),unsafe_allow_html=True)
                st.caption(f'{card["paper_id"]} · PDF页序{card["pdf_page"]} · SHA256 {card["pdf_sha256"]}')
                st.caption('实验组／试样组：'+('、'.join(card['conditions']['实验组提及'])+'（提及，归属未独立核实）' if card['conditions']['实验组提及'] else '未报告／归属未核实'))
                if card['l2_status']=='UNRESOLVED':st.error('UNRESOLVED：数值或归属问题尚未解决，不能作为确定结论。')
                st.markdown('<blockquote class="wb-quote wb-detail-quote">'+escape(card['quote'])+'</blockquote>',unsafe_allow_html=True)
                if st.button('查看此来源原文',key='wb_detail_pdf_'+eid):_show_pdf(st,adapter,eid)
            if len(obj['evidence_ids'])>4:st.caption(f'当前预览4条；全部 {len(obj["evidence_ids"])} 条ID已在上方保留，可按页展开。')

def _answer(st,adapter):
    with st.container(key='wb-answer'):
        st.markdown('### 科研回答')
        selected=st.session_state.get('wb_selected_sources',[])
        st.caption(f'已选择 {len(selected)} 条来源。只在点击下方按钮后调用DeepSeek；浏览、筛选和拖动不调用模型。')
        question=st.session_state.get('wb_question','').strip()
        fingerprint=signature(question,selected,adapter.version)
        if len(selected)>8:st.warning('一次请选择最多8条来源，以保留完整条件和引用预算。')
        clicked=st.button('基于所选证据生成回答',key='wb_generate_answer',type='primary',disabled=not question or not 1<=len(selected)<=8)
        if clicked:
            prior=st.session_state.get('wb_answer')
            if prior and prior['fingerprint']==fingerprint and prior['status']=='COMPLETE':
                st.info('当前问题和来源已有回答，直接复用；未重复调用模型。')
            else:
                started=time.perf_counter();st.session_state['wb_answer_error']=''
                try:
                    from src.smart_search import run_smart_search
                    with st.spinner('正在基于所选原文生成回答；不会重新全文阅读…'):
                        response=run_smart_search(question,base_dir=adapter.root,use_llm=True,selected_source_ids=selected,selected_graph_version=adapter.version)
                    diagnostics=response.get('diagnostics',{});analysis=response.get('research_result',{}).get('read_completed_analysis','')
                    quality=diagnostics.get('read_completed_analysis_quality') or {}
                    status='COMPLETE' if diagnostics.get('llm_executed') and analysis and quality.get('passed') else 'FAILED'
                    st.session_state['wb_answer']={'response':response,'question':question,'fingerprint':fingerprint,'source_ids':list(selected),
                        'status':status,'elapsed_seconds':round(time.perf_counter()-started,2),'version':adapter.version}
                    # Existing answer/subgraph route gets the real result only.
                    st.session_state['smart_search_result']=response
                    st.session_state['answer']=response.get('answer','')
                    if status=='FAILED':st.session_state['wb_answer_error']=diagnostics.get('llm_error') or '回答或引用校验未通过；没有将失败结果标为已完成。'
                    st.rerun()
                except Exception as exc:
                    st.session_state['wb_answer_error']=str(exc)
                    st.session_state['wb_answer']={'status':'FAILED','fingerprint':fingerprint,'response':{},'question':question,'source_ids':list(selected),'version':adapter.version,'elapsed_seconds':round(time.perf_counter()-started,2)}
        record=st.session_state.get('wb_answer')
        if not record:
            st.markdown('<div class="wb-selection">尚未生成科研回答。先检索并选择有来源片段，再主动生成；未认证文献也可进行有归因的原文分析。</div>',unsafe_allow_html=True);return
        if record['fingerprint']!=fingerprint:st.warning('问题或所选来源已改变。下方保留上次回答及其真实来源，不代表当前选择的回答。')
        if record['status']=='FAILED':
            st.error(st.session_state.get('wb_answer_error') or '请求失败，请核对配置、来源和引用状态后重试。')
            diag=record.get('response',{}).get('diagnostics',{})
            st.write('校验问题：'+('；'.join((diag.get('read_completed_analysis_quality') or {}).get('failures',[])) or diag.get('llm_error') or '详见本次记录'))
            st.caption(f'耗时 {record["elapsed_seconds"]} s · 实际token {(diag.get("llm_usage") or {}).get("total_tokens","服务端未返回")}；失败不授予认证。')
            st.download_button('下载本次回答记录',json.dumps(record,ensure_ascii=False,default=str,indent=2),file_name='tfc_answer_record.json',mime='application/json',key='wb_download_answer')
            return
        response=record['response'];research=response.get('research_result',{});diag=response.get('diagnostics',{})
        analysis=research.get('read_completed_analysis','')
        from src.scientific_graph.explorer import qa_evidence_context
        context=qa_evidence_context(response,analysis)
        st.session_state['wb_answer_cited_ids']=sorted(context['cited'])
        st.markdown(chip('回答已生成 · 引用校验通过','ok')+chip('非独立科学认证','warn'),unsafe_allow_html=True)
        st.markdown('**回答与适用范围**');st.markdown(analysis,unsafe_allow_html=False)
        a,b=st.columns(2)
        with a:
            st.markdown('**试验条件可比性**')
            states={s.get('comparability',{}).get('status','INSUFFICIENT_CONDITIONS') for s in research.get('read_completed_sources',[])}
            st.write(' / '.join(sorted(states)))
            st.caption('未完成实验组、R值、温度角色和工艺绑定时，不跨试验池化或按数值直接排序。')
        with b:
            st.markdown('**不确定性及缺失信息**')
            st.write('机器抽取／未独立认证；未报告条件和存在冲突的来源保持原状态。')
            st.caption(f'原文上下文 {len(research.get("read_completed_sources",[]))} 条；正文明确引用图谱来源 {len(context["cited"])} 条。')
        with st.expander('支持来源、引用与实际调用'):
            for source in research.get('read_completed_sources',[]):st.caption(f'{source["doc_id"]} · {source["paper_id"]} · PDF页序{source["page_number"]} · {source["source_status"]}')
            st.caption(f'耗时 {record["elapsed_seconds"]} s · 实际token {(diag.get("llm_usage") or {}).get("total_tokens","服务端未返回")}')
        st.download_button('下载本次回答记录',json.dumps(record,ensure_ascii=False,default=str,indent=2),file_name='tfc_answer_record.json',mime='application/json',key='wb_download_answer')

def _evidence_cards(st,adapter,result,display,narrow):
    with st.container(key='wb-evidence-area'):
        st.markdown('### 来源证据')
        st.caption('同一结构展示Formal和扩展文献。来源定位与机器抽取状态不等于科学认证。')
        ids=list(dict.fromkeys([*display['evidence_ids'],*st.session_state.get('wb_loaded_sources',[])]))
        offset=st.session_state.get('wb_evidence_page',0);size=4 if narrow else 6
        if offset>=len(ids):offset=0
        visible=ids[offset:offset+size]
        if not visible:st.info('当前没有匹配的有来源片段；文献节点仍可查看，不补造实验关系。');return
        for start in range(0,len(visible),1 if narrow else 2):
            cols=st.columns(1 if narrow else 2,gap='medium')
            for col,eid in zip(cols,visible[start:start+(1 if narrow else 2)]):
                with col,st.container(key='wb-source-card-'+eid):
                    card=adapter.source_card(eid)
                    selected=st.session_state.get('wb_selected_sources',[])
                    checked=st.checkbox('用于本次来源分析',value=eid in selected,key='wb_pick_'+eid,
                        disabled=card['l2_status']=='UNRESOLVED' or not card['source_available'])
                    if checked and eid not in selected:selected.append(eid)
                    if not checked and eid in selected:selected.remove(eid)
                    st.session_state['wb_selected_sources']=selected
                    st.markdown('<div class="wb-evidence-title">'+escape(card['title'])+'</div>',unsafe_allow_html=True)
                    st.markdown('<div class="wb-meta">'+escape(card['year'] or '年份未核实')+' · '+escape(card['authors'][:130])+'</div>',unsafe_allow_html=True)
                    st.markdown(_source_chips(card),unsafe_allow_html=True)
                    if card['l2_status']=='UNRESOLVED':st.warning('归属或数值待核，仅供浏览，不能用于确定结论。')
                    st.markdown('<blockquote class="wb-quote">'+escape(card['quote'])+'</blockquote>',unsafe_allow_html=True)
                    st.caption(f'PDF页序 {card["pdf_page"]} · 阅读：{card["reading_status"]}')
                    st.markdown('<div class="wb-source-id">'+escape(eid)+'</div>',unsafe_allow_html=True)
                    c1,c2=st.columns(2)
                    if c1.button('查看原文',key='wb_pdf_'+eid,use_container_width=True):_show_pdf(st,adapter,eid)
                    if c2.button('查看阅读成果',key='wb_read_'+eid,use_container_width=True):_show_reading(st,adapter,eid)
                    if st.button('在图谱定位',key='wb_locate_'+eid,use_container_width=True):
                        target=next((nid for nid,obj in display['objects'].items() if obj['kind']!='Relation' and eid in obj['evidence_ids'] and obj['kind'] in {'Evidence','SourceGroup'}),None)
                        if target:
                            st.session_state.update(wb_selected=target,wb_details_open=True,wb_step=2,wb_locate_nonce=time.time_ns(),wb_scroll_nonce=time.time_ns())
                            st.query_params['graph_s']=target;st.query_params['graph_e']=eid;st.rerun()
                        else:st.warning('当前节点／关系筛选未展示这条来源。请清除图谱类型筛选后再定位。')
        c1,c2,c3=st.columns([1,2,1])
        if c1.button('上一页来源',disabled=offset==0,key='wb_prev'):st.session_state['wb_evidence_page']=max(0,offset-size);st.rerun()
        c2.caption(f'当前展示 {offset+1}–{min(offset+size,len(ids))} / {len(ids)} 条已载入来源')
        if c3.button('下一页来源',disabled=offset+size>=len(ids),key='wb_next'):st.session_state['wb_evidence_page']=offset+size;st.rerun()

def render_workbench(st,base_dir):
    from streamlit.components.v1 import declare_component
    st.markdown('<style>'+ (COMPONENT_DIR/'workbench.css').read_text(encoding='utf-8')+'</style><div class="tfc-workbench"></div>',unsafe_allow_html=True)
    component=declare_component('tfc_scientific_graph',path=str(COMPONENT_DIR))
    try:
        with st.spinner('正在读取当前文献图谱快照…'):adapter=get_adapter(Path(base_dir))
    except (OSError,ValueError,KeyError,RuntimeError) as exc:
        st.error('当前图谱来源不可用：'+str(exc));st.info('未请求重建、未调用模型。请检查当前发布版本和来源访问权限。');return
    viewport=declare_component('tfc_workbench_viewport',path=str(COMPONENT_DIR))(mode='viewport',
        scroll_to=['wb-results','wb-evidence-area','wb-graph-card','wb-answer'][st.session_state.get('wb_step',2)],
        scroll_nonce=st.session_state.get('wb_scroll_nonce',0),key='wb_viewport',default={}) or {}
    narrow=int(viewport.get('width') or 1440)<900
    state=st.session_state
    # Streamlit cleans up widget keys when another page is rendered. Keep a
    # separate session-only view snapshot so returning preserves user inputs.
    for key,value in state.get('wb_preserved_inputs',{}).items():state.setdefault(key,value)
    state.setdefault('wb_step',2);state.setdefault('wb_selected_sources',[])
    with st.container(key='wb-brandbar'):
        brand,version,reset_col,settings=st.columns([5,3,1.3,1.2],vertical_alignment='center')
        brand.markdown('<div class="wb-brand"><span class="wb-logo">'+LOGO+'</span><div><strong>TitaniumFatigueChat</strong><small>钛合金疲劳科研助手</small></div></div>',unsafe_allow_html=True)
        stamp=datetime.fromtimestamp((adapter.explorer.directory/'graph_manifest.json').stat().st_mtime).strftime('%Y-%m-%d %H:%M')
        version.markdown('<div class="wb-index"><b>当前索引 '+escape(adapter.version[-16:])+'</b><br>更新于 '+stamp+' · 快照可读</div>',unsafe_allow_html=True)
        reset_col.button('重置查询',on_click=reset,args=(st,),key='wb_reset',use_container_width=True)
        with settings.popover('显示设置',use_container_width=True):
            st.caption('当前完整版本：'+adapter.version)
            st.checkbox('显示原始片段节点',key='wb_raw_nodes',help='仅展开当前载入的来源，仍受80节点／150关系上限保护。')
            st.checkbox('仅显示本次回答正文引用',key='wb_only_answer',disabled=not state.get('wb_answer_cited_ids'))
            st.button('打开独立认证／历史图谱',key='wb_legacy',on_click=_go_classic,args=(st,))
            st.button('返回文献库',key='wb_back',on_click=_go_library,args=(st,))
    with st.container(key='wb-flow'):
        cols=st.columns(4,gap='medium');search=state.get('wb_result');answer=state.get('wb_answer')
        answer_current=bool(answer and answer.get('fingerprint')==signature(state.get('wb_question','').strip(),state.get('wb_selected_sources',[]),adapter.version))
        done=[bool(search),bool(search and search['initial_sources']),bool(state.get('wb_graph_ready')),bool(answer_current and answer['status']=='COMPLETE')]
        labels=['文献检索','条件与证据','图谱关联','科研回答']
        for i,(col,label) in enumerate(zip(cols,labels)):
            with col,st.container(key=f'wb-step-{i}'):
                current='wb-current' if state['wb_step']==i else '';status=['已检索','来源已定位','局部图已载入','回答已生成'][i] if done[i] else '待操作'
                if i==3 and answer and answer['status']=='FAILED':status='生成失败'
                st.markdown(f'<div class="wb-step-state {current}"><span class="wb-step-number">0{i+1}</span><span class="{"wb-done" if done[i] else ""}">{status}</span></div>',unsafe_allow_html=True)
                st.button(label,key=f'wb_nav_{i}',use_container_width=True,on_click=_select_step,args=(st,i))
                st.caption(['标题／DOI／稳定ID','原文与条件归属','局部关系与来源','按所选证据生成'][i])
    st.markdown('<div class="wb-eyebrow">RESEARCH WORKSPACE</div><div class="wb-section-title"><h1>科研知识图谱</h1><span>检索文献，核对条件，回到原文。</span></div>',unsafe_allow_html=True)
    inherited=state.get('kg_paper_filter','')
    options=adapter.options()
    restore=False
    if not state.get('wb_restore_checked'):
        state['wb_restore_checked']=True
        try:
            saved=json.loads(st.query_params.get('graph_f','{}'))
            valid={'material':options['materials'],'process':options['processes'],'fatigue':options['fatigue'],'ratio':options['ratios'],
                'test_temperature':options['test_temperatures'],'heat_temperature':options['heat_temperatures'],
                'year':options['years'],'paper_id':list(adapter.papers),'scope':['Formal与扩展','仅Formal']}
            for k,values in valid.items():
                if saved.get(k) in values:state['wb_filter_'+k]=saved[k]
            state['wb_question']=str(st.query_params.get('graph_q',''))[:2000]
            restore=bool(state['wb_question'] or any(saved.get(k) for k in valid if k!='scope'))
            state['wb_selected']=str(st.query_params.get('graph_s',''))[:200]
            state['wb_restore_evidence']=str(st.query_params.get('graph_e','')).split(',')[:4]
        except (ValueError,TypeError):pass
    inherit=bool(inherited in adapter.papers and state.get('wb_inherited_paper')!=inherited)
    if inherit:state['wb_filter_paper_id']=inherited;state['wb_inherited_paper']=inherited
    with st.container(key='wb-layout'):
        left,right=st.columns([1,3.2],gap='large')
        with left,st.container(key='wb-filters'),st.expander('研究问题与条件',expanded=not narrow):
            st.text_area('科研问题',key='wb_question',height=120,placeholder=EXAMPLE,max_chars=2000)
            st.caption('输入示例：'+EXAMPLE)
            fields=[('material','材料牌号',options['materials']),('process','制造／热处理／表面工艺',options['processes']),
                    ('fatigue','疲劳类型',options['fatigue']),('ratio','应力比 R（原文提及）',options['ratios'])]
            for field,label,values in fields:st.selectbox(label,['']+values,key='wb_filter_'+field,format_func=lambda v:v or '不限',disabled=not values)
            st.caption('R和工艺按同一来源片段筛选；提及不代表实验组归属已核实。')
            with st.expander('温度与文献条件',expanded=False):
                for field,label,values in [('test_temperature','试验温度（已有角色字段）',options['test_temperatures']),('heat_temperature','热处理温度（已有角色字段）',options['heat_temperatures'])]:
                    st.selectbox(label,['']+values,key='wb_filter_'+field,format_func=lambda v:v or '不限',disabled=not values)
                    if not values:st.caption('暂无可用于此角色筛选的字段；未知温度不会补成试验或热处理温度。')
                st.caption('存在机器候选角色时仍未独立认证，不作为力学可比性的自动确认。')
                st.selectbox('登记年份',['']+options['years'],key='wb_filter_year',format_func=lambda v:v or '不限')
                if 'wb_filter_paper_id' not in state:state['wb_filter_paper_id']=state.get('kg_paper_filter','') if state.get('kg_paper_filter','') in adapter.papers else ''
                st.selectbox('限定文献',['']+sorted(adapter.papers),key='wb_filter_paper_id',format_func=lambda p:adapter.papers[p]['title'] if p else '不限')
            st.selectbox('文献范围',['Formal与扩展','仅Formal'],key='wb_filter_scope')
            st.caption('Formal是文献级身份，不等于科学事实已认证。')
            st.button('检索文献与证据',type='primary',key='wb_search',use_container_width=True,on_click=_request_search,args=(st,))
            st.button('清除筛选',on_click=clear_filters,args=(st,),key='wb_clear',use_container_width=True)
        filters={k:state.get('wb_filter_'+k,'') for k in ['material','process','fatigue','ratio','test_temperature','heat_temperature','year','paper_id','scope']}
        state['wb_preserved_inputs']={key:state[key] for key in INPUT_KEYS if key in state}
        run=state.get('wb_search_requested',False)
        if run or inherit or restore:
            q=state.get('wb_question','').strip()
            if not q and not any(filters.get(k) for k in filters if k!='scope'):
                state['wb_search_requested']=False;st.warning('请输入问题、文献身份或至少一个科研筛选条件。')
            else:
                try:
                    with st.spinner('正在检索当前文献与有来源片段…'):
                        result=adapter.search(filters['paper_id'] if inherit else q or filters['paper_id'],filters)
                    restored=[eid for eid in state.get('wb_restore_evidence',[]) if eid in result['pool']] if restore else []
                    selected=state.get('wb_selected','') if restore else ''
                    unfolded=[eid for eid in restored if selected in {'EVIDENCE:'+eid,'CLAIM:'+eid}]
                    state.update(wb_result=result,wb_loaded_sources=list(dict.fromkeys(result['initial_sources']+restored)),wb_unfolded=unfolded,wb_selected=selected,wb_evidence_page=0,
                        wb_graph_ready=False,wb_selected_sources=[eid for eid in result['initial_sources'] if adapter.sources[eid]['l2_status']!='UNRESOLVED'][:2])
                    for key in list(state):
                        if key.startswith('wb_pick_'):state.pop(key,None)
                    state['wb_search_error']=''
                    state['wb_search_requested']=False
                    st.query_params['workspace']='graph';st.query_params['graph_q']=q;st.query_params['graph_f']=json.dumps(filters,ensure_ascii=False)
                    if not restore:
                        st.query_params.pop('graph_s',None);st.query_params.pop('graph_e',None)
                    st.rerun()
                except Exception as exc:state['wb_search_error']=str(exc);state['wb_search_requested']=False
        with right:
            search_error_slot=st.empty()
            if state.get('wb_search_error'):search_error_slot.error('检索失败：'+state['wb_search_error'])
            result=state.get('wb_result')
            if not result:
                with st.container(key='wb-graph-card'):
                    st.markdown('### 局部关系图')
                    st.markdown('<div class="wb-empty">'+LOGO+'<h3>从一个问题或一篇文献开始</h3><p>左侧输入研究问题，或选择文献与条件。只载入相关局部关系；不会预载全库节点，也不会自动调用DeepSeek。</p></div>',unsafe_allow_html=True)
                _answer(st,adapter);return
            if result['version']!=adapter.version:st.warning('图谱版本已变化，请重新检索以使用当前版本；上次回答不会自动重算。');return
            filter_notice_slot=st.empty()
            if result['filters']!=filters:filter_notice_slot.caption('筛选条件已修改，点击“检索文献与证据”后应用。')
            st.caption(f'当前找到 {len(result["papers"])} 篇文献 · {result["matched_source_count"]} 条来源片段 · {result["diagnostics"]["mode"]}')
            identity_notice=st.empty()
            if result['diagnostics'].get('identity_excluded_by_filters'):identity_notice.info('这篇文献存在于当前库中，但已被本次文献范围／条件筛选排除。可以清除筛选或选择Formal与扩展。')
            with st.container(key='wb-results'),st.expander('匹配文献',expanded=state['wb_step']==0):
                st.dataframe([{'文献ID':pid,'标题':adapter.papers[pid]['title'],'来源':'Formal' if adapter.papers[pid]['formal'] else '扩展已读','阅读状态':adapter.papers[pid]['reading_status']} for pid in result['papers'][:30]],hide_index=True)
                if len(result['papers'])>30:st.caption(f'仅列出前30篇；另有{len(result["papers"])-30}篇可通过限定文献筛选查看。')
            loaded=state.get('wb_loaded_sources',[])[:80]
            if state.get('wb_only_answer'):loaded=[eid for eid in loaded if eid in state.get('wb_answer_cited_ids',[])]
            unfolded=loaded if state.get('wb_raw_nodes') else state.get('wb_unfolded',[])
            display=adapter.project(result,loaded,unfolded,node_types=state.get('wb_node_types',[]),relation_types=state.get('wb_relation_types',[]))
            with st.container(key='wb-graph-card'):
                st.markdown('### 局部关系图')
                st.markdown(chip('机器抽取／未独立认证','warn')+chip(f'{len(display["nodes"])}节点 · {len(display["edges"])}关系'),unsafe_allow_html=True)
                with st.popover('图谱类型筛选'):
                    st.multiselect('节点类型',list(KIND_LABELS),format_func=lambda k:KIND_LABELS[k],key='wb_node_types')
                    types=sorted({e['relation_type'] for e in adapter.graph.edges if e['relation_type']!='HAS_VERSION'})
                    st.multiselect('实际关系类型',types,format_func=lambda k:RELATION_LABELS.get(k,k),key='wb_relation_types')
                if not display['nodes']:
                    st.info('当前条件下没有可展示的局部节点。请调整筛选；不会填充演示节点。')
                else:
                    query_key=signature(result['query'],[json.dumps(result['filters'],sort_keys=True)],adapter.version)+state.get('wb_reset_generation','')
                    payload={k:display[k] for k in ['nodes','edges','view','version']}
                    canvas_key='wb_canvas_'+query_key[:24]
                    state['wb_active_query_key']=query_key
                    component(graph=payload,query_key=query_key,selected_id=state.get('wb_selected',''),
                        locate_nonce=state.get('wb_locate_nonce',0),key=canvas_key,default=None,
                        on_change=lambda:_graph_changed(st,canvas_key,display,query_key,adapter.version))
                    st.caption(f'展示上限 {MAX_NODES}节点／{MAX_EDGES}关系；另有 {display["unloaded_sources"]} 条来源细节未载入。版本与来源节点默认折叠，不增加科学结论。')
                    if display['omitted_nodes'] or display['omitted_edges']:st.warning(f'达到显示上限：另有{display["omitted_nodes"]}个节点、{display["omitted_edges"]}条关系未展示。请缩小条件或分批展开。')
                    items=list(display['objects'])
                    st.selectbox('选择节点或关系（键盘替代）',['']+items,key='wb_keyboard_selection',format_func=lambda k:(KIND_LABELS.get(display['objects'][k]['kind'],'关系')+' · '+display['objects'][k]['label'][:100]) if k in display['objects'] else '未选择')
                    keyboard=state.get('wb_keyboard_selection')
                    if keyboard in display['objects'] and keyboard!=state.get('wb_previous_keyboard'):
                        state['wb_selected']=keyboard;state['wb_previous_keyboard']=keyboard;state['wb_details_open']=True;state['wb_locate_nonce']=time.time_ns()
                        st.query_params['graph_s']=keyboard;st.query_params['graph_e']=','.join(display['objects'][keyboard]['evidence_ids'][:4]);st.rerun()
                    a,b=st.columns([1,3])
                    if a.button('展开关联',key='wb_expand',disabled=state.get('wb_selected') not in display['objects'],use_container_width=True):
                        item=display['objects'][state['wb_selected']]
                        new,unfolded,remaining=adapter.expand(result,display,state['wb_selected'],state.get('wb_loaded_sources',[]),state.get('wb_unfolded',[]))
                        selected=state['wb_selected']
                        if item['kind'] in {'SourceGroup','ReportGroup'}:
                            eid=next((eid for eid in item['evidence_ids'] if eid in unfolded),None)
                            if eid:selected=('EVIDENCE:' if item['kind']=='SourceGroup' else 'CLAIM:')+eid
                        state.update(wb_loaded_sources=new,wb_unfolded=unfolded,wb_expand_remaining=remaining,wb_selected=selected)
                        st.query_params['graph_s']=selected;st.query_params['graph_e']=','.join(item['evidence_ids'][:4]);st.rerun()
                    b.caption('按需展开已有一跳关联；共享材料不代表不同论文实验组可直接比较。')
                    if state.get('wb_expand_remaining'):st.caption(f'此对象还有 {state["wb_expand_remaining"]} 条关联来源未展开。')
            _details(st,adapter,display)
            _evidence_cards(st,adapter,result,display,narrow)
            _answer(st,adapter)
