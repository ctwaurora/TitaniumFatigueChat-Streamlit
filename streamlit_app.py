"""Independent Community Cloud entry for the accepted rights-scoped snapshot."""
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import time
from zipfile import BadZipFile

import streamlit as st

from cloud_store import mount
from cloud_session import login_session
from cloud_planning import FIELDS, evidence_section, planned_steps, planning_prompt

ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='TitaniumFatigueChat',layout='wide')
st.markdown("""<style>
[data-testid=stSidebar]{background:#F0F1FC}
[data-testid=stMetric],div[data-testid=stVerticalBlockBorderWrapper]{background:white;border-radius:12px}
.tfc-loading{background:#fff;border:1px solid #D8DCE8;border-radius:12px;padding:18px;color:#329DB5}
.tfc-loading i{height:12px;display:block;margin:12px 0;border-radius:6px;background:linear-gradient(100deg,#edf0fa,#dce3f6,#edf0fa);
background-size:200% 100%;animation:tfc-shimmer 1.7s linear infinite}
@keyframes tfc-shimmer{to{background-position:-200% 0}}
@media(prefers-reduced-motion:reduce){.tfc-loading i{animation:none}}
</style>""",unsafe_allow_html=True)


def secret(key):
    val=os.environ.get(key)
    if not val:
        try:
            val=st.secrets.get(key)
        except (FileNotFoundError,KeyError):
            pass
    return str(val or '')


@st.cache_resource
def gate():
    from collections import deque
    import threading
    return deque(maxlen=120),{},threading.Lock()


def sign_in():
    password=secret('APP_PASSWORD')
    if len(password)<16:
        st.error('应用尚未配置独立访问密码。')
        st.stop()
    browser=login_session(
        data={
            'write':st.session_state.get('auth_write'),
            'clear':st.session_state.pop('auth_clear',False),
        },
        key='tfc_browser_login',
        default={'token':''},
        on_token_change=lambda:None,
    )
    if browser.token and browser.token==st.session_state.get('auth_write'):
        st.session_state.pop('auth_write',None)
    failures,sessions,lock=gate()
    token=st.session_state.get('auth_session') or browser.token
    if isinstance(token,str) and len(token)==43:
        with lock:
            expiry=sessions.get(hmac.digest(password.encode(),token.encode(),'sha256'),0)
        if expiry>time.monotonic():
            st.session_state['auth_session']=token
            return
    st.session_state.pop('auth_session',None)
    st.title('科研助手登录')
    with st.form('login',clear_on_submit=True):
        submitted=st.text_input('访问密码',type='password')
        go=st.form_submit_button('登录',type='primary')
    if go:
        with lock:
            now=time.monotonic()
            while failures and now-failures[0]>90:
                failures.popleft()
            if len(failures)>=12:
                st.error('尝试过于频繁，请稍后重试。')
                st.stop()
            if hmac.compare_digest(submitted.encode(),password.encode()):
                while sessions and (next(iter(sessions.values()))<=now or len(sessions)>=1024):
                    del sessions[next(iter(sessions))]
                token=secrets.token_urlsafe(32)
                sessions[hmac.digest(password.encode(),token.encode(),'sha256')]=now+8*3600
                st.session_state['auth_session']=token
                st.session_state['auth_write']=token
                st.rerun()
            failures.append(now)
        st.error('访问密码不正确。')
    st.stop()


def sign_out():
    _,sessions,lock=gate()
    token=st.session_state['auth_session']
    password=secret('APP_PASSWORD')
    with lock:
        sessions.pop(hmac.digest(password.encode(),token.encode(),'sha256'),None)
    st.session_state.clear()
    st.session_state['auth_clear']=True


def log_runtime(stage, started):
    try:
        import resource
    except ImportError:
        return
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    print(f'TFC Cloud {stage}: {time.perf_counter()-started:.2f}s, peak RSS {peak:.1f} MiB',flush=True)


@st.cache_resource(max_entries=1,show_spinner='正在核对云端文献快照…')
def get_store(index_url,index_sha,token):
    started=time.perf_counter()
    corpus=mount(index_url,index_sha,token)
    log_runtime('snapshot mounted',started)
    return corpus


def mount_error_detail(error):
    reason=str(error)
    if transport:=re.fullmatch(r'Private asset (api|download) HTTP ([1-5][0-9]{2}) \(([a-z-]+)\)',reason):
        endpoint='GitHub API' if transport[1]=='api' else '签名下载地址'
        category={
            'rate-limit':'请求限额', 'retry-later':'暂时限制', 'token-permissions':'令牌无权读取此工件',
            'bad-credentials':'令牌无效', 'signed-download-rejected':'签名未获接受', 'refused':'请求被拒绝',
        }.get(transport[3],'下载失败')
        return f'{endpoint} HTTP {transport[2]}，{category}'
    if status:=re.fullmatch(r'Private asset HTTP ([1-5][0-9]{2})',reason):
        return f'GitHub 工件读取返回 HTTP {status[1]}'
    return {
        'No RELEASE index URL configured':'缺少私有索引地址',
        'No RELEASE index digest configured':'缺少私有索引 SHA-256',
        'No RELEASE token configured':'缺少私有仓库读取令牌',
        'Bad private release asset identity':'索引或工件地址、哈希格式无效',
        'Bad private release asset size':'工件大小配置超出允许范围',
        'Unexpected private asset redirect':'下载重定向的来源未获准',
        'Private asset exceeds expected length':'工件下载超过预期大小',
        'Private asset size mismatch':'工件下载大小不匹配',
        'Private asset SHA mismatch':'GitHub 返回内容的 SHA-256 与锁定工件不同',
        'Unexpected cloud asset index version':'索引格式版本不匹配',
        'Unexpected core archive members':'核心工件成员清单不匹配',
        'Core data hash mismatch':'解包后数据的 SHA-256 不匹配',
        'Unrecognized scientific snapshot':'科研快照版本不匹配',
        'PDF policy / manifest mismatch':'PDF 权限清单不匹配',
    }.get(reason,type(error).__name__)


def render_pdf(paper,key,page=1):
    if paper.get('source_url'):
        st.link_button('打开出版方原文',paper['source_url'])
    if not paper['cloud_pdf']:
        st.info('本站提供已核对的书目信息及出版方入口。')
        return
    for i,license in enumerate(paper.get('licenses',[]),1):
        st.link_button('原件使用许可' + (f' {i}' if i>1 else ''),license)
    m=st.number_input('PDF 物理页',key='page_'+key,min_value=1,step=1,value=page)
    if st.button('预览 PDF',key='load_'+key):
        current=st.session_state.get('pdf_preview')
        if not current or current[0]!=paper['paper_id']:
            try:
                started=time.perf_counter()
                with st.spinner('正在获取并校验原始 PDF…'):
                    source_path=store.pdf_path(paper['paper_id'])
                log_runtime('PDF resolved',started)
            except Exception as exc:
                st.error(f'获取 PDF 失败（{type(exc).__name__}），可再次尝试。')
                return
        else:
            source_path=current[1]
        st.session_state['pdf_preview']=(paper['paper_id'],source_path)
    preview=st.session_state.get('pdf_preview')
    if preview and preview[0]==paper['paper_id']:
        import fitz
        source_path=preview[1]
        with fitz.open(source_path) as source:
            if m>len(source):
                st.warning(f'此版本共有 {len(source)} 个物理页。')
                return
            picture=source[m-1].get_pixmap(matrix=fitz.Matrix(1.12,1.12),alpha=False).tobytes('png')
        st.caption(f"PDF 物理第 {m} 页 · SHA-256 {paper['pdf_sha256']}")
        st.image(picture)
        st.download_button('下载原始 PDF',data=source_path.read_bytes,file_name=paper['paper_id']+'.pdf',
                           mime='application/pdf',key='pdf_'+key,on_click='ignore')


def render_graph():
    from streamlit.components.v1 import declare_component
    st.header('科研知识图谱')
    query=st.text_input('材料、工艺、论文题名、DOI 或 ID',value='Ti-6Al-4V')
    if not query.strip():
        return
    with st.spinner('正在查询图谱与物理页来源…'):
        nodes,edges=store.graph(query)
    if not nodes:
        st.info('当前查询未找到图谱节点。')
        return
    colors={'Paper':('文献','#627C9B'),'Evidence':('原文证据','#899AB5'),
            'ScientificClaim':('原文报告','#9B7299'),'Material':('材料','#427ACD'),
            'ManufacturingProcess':('制造工艺','#7C62C6'),'ExperimentGroup':('实验组','#BB7651'),
            'PostTreatment':('后处理','#E0924D'),'FatigueOutcome':('疲劳结果','#CA6DA2')}
    rendered=[]
    for n in nodes:
        display,color=colors.get(n['kind'],(n['kind'],'#548E57'))
        rendered.append({'data':{'id':n['id'],'label':n['label'],'full_label':n['label'],
           'kind':n['kind'],'display_kind':display,'color':color,'weight':40 if n['kind']=='Paper' else 22}})
    app=declare_component('tfc_cloud_graph',path=str(ROOT/'candidate_unified/scientific_graph_component'))
    app(graph=dict(nodes=rendered,edges=[{'data':{'id':str(i+1),'source':e['a'],'target':e['b'],
             'label':e['kind'],'relation_type':e['kind']}} for i,e in enumerate(edges)],
             view='evidence',version=store.manifest['accepted_commit'],context=query,highlight_ids=[]),
        selected_id='',key='cloud_kg',default=None)
    if edges:
        picks=list(range(len(edges)))
        n=st.selectbox('来源关系',picks,format_func=lambda i:f"{edges[i]['kind']} · {edges[i]['pid']} · 物理第 {edges[i]['page']} 页")
        edge=edges[n]
        render_pdf(store.papers[edge['pid']],'graph_'+str(n),edge['page'])


MODES={'科研问答':'根据材料、工艺、载荷和结果作直接回答，核对原始实验和转述。',
       '研究空白':'列出已比较的条件、当前语料中的证据缺口、需查反证和可验证边界。',
       '假设生成':'提出可证伪假设，逐一说明独立变量、控制条件、竞争解释和证伪判据。',
       '实验验证方案':'提出预注册式实验方案，说明对照与随机化、终点、重复性、分析及证伪。'}


def evidence_rows(records):
    rows=[]
    for i,source in enumerate(records,1):
        text=source['body'][:2200]
        rows.append(dict(citation_id='S'+str(i),doc_id=source['id'],paper_id=source['pid'],
                        title=source['title'],doi=store.papers.get(source['pid'],{}).get('doi'),
                        page_number=source['page'],file_hash_sha256=source['sha'],original_text=text,text=text,
                        context_excerpt=text,context_truncated=len(text)<len(source['body']),
                        _cloud_evidence=True,verify_request_citation=True,
                        experimental_conditions={},comparability={},source_location={'pdf_page':source['page']},
                        source_status='LITERATURE_SOURCE',l2_status='UNVERIFIED'))
    return rows


def resolve_evidence_pdf(row):
    paper_id=row['paper_id']
    pdf_sha=row['file_hash_sha256']
    upload=st.session_state.get('session_upload')
    if upload and upload['id']==paper_id and upload['sha']==pdf_sha and upload['permitted']:
        return upload['raw']
    paper=store.papers.get(paper_id)
    if paper and paper['cloud_full_text'] and paper['cloud_pdf'] and paper['pdf_sha256']==pdf_sha:
        try:
            return store.pdf_path(paper_id)
        except BadZipFile:
            return None
    return None


def render_qa():
    mode=st.radio('分析功能',tuple(MODES),horizontal=True)
    current=st.session_state.get('last_question','')
    with st.form('qa'):
        question=st.text_area('科研问题',value=current,max_chars=1600)
        submitted=st.form_submit_button('开始分析',type='primary')
    slot=st.empty()
    retry=False
    if st.session_state.get('answer_mode')==mode and st.session_state.get('answer_failed'):
        retry=st.button('重试本次问题',key='retry_qa')
    if (submitted or retry) and question.strip():
        started=time.perf_counter()
        st.session_state['last_question']=question
        st.session_state['answer_mode']=mode
        st.session_state.pop('answer',None)
        st.session_state['answer_failed']=False
        slot.markdown('<div class="tfc-loading" role="status">正在检索文献并生成回答…<i style="width:96%"></i><i style="width:78%"></i><i style="width:91%"></i><i style="width:58%"></i></div>',
                      unsafe_allow_html=True)
        try:
            records=store.search(question)
            upload=st.session_state.get('session_upload')
            if upload and upload['permitted'] and upload['id'].casefold() in question.casefold():
                requested=re.search(r'(?:第|page\s+)(\d+)',question)
                selected=int(requested[1]) if requested else 1
                if selected<=len(upload['pages']):
                    records=[dict(id=upload['id']+f':{selected}',pid=upload['id'],sha=upload['sha'],
                                  page=selected,title=upload['name'],body=upload['pages'][selected-1])]
            rows=evidence_rows(records)
            if not rows:
                st.session_state['answer']=('本次检索在获准全文层中未找到可核对的证据。',[],[],{})
            else:
                from src.deepseek_client import DeepSeekClient
                from src.qa_generation import generate
                is_plan=mode in FIELDS
                prompt=(planning_prompt(mode) if is_plan else MODES[mode]+' 每条引文附 [S编号]。')
                prompt+=' 严格区分未断下限、频率下降、断裂寿命、萌生与扩展。'
                outcome=generate(question,'hypothesis' if mode=='假设生成' else 'scientific_analysis',
                    rows,{'sources':[{'scope':{'experiment_group':None,'observations':[]}} for r in rows]},
                    prompt,DeepSeekClient,resolve_pdf=resolve_evidence_pdf,
                    evidence_section=evidence_section if is_plan else None)
                plan=planned_steps(mode,outcome.raw_answer) if is_plan and outcome.used else {}
                if outcome.failure or not outcome.executed or not outcome.used:
                    st.session_state['answer_failed']=True
                    answer='本次生成未形成通过引用核对的结论。可重试，或查看下方已按 PDF 物理页定位的原文。'
                else:
                    answer=outcome.answer
                    if is_plan and len(plan)<len(FIELDS[mode]):
                        st.session_state['answer_failed']=True
                        answer+='\n\n部分拟议内容未满足格式或证据边界要求，可重试。'
                st.session_state['answer']=(answer,rows,sorted(outcome.used),plan)
        except (OSError,ValueError,RuntimeError,KeyError) as exc:
            st.session_state['answer_failed']=True
            st.session_state['answer']=(f'分析未完成（{type(exc).__name__}）。可重试。',[],[],{})
        finally:
            slot.empty()
            log_runtime('analysis workflow',started)
    if st.session_state.get('answer_mode')==mode and (result:=st.session_state.get('answer')):
        st.markdown(result[0])
        if len(result)>3 and result[3]:
            st.subheader('拟议研究记录')
            st.caption('以下是待验证的研究建议。已核对的文献事实和实际引文列在同一回答中。')
            for label,text in result[3].items():
                st.markdown('**'+label+'**')
                st.text(text)
        if result[2]:
            st.caption('实际引用：'+'、'.join(result[2]))
        for row in result[1]:
            with st.expander(f"[{row['citation_id']}] {row['title']} · PDF 物理第 {row['page_number']} 页"):
                st.text(row['context_excerpt'])
                paper=store.papers.get(row['paper_id'])
                if paper:
                    render_pdf(paper,'qa_'+row['citation_id'],row['page_number'])


def render_upload():
    st.header('PDF 上传与会话检索')
    st.caption('文件保留在当前会话，可用于原文定位。清除会话后须重新上传。')
    uploaded=st.file_uploader('上传 PDF',type=['pdf'])
    permitted=st.checkbox('我有权将此 PDF 的必要片段送交当前科研问答模型')
    if uploaded and st.button('解析并加入本次会话'):
        import fitz
        raw=uploaded.getvalue()
        try:
            with fitz.open(stream=raw,filetype='pdf') as source:
                if source.is_encrypted or len(source)>240:
                    raise ValueError('Unsupported document')
                pages=[p.get_text()[:12000] for p in source]
            if not any(p.strip() for p in pages):
                raise ValueError('No machine-readable text')
            sha=hashlib.sha256(raw).hexdigest()
            st.session_state['session_upload']=dict(id='SESSION-'+sha[:12],sha=sha,name=uploaded.name,
                pages=pages,permitted=permitted,raw=raw)
        except (RuntimeError,ValueError):
            st.error('该 PDF 未能解析为可检索文本。')
    if entry:=st.session_state.get('session_upload'):
        st.caption(f"{entry['name']} · {len(entry['pages'])} 个物理页 · {entry['id']}")
        text=st.text_input('查找会话原文')
        matches=[(i,p) for i,p in enumerate(entry['pages'],1) if text and text.casefold() in p.casefold()]
        for page, excerpt in matches[:8]:
            with st.expander(f'物理第 {page} 页'):
                st.text(excerpt[:2400])


def render_formulas():
    st.header('文献公式与理论模型')
    from src.mechanics_cloud_models import THEORY
    with st.expander('基础理论模型参考'):
        for title,formula,scope in THEORY:
            st.markdown('**'+title+'**')
            st.latex(formula)
            st.caption(scope)
    query=st.text_input('搜索文献公式',value='fatigue')
    if query.strip():
        for row in store.search(query,layer='formula',limit=10):
            with st.expander(f"{row['title']} · 物理第 {row['page']} 页"):
                st.text(row['body'][:1600])
                render_pdf(store.papers[row['pid']],'formula_'+row['id'],row['page'])


sign_in()
try:
    store=get_store(secret('TFC_CLOUD_INDEX_URL'),secret('TFC_CLOUD_INDEX_SHA256'),
                    secret('TFC_PRIVATE_RAG_BEARER_TOKEN'))
except (OSError,ValueError,RuntimeError,KeyError) as exc:
    detail=mount_error_detail(exc)
    print('TFC Cloud snapshot rejected: '+detail,flush=True)
    st.error(f'云端文献资产未完成校验（{detail}）。')
    st.stop()

with st.sidebar:
    st.title('TitaniumFatigueChat')
    counts=store.manifest['counts']
    for label,key in [('文献总数','papers'),('DeepSeek 完整审读','paper_read'),('历史全页阅读','paper_historical'),
                      ('获准全文 RAG','paper_full_text'),('获准证据图谱','paper_graph'),('可访问完整 PDF','paper_pdf')]:
        st.metric(label,counts[key])
    view=st.radio('工作区',('智能分析','文献库','知识图谱','公式与理论模型','会话上传'))
    st.button('退出登录',on_click=sign_out)
    st.caption('当前云端快照 '+store.manifest['accepted_commit'][:7])

if view=='文献库':
    st.header('统一文献知识库')
    q=st.text_input('标题、DOI 或文献 ID').strip().casefold()
    options=[p for p,row in store.papers.items() if q in (p+' '+row['title']+' '+str(row.get('doi') or '')).casefold()]
    st.caption(f'匹配 {len(options)} 篇')
    if options:
        p=st.selectbox('文献',options,format_func=lambda i:store.papers[i]['title'])
        paper=store.papers[p]
        st.subheader(paper['title'])
        st.caption(f"{p} · {paper.get('doi') or '未核实 DOI'} · {paper['review']}")
        render_pdf(paper,'library')
elif view=='知识图谱':
    render_graph()
elif view=='公式与理论模型':
    render_formulas()
elif view=='会话上传':
    render_upload()
else:
    render_qa()
