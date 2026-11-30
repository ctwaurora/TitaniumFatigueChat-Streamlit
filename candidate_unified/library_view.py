"""Read-only presentation of the existing published library and graph records."""
import re
from urllib.parse import quote

from src.mentor_rights import enabled as mentor_enabled, permits
from src.serving_generation import pinned_read


_LOCAL_PATH = re.compile(r'(?:[A-Za-z]:[\\/]|\\\\[^\\\s]+\\|file://|/(?:Users|home|mnt|private|tmp)/)', re.I)


def public_fields(value):
    if isinstance(value, dict):
        return {key: public_fields(item) for key, item in value.items()
                if not any(word in key.casefold() for word in ('path', 'directory', 'secret', 'password', 'api_key', 'token'))}
    if isinstance(value, (list, tuple)):
        return [public_fields(item) for item in value]
    if isinstance(value, str) and _LOCAL_PATH.search(value):
        return '服务端文件位置已隐藏'
    return value


@pinned_read
def published_pdf_path(base_dir, paper_id, digest=None):
    from candidate_unified.disk_graph import get_adapter
    from src.pdf_storage import verified_pdf_path
    from src.library_page_overlay import candidate_members

    adapter = get_adapter(base_dir)
    for member in candidate_members(adapter.snapshot):
        sha = member['file_hash_sha256']
        if paper_id == member['paper_id'] and (digest is None or digest == sha) and permits(paper_id,sha,pdf=True):
            return verified_pdf_path(member['source_pdf_path'],sha,base_dir)

    row = adapter.papers[paper_id]
    for version in row["versions"]:
        sha = version["sha256"]
        if (not version.get("identity_conflict") and (digest is None or sha == digest)
                and permits(paper_id, sha, pdf=True)):
            try:
                return verified_pdf_path(version["path"], sha, base_dir)
            except (OSError, ValueError):
                continue
    raise ValueError("PDF_VERSION_UNAVAILABLE")


@pinned_read
def render_unified_library(st, base_dir):
    from candidate_unified.disk_graph import get_adapter
    from src.scientific_graph.literature import membership_snapshot
    from src.library_page_overlay import candidate_members
    from scientific_graph_page import _open_source_pdf

    st.subheader('统一文献知识库')
    query = st.text_input('统一搜索标题、DOI或稳定ID', key='unified_literature_query').strip().casefold()
    with st.spinner('正在查询文献与版本…'):
        papers = get_adapter(base_dir).papers
        local = candidate_members(membership_snapshot(base_dir)['signature'])
        eligible = [row for row in local if query in ' '.join((row['title'],row['doi'],row['paper_id'])).casefold()]
        rows = [row for row in papers.values() if row['graph_paper'] and row['rag_status'] != 'NOT_INDEXED'
                and query in ' '.join(str(row.get(key) or '') for key in ('title', 'doi', 'paper_id', 'identity_aliases')).casefold()]
    if rows or eligible:
        st.caption(f'匹配 {len({row["paper_id"] for row in [*rows,*eligible]})} 篇')
    if eligible:
        label = '新增已验收文献' if mentor_enabled() else '本地隔离补入文献'
        with st.expander(f'{label} {len(eligible)} 篇',expanded=bool(query)):
            for item in eligible:
                pid = item['paper_id']
                st.write(item['title'])
                st.caption(' · '.join(filter(None,(pid,item['doi'],'已完成全文审读'))))
                if item.get('source_url'):
                    st.link_button('出版方原文',item['source_url'])
                if permits(pid,item['file_hash_sha256'],pdf=True):
                    st.button('查看原文',key='owner_source_'+pid,on_click=_open_source_pdf,
                              args=(st,{'paper_id':pid,'page':1,'pdf_sha256':item['file_hash_sha256']}))
                if st.button('查看页级图谱证据',key='owner_graph_'+pid):
                    st.session_state.update(page='knowledge_graph',kg_query=pid,kg_paper_filter=pid)
                    st.query_params['workspace']='graph'
                    st.rerun()
    if not rows:
        if not eligible:
            from src.mentor_rights import excluded_additions
            sources = [row for row in excluded_additions() if query and query in
                       ' '.join(row[key] for key in ('title','paper_id','doi')).casefold()] if mentor_enabled() else []
            if sources:
                for item in sources:
                    st.info(f"{item['title']} · 本机已验收，导师版全文权限待核。{item['rationale']}")
                    st.link_button('打开出版方原文', item['source_url'])
            else:
                st.info('当前发布版本中没有匹配文献。')
        return
    st.dataframe([{'文献ID': row['paper_id'], '标题': row['title'], '审读记录': row['reading_status']} for row in rows], hide_index=True)
    pid = st.selectbox('选择文献查看原文、阅读成果和图谱', [row['paper_id'] for row in rows], format_func=lambda key: papers[key]['title'])
    paper=papers[pid]
    with st.container(border=True):
        st.markdown(f"#### {paper['title']}")
        st.caption(f"{pid} · {paper['reading_status']}")
        if paper.get('doi'):
            st.link_button('DOI 来源','https://doi.org/'+quote(paper['doi'],safe='/'))
        elif mentor_enabled():
            from src.mentor_rights import policy
            if source_url:=policy().get(pid,{}).get('source_url'):
                st.link_button('已核对的出版方或机构来源',source_url)
        with st.expander('文献版本与登记信息'):
            st.json(public_fields({k:paper[k] for k in ('paper_id','title','doi','reading_status','versions')}))
    versions=[v['sha256'] for v in paper['versions'] if v.get('file_available') and v.get('sha256')
              and not v.get('identity_conflict') and permits(pid, v['sha256'], pdf=True)]
    if versions:
        digest=st.selectbox('PDF 版本（SHA-256）',versions,key='library_version_'+pid)
        st.button('查看整篇原文',on_click=_open_source_pdf,args=(st,{'paper_id':pid,'page':1,'pdf_sha256':digest}))
    elif mentor_enabled():
        st.info('此版本提供出版方来源。')
        from src.mentor_rights import policy
        if source_url:=policy().get(pid,{}).get('source_url'):
            st.link_button('打开出版方原文',source_url)
    else:
        st.info('暂无可核对的 PDF 版本。')
    if st.button('查看此论文的来源图谱'):
        st.session_state.update(page='knowledge_graph',kg_query=pid,kg_paper_filter=pid)
        st.query_params['workspace']='graph';st.rerun()


def bound_group_conditions(selected, source):
    """Filter source-located condition records by their explicit experiment group."""
    result = []
    for record in source['conditions'].get('linked_condition_evidence', ()):
        group = record.get('group_id') or record.get('experiment_group_id')
        paper = record.get('canonical_paper_id') or record.get('paper_id')
        digest = record.get('source_hash') or record.get('pdf_sha256')
        page = record.get('page_number') or record.get('physical_page')
        if group == selected and paper == source['paper_id'] and digest == source['pdf_sha256'] and str(page) == str(source['page']):
            result.append(public_fields(record))
    return result
