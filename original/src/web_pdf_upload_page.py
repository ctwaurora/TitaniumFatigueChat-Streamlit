"""Library controls for the persistent PDF handoff."""
from pathlib import Path

from src import web_pdf_uploads as uploads
from src.read_completed_rag import read, root


def render_uploads(st, base):
    base = Path(base)
    with st.expander('上传PDF并自动阅读'):
        st.caption('通过首页身份与领域核验后，后台使用 DeepSeek 阅读。阅读、RAG 和图谱分别更新。')
        with st.form('web_pdf_upload_form', clear_on_submit=True):
            files = st.file_uploader('选择一篇或多篇 PDF', type=['pdf'], accept_multiple_files=True,
                                     max_upload_size=uploads.MAX_BYTES // (1024 * 1024))
            submitted = st.form_submit_button('提交后台处理', type='primary')
        if submitted:
            if not files:
                st.warning('请选择 PDF。')
            for file in files:
                try:
                    with st.spinner('正在核对上传文件并登记任务…'):
                        receipt = uploads.submit(base, file.name, file.getvalue())
                    if receipt.get('duplicate_uploads'):
                        st.info(f"{file.name} · 相同 SHA 已登记，沿用原任务。")
                    else:
                        st.success(f"{file.name} · 已加入后台队列。")
                except (OSError, RuntimeError, ValueError) as exc:
                    st.error(f'{file.name} · {exc}')
        try:
            uploads.ensure_worker(base)
        except (OSError, RuntimeError) as exc:
            st.warning(f'后台任务已保存，启动失败：{exc}')
        jobs = sorted(uploads.tasks(base), key=lambda row: row['created'], reverse=True)
        if not jobs:
            return
        st.button('刷新上传任务')
        queue = read(root(base) / 'incremental_queue.json')
        heartbeat = read(root(base) / 'worker_heartbeat.json')
        from src.scientific_graph.literature import active, membership_snapshot, readjl
        snapshot = membership_snapshot(base)
        release = Path(snapshot['extension_release'])
        members = {(row['paper_id'], row['version_id']) for row in
                   read(release / 'inventory.json').get('members', [])}
        members.update((row['document_id'], row['sha256']) for row in snapshot['formal_rows'])
        graph_directory = active(base)
        graph_rows = {row['paper_id']: row for row in
                      (readjl(graph_directory / 'unified_rows.jsonl') if graph_directory else [])}
        for job in jobs[:30]:
            digest = job['sha256']
            pid = job.get('paper_id')
            row = graph_rows.get(pid, {})
            versions = {version['sha256'] for version in row.get('versions', ())}
            same_version = digest in versions
            indexed = (pid, digest) in members
            graph = same_version and row.get('graph_paper')
            state = job['status']
            label = {'WAITING': '等待处理', 'PARSING': '首页身份核验', 'READING': 'DeepSeek 阅读中',
                     'PUBLISHING': '阅读完成，准备索引', 'INDEX_QUEUED': '已提交增量入库',
                     'FAILED': '失败', 'HELD': '隔离待核验', 'DUPLICATE': '重复文件'}.get(state, state)
            if indexed and graph:
                label = '已完成'
            elif indexed:
                label = 'RAG可用，图谱待同步'
            st.markdown(f"**{label}**")
            st.text(job.get('title') or job['filename'])
            st.caption(f"{job['filename']} · {pid or '尚未分配文献 ID'} · SHA256 {digest}")
            reading = '完成' if job.get('reading_complete') else '沿用既有记录' if state == 'DUPLICATE' else label
            st.caption(f"阅读：{reading} ｜ RAG：{'已可检索' if indexed else '未入库'} ｜ "
                       f"图谱：{'可查询' if graph else '待同步或未入库'} ｜ "
                       f"科研问答：{'可用' if indexed else '暂不可用'} ｜ 重复提交 {job.get('duplicate_uploads', 0)} 次")
            calls = job.get('calls', ())
            if calls:
                models = sorted({call['model'] for call in calls if call.get('model')})
                st.caption(f"返回模型 {'、'.join(models) or '尚无响应'} · "
                           f"API 调用 {job.get('usage', {}).get('api_call_count', 0)} 次 · "
                           f"已记录 {job.get('usage', {}).get('total_tokens', 0):,} tokens")
            if job.get('reason'):
                st.warning(job['reason'])
            index = queue.get(digest, {})
            if state == 'INDEX_QUEUED' and not indexed and index.get('status') == 'BLOCKED':
                st.warning(f"RAG校验阻塞：{index.get('reason') or '待复核来源'}")
            graph_failure = heartbeat.get('literature_graph', {})
            if indexed and not graph and graph_failure.get('status') == 'RETRY_GRAPH_ONLY':
                st.warning(f"图谱待重试：{graph_failure.get('error', '')}")
            if state == 'FAILED' or (state == 'INDEX_QUEUED' and not (indexed and graph)):
                if st.button('重试未完成步骤', key=f'web_pdf_retry_{digest}'):
                    uploads.retry(base, digest)
                    st.rerun()
