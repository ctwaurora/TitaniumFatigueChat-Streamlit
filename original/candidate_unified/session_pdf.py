"""Deliver verified PDF bytes only inside the authenticated Streamlit session."""
from src.app_auth import is_authenticated
from src.read_completed_context import render_sources


def render_pdf_bytes(st, *, image, path, paper_id, page, digest):
    if not is_authenticated(st.session_state):
        return
    from candidate_unified.web_session import enabled
    if not enabled():
        # An unguarded Streamlit media or Blob URL would outlive logout.
        st.info("受限 PDF 预览和下载需要启用服务端会话。")
        return
    url = f"/_tfc/pdf/{paper_id}/{digest}"
    with st.container(horizontal=True):
        zoom = st.slider("PDF 缩放", min_value=50, max_value=200, value=100, step=25,
                         format="%d%%", key=f"pdf_zoom_{paper_id}_{digest}")
        st.markdown(f'<a href="{url}" download="{paper_id}.pdf">下载原始 PDF</a>',
                    unsafe_allow_html=True)
    st.markdown(
        f'<div class="tfc-pdf-preview"><img src="{url}/page/{int(page)}" decoding="async"'
        f' style="width:{zoom}%;max-width:none" alt="PDF 物理第 {int(page)} 页"></div>',
        unsafe_allow_html=True,
    )



def render_session_sources(st, result, base):
    """Retain the source cards and route their PDF actions through the same viewer."""
    from scientific_graph_page import _open_source_pdf

    rows = (result.get("research_result") or {}).get("read_completed_sources", ())
    source_by_key = {"read-source-" + row["doc_id"]: row for row in rows}

    class SourceWidgets:
        def __getattr__(self, name):
            return getattr(st, name)

        def download_button(self, label, data, *, key, **kwargs):
            row = source_by_key[key]
            source = {"paper_id": row["paper_id"], "page": row["page_number"], "pdf_sha256": row["file_hash_sha256"]}
            if st.button(f"查看原文 · 物理第 {source['page']} 页", key=key):
                _open_source_pdf(st, source)
                st.rerun(scope="app")

    render_sources(SourceWidgets(), result, base)
