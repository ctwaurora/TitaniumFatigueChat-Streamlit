"""Authenticated cloud view with explicit metadata, RAG, graph, and PDF scopes."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time

import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="TitaniumFatigueChat", layout="wide")

from src.app_auth import require_authentication, render_logout_control


if not require_authentication(st):
    st.stop()

from src.api_keys import safe_get_secret
from candidate_unified.compliant_cloud_store import CompliantStore, fetch_asset, mount_core


@st.cache_resource(max_entries=1, show_spinner="正在核验文献快照…")
def load_store(url: str, sha: str, _token: str, local_archive: str = "") -> CompliantStore:
    if local_archive and not (ROOT / "DEPLOY_VERSION.json").exists():
        cache = Path(os.environ.get("TFC_LOCAL_COMPLIANT_CACHE") or
                     ROOT / "candidate_unified/runtime/compliant-app-cache")
        archive = Path(local_archive)
        local_pdf_dir = archive.parent
    else:
        cache = Path(tempfile.gettempdir()) / "tfc-rights-cloud"
        archive = fetch_asset(url, sha, _token, cache / (sha + ".zip"))
        local_pdf_dir = None
    root = mount_core(archive, sha, cache / "mount")
    return CompliantStore(root, token=_token, local_pdf_dir=local_pdf_dir)


try:
    local_archive = os.environ.get("TFC_LOCAL_COMPLIANT_CORE", "")
    if local_archive and not (ROOT / "DEPLOY_VERSION.json").exists():
        archive_sha = hashlib.sha256(Path(local_archive).read_bytes()).hexdigest()
        store = load_store("", archive_sha, "", local_archive)
    else:
        store = load_store(safe_get_secret("TFC_PRIVATE_RAG_BUNDLE_URL"),
                           safe_get_secret("TFC_PRIVATE_RAG_BUNDLE_SHA256"),
                           safe_get_secret("TFC_PRIVATE_RAG_BEARER_TOKEN"))
except Exception as exc:
    st.error(f"私有工件核验未完成（{type(exc).__name__}）。")
    st.stop()


with st.sidebar:
    st.title("TitaniumFatigueChat")
    st.metric("文献元数据", len(store.papers))
    st.metric("可检索原文", store.manifest["cloud_rag_papers"])
    st.metric("可预览PDF", store.manifest["cloud_pdf_papers"])
    view = st.radio("工作区", ("文献库", "知识图谱", "科研问答"), label_visibility="collapsed")
    render_logout_control(st)


def source_link(paper: dict) -> None:
    if paper.get("source_url"):
        st.link_button("出版商来源", paper["source_url"])


def pdf_controls(paper: dict, key: str) -> None:
    if not paper["cloud_pdf"]:
        st.caption("此版本未获云端PDF分发许可。")
        source_link(paper)
        return
    page = st.number_input("PDF物理页", min_value=1, value=1, step=1, key="pdf_page_" + key)
    if not st.button("预览原始PDF", key="pdf_preview_" + key):
        return
    try:
        import fitz
        data = store.pdf_bytes(paper["paper_id"])
        with fitz.open(stream=data, filetype="pdf") as document:
            if page > len(document):
                st.warning(f"该PDF共{len(document)}页。")
                return
            image = document[page - 1].get_pixmap(matrix=fitz.Matrix(1.2, 1.2), alpha=False).tobytes("png")
        st.caption(f"{paper['paper_id']} · SHA-256 {paper['pdf_sha256']} · 物理第{page}页")
        st.image(image)
        st.download_button("下载原始PDF", data=data, file_name=paper["paper_id"] + ".pdf",
                           mime="application/pdf", key="pdf_download_" + key)
    except (OSError, ValueError, KeyError, FileNotFoundError) as exc:
        st.error(f"PDF资产未通过核验（{type(exc).__name__}）。")


if view == "文献库":
    st.header("文献库")
    st.caption(f"{len(store.papers)}篇元数据 · {store.manifest['cloud_rag_papers']}篇原文可检索 · "
               f"{store.manifest['cloud_pdf_papers']}篇PDF可提供")
    query = st.text_input("标题、DOI或Paper ID").strip().casefold()
    matches = [paper for paper in store.papers.values() if query in (
        paper["paper_id"] + " " + paper["title"] + " " + paper["doi"]).casefold()]
    if matches:
        chosen = st.selectbox("文献", [paper["paper_id"] for paper in matches],
                              format_func=lambda pid: store.papers[pid]["title"])
        paper = store.papers[chosen]
        st.subheader(paper["title"])
        st.caption(f"{chosen} · {paper['partition']} · {paper['rights_class']}")
        st.code(paper["pdf_sha256"], language=None)
        source_link(paper)
        pdf_controls(paper, "library_" + chosen)
    else:
        st.info("没有匹配文献。")

elif view == "知识图谱":
    st.header("科研知识图谱")
    st.caption(f"{store.manifest['graph']['nodes']:,}节点 · "
               f"{store.manifest['graph']['relations']:,}关系 · 自动抽取，未独立科学认证")
    query = st.text_input("搜索实体、论文或Paper ID")
    if query.strip():
        began = time.perf_counter()
        nodes = store.graph_nodes(query)
        st.caption(f"匹配{len(nodes)}个节点 · {(time.perf_counter()-began)*1000:.1f} ms")
        if nodes:
            chosen = st.selectbox("节点", [n["id"] for n in nodes],
                                  format_func=lambda nid: next(n["label"] for n in nodes if n["id"] == nid))
            relations = store.graph_relations(chosen)
            st.caption(f"当前节点显示{len(relations)}条来源关系")
            if relations:
                chosen_relation = st.selectbox("关系", [r["id"] for r in relations],
                                               format_func=lambda rid: next(
                                                   f"{r['kind']} · {r['paper_id'] or '未绑定来源'} · #{rid}"
                                                   for r in relations if r["id"] == rid))
                relation = next(r for r in relations if r["id"] == chosen_relation)
                st.dataframe([{"关系ID": r["id"], "类型": r["kind"], "Paper ID": r["paper_id"],
                              "物理页": r["physical_page"], "原文可用": bool(r["quote"])}
                             for r in relations], hide_index=True)
                st.subheader(f"关系 #{chosen_relation}")
                st.caption(f"{relation['source_id']} → {relation['target_id']}")
                st.caption(f"Paper ID {relation['paper_id'] or '未绑定'} · "
                           f"PDF SHA-256 {relation['pdf_sha256'] or '未绑定'} · "
                           f"物理页 {relation['physical_page'] or '未绑定'}")
                st.caption("关系为机器抽取，原始实验观察与作者解释尚未人工判定。")
                if relation["quote"]:
                    st.text(relation["quote"])
                elif relation["paper_id"] in store.papers:
                    st.info("此来源原文未获云端分发许可。")
                    source_link(store.papers[relation["paper_id"]])
                if relation["paper_id"] in store.papers:
                    pdf_controls(store.papers[relation["paper_id"]], "graph_" + str(chosen_relation))
        else:
            st.info("没有匹配节点。")

else:
    st.header("科研问答")
    st.caption(f"合规原文检索覆盖{store.manifest['cloud_rag_papers']}篇；其余文献仅提供元数据和来源链接。")
    with st.form("qa_form"):
        question = st.text_area("研究问题", height=100)
        submitted = st.form_submit_button("检索并生成回答", type="primary")
    if submitted and question.strip():
        began = time.perf_counter()
        pages = store.search_pages(question.strip())
        if pages:
            from src.deepseek_client import DeepSeekClient
            evidence = "\n\n".join(
                f"[{i}] Paper ID: {row['paper_id']}; PDF SHA-256: {row['pdf_sha256']}; "
                f"physical page: {row['physical_page']}; title: {row['title']}\n{row['text'][:1800]}"
                for i, row in enumerate(pages, 1))
            client = DeepSeekClient()
            answer = client.chat([
                {"role": "system", "content": "Answer scientific questions using only the supplied source pages. "
                 "Cite each factual claim with its evidence number, Paper ID and physical PDF page. "
                 "Distinguish observations, author interpretations, and inferences. "
                 "State missing evidence plainly; do not invent values or conditions."},
                {"role": "user", "content": f"Question:\n{question.strip()}\n\nSource pages:\n{evidence}"},
            ], temperature=0.1, max_tokens=1400)
            st.session_state["compliant_qa"] = (answer, pages, client.usage_snapshot(),
                                                time.perf_counter() - began)
        else:
            st.session_state["compliant_qa"] = ("合规原文层未召回可用证据。", [], {},
                                                time.perf_counter() - began)
    if "compliant_qa" in st.session_state:
        answer, pages, usage, latency = st.session_state["compliant_qa"]
        st.markdown(answer)
        st.caption(f"{len(pages)}个证据页 · {latency:.2f}秒 · "
                   f"输入{usage.get('prompt_tokens',0)} token · 输出{usage.get('completion_tokens',0)} token")
        for index, row in enumerate(pages, 1):
            with st.expander(f"[{index}] {row['title']} · 物理第{row['physical_page']}页"):
                st.caption(f"{row['paper_id']} · PDF SHA-256 {row['pdf_sha256']}")
                st.text(row["text"])
                source_link(store.papers[row["paper_id"]])
