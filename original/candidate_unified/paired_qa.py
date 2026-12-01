"""Page-only, read-only QA over an authenticated paired RAG snapshot."""
from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3
import tempfile
from urllib.parse import quote

from filelock import FileLock

from candidate_unified.paired_identity import approved_pdf_binding
from candidate_unified.paired_mount import mounted_manifest


STOP = {"the", "and", "for", "with", "from", "that", "this", "what", "which",
        "paper", "papers", "study", "studies", "effect", "fatigue", "ti", "6al", "4v"}


def _search_terms(question: str) -> list[str]:
    from src.research_topics import expand_topic_query

    expanded = expand_topic_query(question)
    terms = re.findall(r"[a-zA-Z][a-zA-Z0-9]{2,}", expanded.casefold())
    return list(dict.fromkeys(term for term in terms if term not in STOP))[:18]


def _source_files(root: Path, manifest: dict) -> tuple[Path, Path]:
    return (root / "data/rag/page_documents.jsonl",
            root / manifest["extension_directory"] / "data/rag/page_documents.jsonl")


def _expected_pages(root: Path, manifest: dict) -> int:
    formal = json.loads((root / "data/rag/manifest.json").read_text(encoding="utf-8-sig"))
    extension = json.loads((root / manifest["extension_directory"] /
                            "data/rag/manifest.json").read_text(encoding="utf-8-sig"))
    return int(formal["document_counts"]["page"]) + int(extension["document_counts"]["page"])


def _build_index(root: Path, target: Path, manifest: dict) -> None:
    members = {row["paper_id"]: row for row in json.loads((root / "members.json").read_text(encoding="utf-8"))}
    if len(members) != manifest["paper_count"]:
        raise ValueError("Paired member count mismatch")
    formal_manifest = json.loads((root / "data/system/active_formal_dataset_manifest.json").read_text(encoding="utf-8-sig"))
    formal_by_id = {row["document_id"]: row for row in formal_manifest["papers"]}
    with closing(sqlite3.connect(target)) as db:
        db.execute("CREATE VIRTUAL TABLE pages USING fts5(doc_id UNINDEXED, paper_id UNINDEXED, "
                   "sha UNINDEXED, canonical_sha UNINDEXED, version_relation UNINDEXED, "
                   "page UNINDEXED, doi UNINDEXED, partition UNINDEXED, "
                   "title, body, tokenize='unicode61')")
        count = 0
        for partition, source in zip(("Formal", "Extension"), _source_files(root, manifest)):
            with source.open(encoding="utf-8-sig") as stream:
                for line in stream:
                    row = json.loads(line)
                    paper = members.get(row.get("paper_id"))
                    sha = row.get("file_hash_sha256")
                    page = row.get("page_number")
                    binding = (approved_pdf_binding(paper, sha, partition.casefold(), formal_by_id, page)
                               if isinstance(page, int) and page >= 1 else None)
                    if not binding or row.get("index_type") != "page":
                        raise ValueError(f"RAG page binding mismatch: {partition}:{row.get('doc_id')}")
                    db.execute("INSERT INTO pages VALUES (?,?,?,?,?,?,?,?,?,?)",
                               (row["doc_id"], paper["paper_id"], sha,
                                binding["canonical_sha"], binding["version_relation"], page,
                                paper.get("doi") or "", partition, paper["title"],
                                row.get("original_text") or row.get("text") or ""))
                    count += 1
        if count != _expected_pages(root, manifest):
            raise ValueError(f"Unexpected page count: {count}")
        db.execute("CREATE TABLE identity (archive_sha TEXT PRIMARY KEY, pages INTEGER NOT NULL)")
        db.execute("INSERT INTO identity VALUES (?,?)", ((root / ".verified").read_text(), count))
        db.commit()


def index_path(root: Path, cache: Path | None = None) -> Path:
    root = Path(root)
    manifest = mounted_manifest(root)
    if not manifest:
        raise ValueError("Verified paired snapshot required")
    archive_sha = (root / ".verified").read_text(encoding="ascii")
    expected_pages = _expected_pages(root, manifest)
    cache = cache or Path(tempfile.gettempdir()) / "tfc-paired-search"
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"{archive_sha[:20]}.sqlite3"
    with FileLock(str(target) + ".lock", timeout=300):
        if target.is_file():
            with closing(sqlite3.connect(target.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                if db.execute("SELECT archive_sha,pages FROM identity").fetchone() == (archive_sha, expected_pages):
                    return target
            raise ValueError("Existing search index provenance mismatch")
        stage = target.with_suffix(".building")
        try:
            _build_index(root, stage, manifest)
            stage.replace(target)
        finally:
            stage.unlink(missing_ok=True)
    return target


def retrieve_pages(question: str, root: Path, *, limit: int = 10, cache: Path | None = None) -> list[dict]:
    terms = _search_terms(question)
    if not terms:
        return []
    expression = " OR ".join(f'"{term}"' for term in terms)
    path = index_path(root, cache)
    selected = []
    per_paper = {}
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        for row in db.execute("SELECT doc_id,paper_id,sha,canonical_sha,version_relation,"
                              "page,doi,partition,title,body,"
                              "bm25(pages,0,0,0,0,0,0,0,0,3,1) AS rank "
                              "FROM pages WHERE pages MATCH ? ORDER BY rank LIMIT 120", (expression,)):
            doc_id, paper_id, sha, canonical_sha, relation, page, doi, partition, title, body, score = row
            if per_paper.get(paper_id, 0) >= 2:
                continue
            selected.append({"doc_id": doc_id, "paper_id": paper_id, "pdf_sha256": sha,
                             "canonical_pdf_sha256": canonical_sha, "version_relation": relation,
                             "pdf_page": page, "doi": doi, "partition": partition,
                             "title": title, "original_text": body, "retrieval_score": score,
                             "pdf_access": "SOURCE_LINK_ONLY",
                             "source_url": "https://doi.org/" + quote(doi, safe="/") if doi else None})
            per_paper[paper_id] = per_paper.get(paper_id, 0) + 1
            if len(selected) >= limit:
                break
    return selected


def ask_deepseek(question: str, pages: list[dict]) -> dict:
    if not pages:
        return {"answer": "当前已发布RAG页面未检索到可用证据。", "usage": {}, "model_called": False}
    from src.deepseek_client import DeepSeekClient

    evidence = "\n\n".join(
        f"[{i}] Paper ID: {row['paper_id']}; PDF SHA-256: {row['pdf_sha256']}; "
        f"physical page: {row['pdf_page']}; source tier: {row['partition']}; "
        f"title: {row['title']}\n{row['original_text'][:1800]}"
        for i, row in enumerate(pages, 1))
    client = DeepSeekClient()
    answer = client.chat([
        {"role": "system", "content": "Answer scientific questions using only the supplied source pages. "
         "Cite each factual claim with its evidence number, Paper ID and physical PDF page. "
         "Distinguish direct observations, author interpretations, and uncertain inferences. "
         "Do not invent experimental conditions, values or PDF access. State missing evidence plainly."},
        {"role": "user", "content": f"Question:\n{question}\n\nSource pages:\n{evidence}"},
    ], temperature=0.1, max_tokens=1400)
    return {"answer": answer, "usage": client.usage_snapshot(), "model_called": True,
            "response_metadata": client.last_response_metadata}


def render_qa_page(st, root: Path) -> None:
    st.subheader("科研问答")
    with st.form("paired_qa_form"):
        question = st.text_area("研究问题", height=120)
        submitted = st.form_submit_button("检索并生成回答", type="primary")
    if submitted and question.strip():
        try:
            with st.spinner("检索已发布原文页并生成回答…"):
                pages = retrieve_pages(question.strip(), root)
                result = ask_deepseek(question.strip(), pages)
            st.session_state["paired_qa_result"] = {"question": question.strip(),
                                                    "pages": pages, **result}
        except Exception as exc:
            st.error(f"本次问答未完成（{type(exc).__name__}）。")
            return
    result = st.session_state.get("paired_qa_result")
    if not result:
        return
    st.markdown(result["answer"])
    pages = result["pages"]
    st.caption(f"本次使用 {len(pages)} 个RAG物理页；PDF未获准云端分发，以下为出版商来源链接。")
    if result["model_called"]:
        usage = result["usage"]
        st.caption(f"DeepSeek token：输入 {usage['prompt_tokens']}，输出 "
                   f"{usage['completion_tokens']}，合计 {usage['total_tokens']}")
    for index, row in enumerate(pages, 1):
        with st.expander(f"[{index}] {row['title']} · PDF物理第{row['pdf_page']}页"):
            st.caption(f"{row['partition']} · {row['paper_id']} · PDF SHA-256 {row['pdf_sha256']}")
            if row["canonical_pdf_sha256"] != row["pdf_sha256"]:
                st.caption(f"已登记的同源再生成PDF SHA-256：{row['canonical_pdf_sha256']}")
            st.text(row["original_text"])
            if row["source_url"]:
                st.link_button("出版商原文", row["source_url"])
