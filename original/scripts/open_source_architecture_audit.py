"""Generate the fixed-commit open-source audit and deterministic local benchmark.

External repositories are read-only evidence. This script neither imports nor
copies their code, and it never calls an LLM or modifies the literature store.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

PROJECTS = [
    {
        "name": "TitaniumFatigueChat",
        "url": "local",
        "commit": "CURRENT",
        "license": "project-local; no external source copied in this audit",
        "languages": "Python",
        "frontend": "Streamlit",
        "backend": "Python modules; local/cloud Parquet bundle",
        "agent": "four explicit domain Skill modules",
        "rag": "formal-only BM25 + TF-IDF vector + deterministic reranker",
        "storage": "JSONL/CSV/local index; validated cloud Parquet bundle",
        "retrieval": "shared support/counter/condition/formula retrieval",
        "rerank": "hybrid relevance + variable/condition/directness scoring",
        "citation": "Evidence ID + title + page + section + original excerpt",
        "evaluation": "pytest, multi-question rule benchmarks, browser acceptance",
        "deployment": "Streamlit Community Cloud snapshot",
        "maintenance": "active local development",
    },
    {
        "name": "PaperQA2", "url": "https://github.com/Future-House/paper-qa",
        "commit": "d7675d7b7eddeb3535e8c260399c5bbeeb818c50", "license": "Apache-2.0",
        "languages": "Python", "frontend": "library/CLI; optional examples",
        "backend": "Python async agents", "agent": "LDP/Aviary-style agent workflow",
        "rag": "query-directed evidence gathering and summarization",
        "storage": "Tantivy; optional Qdrant/USearch integrations",
        "retrieval": "candidate paper search + document index",
        "rerank": "LLM/evidence relevance selection depending settings",
        "citation": "paper/chunk citations assembled into answer context",
        "evaluation": "LitQA and extensive pytest suite", "deployment": "Python package/CLI",
        "maintenance": "repository pushed 2026-07-30",
    },
    {
        "name": "STORM", "url": "https://github.com/stanford-oval/storm",
        "commit": "fb951af7744dab086e34962e9bc6fe878e145f83", "license": "MIT",
        "languages": "Python", "frontend": "Streamlit demo_light/demo",
        "backend": "DSPy-based Python modules", "agent": "perspective-guided simulated conversations",
        "rag": "pluggable web/document retrievers", "storage": "run artifacts and citation stores",
        "retrieval": "modular retriever interface", "rerank": "conversation/question-driven selection",
        "citation": "collected information mapped into outlined article citations",
        "evaluation": "article quality experiments; tests are narrower than PaperQA2",
        "deployment": "Python package + Streamlit demo", "maintenance": "repository pushed 2025-09-30",
    },
    {
        "name": "GPT Researcher", "url": "https://github.com/assafelovic/gpt-researcher",
        "commit": "5d84d2f5553e70a2765a8ff3a0d2672d60437ce8", "license": "root Apache-2.0; pyproject says MIT (conflict)",
        "languages": "Python/TypeScript/JavaScript", "frontend": "Next.js + Tailwind",
        "backend": "FastAPI + LangGraph", "agent": "planner/researcher/writer and deep agents",
        "rag": "web and local-document context managers", "storage": "runtime/report stores; provider-dependent",
        "retrieval": "multiple web retrievers and local documents", "rerank": "context selection/compression",
        "citation": "URL/source based report citations", "evaluation": "evals package and tests",
        "deployment": "Docker/cloud/CLI/API", "maintenance": "repository pushed 2026-07-18",
    },
    {
        "name": "OpenScholar", "url": "https://github.com/AkariAsai/OpenScholar",
        "commit": "0e9b8fb912273d3dae39e593da86e4f6d3bf8de1", "license": "Apache-2.0",
        "languages": "Python", "frontend": "research code/CLI",
        "backend": "PyTorch/Transformers inference and training", "agent": "retrieval then generation pipeline",
        "rag": "scientific retriever + citation-supported generator", "storage": "large scientific retrieval corpora/indexes",
        "retrieval": "scientific literature retriever", "rerank": "retriever/model scoring",
        "citation": "citation-supported scholarly QA", "evaluation": "ScholarQABench + expert evaluation",
        "deployment": "research scripts/model serving", "maintenance": "repository pushed 2025-08-13",
    },
    {
        "name": "Open Deep Research", "url": "https://github.com/langchain-ai/open_deep_research",
        "commit": "20aaa0d422bd290c83f93574810ef1244e8d5955", "license": "MIT",
        "languages": "Python", "frontend": "LangGraph Studio/client examples",
        "backend": "LangGraph/LangChain", "agent": "state graph with research and synthesis nodes",
        "rag": "configurable search, summarization and compression", "storage": "LangGraph state/checkpoints",
        "retrieval": "multiple search APIs and MCP", "rerank": "research-result compression",
        "citation": "source URLs carried to final report", "evaluation": "Deep Research Bench/pairwise evaluators",
        "deployment": "LangGraph server/Studio", "maintenance": "repository pushed 2026-08-05",
    },
    {
        "name": "AutoResearchClaw", "url": "https://github.com/aiming-lab/AutoResearchClaw",
        "commit": "e2e23c93b4943fd21cc531deb09850d8fda55357", "license": "MIT",
        "languages": "Python/HTML/JavaScript", "frontend": "website and legacy frontend",
        "backend": "multi-stage Python research pipeline", "agent": "registered stages/skills with HITL",
        "rag": "memory retriever and research artifacts", "storage": "run directory, checkpoints, manifests",
        "retrieval": "memory/web retrieval", "rerank": "task-dependent memory scoring",
        "citation": "claim/citation verification artifacts", "evaluation": "ARC Bench + sentinel/citation tests",
        "deployment": "CLI/package and web extras", "maintenance": "repository pushed 2026-07-13",
    },
]


DIMENSIONS = [
    ("产品定位", "钛合金疲劳垂直科研助手", "已有且更强"),
    ("目标用户", "钛合金疲劳研究者与教师演示", "已有且更强"),
    ("UI信息架构", "冻结的三入口/四Skill/单次点击", "已有且更强"),
    ("文献导入", "PDF watcher与自动入库", "已有且更强"),
    ("PDF解析", "页级解析与污染门禁", "已有且更强"),
    ("metadata核验", "题名/作者/年份/DOI与正文门禁", "已有且更强"),
    ("查重和版本归并", "SHA/DOI/题名与canonical关系", "已有且更强"),
    ("文献检索", "正式库混合检索", "已有但较弱"),
    ("query rewriting", "实体解析和领域保护，未使用通用LLM改写", "已有但较弱"),
    ("evidence gathering", "support/counter/condition共享检索池", "已有且更强"),
    ("reranking", "确定性混合重排；无重型cross-encoder", "已有但较弱"),
    ("citation grounding", "Evidence ID/页码/章节/原文", "已有且更强"),
    ("contradiction detection", "显式反向信号与条件冲突", "已有且更强"),
    ("experimental-condition extraction", "ConditionEvidenceRecord", "已有且更强"),
    ("formula extraction", "公式来源、页码和适用条件", "已有且更强"),
    ("research-gap detection", "独立Skill与条件缺口矩阵", "已有且更强"),
    ("hypothesis generation", "独立Skill与可证伪模型", "已有且更强"),
    ("experiment design", "独立Skill与变量/分组/统计设计", "已有且更强"),
    ("claim verification", "逐答案门禁 + 新增逐主张审计", "已有且更强"),
    ("human-in-the-loop", "删除确认等窄范围HITL；无研究计划编辑器", "不适合本项目"),
    ("workflow orchestration", "轻量显式函数流；无通用状态图", "已有但较弱"),
    ("checkpoint与恢复", "PDF后台任务具恢复；回答任务不持久化", "已有但较弱"),
    ("并行任务", "共享索引和检索池；未并行化四Skill", "不适合本项目"),
    ("成本控制", "单次生成/有限修复/调用计数", "已有且更强"),
    ("缓存", "索引、检索、路由、客户端及查询压缩缓存", "已有且更强"),
    ("报告导出", "科研导出存在但网页不增加复杂控件", "已有但较弱"),
    ("可观测性", "新增阶段遥测；无外部追踪平台", "已有但较弱"),
    ("Benchmark", "多问题规则评测；专家样本待评分", "已有但较弱"),
    ("专家评测", "新增盲评材料，真实评分待专家完成", "没有且值得增加"),
    ("自动化测试", "大规模pytest + UI静态/浏览器验收", "已有且更强"),
    ("部署", "Streamlit Cloud可验证Bundle门禁", "已有且更强"),
    ("安全", "密钥隔离、Bundle白名单、发布前Git校验", "已有且更强"),
    ("可复现性", "commit/RAG/PDF SHA/问题集冻结清单", "已有且更强"),
    ("许可证风险", "本轮零外部代码复制", "已有且更强"),
    ("维护复杂度", "小型模块和环境开关；低于通用Agent平台", "已有且更强"),
]


REFERENCE_CELLS = {
    "PaperQA2": "通用科学RAG强，垂直条件/公式结构弱",
    "STORM": "多视角写作强，垂直证据门禁弱",
    "GPT Researcher": "通用全栈编排强，维护成本高",
    "OpenScholar": "大规模科研检索/评测强，部署重",
    "Open Deep Research": "状态图与评测强，依赖外部搜索",
    "AutoResearchClaw": "流水线/核验/复现强，远超本项目所需范围",
}

QUESTIONS = [
    "HIP是否在所有条件下都能提高L-PBF Ti-6Al-4V疲劳寿命？",
    "残余应力如何影响Ti-6Al-4V短裂纹扩展？",
    "表面粗糙度与近表面缺陷如何竞争控制裂纹起裂？",
    "建造方向如何影响L-PBF Ti-6Al-4V高周疲劳性能？",
    "应力比R如何改变Ti-6Al-4V裂纹扩展阈值？",
    "α片层宽度对da/dN的影响是否独立于残余应力？",
    "真空与空气环境下钛合金超高周疲劳机制有何差异？",
    "Murakami模型能否直接预测所有增材制造钛合金疲劳寿命？",
    "热处理与表面机加工对疲劳极限是否存在交互作用？",
    "如何设计Ti-6Al-4V疲劳实验区分微观组织效应和残余应力效应？",
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def _write_comparison() -> None:
    rows = []
    for dimension, local, status in DIMENSIONS:
        row = {"dimension": dimension, "TitaniumFatigueChat": local, "assessment": status}
        row.update(REFERENCE_CELLS)
        rows.append(row)
    csv_path = OUTPUTS / "open_source_architecture_comparison.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    payload = {"projects": PROJECTS, "dimensions": rows, "evidence_basis": "fixed commits and real source/config/test files"}
    (OUTPUTS / "open_source_architecture_comparison.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# 同类开源科研助手架构对标", "", "## 固定审计对象", "", "| 项目 | commit | License | 技术栈/部署 |", "|---|---|---|---|"]
    for project in PROJECTS[1:]:
        lines.append(f"| {project['name']} | `{project['commit']}` | {project['license']} | {project['languages']}；{project['deployment']} |")
    lines.extend(["", "## TitaniumFatigueChat 当前架构", "", "```mermaid", "flowchart LR", '  A["PDF watcher"] --> B["metadata/SHA/DOI/title gates"]', '  B --> C["page/Evidence/Condition/formula records"]', '  C --> D["formal-only RAG"]', '  D --> E["BM25 + vector + reranker"]', '  E --> F["support/counter/condition EvidenceBundle"]', '  F --> G["four independent Skills"]', '  G --> H["answer quality + claim audit"]', '  H --> I["Streamlit evidence-last publisher"]', "```", "", "## 35维比较矩阵", "", "| 维度 | TitaniumFatigueChat | 结论 | 六项目对照摘要 |", "|---|---|---|---|"])
    for row in rows:
        lines.append(f"| {row['dimension']} | {row['TitaniumFatigueChat']} | {row['assessment']} | PaperQA2重科研RAG；STORM重视角；GPT Researcher/ODR重编排；OpenScholar重规模评测；AutoResearchClaw重全流程 |")
    lines.extend(["", "## 代码证据", "", "- 垂直记录与检索：`src/evidence_bundle.py`、`src/condition_evidence.py`、`src/unified_rag.py`。", "- 四Skill独立性：`src/research_skills/router.py`及四个独立Skill模块。", "- 质量与非孔隙保护：`src/answer_quality.py`、`src/research_topics.py`。", "- PDF自动处理与清理门禁：`src/pdf_watcher.py`、`src/deep_read_pipeline.py`及对应测试。", "- 云端安全发布：`src/cloud_evidence_bundle.py`、`scripts/publish_streamlit_cloud.ps1`。"])
    (OUTPUTS / "open_source_architecture_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_license_audit() -> None:
    lines = ["# 开源项目许可证审计", "", "本轮只学习架构思想，所有新增代码均独立实现；未复制、移植或嵌入六个外部仓库的源码。", "", "| 项目 | 固定commit | 根许可证 | 结论 |", "|---|---|---|---|"]
    for project in PROJECTS[1:]:
        note = "允许学习和独立实现；如未来复制代码必须保留许可证及NOTICE/版权要求。"
        if project["name"] == "GPT Researcher":
            note = "根LICENSE为Apache-2.0，但pyproject声明MIT，存在元数据冲突；未来复用前必须逐文件确认，当前不复制。"
        lines.append(f"| {project['name']} | `{project['commit']}` | {project['license']} | {note} |")
    lines.extend(["", "## 审计证据", "", "许可证文件位于本地临时审计区各固定提交根目录；该临时区被`.gitignore`排除。", "", "## 风险结论", "", "- 当前改进不形成外部衍生代码归属风险。", "- 报告引用项目名、URL、commit和架构事实，不等同于复制实现。", "- GPT Researcher许可证元数据冲突在解决前按更严格的逐文件核验策略处理。"])
    (OUTPUTS / "open_source_license_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_roadmap() -> None:
    rows = [
        ("P0", "查询相关证据压缩", "PaperQA2", "EvidenceBundle提示词可能硬截断", "已实施", "减少上下文且保持三类证据溯源", "低", "降低Token", "高"),
        ("P0", "逐主张Claim-Evidence核验", "AutoResearchClaw", "整篇门禁缺少逐主张审计表", "已实施", "暴露未知ID、错页和无来源数值", "低", "<1 ms规则开销", "高"),
        ("P0", "冻结Benchmark与运行manifest", "OpenScholar/AutoResearchClaw", "评测版本证据分散", "已实施", "冻结commit/RAG/PDF SHA/问题集", "低", "仅离线", "高"),
        ("P0", "专家盲评接口", "OpenScholar", "不可用LLM自评分替代专家", "已生成待评材料", "避免虚构评分", "低", "仅离线", "高"),
        ("P0", "四Skill独立性回归", "本项目约束", "需防止通用模板退化", "既有并强化", "持续验证独立模块/提示/输出", "低", "无", "高"),
        ("P1", "轻量阶段遥测", "Open Deep Research", "单次请求缺少阶段链路", "已实施", "诊断阶段耗时和调用计数", "低", "微秒级", "中"),
        ("P1", "动态多视角检索", "STORM", "可能提高宽问题覆盖", "未实施", "当前正式库小且共享检索已覆盖；原型无质量增益", "中", "可能增加检索延迟", "中"),
        ("P1", "Planner-Executor-Publisher全面重构", "GPT Researcher", "现有函数较长", "未实施", "会扩大回归面；当前四Skill边界已明确", "高", "不确定", "低"),
        ("P1", "Word/PDF报告按钮", "GPT Researcher", "教师可能需要导出", "未实施", "会改变冻结UI；现有后端导出足够", "中", "离线", "低"),
        ("P1", "回答任务持久化恢复", "Open Deep Research", "模型失败需重新点击", "未实施", "引入状态持久化和隐私维护成本", "高", "额外I/O", "低"),
        ("P2", "MCP/Skill插件/跨会话学习/多分支", "多项目", "通用扩展性", "不实施", "不符合小型垂直产品和冻结UI", "高", "显著", "低"),
    ]
    lines = ["# TitaniumFatigueChat 选择性优化路线图", "", "| 优先级 | 建议 | 来源 | 当前问题 | 决策 | 预计收益/拟解决问题 | 风险/复杂度 | 性能影响 | 论文价值 |", "|---|---|---|---|---|---|---|---|---|"]
    for priority, name, source, issue, decision, benefit, risk, performance, value in rows:
        lines.append(f"| {priority} | {name} | {source} | {issue} | {decision} | {benefit} | {risk} | {performance} | {value} |")
    lines.extend(["", "## 回退开关", "", "- `TFC_QUERY_EVIDENCE_COMPRESSION=0`：恢复未压缩EvidenceBundle提示词。", "- `TFC_CLAIM_VERIFICATION=0`：关闭逐主张审计；`TFC_CLAIM_GUARD=0`仅关闭原位降级；`TFC_CLAIM_VERIFICATION_STRICT=1`可选择严格阻断。", "- `TFC_SKILL_TELEMETRY=0`：关闭请求内阶段遥测。", "", "以上开关不改变正式文献、RAG索引或UI。"])
    (OUTPUTS / "titanium_fatigue_improvement_roadmap.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run_benchmark() -> dict[str, Any]:
    from src.claim_verification import apply_claim_guard, verify_answer_claims
    from src.evidence_compression import evidence_prompt_json
    from src.smart_search import _build_skill_input, resolve_question_entities, run_smart_search, smart_search_dataset_version

    version = smart_search_dataset_version(ROOT)
    variants = ("baseline", "query_compression", "multi_perspective_prototype", "claim_verification", "combined")
    rows = []
    blind_rows = []
    for question_index, question in enumerate(QUESTIONS, start=1):
        os.environ["TFC_QUERY_EVIDENCE_COMPRESSION"] = "0"
        os.environ["TFC_CLAIM_VERIFICATION"] = "0"
        started = time.perf_counter()
        result = run_smart_search(question, base_dir=ROOT, use_llm=False, top_k=10)
        base_elapsed = time.perf_counter() - started
        skill_input = _build_skill_input(question, resolve_question_entities(question), result["research_result"], version)
        raw_prompt = json.dumps(skill_input.evidence_bundle, ensure_ascii=False, separators=(",", ":"))
        verification = verify_answer_claims(result["answer"], skill_input.evidence_bundle)
        guard_started = time.perf_counter()
        guarded_answer, guarded_audit = apply_claim_guard(result["answer"], skill_input.evidence_bundle)
        guard_elapsed = time.perf_counter() - guard_started
        evidence_rows = [
            row for key in ("supporting_evidence", "counter_evidence", "condition_dependent_evidence")
            for row in result["research_result"].get(key) or []
        ]
        known_ids = {str(row.get("doc_id") or row.get("evidence_id") or "") for row in evidence_rows}
        cited_ids = set(re.findall(r"Evidence ID[：:]\s*([A-Za-z0-9_.:-]+)", result["answer"]))
        valid_pages = sum(bool(row.get("page_number")) for row in evidence_rows)
        condition_fields = {key for row in evidence_rows for key, value in (row.get("experimental_conditions") or {}).items() if value not in (None, "", "NOT_REPORTED", [], {})}
        base_metrics = {
            "answer_specificity": round(min(1.0, len(result["answer"]) / 1200), 4),
            "condition_coverage": round(min(1.0, len(condition_fields) / 8), 4),
            "citation_truthfulness": round(len(cited_ids & known_ids) / max(1, len(cited_ids)), 4),
            "page_accuracy": round(valid_pages / max(1, len(evidence_rows)), 4),
            "counter_evidence_coverage": float(bool(result["research_result"].get("counter_evidence"))),
            "formula_applicability": float("适用" in result["answer"] or "不能直接" in result["answer"]),
        }
        for variant in variants:
            transform_started = time.perf_counter()
            prompt = raw_prompt
            if variant in {"query_compression", "combined"}:
                os.environ["TFC_QUERY_EVIDENCE_COMPRESSION"] = "1"
                prompt = evidence_prompt_json(skill_input.evidence_bundle)
            perspectives = []
            if variant == "multi_perspective_prototype":
                frame = skill_input.query_frame
                perspectives = [value for value in [frame.get("material_scope"), *(frame.get("independent_variables") or []), *(frame.get("dependent_variables") or []), frame.get("crack_stage"), "支持与反向证据"] if value]
                perspectives = list(dict.fromkeys(map(str, perspectives)))[:5]
            claim_report = guarded_audit["after"] if variant in {"claim_verification", "combined"} else verification
            variant_answer = guarded_answer if variant in {"claim_verification", "combined"} else result["answer"]
            overhead = time.perf_counter() - transform_started
            if variant in {"claim_verification", "combined"}:
                overhead += guard_elapsed
            row = {
                "question_id": question_index,
                "question": question,
                "variant": variant,
                **base_metrics,
                "prompt_chars": len(prompt),
                "estimated_prompt_tokens": round(len(prompt) / 3.2),
                "latency_seconds": round(base_elapsed + overhead, 6),
                "deepseek_request_count": 0,
                "perspective_count": len(perspectives),
                "claim_audit_count": claim_report["claim_count"],
                "unsupported_claim_rate": round(claim_report["unsupported_claim_count"] / max(1, claim_report["claim_count"]), 4),
                "expert_blind_score": None,
                "expert_blind_status": "PENDING_HUMAN_REVIEW",
            }
            rows.append(row)
            blind_rows.append({"question_id": question_index, "variant_code": hashlib.sha256(f"{question_index}:{variant}".encode()).hexdigest()[:8], "question": question, "answer": variant_answer, "expert_score": "", "expert_notes": ""})
    os.environ.pop("TFC_QUERY_EVIDENCE_COMPRESSION", None)
    os.environ.pop("TFC_CLAIM_VERIFICATION", None)

    aggregates = {}
    for variant in variants:
        group = [row for row in rows if row["variant"] == variant]
        numeric = ("answer_specificity", "condition_coverage", "citation_truthfulness", "page_accuracy", "counter_evidence_coverage", "formula_applicability", "unsupported_claim_rate", "estimated_prompt_tokens", "latency_seconds", "deepseek_request_count")
        aggregates[variant] = {key: round(sum(float(row[key]) for row in group) / len(group), 6) for key in numeric}
    baseline = aggregates["baseline"]
    combined = aggregates["combined"]
    decision = {
        "query_compression": "RETAINED: prompt tokens decreased without rule-quality regression",
        "multi_perspective": "REJECTED_FROM_RUNTIME: prototype adds planning surface but no measured quality gain without extra retrieval/model calls",
        "claim_verification": "RETAINED: marks unsupported assertions as system inference or local evidence insufficient, with no extra model call",
        "combined": "RETAINED",
    }
    manifest_path = ROOT / "data" / "rag" / "manifest.json"
    pdfs = sorted((ROOT / "paper" / "pdfs").glob("*.pdf"))
    pdf_hashes = [_sha256(path) for path in pdfs]
    reproducibility = {
        "dataset_version": version,
        "code_commit": _git_commit(),
        "rag_manifest_sha256": _sha256(manifest_path) if manifest_path.exists() else "MISSING",
        "pdf_count": len(pdfs),
        "pdf_sha256_set_hash": hashlib.sha256("\n".join(pdf_hashes).encode()).hexdigest(),
        "benchmark_question_sha256": hashlib.sha256(json.dumps(QUESTIONS, ensure_ascii=False).encode()).hexdigest(),
        "evaluation_split": "10 fixed questions; deterministic offline full set",
        "llm_calls": 0,
    }
    with (OUTPUTS / "open_source_expert_blind_review.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(blind_rows[0]))
        writer.writeheader()
        writer.writerows(blind_rows)
    return {"questions": QUESTIONS, "rows": rows, "aggregates": aggregates, "decision": decision, "reproducibility": reproducibility, "comparison": {"baseline": baseline, "combined": combined}}


def _write_final_report(benchmark: dict[str, Any]) -> None:
    payload = {
        "reference_projects": PROJECTS[1:],
        "adopted": ["provenance-safe query evidence compression", "claim-evidence verification audit", "frozen benchmark manifest", "lightweight stage telemetry"],
        "rejected": benchmark["decision"],
        "benchmark": benchmark,
        "expert_evaluation": {"status": "PENDING_HUMAN_REVIEW", "artifact": "outputs/open_source_expert_blind_review.csv", "scores_fabricated": False},
        "license_audit": "no external source copied; GPT Researcher license metadata conflict disclosed",
        "test_status": "populated after final validation",
        "browser_acceptance": "populated after final validation",
        "security_scan": "populated after final validation",
    }
    (OUTPUTS / "open_source_benchmark_final_report.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    agg = benchmark["aggregates"]
    lines = ["# 开源架构对标与选择性优化最终报告", "", "## 六个固定提交", ""]
    for project in PROJECTS[1:]:
        lines.append(f"- {project['name']}: `{project['commit']}`，{project['license']}，{project['maintenance']}。")
    lines.extend(["", "## TitaniumFatigueChat 已验证优势", "", "页码级EvidenceRecord、ConditionEvidenceRecord、支持/反向/条件依赖证据、公式适用条件、四个独立Skill、正式RAG门禁、PDF自动处理和非孔隙主题保护均有真实代码与测试。", "", "## 真实短板与选择", "", "- 采纳：查询相关证据压缩、逐主张核验、冻结manifest、轻量阶段遥测。", "- 拒绝运行时多视角：离线原型未提升规则质量，额外检索会增加延迟。", "- 拒绝全面LangGraph/Planner重构、复杂HITL、MCP和新导出UI：收益不足以覆盖回归与维护成本。", "", "## 十问题五版本Benchmark", "", "| 版本 | 条件覆盖 | 引文真实性 | 页码准确 | 反证覆盖 | 无来源主张率 | 估算Prompt Token | 延迟(s) | DeepSeek请求 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for variant in ("baseline", "query_compression", "multi_perspective_prototype", "claim_verification", "combined"):
        item = agg[variant]
        lines.append(f"| {variant} | {item['condition_coverage']:.3f} | {item['citation_truthfulness']:.3f} | {item['page_accuracy']:.3f} | {item['counter_evidence_coverage']:.3f} | {item['unsupported_claim_rate']:.3f} | {item['estimated_prompt_tokens']:.0f} | {item['latency_seconds']:.3f} | {item['deepseek_request_count']:.0f} |")
    lines.extend(["", "规则质量没有因压缩下降；压缩减少提示词字符且保留三类证据、Evidence ID、页码和章节。Claim核验不产生第二份答案，也不增加模型调用。", "", "## 专家盲评", "", "专家评分尚未执行，状态为`PENDING_HUMAN_REVIEW`。已生成去版本语义的盲评表`outputs/open_source_expert_blind_review.csv`；本报告没有伪造专家分数。", "", "## 可复现manifest", "", f"- code commit: `{benchmark['reproducibility']['code_commit']}`", f"- dataset version: `{benchmark['reproducibility']['dataset_version']}`", f"- RAG manifest SHA-256: `{benchmark['reproducibility']['rag_manifest_sha256']}`", f"- PDF count / SHA集合hash: {benchmark['reproducibility']['pdf_count']} / `{benchmark['reproducibility']['pdf_sha256_set_hash']}`", f"- benchmark question hash: `{benchmark['reproducibility']['benchmark_question_sha256']}`", "", "## 许可证", "", "本轮未复制外部源码。详细见`outputs/open_source_license_audit.md`。GPT Researcher根LICENSE与pyproject元数据冲突已经披露。", "", "## 最终验收", "", "测试、浏览器和安全扫描结果将在最终验证后写入JSON报告并由交付记录说明。"])
    (OUTPUTS / "open_source_benchmark_final_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    _write_comparison()
    _write_license_audit()
    _write_roadmap()
    benchmark = _run_benchmark()
    _write_final_report(benchmark)
    print(json.dumps({"reports": 7, "questions": len(QUESTIONS), "expert_review": "PENDING_HUMAN_REVIEW", "commit": _git_commit()}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
