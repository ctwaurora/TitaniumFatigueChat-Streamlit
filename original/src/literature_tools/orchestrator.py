"""Append-only candidate workflow, separate from the project's scientific core.

This class records externally supplied gate proofs. It does not *perform* the
Material/Evidence/Scientific Gates and cannot write the Active registry/RAG.
Only RETRIEVAL_VERIFIED represents a completely ingested new Formal document.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


STATES = (
    "DISCOVERED", "METADATA_VERIFIED", "OA_RESOLVED", "FULLTEXT_DOWNLOAD_QUEUED",
    "PDF_DOWNLOADED", "FULLTEXT_VALIDATED", "MATERIAL_SCREENED",
    "SCIENTIFIC_SCOPE_SCREENED", "DEDUPLICATED", "TIER_ASSIGNED", "DEEP_READ",
    "PAPER_CARD_COMPLETE", "EVIDENCE_EXTRACTED", "CONDITION_EVIDENCE_EXTRACTED",
    "FORMULA_EXTRACTED", "FORMAL_ACCEPTED", "COPIED_TO_ACTIVE_PDFS",
    "ACTIVE_REGISTRY_UPDATED", "RAG_INGESTED", "RETRIEVAL_VERIFIED",
)


@dataclass(frozen=True)
class WorkflowSnapshot:
    candidate_id: str
    state: str
    document_id: str
    proofs: dict[str, dict[str, Any]]

    @property
    def counted_as_formal(self) -> bool:
        return self.state == "RETRIEVAL_VERIFIED"


class LiteratureOrchestrator:
    def __init__(self, journal: Path) -> None:
        self.journal = Path(journal)
        self._events: list[dict[str, Any]] = []
        if self.journal.is_file():
            with self.journal.open("r", encoding="utf-8") as stream:
                self._events = [json.loads(line) for line in stream if line.strip()]

    def snapshot(self, candidate_id: str) -> WorkflowSnapshot | None:
        events = [item for item in self._events if item.get("candidate_id") == candidate_id and item.get("event") == "TRANSITION"]
        if not events:
            return None
        proofs = {item["state"]: item["proof"] for item in events}
        last = events[-1]
        return WorkflowSnapshot(candidate_id, last["state"], last.get("document_id") or "", proofs)

    def _append(self, event: dict[str, Any]) -> None:
        self.journal.parent.mkdir(parents=True, exist_ok=True)
        with self.journal.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        self._events.append(event)

    @staticmethod
    def _validate(state: str, proof: dict[str, Any]) -> None:
        required: dict[str, tuple[str, ...]] = {
            "DISCOVERED": ("source", "canonical_title"),
            "METADATA_VERIFIED": ("provider", "source_url", "verified_fields"),
            "OA_RESOLVED": ("source_url", "access_basis"),
            "FULLTEXT_DOWNLOAD_QUEUED": ("queue_id",),
            "PDF_DOWNLOADED": ("path", "sha256", "bytes"),
            "FULLTEXT_VALIDATED": ("valid_pdf", "page_count", "full_text_available"),
            "MATERIAL_SCREENED": ("material_gate_pass",),
            "SCIENTIFIC_SCOPE_SCREENED": ("scientific_scope_pass",),
            "DEDUPLICATED": ("dedup_pass", "canonical_document_id"),
            "TIER_ASSIGNED": ("tier",),
            "DEEP_READ": ("page_record_path", "page_coverage_ratio"),
            "PAPER_CARD_COMPLETE": ("card_path", "audit_report_path", "audit_status", "card_completeness"),
            "EVIDENCE_EXTRACTED": ("record_count",),
            "CONDITION_EVIDENCE_EXTRACTED": ("record_count",),
            "FORMULA_EXTRACTED": ("formula_gate_status",),
            "COPIED_TO_ACTIVE_PDFS": ("path", "sha256"),
            "ACTIVE_REGISTRY_UPDATED": ("document_id",),
            "RAG_INGESTED": ("document_id", "chunk_count"),
            "RETRIEVAL_VERIFIED": ("title_pass", "doi_pass", "semantic_pass"),
        }
        missing = [key for key in required.get(state, ()) if key not in proof or proof[key] in (None, "")]
        if missing:
            raise ValueError(f"{state}_MISSING_PROOF: {missing}")
        if state == "METADATA_VERIFIED" and (
            proof.get("critical_conflicts") or not {"title", "authors", "year", "DOI"}.issubset(set(proof["verified_fields"]))
        ):
            raise ValueError("METADATA_NOT_VERIFIED")
        if state == "OA_RESOLVED" and proof["access_basis"] not in {"PUBLIC_OA", "AUTHORIZED_INSTITUTIONAL", "OFFICIAL_REPOSITORY"}:
            raise ValueError("ACCESS_BASIS_NOT_ALLOWED")
        if state == "FULLTEXT_VALIDATED" and (
            proof["valid_pdf"] is not True or proof["full_text_available"] is not True or int(proof["page_count"]) < 3
        ):
            raise ValueError("FULLTEXT_NOT_VALIDATED")
        for flag_state, key in (("MATERIAL_SCREENED", "material_gate_pass"), ("SCIENTIFIC_SCOPE_SCREENED", "scientific_scope_pass"), ("DEDUPLICATED", "dedup_pass")):
            if state == flag_state and proof[key] is not True:
                raise ValueError(f"{state}_FAILED")
        if state == "DEEP_READ" and float(proof["page_coverage_ratio"]) < 0.95:
            raise ValueError("DEEP_READ_COVERAGE_INSUFFICIENT")
        if state == "DEEP_READ" and not Path(str(proof["page_record_path"])).is_file():
            raise ValueError("DEEP_READ_RECORD_NOT_FOUND")
        if state == "PAPER_CARD_COMPLETE" and (
            proof["audit_status"] != "pass" or proof["card_completeness"] != "COMPLETE"
        ):
            raise ValueError("PAPER_CARD_INCOMPLETE")
        if state == "PAPER_CARD_COMPLETE":
            card_path = Path(str(proof["card_path"]))
            report_path = Path(str(proof["audit_report_path"]))
            if not card_path.is_file() or not report_path.is_file():
                raise ValueError("PAPER_CARD_ARTIFACT_MISSING")
            card = card_path.read_text(encoding="utf-8")
            audit = json.loads(report_path.read_text(encoding="utf-8"))
            if not all(f"## {number:02d}" in card for number in range(1, 17)) or "Card completeness: Complete" not in card:
                raise ValueError("PAPER_CARD_CONTENT_INCOMPLETE")
            if audit.get("summary", {}).get("status") != "pass" or audit.get("summary", {}).get("errors") != 0:
                raise ValueError("PAPER_CARD_AUDIT_NOT_PASS")
        if state in {"PDF_DOWNLOADED", "COPIED_TO_ACTIVE_PDFS"}:
            path = Path(str(proof["path"]))
            if not path.is_file():
                raise ValueError("PDF_PROOF_FILE_MISSING")
            with path.open("rb") as stream:
                if stream.read(5) != b"%PDF-":
                    raise ValueError("PDF_PROOF_MAGIC_INVALID")
            hasher = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    hasher.update(block)
            digest = hasher.hexdigest()
            if digest.lower() != str(proof["sha256"]).lower():
                raise ValueError("PDF_PROOF_HASH_MISMATCH")
        if state in {"EVIDENCE_EXTRACTED", "CONDITION_EVIDENCE_EXTRACTED"} and int(proof["record_count"]) < 1:
            raise ValueError(f"{state}_EMPTY")
        if state == "FORMULA_EXTRACTED" and proof["formula_gate_status"] not in {"PASS", "NOT_APPLICABLE"}:
            raise ValueError("FORMULA_GATE_NOT_RESOLVED")
        if state == "RAG_INGESTED" and int(proof["chunk_count"]) < 1:
            raise ValueError("RAG_EMPTY")
        if state == "RETRIEVAL_VERIFIED" and any(proof[key] is not True for key in ("title_pass", "doi_pass", "semantic_pass")):
            raise ValueError("RETRIEVAL_NOT_VERIFIED")

    def transition(self, candidate_id: str, state: str, proof: dict[str, Any], *, document_id: str = "") -> WorkflowSnapshot:
        if not candidate_id or state not in STATES:
            raise ValueError("INVALID_CANDIDATE_OR_STATE")
        current = self.snapshot(candidate_id)
        if current is None:
            if state != "DISCOVERED":
                raise ValueError("FIRST_STATE_MUST_BE_DISCOVERED")
        else:
            expected = STATES[STATES.index(current.state) + 1] if current.state != STATES[-1] else None
            if state == current.state and current.proofs[state] == proof:
                return current
            if state != expected:
                raise ValueError(f"INVALID_TRANSITION_{current.state}_TO_{state}; EXPECTED_{expected}")
        self._validate(state, proof)
        if state in {"DEDUPLICATED", "ACTIVE_REGISTRY_UPDATED", "RAG_INGESTED"}:
            proved_id = proof.get("canonical_document_id") or proof.get("document_id")
            if document_id and document_id != proved_id:
                raise ValueError("DOCUMENT_ID_PROOF_MISMATCH")
            document_id = str(proved_id)
        elif current:
            document_id = current.document_id
        self._append({
            "event": "TRANSITION", "candidate_id": candidate_id, "state": state,
            "document_id": document_id, "proof": proof,
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
        return self.snapshot(candidate_id)  # type: ignore[return-value]

    def record_failure(self, candidate_id: str, *, stage: str, reason: str, provider: str = "") -> None:
        if not candidate_id or not stage or not reason:
            raise ValueError("FAILURE_RECORD_INCOMPLETE")
        self._append({
            "event": "FAILURE", "candidate_id": candidate_id, "stage": stage,
            "reason": reason, "provider": provider,
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
