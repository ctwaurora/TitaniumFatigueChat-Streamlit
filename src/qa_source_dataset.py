"""Describe the full source-analysis dataset without rewriting formal identity."""
import hashlib
import json
from pathlib import Path


def source_contract(base_dir, retrieval, formal_contract):
    from src.scientific_graph.literature import membership_snapshot
    root=Path(base_dir);membership=membership_snapshot(root)
    count=len(membership['paper_ids'])
    if (retrieval.get('unified_paper_count')!=count or
            retrieval.get('snapshot')!=membership['signature']):
        raise ValueError('SOURCE_RUN_DATASET_CHANGED')
    paths=[root/'data/rag/manifest.json',Path(membership['extension_release'])/'data/rag/manifest.json']
    manifests=[json.loads(p.read_text(encoding='utf-8-sig')) for p in paths]
    chunks=sum(sum(int(v) for v in m['document_counts'].values()) for m in manifests)
    identity=dict(snapshot=membership['signature'],
                  formal_manifest_sha256=hashlib.sha256(paths[0].read_bytes()).hexdigest(),
                  extension_manifest_sha256=hashlib.sha256(paths[1].read_bytes()).hexdigest(),
                  formal_dataset_hash=formal_contract['dataset_hash'])
    return dict(dataset_version='UNIFIED_SOURCE_'+membership['signature'],
                dataset_hash=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest(),
                dataset_fingerprint=membership['signature'],paper_count=count,rag_count=count,
                chunk_count=chunks,dataset_scope='FULL_CURRENT_PRODUCTION_SOURCE_RAG',
                formal_dataset_contract=formal_contract,source_dataset_binding=identity)
