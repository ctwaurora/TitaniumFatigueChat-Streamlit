"""Read-only, bounded projection of the existing graph. Never certifies evidence."""
from __future__ import annotations

import hashlib
import json
import re
import time
from functools import lru_cache
from pathlib import Path

from src.evidence_consumption import annotate_consumption, load_consumption_policy, consumption_version
from src.pdf_storage import resolve_pdf_path
from src.local_state_io import publication_read
from .retrieval import GraphIndex, condition_match
from .condition import query_conditions

GRAPH_FILES = ('graph_manifest.json', 'graph_quality_report.json', 'nodes.jsonl',
               'edges.jsonl', 'claims.jsonl', 'condition_bundles.jsonl')


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _rows(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8-sig').splitlines() if s.strip()]


def _stamp(path):
    path = Path(path)
    return (str(path), path.stat().st_size, path.stat().st_mtime_ns) if path.is_file() else (str(path), 0, 0)


@lru_cache(maxsize=4)
def _graph(directory, stamps):
    return GraphIndex(Path(directory))


def graph_location(root):
    root = Path(root)
    config = _read(root / 'config/scientific_graph_view.json')
    if config.get('read_only') is not True:
        raise ValueError('GRAPH_EXPLORER_REQUIRES_READ_ONLY_CONFIGURATION')
    directory = Path(config['graph_directory'])
    return directory if directory.is_absolute() else root / directory


class GraphExplorer:
    @publication_read
    def __init__(self, base_dir: Path, directory: Path | None = None):
        self.root = Path(base_dir).resolve()
        self.directory = Path(directory) if directory else graph_location(self.root)
        self.graph = _graph(str(self.directory), tuple(_stamp(self.directory / n) for n in GRAPH_FILES))
        self.edges_by_evidence = {}
        for edge in self.graph.edges:
            self.edges_by_evidence.setdefault(edge.get('evidence_id'), []).append(edge)
        self.manifest = _read(self.directory / 'graph_manifest.json')
        self.formal = {r['document_id']: r for r in _rows(self.root / 'data/system/active_formal_registry.jsonl')}
        self.policy = load_consumption_policy(self.root)
        self.evidence = {}
        self.claims = {}
        self.rejected = 0
        # GraphIndex's optional production filter can hold declared-layered
        # claims aside. The viewer must re-evaluate BOTH sets against the current
        # policy, including for the explicitly isolated candidate view.
        source_claims = {**self.graph.unverified_claims, **self.graph.claims}
        for cid, claim in source_claims.items():
            eid = claim['created_from']
            evidence = self.graph.nodes.get('EVIDENCE:' + eid, {})
            paper = self.formal.get(evidence.get('paper_id'), {})
            bundle = self.graph.bundles.get(claim.get('condition_bundle_id'), {})
            text = str(evidence.get('source_text') or '')
            if (not paper or evidence.get('source_hash') != paper.get('sha256')
                    or evidence.get('provenance_status') != 'PASS' or not text
                    or hashlib.sha256(text.encode()).hexdigest() != evidence.get('source_text_hash')
                    or not str(evidence.get('page', '')).isdigit() or int(evidence['page']) < 1
                    or not evidence.get('section') or bundle.get('paper_id') != evidence.get('paper_id')
                    or bundle.get('evidence_id') != eid or claim.get('paper_id') != evidence.get('paper_id')):
                self.rejected += 1
                continue
            annotated = annotate_consumption({**evidence, 'evidence_id': eid}, self.policy)
            # Historical EXACT_PAGE_QUOTE_VERIFIED is NOT independent L2 certification.
            verified = annotated.get('l2_status') == 'VERIFIED' and annotated.get('l3_eligible') is True
            self.evidence[eid] = {**annotated, 'l2_status': annotated.get('l2_status') or 'UNVERIFIED_LEGACY',
                                  'viewer_verified': verified}
            self.claims[cid] = claim
        self.version = hashlib.sha256(json.dumps([
            [_stamp(self.directory / n) for n in GRAPH_FILES],
            _stamp(self.root / 'data/system/active_formal_registry.jsonl'),
            _stamp(self.root / 'data/system/layered_evidence_consumption.json'),
            _stamp(self.root / 'data/rag/manifest.json'), consumption_version(self.root)], sort_keys=True).encode()).hexdigest()

    def stats(self):
        return {'graph_version': self.manifest.get('graph_version'),
                'source_corpus_version': self.manifest.get('source_corpus_version'),
                'nodes': len(self.graph.nodes), 'edges': len(self.graph.edges),
                'claims': len(self.graph.claims) + len(self.graph.unverified_claims),
                'papers': sum(n.get('entity_type') == 'Paper' for n in self.graph.nodes.values()),
                'current_sha_bound_claims': len(self.claims),
                'independent_l2_l3_verified_claims': sum(e['viewer_verified'] for e in self.evidence.values()),
                'rejected_source_bindings': self.rejected,
                'node_types': sorted({n['entity_type'] for n in self.graph.nodes.values()}),
                'relation_types': sorted({e['relation_type'] for e in self.graph.edges}),
                'read_only': True, 'production_activation': False}

    def choices(self, kind):
        return sorted(n['canonical_name'] for n in self.graph.nodes.values() if n.get('entity_type') == kind)

    def _edge_is_bound(self, edge, evidence):
        if (edge.get('source_hash') != evidence['source_hash'] or edge.get('paper_id') != evidence['paper_id']
                or edge.get('source_text_hash') != evidence['source_text_hash']):
            return False
        for nid in (edge['source_id'], edge['target_id']):
            node = self.graph.nodes.get(nid, {})
            kind = node.get('entity_type')
            if not kind: return False
            if kind == 'Paper' and nid != 'PAPER:' + evidence['paper_id']: return False
            if kind == 'Evidence' and nid != evidence['node_id']: return False
            if kind == 'ConditionBundle' and nid != evidence['condition_bundle_id']: return False
            claim = self.claims.get(nid, {})
            if kind == 'ScientificClaim' and (node.get('paper_id') != evidence['paper_id']
                    or claim.get('created_from') != edge['evidence_id']): return False
        return True

    def subgraph(self, query='', *, view='verified', material='', process='', conditions=None,
                 paper_id='', focus_ids=(), evidence_ids=None, node_types=(), max_nodes=100, max_edges=150):
        started = time.perf_counter()
        if view not in {'verified', 'candidate'}:
            raise ValueError('UNKNOWN_GRAPH_VIEW')
        max_nodes = min(100, max(1, int(max_nodes)))
        max_edges = min(150, max(0, int(max_edges)))
        conditions = {k: v for k, v in (conditions or {}).items() if k in {'R_ratio', 'temperature', 'fatigue_regime'} and v != ''}
        if material: conditions['material'] = material
        if process: conditions['manufacturing_process'] = process
        seeds = set(str(x) for x in focus_ids if str(x) in self.graph.nodes)
        if len(seeds) > 8: raise ValueError('TOO_MANY_EXPANSION_SEEDS')
        needle = str(query)[:300].strip().casefold()
        if needle:
            seeds |= self.graph.seeds(needle, query_conditions(needle))
            seeds |= {nid for nid, node in self.graph.nodes.items()
                      if needle in str(node.get('canonical_name', '')).casefold() or needle == nid.casefold()}
        if paper_id: seeds.add('PAPER:' + paper_id)
        distance = self.graph.expand(seeds, max_hops=2) if seeds else {}
        candidates = []
        for cid, claim in self.claims.items():
            evidence = self.evidence[claim['created_from']]
            if view == 'verified' and not evidence['viewer_verified']: continue
            if view == 'candidate' and evidence['viewer_verified']: continue
            if paper_id and claim['paper_id'] != paper_id: continue
            if evidence_ids is not None and claim['created_from'] not in evidence_ids: continue
            if evidence_ids is None and seeds and cid not in distance and 'EVIDENCE:' + claim['created_from'] not in distance: continue
            if evidence_ids is None and needle and not seeds: continue
            bundle = self.graph.bundles[claim['condition_bundle_id']]
            if conditions and (any(bundle.get(k) in {None, 'NOT_REPORTED', ''} for k in conditions)
                               or condition_match(conditions, bundle)[1]): continue
            candidates.append((distance.get(cid, 3), cid))
        candidates.sort()
        selected_nodes = set()
        selected_evidence = set()
        for _, cid in candidates:
            claim = self.claims[cid]; eid = claim['created_from']; evidence = self.evidence[eid]
            package = {cid, 'EVIDENCE:' + eid, claim['condition_bundle_id'], 'PAPER:' + evidence['paper_id']}
            for edge in self.edges_by_evidence.get(eid, []):
                if self._edge_is_bound(edge, evidence):
                    package.update((edge['source_id'], edge['target_id']))
            package &= self.graph.nodes.keys()
            if len(selected_nodes | package) > max_nodes: continue
            selected_nodes |= package; selected_evidence.add(eid)
        if node_types:
            selected_nodes = {nid for nid in selected_nodes if self.graph.nodes[nid]['entity_type'] in node_types}
        nodes = []
        for nid in sorted(selected_nodes):
            node = self.graph.nodes[nid]
            status = ('VERIFIED' if view == 'verified' else 'CANDIDATE_NOT_VERIFIED')
            label = str(node.get('canonical_name') or nid)
            if node['entity_type'] == 'Evidence':
                label = f"原文证据 · p.{node.get('page', '?')}"
            elif node['entity_type'] == 'ConditionBundle':
                bundle = self.graph.bundles.get(nid, {})
                label = ' · '.join(str(bundle[k]) for k in ('material','manufacturing_process','R_ratio')
                                   if bundle.get(k) not in (None, '', 'NOT_REPORTED')) or '条件组合（登记字段不完整）'
            nodes.append({'data': {'id': nid, 'label': label,
                                   'kind': node['entity_type'], 'evidence_status': status}})
        edges = []
        for i, edge in enumerate(self.graph.edges):
            if (edge.get('evidence_id') in selected_evidence and edge['source_id'] in selected_nodes
                    and edge['target_id'] in selected_nodes):
                evidence = self.evidence[edge['evidence_id']]
                if not self._edge_is_bound(edge, evidence): continue
                edges.append({'data': {'id': 'edge-' + str(i), 'source': edge['source_id'], 'target': edge['target_id'],
                    'label': edge['relation_type'], 'evidence_id': edge['evidence_id'],
                    'evidence_status': 'VERIFIED' if view == 'verified' else 'CANDIDATE_NOT_VERIFIED'}})
        edge_truncated = len(edges) > max_edges
        edges = edges[:max_edges]
        # Do not strand facts after the edge cap: show only real connected endpoints.
        endpoints = {e['data'][k] for e in edges for k in ('source', 'target')}
        nodes = [n for n in nodes if n['data']['id'] in endpoints]
        return {'nodes': nodes, 'edges': edges, 'view': view, 'version': self.version,
                'candidate_claim_count': len(candidates), 'truncated': edge_truncated or len(candidates) > len(selected_evidence),
                'query_ms': round((time.perf_counter() - started) * 1000, 2),
                'allowed_node_ids': [n['data']['id'] for n in nodes],
                'evidence_ids': sorted({e['data']['evidence_id'] for e in edges})}

    def details(self, node_id, *, view='verified'):
        if view not in {'verified', 'candidate'}:
            raise ValueError('UNKNOWN_GRAPH_VIEW')
        node = self.graph.nodes.get(node_id)
        if not node: raise ValueError('UNKNOWN_NODE')
        eids = {e.get('evidence_id') for e in self.graph.edges
                if node_id in {e['source_id'], e['target_id']}}
        sources = []
        for eid in sorted(eids - {None}):
            e = self.evidence.get(eid)
            if not e or view == 'verified' and not e['viewer_verified']: continue
            if view == 'candidate' and e['viewer_verified']: continue
            paper = self.formal[e['paper_id']]
            sources.append({'evidence_id': eid, 'paper_id': e['paper_id'], 'title': paper['title'],
                'doi': paper.get('doi') or '', 'page': e['page'], 'section': e['section'],
                'pdf_sha256': e['source_hash'], 'source_text_hash': e['source_text_hash'],
                'source_text': e['source_text'], 'evidence_role': e.get('evidence_role'),
                'l2_status': e['l2_status'], 'l3_eligible': e['viewer_verified'],
                'conditions': self.graph.bundles[e['condition_bundle_id']]})
            if len(sources) >= 12: break
        return {'id': node_id, 'kind': node['entity_type'], 'label': node.get('canonical_name') or node_id,
                'properties': {k: v for k, v in node.items() if k not in {'source_text', 'canonical_name'}},
                'sources': sources}

    def pdf_source(self, paper_id):
        paper = self.formal.get(paper_id)
        if not paper: raise ValueError('NON_FORMAL_SOURCE_FORBIDDEN')
        from src.pdf_storage import verified_pdf_path
        path = verified_pdf_path(paper['local_file_path'], paper['sha256'], self.root)
        if _pdf_digest(str(path), _stamp(path)) != paper['sha256']:
            raise ValueError('SOURCE_PDF_SHA_MISMATCH')
        return path


@lru_cache(maxsize=32)
def _pdf_digest(path, stamp):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def qa_evidence_context(result, answer=''):
    research = (result or {}).get('research_result') or {}
    rows = [r for name in ('supporting_evidence', 'counter_evidence',
        'condition_dependent_evidence', 'alternative_mechanism_evidence', 'supporting_context_evidence',
        'limitation_evidence', 'review_background_evidence', 'retrieved_evidence_pool', 'selected_evidence_bundle')
        for r in research.get(name, []) if isinstance(r, dict)]
    retrieved = {str(r.get('evidence_id') or r.get('doc_id')) for r in rows
                 if r.get('evidence_id') or (r.get('index_type') == 'evidence' and str(r.get('doc_id', '')).startswith('EV_'))}
    retrieved.update(str(r['doc_id']) for r in research.get('read_completed_sources',[]) if r.get('graph_source'))
    cited = set(re.findall(r'EV_[A-Za-z0-9]+|LG_[A-Za-z0-9]+', str(answer))) & retrieved
    return {'retrieved': retrieved, 'cited': cited}
