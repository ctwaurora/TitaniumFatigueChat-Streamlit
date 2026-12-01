"""Audit saved API receipts and paired source identity without calling a model."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'runs/20261108/qa_round4'


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def main():
    baseline = list(DEST.glob('baseline_*_B*.json'))
    assert len(baseline) == 45
    hashes = []
    for number in range(1,16):
        records = [read(DEST/f'baseline_{number:02}_{method}.json') for method in ['B0','B2','B3']]
        assert records[0]['parameters'] == records[1]['parameters'] == records[2]['parameters']
        left, right = records[1:]
        assert left['context_sha256'] == right['context_sha256']
        for r in [left, right]:
            context = r['prompt'].split('本次检索原文：\n',1)[1]
            assert hashlib.sha256(context.encode()).hexdigest() == r['context_sha256']
        assert records[0]['context_sha256'] is None
        hashes.append(left['context_sha256'])
    candidate = list(DEST.glob('candidate_*_B*.json'))
    assert len(candidate) == 14
    for label in ['paired_04','paired_09','paired_11','paired_15','new_1','new_2']:
        left,right = [read(DEST/f'candidate_{label}_{method}.json') for method in ['B2','B3']]
        assert left['context_sha256'] == right['context_sha256']
        assert left['prompt'].split('本次检索原文：\n',1)[1] == right['prompt'].split('本次检索原文：\n',1)[1]
    records = [read(f) for f in baseline+candidate]
    expected_parameters = records[0]['parameters']
    for record in records:
        assert record['parameters'] == expected_parameters
        metadata = record['metadata']
        assert metadata['requested_model'] == 'deepseek-chat'
        assert metadata['model'] == 'deepseek-flash'
        assert metadata['service_origin'] == 'https://api.deepseek.com'
        assert metadata['request_parameters']['temperature'] == expected_parameters['temperature']
        assert metadata['request_parameters']['max_tokens'] == expected_parameters['max_tokens']
        assert metadata['usage']['total_tokens'] == record['usage']['total_tokens']
    ids = [r.get('metadata',{}).get('id') for r in records]
    assert all(ids) and len(ids) == len(set(ids))
    invalid = [read(f) for f in DEST.glob('invalid_loader_candidate_*_B*.json')]
    assert len(invalid) == 14
    all_ids = ids + [r['metadata']['id'] for r in invalid]
    assert len(all_ids) == len(set(all_ids))
    result = dict(baseline_responses=len(baseline), candidate_responses=len(candidate),
                  baseline_paired_contexts=15, candidate_paired_contexts=6,
                  same_model_request_parameters=True, distinct_provider_response_ids=True,
                  invalid_loader_calls_excluded=14,
                  total_actual_provider_responses=len(all_ids),
                  total_tokens_including_invalid_loader_calls=sum(r['usage']['total_tokens'] for r in records+invalid),
                  actual_models=sorted({r['metadata']['model'] for r in records+invalid}),
                  server_fingerprints=sorted({r['metadata']['system_fingerprint'] for r in records+invalid}),
                  scientific_accuracy_certified=False)
    (DEST/'integrity.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result))


if __name__=='__main__':main()
