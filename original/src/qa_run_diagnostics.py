"""Present the dataset actually used by a completed run, not a legacy global count."""
from pathlib import Path


def run_dataset_caption(base_dir, snapshot_meta):
    from src.run_snapshot import load_run_snapshot, RunSnapshotError
    run_id = str((snapshot_meta or {}).get('run_id') or '')
    if not run_id:
        return '运行记录未保存；本次检索范围未能核实。'
    try:
        snapshot = load_run_snapshot(run_id, base_dir=Path(base_dir))
    except (RunSnapshotError, OSError, ValueError):
        return f'运行记录：{run_id} · 本次数据集记录暂不可读，不能用全局统计替代。'
    label = '本次统一原文库' if snapshot.get('dataset_scope') == 'FULL_CURRENT_PRODUCTION_SOURCE_RAG' else '本次数据集'
    return (f"运行记录：{run_id} · {label}：{snapshot.get('dataset_version') or '未记录'} · "
            f"文献={snapshot.get('paper_count', '未记录')} · RAG={snapshot.get('rag_count', '未记录')} · "
            f"分块={snapshot.get('chunk_count', '未记录')}")
