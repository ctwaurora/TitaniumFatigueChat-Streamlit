"""Candidate extension of the existing cloud evidence exporter."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.export_cloud_evidence_bundle import export_cloud_evidence_bundle
from candidate_unified.paired_export import export_pair

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--format", choices=("legacy","paired"), required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    result=(export_pair if args.format=="paired" else export_cloud_evidence_bundle)(ROOT,args.output)
    if args.format=="paired":
        receipt=args.output.with_suffix(".receipt.json")
        receipt.write_text(json.dumps(result,indent=2),encoding="utf8")
    print(json.dumps({k:v for k,v in result.items() if k in ("schema","paper_count","archive_sha256","archive_bytes")}))
