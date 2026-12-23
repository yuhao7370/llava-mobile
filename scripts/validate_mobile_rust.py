"""Supervise the real mobile Rust/C++ pipeline on this Windows host."""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
from llava_mobile.jobs import run_job, write_json
from llava_mobile.resources import Policy, collect_snapshot, apply_current_process_limits
from validate_qwen import probe_worker_decision
ROOT = Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--backend',choices=['resident','compact','hybrid'],required=True);p.add_argument('--model',choices=['qwen','llava'],default='qwen');p.add_argument('--worker',action='store_true');args=p.parse_args()
    if args.worker:
        output=Path(os.environ['LLAVA_RUN_DIR']); request=json.loads((output/'request.json').read_text(encoding="utf-8"))
        policy=Policy(**request['policy']); apply_current_process_limits(policy,kind='reference')
        if not probe_worker_decision(collect_snapshot(ROOT),'reference',policy).allowed: return 2
        env={**os.environ,'PATH':str(ROOT/'.cache/native/host')+os.pathsep+os.environ['PATH']}
        if args.model == 'qwen':
            ref=json.loads((ROOT/'.dev/qwen/mobile-reference-latest.json').read_text(encoding="utf-8"))
            bundle=ROOT/'models/bundles/qwen3.5-0.8b-mobile-fp32-v1'
            fixtures=Path(ref['report_path']).parent
        else:
            catalog=json.loads((ROOT/'apps/chat/src-tauri/mobile-model.json').read_text(encoding="utf-8"))
            bundle=ROOT/'dist/models'/catalog['id']
            fixtures=ROOT/'apps/chat/public/example-pier.png'
        with (output/'native.log').open('w',encoding='utf-8') as log:
            result=subprocess.run([str(ROOT/'.cache/cargo-target/release/mobile-pack-verify.exe'),
                str(bundle),str(fixtures),args.backend],
                env=env,stdout=log,stderr=subprocess.STDOUT)
        write_json(output/'worker-result.json',{'worker_status':'succeeded' if result.returncode==0 else 'failed',
            'backend':args.backend,'exit_code':result.returncode})
        return result.returncode
    snapshot=collect_snapshot(ROOT);base=Policy.load(ROOT)
    policy=replace(base,allow_gpu=False,block_heavy_while_training=snapshot.training_status!='unknown',
        estimated_memory_gib={**base.estimated_memory_gib,'reference':5.0})
    report=run_job(ROOT,'reference',[sys.executable,'-u',str(Path(__file__).resolve()),'--backend',args.backend,'--model',args.model,'--worker'],
        {'stage':'mobile-rust','backend':args.backend,'model':args.model},policy,snapshot_provider=lambda:snapshot,timeout_seconds=1800)
    write_json(ROOT/f'.dev/{args.model}/rust-{args.backend}-latest.json',report)
    print(json.dumps({k:report.get(k) for k in ['status','report_path','elapsed_seconds','peak_job_committed_mib']}))
    return 0 if report['status']=='succeeded' else 1

if __name__=='__main__':raise SystemExit(main())
