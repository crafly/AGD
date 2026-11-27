#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
except ImportError as error:
    raise SystemExit(f'{error}\nInstall with: python -m pip install -r requirements_ssh_suite.txt')

from ssh_suite.core import FACTORS
from ssh_suite.data import prepare
from ssh_suite.inference import baseline_experiment, descriptives, main_ed_id, main_fd, main_robustness
from ssh_suite.spatial import njit

ROOT=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser(description='Paper-audited SSH baselines and complete AD-GD main experiment')
    p.add_argument('--data-dir',type=Path,default=ROOT.parent)
    p.add_argument('--results-dir',type=Path,default=ROOT.parent/'results_ssh_suite_paper_literal')
    p.add_argument('--mode',choices=['all','main','baseline'],default='all')
    p.add_argument('--b-perm',type=int,default=1000)
    p.add_argument('--b-detector',type=int,default=10000)
    p.add_argument('--b-boot',type=int,default=10000)
    p.add_argument('--b-cluster',type=int,default=10000)
    p.add_argument('--alpha',type=float,default=.05)
    p.add_argument('--bins',type=int,default=6)
    p.add_argument('--jobs',type=int,default=4,help='Shared-memory worker threads for exact qs permutations')
    p.add_argument('--seed',type=int,default=20260918)
    p.add_argument('--qs-permutation',choices=['both','labels'],default='both')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--no-figures',action='store_true')
    p.add_argument('--allow-slow-qs',action='store_true',help='Explicitly allow unaccelerated full qs runs')
    p.add_argument('--smoke',action='store_true',help='19 draws per task; diagnostic only, NOT formal results')
    args=p.parse_args()
    if args.smoke:
        args.b_perm=args.b_detector=args.b_boot=args.b_cluster=19
    if min(args.b_perm,args.b_detector,args.b_boot,args.b_cluster,args.jobs)<1 or not 0<args.alpha<.5:
        p.error('Positive draw counts/jobs and 0<alpha<0.5 required')
    if args.mode in ('all','baseline') and args.b_perm>100 and njit is None and not args.allow_slow_qs:
        raise SystemExit('Full baseline run requires numba. Install requirements_ssh_suite.txt before running.')
    output=args.results_dir.resolve()
    output.mkdir(parents=True,exist_ok=True)
    frame,flow,source=prepare(args.data_dir)
    config={k:v for k,v in vars(args).items() if k not in ('resume','data_dir','results_dir','jobs','no_figures','mode')}
    code_digest=hashlib.sha256()
    for code_path in [Path(__file__).resolve()]+sorted((ROOT/'ssh_suite').glob('*.py')):
        code_digest.update(code_path.name.encode('utf-8'))
        code_digest.update(code_path.read_bytes())
    identity=dict(config=config,city_sha256=source['city_sha256'],country_sha256=source['country_sha256'],
                  computation_code_sha256=code_digest.hexdigest())
    manifest_path=output/'manifest.json'
    if manifest_path.exists():
        previous=json.loads(manifest_path.read_text(encoding='utf-8'))
        if not args.resume:
            raise SystemExit('Results directory already has a manifest. Use a new directory or --resume; no overwrite.')
        if previous['identity']!=identity:
            raise SystemExit('Resume configuration/input hashes differ. Use a new results directory.')
        manifest=previous
    else:
        if any(output.iterdir()):
            raise SystemExit('Results directory is not empty and has no manifest; choose a new directory.')
        manifest=dict(identity=identity,completed_stages=[],sources=source,
                      factors=list(FACTORS),python=sys.version,numpy=np.__version__,pandas=pd.__version__,
                      platform=platform.platform(),
                      formal=(not args.smoke and args.b_perm >= 1000
                              and min(args.b_detector,args.b_boot,args.b_cluster) >= 10000),
                      fd_tail='greater_or_equal_add_one',
                      main_ED_ID_scale='paper_defined_normalized_S_not_raw_C',
                      main_output='raw_C_statistics_and_q_plus_paper_defined_final_FD',
                      baseline_output='native_paper_indices_no_additional_normalization',
                      information_estimator='equal_width_histogram_on_original_POP_MAX',
                      log_base_2023='natural_log_nats',log_base_2026='log2_bits_author_code',
                      main_ED_ID_bootstrap_interval='alpha,1-alpha (90% at alpha=.05)',
                      robustness_bootstrap_intervals={'paper_literal':'alpha,1-alpha (90% at alpha=.05)',
                                                      'two_sided_95':'alpha/2,1-alpha/2 (95% at alpha=.05)'})
    def save_manifest():
        manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    save_manifest()
    data_dir=output/'data'
    data_dir.mkdir(exist_ok=True)
    frame.to_csv(data_dir/'analysis_data.csv',index=False,encoding='utf-8-sig')
    flow.to_csv(data_dir/'data_flow.csv',index=False,encoding='utf-8-sig')
    descriptives(frame,data_dir)
    expected={'Africa':1275,'Asia':1793,'Europe':1392,'North America':1447,'South America':1040,'Oceania':323}
    counts=frame.CONTINENT.value_counts().to_dict()
    print(f'[data] cities={len(frame)}, countries={frame.ADM0_A3.nunique()}, continents={counts}',flush=True)
    if counts!=expected:
        print('WARNING: sample counts differ from 5.1.x cross-check. No data adjusted to match.',flush=True)
    def stage(name,func):
        if name in manifest['completed_stages']:
            print(f'[resume] skip completed {name}',flush=True)
            return
        started=time.time()
        result=func()
        if isinstance(result,dict):
            manifest[name+'_details']=result
        manifest['completed_stages'].append(name)
        manifest[name+'_seconds']=time.time()-started
        save_manifest()
    main_dir,baseline_dir=output/'main',output/'baselines'
    main_dir.mkdir(exist_ok=True)
    baseline_dir.mkdir(exist_ok=True)
    if args.mode in ('all','main'):
        stage('main_fd',lambda:main_fd(frame,main_dir,args.b_perm,args.seed,args.alpha))
        stage('main_ed_id',lambda:main_ed_id(frame,main_dir,args.b_detector,args.seed,args.alpha))
        stage('main_robustness',lambda:main_robustness(frame,main_dir,args.b_perm,args.b_boot,args.b_cluster,args.seed,args.alpha))
    if args.mode in ('all','baseline'):
        stage('baseline_fd_and_points',lambda:baseline_experiment(frame,baseline_dir,args.b_perm,args.seed,args.alpha,
                   args.bins,args.jobs,args.resume,args.qs_permutation,args.allow_slow_qs))
    if not args.no_figures:
        from make_suite_figures import make_figures
        # Re-run figures on resume when another mode has subsequently been added.
        make_figures(output)
    print(f'COMPLETE: {output}',flush=True)
    if not manifest['formal']:
        print('WARNING: diagnostic/reduced-draw run, not the requested formal experiment.',flush=True)


if __name__=='__main__':
    main()
