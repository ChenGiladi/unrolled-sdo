#!/usr/bin/env python3
"""Verify frozen evidence and rerun learned inference on both current v4 controls.

The default needs only the released synthetic files and requirements-reproduce.txt.
It does not rerun the historical classical solver or retrain the checkpoint.
All generated outputs are stored in a new reproduction_runs child directory.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
CODE = ROOT / 'code'
MODEL = CODE / 'results/controlled_benchmark_v2/model/unrolled_sdo_v2_parameters.json'
RUNS = ['confirmation_seed_9780000000', 'mindist5_seed_9780000000']
REGIMES = ['nominal', 'noise', 'shape_mismatch', 'pile_up']
METHODS = ['classical_sdo', 'full_sdo_unroll']
SOLVER_SHA256 = '29de9f43bf37eab26bf677a8a1aa8fb5c1d465b4afc0848ec54500e9a13017c1'

def output_directory(value: str | None) -> Path:
    parent = (ROOT / 'reproduction_runs').resolve()
    path = Path(value).resolve() if value else parent / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    if not path.is_relative_to(parent) or path == parent:
        raise ValueError('Output must be a new child of this repository\'s reproduction_runs/')
    if path.exists():
        raise ValueError(f'Output already exists: {path}')
    return path

def require_solver() -> None:
    path = CODE / 'reference_sdo/sdo.py'
    if not path.is_file():
        raise ValueError('Classical solver missing. See code/reference_sdo/README_PLACEMENT.txt; default reproduction needs no solver.')
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOLVER_SHA256:
        raise ValueError('Classical solver hash differs from the frozen source; see code/reference_sdo/README_PLACEMENT.txt.')

def run_stage(name: str, command: list[str], out: Path) -> None:
    print(f'[{name}]', flush=True)
    env = os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=str(CODE), SDO_OUTPUT_DIR=str(out / 'conference'))
    for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
        env[key] = '1'
    result = subprocess.run([sys.executable, *command], cwd=ROOT, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (out / f'{name}.log').write_text(result.stdout, encoding='utf-8')
    if result.returncode:
        print(result.stdout)
        raise RuntimeError(f'{name} failed ({result.returncode}); see {out / (name + ".log")}')

def check_evidence(directory: Path, out: Path) -> dict:
    import numpy as np
    from sdo_unroll.inference import infer_numpy, find_events
    from sdo_unroll.metrics import match_events

    params = json.loads(MODEL.read_text())
    summary = json.loads((directory / 'evaluation_summary.json').read_text())
    summary = {(r['method'], r['regime'], r['split']): r for r in summary['rows']}
    with (directory / 'trace_metrics.csv').open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    report = {'run': directory.name, 'cells': {}, 'learned_per_trace': []}
    # Recompute all 16 aggregate cells from per-trace TP/FP/FN, including validation.
    for split, count in [('validation',256), ('test',512)]:
        for regime in REGIMES:
            for method in METHODS:
                cell = [r for r in rows if (r['method'],r['regime'],r['split']) == (method,regime,split)]
                if len(cell) != count or len({r['trace_id'] for r in cell}) != count:
                    raise ValueError(f'Unexpected trace cardinality: {method}/{regime}/{split}')
                tp, fp, fn = [sum(int(r[k]) for r in cell) for k in ('tp','fp','fn')]
                if min(tp,fp,fn) < 0:
                    raise ValueError('Negative event count')
                p = tp/(tp+fp) if tp+fp else 0.
                r = tp/(tp+fn) if tp+fn else 0.
                f = 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.
                ref = summary[(method,regime,split)]
                np.testing.assert_allclose([p,r,f], [ref['precision'],ref['recall'],ref['f1']], rtol=0, atol=1e-12)
                report['cells'][f'{split}/{regime}/{method}'] = dict(n_traces=count,tp=tp,fp=fp,fn=fn,precision=p,recall=r,f1=f)

            with np.load(directory / 'inputs' / f'synthetic_{split}_{regime}.npz', allow_pickle=False) as inputs, \
                 np.load(directory / 'raw_predictions' / f'synthetic_{split}_{regime}_full_sdo_unroll.npz', allow_pickle=False) as raw:
                np.testing.assert_array_equal(inputs['trace_ids'], raw['trace_ids'])
                if len(inputs['signal']) != count:
                    raise ValueError('Input trace cardinality mismatch')
                ref = summary[('full_sdo_unroll',regime,split)]
                distance = int(ref['minimum_detection_distance_samples'])
                tolerance = int(ref['matching_tolerance_samples'])
                threshold = float(raw['threshold'])
                indexed = {r['trace_id']:r for r in rows if (r['method'],r['regime'],r['split']) == ('full_sdo_unroll',regime,split)}
                for i, signal in enumerate(inputs['signal']):
                    result = infer_numpy(signal, params)
                    # Raw predictions are stored as float32, so compare at their storage precision.
                    np.testing.assert_allclose(result['code'], raw['code'][i], rtol=2e-6, atol=2e-7)
                    positions, _ = find_events(result['code'], threshold, minimum_distance=distance)
                    n = int(raw['predicted_count'][i])
                    np.testing.assert_array_equal(positions, raw['predicted_positions'][i,:n])
                    truth = inputs['truth_positions'][i,:int(inputs['truth_count'][i])]
                    pairs, missed, false = match_events(truth, positions, tolerance)
                    tid = str(inputs['trace_ids'][i])
                    expected = indexed[tid]
                    actual = [len(pairs),len(false),len(missed)]
                    if actual != [int(expected[k]) for k in ('tp','fp','fn')]:
                        raise ValueError(f'Event mismatch: {tid}')
                    report['learned_per_trace'].append(dict(trace_id=tid,split=split,regime=regime,
                        code_max_abs_difference=float(np.max(np.abs(result['code']-raw['code'][i]))),
                        tp=actual[0],fp=actual[1],fn=actual[2],predicted_positions=positions.tolist()))
    report['learned_traces_recomputed'] = len(report['learned_per_trace'])
    report['status'] = 'PASS'
    (out / f'{directory.name}.json').write_text(json.dumps(report, indent=2)+'\n')
    return {k:v for k,v in report.items() if k != 'learned_per_trace'}

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', help='New child of reproduction_runs (default: UTC timestamp)')
    parser.add_argument('--plan', action='store_true', help='Print stages without creating files')
    parser.add_argument('--tests', action='store_true', help='Also run all tests; needs CPU PyTorch')
    parser.add_argument('--figures', action='store_true', help='Also regenerate the conference figure and plotted CSVs')
    parser.add_argument('--full-benchmarks', action='store_true', help='Also rerun both complete classical/learned comparisons (slow; requires original solver)')
    args = parser.parse_args()
    output = output_directory(args.output)
    if args.plan:
        print('Verify release hashes; recompute both v4 tables and all learned validation/test predictions;\n'
              'recompute conference bootstrap/response statistics and verify all conference macros.\n'
              f'Tests: {args.tests}; figures: {args.figures}; full solver benchmarks: {args.full_benchmarks}\nOutput: {output}')
        return 0
    from verify_release import verify
    files = verify()
    if args.full_benchmarks:
        require_solver()  # Preflight before any expensive stage or output creation.
    sys.path.insert(0, str(CODE))
    import numpy as np
    import scipy
    from threadpoolctl import threadpool_limits
    output.mkdir(parents=True)
    report = dict(status='RUNNING', files_verified=files, python=sys.version,
                  platform=platform.platform(), numpy=np.__version__, scipy=scipy.__version__,
                  timing_reproduction=False, training_reproduction=False, full_benchmarks=args.full_benchmarks)
    try:
        if args.tests:
            run_stage('tests',['-m','pytest','code/tests','-q','-p','no:cacheprovider'],output)
        report['runs'] = []
        with threadpool_limits(limits=1):
            for name in RUNS:
                print(f'[verify {name}: 3072 learned traces]',flush=True)
                report['runs'].append(check_evidence(CODE / 'results/controlled_benchmark_v4' / name, output))
        audit = 'experiments/conference_audit/'
        for name in ['bootstrap_f1_ci','classical_theta_stats','extract_numbers']:
            run_stage(name,[audit + name + '.py'],output)
        for name in ['f1_bootstrap.json','classical_theta.json']:
            actual = json.loads((output/'conference'/name).read_text())
            expected = json.loads((ROOT/audit/name).read_text())
            if actual != expected:
                raise ValueError(f'Conference audit differs: {name}')
        def macros(path):
            return [line for line in path.read_text().splitlines() if line.startswith('\\newcommand')]
        actual = macros(output/'conference/numbers.tex')
        if actual != macros(ROOT/audit/'numbers.reference.tex'):
            raise ValueError('Conference number macros differ from the paper reference')
        report['conference_macros_verified'] = len(actual)
        if args.figures:
            run_stage('conference_figures',[audit+'make_conf_figures.py'],output)
        if args.full_benchmarks:
            for distance,name in zip([1,5],RUNS):
                target = output / ('rerun_' + name)
                command = ['code/scripts/controlled_benchmark_v4.py','--model-json',str(MODEL),
                    '--output-dir',str(target),'--seed','9780000000','--validation-per-regime','256',
                    '--test-per-regime','512','--length','256','--sample-rate-hz','1000000',
                    '--signal-scale-adc','200','--energy-kev-per-adc','0.089','--threshold-grid-size','96',
                    '--minimum-distance',str(distance),'--tolerance','5','--runtime-repeats','1']
                run_stage('full_' + name,command,output)
                # Timing is deliberately excluded; compare all 16 point-score cells.
                fresh = json.loads((target/'evaluation_summary.json').read_text())['rows']
                old = json.loads((CODE/'results/controlled_benchmark_v4'/name/'evaluation_summary.json').read_text())['rows']
                keyed = {(r['split'],r['regime'],r['method']):r for r in old}
                if len(fresh)!=len(old): raise ValueError('Full benchmark cell count mismatch')
                for r in fresh:
                    q = keyed[(r['split'],r['regime'],r['method'])]
                    np.testing.assert_allclose([r[k] for k in ('precision','recall','f1')],
                                               [q[k] for k in ('precision','recall','f1')],rtol=0,atol=5e-5)
        report['status'] = 'PASS'
    except Exception as exc:
        report['status'] = 'FAIL'
        report['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        (output/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f'REPRODUCTION: PASS; report: {output / "verification.json"}')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
