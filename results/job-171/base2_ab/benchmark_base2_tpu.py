"""Run the frozen three-line ablation on TPU. No JAX import in supervisor."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
import traceback

HASHES = {
    'before': '8e6bffcb41d2bfaa97a4faa08c9e6168b183fd64ef6ac312fc0968d82797b676',
    'after': '33c79f4875d2c303d7325ba7eb07a5791d68b5a0f466dfe6ea0508048d81ced3',
}
SHAPE = (1, 96, 8192, 128)
USEFUL_FLOPS = 4 * SHAPE[0] * SHAPE[1] * SHAPE[3] * SHAPE[2] * (SHAPE[2] + 1) // 2


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def summarize(samples):
    import numpy as np
    return {'samples_ms': samples, 'count': len(samples),
            'median_ms': statistics.median(samples), 'mean_ms': statistics.mean(samples),
            'min_ms': min(samples), 'max_ms': max(samples),
            'std_ms': float(np.std(samples)),
            'p5_ms': float(np.percentile(samples, 5)),
            'p95_ms': float(np.percentile(samples, 95))}


def validate(actual, expected):
    import numpy as np
    a, b = (x.astype(np.float64).ravel() for x in (actual, expected))
    difference = np.abs(a - b)
    cosine = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    result = {'finite': bool(np.isfinite(a).all()), 'cosine_similarity': cosine,
              'max_abs_diff': float(difference.max()),
              'mean_abs_diff': float(difference.mean()),
              'relative_l2_error': float(np.linalg.norm(a-b) / np.linalg.norm(b)),
              'atol': 0.01, 'rtol': 0.01, 'pass': False}
    np.testing.assert_allclose(actual, expected, atol=0.01, rtol=0.01)
    assert result['finite'] and cosine >= 0.9999, result
    result['pass'] = True
    return result


def reference(qkv, rows):
    import numpy as np
    q, k, v = qkv
    pieces = []
    for start in range(0, len(rows), 8):
        selected = rows[start:start+8]
        scores = np.einsum('bhqd,bhkd->bhqk', q[:, :, selected], k, optimize=True)
        scores *= 1.0 / math.sqrt(q.shape[-1])
        visible = np.arange(k.shape[-2])[None, :] <= selected[:, None]
        scores = np.where(visible[None, None], scores, -np.inf)
        scores -= np.max(scores, axis=-1, keepdims=True)
        weights = np.exp(scores)
        weights /= np.sum(weights, axis=-1, keepdims=True)
        pieces.append(np.einsum('bhqk,bhkd->bhqd', weights, v, optimize=True))
    return np.concatenate(pieces, axis=2)


def parse_trace(directory, expected_count):
    import xplane_pb2
    events, selected, planes = [], [], []
    files = sorted(directory.rglob('*.xplane.pb'))
    for path in files:
        space = xplane_pb2.XSpace.FromString(path.read_bytes())
        for plane in space.planes:
            if not plane.name.startswith('/device:TPU:'):
                continue
            plane_stats = {}
            for item in plane.stats:
                key = plane.stat_metadata[item.metadata_id].name
                field = item.WhichOneof('value')
                value = getattr(item, field) if field else None
                if field == 'ref_value':
                    value = plane.stat_metadata[value].name
                if isinstance(value, bytes):
                    value = {'bytes_length': len(value)}
                plane_stats[key] = value
            planes.append({'name': plane.name, 'stats': plane_stats})
            for line in plane.lines:
                if line.name not in ('XLA Ops', 'XLA Modules'):
                    continue
                for event in line.events:
                    name = plane.event_metadata[event.metadata_id].name
                    event_stats = {}
                    for item in event.stats:
                        key = plane.stat_metadata[item.metadata_id].name
                        field = item.WhichOneof('value')
                        value = getattr(item, field) if field else None
                        if field == 'ref_value':
                            value = plane.stat_metadata[value].name
                        if isinstance(value, bytes):
                            value = {'bytes_length': len(value)}
                        event_stats[key] = value
                    record = {'plane': plane.name, 'line': line.name, 'name': name,
                              'duration_ps': event.duration_ps, 'stats': event_stats}
                    events.append(record)
                    if line.name == 'XLA Ops' and 'rpa_q_subchunks' in name:
                        selected.append(record)
    # Strict op-level device durations only: never substitute host duration or
    # sum nested events when the target event/metadata is missing.
    times = [e['stats'].get('device_duration_ps') for e in selected]
    valid = (len(times) == expected_count and
             all(isinstance(t, (int, float)) and t > 0 for t in times))
    return {'status': 'pass' if valid else 'timing_event_count_or_metadata_mismatch',
            'scope': 'XLA Ops rpa_q_subchunks; device_duration_ps; no nested sum',
            'expected_count': expected_count, 'selected_events': selected,
            'device_duration_ps_samples': times,
            'timing': summarize([t / 1e9 for t in times]) if valid else None,
            'all_outer_events': events, 'device_planes': planes,
            'xplane_files': [str(p.relative_to(directory)) for p in files]}


def worker(opts, directory):
    import importlib.metadata
    import numpy as np
    import jax
    import jax.numpy as jnp
    sys.path.insert(0, str(Path(__file__).resolve().parent / opts.variant))
    from rpa_q_subchunks_probe import rpa_q_subchunks_probe, issued_matmul_flops

    report = {'status': 'starting', 'variant': opts.variant, 'round': opts.round,
              'shape_bhsd': SHAPE, 'dtype': 'bfloat16', 'block_q': 512,
              'q_half': 256, 'block_k': 1024, 'return_lse': False,
              'input_seed': 0, 'input_scale': 0.02,
              'versions': {n: importlib.metadata.version(n) for n in ('jax', 'jaxlib', 'libtpu')},
              'device_kind': [d.device_kind for d in jax.devices()],
              'devices': [str(d) for d in jax.devices()],
              'source_sha256': HASHES[opts.variant],
              'libtpu_init_args': os.environ['LIBTPU_INIT_ARGS'],
              'useful_matmul_flops': USEFUL_FLOPS,
              'issued_logical_matmul_flops': issued_matmul_flops(SHAPE)}
    save(directory/'result.json', report)
    assert jax.default_backend() == 'tpu' and len(jax.devices()) == 1
    assert 'v6' in jax.devices()[0].device_kind.lower(), report['device_kind']
    assert report['versions'] == {'jax': '0.12.1', 'jaxlib': '0.12.1', 'libtpu': '0.0.53.2'}

    def make_inputs(shape, scale):
        keys = jax.random.split(jax.random.key(0), 3)
        values = tuple(jax.random.normal(k, shape, dtype=jnp.bfloat16) *
                       jnp.asarray(scale, jnp.bfloat16) for k in keys)
        jax.block_until_ready(values)
        return values

    fn = jax.jit(lambda q, k, v: rpa_q_subchunks_probe(
        q, k, v, block_q=512, block_k=1024,
        sm_scale=1.0/math.sqrt(128), return_lse=False))
    if opts.check_correctness:
        print('SMALL_CORRECTNESS_BEGIN', opts.variant, flush=True)
        small_inputs = make_inputs((1, 2, 2048, 128), 1.0)
        small_out = np.asarray(fn(*small_inputs).block_until_ready()).astype(np.float32)
        small_host = tuple(np.asarray(x).astype(np.float32) for x in small_inputs)
        small_expected = reference(small_host, np.arange(2048))
        report['small_correctness'] = validate(small_out, small_expected)
        report['small_correctness']['scope'] = 'All rows, all heads, scale=1.0; independent NumPy FP32 causal attention'
        del small_inputs, small_out, small_host, small_expected
        save(directory/'result.json', report)

    print('PRODUCTION_COMPILE_BEGIN', opts.variant, opts.round, flush=True)
    inputs = make_inputs(SHAPE, 0.02)
    start = time.monotonic()
    lowered = fn.lower(*inputs)
    compiled = lowered.compile()
    report['compile_seconds'] = time.monotonic() - start
    print('PRODUCTION_COMPILE_DONE', report['compile_seconds'], flush=True)
    if opts.check_correctness:
        (directory/'stablehlo.mlir').write_text(str(lowered.compiler_ir('stablehlo')))
        (directory/'compiled_hlo.txt').write_text(compiled.as_text())
    out = compiled(*inputs).block_until_ready()
    if opts.check_correctness:
        print('PRODUCTION_REFERENCE_BEGIN', opts.variant, flush=True)
        host_inputs = tuple(np.asarray(x).astype(np.float32) for x in inputs)
        report['input_sha256'] = [hashlib.sha256(x.tobytes()).hexdigest() for x in host_inputs]
        rows = np.unique(np.concatenate((
            np.linspace(0, 8191, 33, dtype=np.int32),
            np.array([0, 1, 127, 128, 255, 256, 511, 512, 1023, 1024]),
            np.arange(512, 8192, 512)-1, np.arange(512, 8192, 512))))
        expected = reference(host_inputs, rows)
        host_out = np.asarray(out).astype(np.float32)
        report['production_correctness'] = validate(host_out[:, :, rows], expected)
        report['production_correctness'].update(
            rows=rows.tolist(), all_output_finite=bool(np.isfinite(host_out).all()),
            scope='Selected Q rows at boundaries and uniformly spaced, all 96 heads; FP32 reference')
        assert report['production_correctness']['all_output_finite']
        # Temporary full outputs enable a complete A/B check by the supervisor.
        # They live outside retained results; summary records all comparison metrics.
        np.save(opts.scratch / (opts.variant+'_output.npy'), host_out)
        np.save(directory/'reference_rows_output.npy', host_out[:, :, rows])
        np.save(directory/'reference_rows_expected.npy', expected)
        report['output_sha256_float32'] = hashlib.sha256(host_out.tobytes()).hexdigest()
        del host_inputs, host_out, expected
        save(directory/'result.json', report)
        print('CORRECTNESS_PASS', opts.variant, flush=True)

    for _ in range(10):
        compiled(*inputs).block_until_ready()
    samples = []
    for _ in range(30):
        start = time.perf_counter_ns()
        compiled(*inputs).block_until_ready()
        samples.append((time.perf_counter_ns()-start)/1e6)
    report['host_sync'] = summarize(samples)
    save(directory/'result.json', report)
    print('PROFILE_BEGIN', opts.variant, opts.round, flush=True)
    with jax.profiler.trace(str(directory/'profile'), create_perfetto_link=False):
        for i in range(10):
            with jax.profiler.TraceAnnotation('base2_ab', variant=opts.variant, iteration=i):
                compiled(*inputs).block_until_ready()
    timing = parse_trace(directory/'profile', expected_count=10)
    save(directory/'device_timing.json', timing)
    assert timing['status'] == 'pass', timing['status']
    report['device_timing'] = timing['timing']
    seconds = timing['timing']['median_ms'] / 1000
    report['mfu_percent'] = {
        str(peak): {'useful': 100*USEFUL_FLOPS/(seconds*peak*1e12),
                    'issued_logical': 100*report['issued_logical_matmul_flops']/(seconds*peak*1e12)}
        for peak in (918.0, 946.7)}
    report['status'] = 'pass'
    save(directory/'result.json', report)
    print('WORKER_PASS', opts.variant, opts.round, timing['timing']['median_ms'], flush=True)


def supervisor(opts, directory):
    import numpy as np
    source = Path(__file__).resolve().parent
    manifest = {}
    for variant, expected in HASHES.items():
        path = source/variant/'rpa_q_subchunks_probe.py'
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual == expected, (variant, actual)
        manifest[variant] = actual
        target = directory/'source'/variant
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target/path.name)
    before = (source/'before/rpa_q_subchunks_probe.py').read_text().splitlines()
    after = (source/'after/rpa_q_subchunks_probe.py').read_text().splitlines()
    changes = [{'line': i+1, 'before': a, 'after': b}
               for i, (a, b) in enumerate(zip(before, after)) if a != b]
    assert len(before) == len(after) and [x['line'] for x in changes] == [96, 99, 100]
    report = {'status': 'running', 'source_sha256': manifest, 'source_changes': changes,
              'shape_bhsd': SHAPE, 'useful_matmul_flops': USEFUL_FLOPS,
              'protocol': '4 sequential paired rounds; AB, BA, AB, BA; fresh child process per run; '
                          '10 warmups + 30 host sync samples + 10 XPlane device samples per run',
              'order': [], 'runs': [], 'started_unix_seconds': time.time()}
    save(directory/'summary.json', report)
    seen = set()
    for round_id in range(4):
        for variant in (('before', 'after') if round_id % 2 == 0 else ('after', 'before')):
            run_name = f'round_{round_id+1}_{variant}'
            child_dir = directory/run_name
            child_dir.mkdir(parents=True, exist_ok=True)
            command = [sys.executable, str(Path(__file__).resolve()), '--worker',
                       '--variant', variant, '--round', str(round_id+1),
                       '--output', str(child_dir), '--scratch', str(opts.scratch)]
            if variant not in seen:
                command.append('--check-correctness')
            env = dict(os.environ, JAX_PLATFORMS='tpu,cpu', JAX_ENABLE_COMPILATION_CACHE='false',
                       LIBTPU_INIT_ARGS='--xla_enable_custom_call_region_trace=true '
                       '--xla_xprof_register_llo_debug_info=true '
                       '--xla_tpu_use_enhanced_launch_barrier=true')
            print('RUN_BEGIN', run_name, flush=True)
            with (child_dir/'worker.log').open('w') as logfile:
                process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE,
                                           stderr=subprocess.STDOUT, text=True, bufsize=1)
                for line in process.stdout:
                    logfile.write(line)
                    logfile.flush()
                    print(line, end='', flush=True)
                code = process.wait()
            result = json.loads((child_dir/'result.json').read_text())
            report['order'].append(run_name)
            report['runs'].append({'name': run_name, 'exit_code': code, **result})
            save(directory/'summary.json', report)
            assert code == 0 and result['status'] == 'pass', (run_name, code, result.get('error'))
            seen.add(variant)
    summaries = {}
    for variant in HASHES:
        runs = [r for r in report['runs'] if r['variant'] == variant]
        medians = [r['device_timing']['median_ms'] for r in runs]
        milliseconds = statistics.median(medians)
        summaries[variant] = {
            'device': summarize([t for r in runs for t in r['device_timing']['samples_ms']]),
            'per_run_device_medians_ms': medians,
            'median_of_run_device_medians_ms': milliseconds,
            'host_sync': summarize([t for r in runs for t in r['host_sync']['samples_ms']]),
            'mfu_percent': {str(peak): {'useful': 100*USEFUL_FLOPS/(milliseconds/1000*peak*1e12),
                          'issued_logical': 100*runs[0]['issued_logical_matmul_flops']/(milliseconds/1000*peak*1e12)}
                            for peak in (918.0, 946.7)}}
    pairs = []
    for round_id in range(1, 5):
        runs = {r['variant']: r for r in report['runs'] if r['round'] == round_id}
        a, b = (runs[v]['device_timing']['median_ms'] for v in ('before', 'after'))
        pairs.append({'round': round_id, 'before_ms': a, 'after_ms': b,
                      'speedup': a/b, 'latency_reduction_percent': (1-b/a)*100})
    first_runs = {v: next(r for r in report['runs'] if r['variant'] == v) for v in HASHES}
    assert first_runs['before']['input_sha256'] == first_runs['after']['input_sha256']
    outputs = [np.load(opts.scratch/(v+'_output.npy'), mmap_mode='r') for v in HASHES]
    a, b = outputs
    accum = {'n': 0, 'different': 0, 'abs_sum': 0.0, 'max_abs_diff': 0.0,
             'a2': 0.0, 'b2': 0.0, 'ab': 0.0, 'diff2': 0.0, 'allclose': True}
    for h in range(SHAPE[1]):
        x, y = (o[:, h].astype(np.float64).ravel() for o in outputs)
        difference = np.abs(x-y)
        accum['n'] += x.size
        accum['different'] += int(np.count_nonzero(x != y))
        accum['abs_sum'] += float(difference.sum())
        accum['max_abs_diff'] = max(accum['max_abs_diff'], float(difference.max()))
        accum['a2'] += float(x@x)
        accum['b2'] += float(y@y)
        accum['ab'] += float(x@y)
        accum['diff2'] += float(difference@difference)
        accum['allclose'] &= bool(np.allclose(x, y, atol=0.01, rtol=0.01))
    comparison = {'scope': 'All B1 H96 S8192 D128 output elements',
                  'element_count': accum['n'], 'different_elements': accum['different'],
                  'max_abs_diff': accum['max_abs_diff'],
                  'mean_abs_diff': accum['abs_sum']/accum['n'],
                  'cosine_similarity': accum['ab']/math.sqrt(accum['a2']*accum['b2']),
                  'relative_l2_error': math.sqrt(accum['diff2']/accum['a2']),
                  'allclose_atol_rtol_0_01': accum['allclose']}
    assert comparison['allclose_atol_rtol_0_01'] and comparison['cosine_similarity'] >= 0.9999
    report.update(status='pass', aggregates=summaries, paired_rounds=pairs,
                  median_paired_speedup=statistics.median(p['speedup'] for p in pairs),
                  full_output_ab_comparison=comparison, finished_unix_seconds=time.time())
    save(directory/'summary.json', report)
    print('ALL_PASS', json.dumps({'aggregates': summaries, 'pairs': pairs}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--variant', choices=tuple(HASHES))
    parser.add_argument('--round', type=int, default=0)
    parser.add_argument('--check-correctness', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scratch', type=Path, required=True)
    opts = parser.parse_args()
    opts.output = opts.output.resolve()
    opts.scratch = opts.scratch.resolve()
    opts.output.mkdir(parents=True, exist_ok=True)
    opts.scratch.mkdir(parents=True, exist_ok=True)
    try:
        (worker if opts.worker else supervisor)(opts, opts.output)
    except Exception as error:
        path = opts.output/('result.json' if opts.worker else 'summary.json')
        report = json.loads(path.read_text()) if path.exists() else {}
        report.update(status='error', error=str(error), traceback=traceback.format_exc())
        save(path, report)
        traceback.print_exc()
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
