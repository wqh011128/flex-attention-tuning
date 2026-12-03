"""Frozen original/transposed-flow A/B on one real TPU; no kernel edits."""
from __future__ import annotations

import argparse
import hashlib
import importlib
from importlib import metadata
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
import traceback


MODULES = {'before': 'rpa_q_subchunks_probe',
           'after': 'rpa_q_subchunks_transposed_flow_probe'}
NAMES = {'before': 'rpa_q_subchunks_full_kv_probe',
         'after': 'rpa_q_subchunks_transposed_flow_probe'}
HASHES = {'before': '8e6bffcb41d2bfaa97a4faa08c9e6168b183fd64ef6ac312fc0968d82797b676',
          'after': 'c91154eebc5a7c60ab131b316ceb3db940f0664d0a9f8e05f70fdc6d98dda0f2'}
FLAGS = ('--xla_enable_custom_call_region_trace=true '
         '--xla_xprof_register_llo_debug_info=true '
         '--xla_tpu_use_enhanced_launch_barrier=true')
ISSUED = 1855425871872
USEFUL = 1649468768256


def save(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def describe(samples):
    import numpy as np
    return {'samples_ms': list(samples), 'count': len(samples),
            'median_ms': statistics.median(samples), 'mean_ms': statistics.mean(samples),
            'min_ms': min(samples), 'max_ms': max(samples),
            'std_ms': float(np.std(samples)), 'p5_ms': float(np.percentile(samples, 5)),
            'p95_ms': float(np.percentile(samples, 95))}


def trace_timing(directory, variant):
    import xplane_pb2
    files = sorted(directory.rglob('*.xplane.pb'))
    selected, outer = [], []
    for path in files:
        space = xplane_pb2.XSpace.FromString(path.read_bytes())
        for plane in space.planes:
            if not plane.name.startswith('/device:TPU:'):
                continue
            for line in plane.lines:
                if line.name not in ('XLA Ops', 'XLA Modules'):
                    continue
                for event in line.events:
                    event_meta = plane.event_metadata[event.metadata_id]
                    stats = {}
                    for stat in [*event_meta.stats, *event.stats]:
                        key = plane.stat_metadata[stat.metadata_id].name
                        field = stat.WhichOneof('value')
                        value = getattr(stat, field) if field else None
                        if field == 'ref_value':
                            value = plane.stat_metadata[value].name
                        if isinstance(value, bytes):
                            value = {'bytes_length': len(value)}
                        stats[key] = value
                    item = {'file': str(path), 'plane': plane.name, 'line': line.name,
                            'name': event_meta.name, 'stats': stats,
                            'event_duration_ps': event.duration_ps,
                            'aggregation': event.WhichOneof('data')}
                    outer.append(item)
                    if line.name == 'XLA Ops' and NAMES[variant] in event_meta.name:
                        selected.append(item)
    result = {'time_source': 'XPlane device_duration_ps; no event-duration fallback',
              'scope': 'Complete selected Pallas custom call, not sum of nested regions',
              'xplane_files': [str(p) for p in files],
              'selected_events': selected, 'outer_events': outer}
    save(directory.parent/'device_timing.json', result)
    assert len(selected) == 5, ('Expected five complete custom calls', len(selected))
    durations = []
    for item in selected:
        value = item['stats'].get('device_duration_ps')
        assert isinstance(value, (int, float)) and value > 0, item
        assert item['aggregation'] != 'num_occurrences', item
        durations.append(value/1e9)
    result['status'] = 'pass'
    result['device'] = describe(durations)
    save(directory.parent/'device_timing.json', result)
    return result


def worker(opts):
    # Must precede JAX import. Dump only final LLO, not heavy bundle instrumentation.
    out = opts.output
    out.mkdir(parents=True, exist_ok=False)
    dump = out/'jf'
    dump.mkdir()
    os.environ['JAX_PLATFORMS'] = 'tpu,cpu'
    os.environ['JAX_ENABLE_COMPILATION_CACHE'] = 'false'
    os.environ['LIBTPU_INIT_ARGS'] = (FLAGS + f' --xla_jf_dump_to={dump}'
        ' --xla_jf_dump_llo_text=true --xla_jf_dump_llo_pass_label_regex=^final_bundles$')
    report = {'status': 'starting', 'variant': opts.variant, 'round': opts.round,
              'shape_bhsd': [1,96,8192,128], 'block_q':512, 'block_k':1024,
              'dtype':'bfloat16', 'causal':True, 'flags':os.environ['LIBTPU_INIT_ARGS'],
              'issued_logical_matmul_flops': ISSUED, 'useful_matmul_flops':USEFUL,
              'peak_tflops_convention':918.0}
    save(out/'result.json', report)
    try:
        import numpy as np
        import jax
        import jax.numpy as jnp
        from jax import lax
        module = importlib.import_module(MODULES[opts.variant])
        kernel = jax.jit(module.rpa_q_subchunks_probe,
                         static_argnames=('block_q', 'block_k'))
        source = Path(module.__file__)
        report['source_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
        assert report['source_sha256'] == HASHES[opts.variant]
        report['versions'] = {n:metadata.version(n) for n in ('jax','jaxlib','libtpu')}
        assert report['versions'] == {'jax':'0.12.1','jaxlib':'0.12.1','libtpu':'0.0.53.2'}
        report['devices'] = [str(d) for d in jax.devices()]
        report['device_kind'] = [d.device_kind for d in jax.devices()]
        assert jax.default_backend() == 'tpu' and len(jax.devices()) == 1
        assert all('v6' in x.lower() for x in report['device_kind'])
        save(out/'result.json', report)

        @jax.jit
        def reference(q, k, v):
            # Independent FP32 attention, all query rows, chunked to bound memory.
            b,h,s,d = q.shape
            q,k,v = [x.astype(jnp.float32) for x in (q,k,v)]
            chunk = 32
            initial = jnp.zeros((b,h,s,d), jnp.float32)
            def body(i, output):
                start = i*chunk
                qq = lax.dynamic_slice_in_dim(q,start,chunk,axis=2)
                scores = jnp.einsum('bhqd,bhkd->bhqk',qq,k,
                    precision=lax.Precision.HIGHEST) * (d**-0.5)
                mask = jnp.arange(s)[None,:] <= (start+jnp.arange(chunk))[:,None]
                scores = jnp.where(mask, scores, -jnp.inf)
                p = jax.nn.softmax(scores,axis=-1)
                value = jnp.einsum('bhqk,bhkd->bhqd',p,v,
                    precision=lax.Precision.HIGHEST)
                return lax.dynamic_update_slice_in_dim(output,value,start,axis=2)
            return lax.fori_loop(0,s//chunk,body,initial)

        @jax.jit
        def compare(actual, expected):
            a = actual.astype(jnp.float32)
            diff = jnp.abs(a-expected)
            finite = jnp.all(jnp.isfinite(a)) & jnp.all(jnp.isfinite(expected))
            cosine = jnp.sum(a*expected)/(jnp.linalg.norm(a)*jnp.linalg.norm(expected))
            return (finite, jnp.max(diff), cosine,
                    jnp.all(diff <= 0.01+0.01*jnp.abs(expected)))

        def inputs(shape,scale):
            keys = jax.random.split(jax.random.key(0),3)
            args = tuple(jax.random.normal(key,shape,dtype=jnp.bfloat16)*
                         jnp.asarray(scale,jnp.bfloat16) for key in keys)
            jax.block_until_ready(args)
            return args

        checks=[]
        if opts.round == 0:
            for shape in ((1,2,2048,128),(1,96,8192,128)):
                for scale in (0.02,1.0):
                    args = inputs(shape,scale)
                    actual = kernel(*args,block_q=512,block_k=1024)
                    expected = reference(*args)
                    values = jax.device_get(compare(actual,expected))
                    check={'shape_bhsd':list(shape),'scale':scale,'full_output':True,
                           'finite':bool(values[0]),'max_abs_diff':float(values[1]),
                           'cosine_similarity':float(values[2]),'allclose':bool(values[3]),
                           'reference':'Independent chunked FP32 JAX attention, precision=HIGHEST',
                           'atol':0.01,'rtol':0.01}
                    checks.append(check)
                    report['correctness']=checks
                    save(out/'result.json',report)
                    print('CORRECTNESS',json.dumps(check),flush=True)
                    assert check['finite'] and check['allclose'] and check['cosine_similarity']>=0.9999,check
                    del args,actual,expected
            report['reference_cost_analysis_small'] = reference.lower(
                *[jax.ShapeDtypeStruct((1,2,2048,128),jnp.bfloat16)]*3).compile().cost_analysis()
        else:
            report['correctness_scope']='Covered by both variants in round 0; exact source hash checked again'

        args=inputs((1,96,8192,128),0.02)
        assert module.issued_matmul_flops(args[0].shape)==ISSUED
        started=time.perf_counter()
        compiled=kernel.lower(*args,block_q=512,block_k=1024).compile()
        report['compile_seconds']=time.perf_counter()-started
        analysis=compiled.memory_analysis()
        report['compiled_memory_analysis']=str(analysis)
        for _ in range(5):
            jax.block_until_ready(compiled(*args))
        samples=[]
        for _ in range(20):
            start=time.perf_counter()
            jax.block_until_ready(compiled(*args))
            samples.append((time.perf_counter()-start)*1000)
        report['host_sync']=describe(samples)
        save(out/'result.json',report)
        print('PROFILE_BEGIN',opts.variant,opts.round,flush=True)
        with jax.profiler.trace(str(out/'profile'),create_perfetto_link=False):
            for _ in range(5):
                jax.block_until_ready(compiled(*args))
        report['device_timing']=trace_timing(out/'profile',opts.variant)
        seconds=report['device_timing']['device']['median_ms']/1000
        report['device_issued_mfu_percent']=100*ISSUED/(seconds*918e12)
        report['device_useful_mfu_percent']=100*USEFUL/(seconds*918e12)
        report['status']='pass'
        report['finished']=True
        save(out/'result.json',report)
        print('WORKER_PASS',opts.variant,opts.round,
              report['device_timing']['device']['median_ms'],flush=True)
    except BaseException as error:
        report.update(status='error',error=str(error),traceback=traceback.format_exc())
        save(out/'result.json',report)
        raise


def summarize(root, records):
    reports=[json.loads((root/r['label']/'result.json').read_text()) for r in records
             if (root/r['label']/'result.json').is_file()]
    result={'status':'complete' if len(reports)==6 and all(r['status']=='pass' for r in reports)
            else 'incomplete', 'variants':{},'records':records,
            'issued_flops':ISSUED,'useful_flops':USEFUL,'peak_tflops_convention':918.0,
            'time_source':'XPlane device_duration_ps, complete custom-call; light trace',
            'scope':'One v6e, B1/H96/S8192/D128 BF16 causal Q512/K1024, three sequential alternating rounds'}
    for variant in MODULES:
        good=[r for r in reports if r['variant']==variant and r['status']=='pass']
        if not good:
            continue
        dev=[x for r in good for x in r['device_timing']['device']['samples_ms']]
        host=[x for r in good for x in r['host_sync']['samples_ms']]
        seconds=statistics.median(dev)/1000
        result['variants'][variant]={'device':describe(dev),'host_sync':describe(host),
            'round_device_medians_ms':[r['device_timing']['device']['median_ms'] for r in good],
            'issued_mfu_percent':100*ISSUED/(seconds*918e12),
            'useful_mfu_percent':100*USEFUL/(seconds*918e12),
            'correctness':[x for r in good for x in r.get('correctness',[])],
            'source_sha256':HASHES[variant]}
    if len(result['variants'])==2:
        a,b=[result['variants'][v]['device']['median_ms'] for v in ('before','after')]
        result.update(speedup_before_over_after=a/b,device_latency_change_percent=100*(b/a-1),
                      mfu_relative_change_percent=100*(a/b-1))
    save(root/'summary.json',result)
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--variant',choices=tuple(MODULES))
    parser.add_argument('--round',type=int)
    parser.add_argument('--output',type=Path)
    opts=parser.parse_args()
    if opts.worker:
        worker(opts)
        return
    root=Path(os.environ['TPU_OUTPUT_DIR'])/'transposed_flow_ab'
    root.mkdir(parents=True,exist_ok=False)
    records=[]
    save(root/'status.json',{'status':'running','records':records})
    for round_id,order in enumerate((('before','after'),('after','before'),('before','after'))):
        for variant in order:
            label=f'round{round_id}_{variant}'
            command=[sys.executable,'-u',__file__,'--worker','--variant',variant,
                     '--round',str(round_id),'--output',str(root/label)]
            print('START',label,flush=True)
            with (root/(label+'.log')).open('w') as log:
                process=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=1200)
            record={'label':label,'variant':variant,'round':round_id,'return_code':process.returncode}
            records.append(record)
            save(root/'status.json',{'status':'running','records':records})
            result=summarize(root,records)
            print('FINISHED',json.dumps(record),flush=True)
            if process.returncode:
                save(root/'status.json',{'status':'failed','records':records})
                print((root/(label+'.log')).read_text()[-16000:],flush=True)
                raise RuntimeError(label+' failed')
    save(root/'status.json',{'status':'complete','records':records})
    print('AB_COMPLETE',json.dumps(result),flush=True)


if __name__=='__main__':
    main()
