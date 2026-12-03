"""Real TPU A/B of frozen transposed-flow and first-KV-specialized kernels."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import functools
import hashlib
import importlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time
import traceback

import jax
import jax.numpy as jnp
import numpy as np

from benchmark_utils import bench, compute_stats
from correctness import check_pass, cos_sim, max_diff, mean_diff
import xplane_pb2

STUDY = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ["TPU_OUTPUT_DIR"]).resolve() / "first_kv_ab"
SIDES = ("before", "after")
MODULES = {"before": "rpa_q_subchunks_transposed_flow_probe",
           "after": "rpa_q_subchunks_transposed_first_kv_probe"}
HASHES = {"before": "c91154eebc5a7c60ab131b316ceb3db940f0664d0a9f8e05f70fdc6d98dda0f2",
          "after": "d6fe5c6e7262469d4da4aad29c5aa210960aedd8ac4625101a43a6d225767106"}
SHAPE = (1, 96, 8192, 128)
KWARGS = dict(block_q=512, block_k=1024, sm_scale=1 / math.sqrt(128),
              return_lse=False, debug=False)
PEAK = 918e12  # Preserve the study's existing issue489 BF16 peak convention.
STATE = {"status": "running", "phase": "environment", "started_utc":
         datetime.now(timezone.utc).isoformat(), "shape_bhsd": SHAPE,
         "static_args": KWARGS, "correctness": [], "host_rounds": [],
         "profile_rounds": []}


def save(name, value):
  path = ROOT / name
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_suffix(path.suffix + ".tmp")
  tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
  tmp.replace(path)


def phase(name):
  STATE["phase"] = name
  save("manifest.json", STATE)
  print("PHASE", name, flush=True)


def inputs(shape, scale):
  keys = jax.random.split(jax.random.key(0), 3)
  arrays = tuple((jax.random.normal(k, shape, dtype=jnp.float32) * scale)
                 .astype(jnp.bfloat16) for k in keys)
  jax.block_until_ready(arrays)
  return arrays


def metrics(a, b):
  a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
  cosine = cos_sim(a, b)
  result = {"shape": list(a.shape), "finite": bool(np.isfinite(a).all()
              and np.isfinite(b).all()), "cosine_similarity": cosine,
            "max_abs_diff": max_diff(a, b), "mean_abs_diff": mean_diff(a, b),
            "allclose": bool(np.allclose(a, b, atol=0.01, rtol=0.01)),
            "atol": 0.01, "rtol": 0.01}
  result["pass"] = result["finite"] and result["allclose"] and check_pass(cosine) == "PASS"
  return result


@functools.partial(jax.jit, static_argnames=("chunk",))
def reference_chunk(q, k, v, start, *, chunk):
  """Independent pure-JAX FP32 reference; complete key sequence per query chunk."""
  qpart = jax.lax.dynamic_slice_in_dim(q, start, chunk, axis=2).astype(jnp.float32)
  k, v = k.astype(jnp.float32), v.astype(jnp.float32)
  scores = jnp.einsum("bhqd,bhkd->bhqk", qpart, k, precision=jax.lax.Precision.HIGHEST)
  scores *= 1 / math.sqrt(q.shape[-1])
  rows = start + jnp.arange(chunk, dtype=jnp.int32)
  mask = jnp.arange(k.shape[2])[None, :] <= rows[:, None]
  scores = jnp.where(mask[None, None, :, :], scores, -jnp.inf)
  maximum = jnp.max(scores, axis=-1, keepdims=True)
  weights = jnp.exp(scores - maximum)
  denominator = jnp.sum(weights, axis=-1, keepdims=True)
  output = jnp.einsum("bhqk,bhkd->bhqd", weights / denominator, v,
                      precision=jax.lax.Precision.HIGHEST)
  return output, maximum[..., 0] + jnp.log(denominator[..., 0])


def correctness(kernels):
  phase("small_tpu_correctness")
  for scale in (0.02, 1.0):
    # The optional rank-3 LSE BlockSpec needs H=1 so its unit head block
    # equals the complete head dimension on TPU. Production times O only.
    arrays = inputs((1, 1, 2048, 128), scale)
    expected = reference_chunk(*arrays, jnp.int32(0), chunk=2048)
    expected = jax.device_get(expected)
    outputs = {}
    for side in SIDES:
      output = kernels[side](*arrays, **{**KWARGS, "return_lse": True})
      outputs[side] = jax.device_get(output)
      results = {name: metrics(a, b) for name, a, b in
                 zip(("O", "LSE"), outputs[side], expected)}
      record = {"stage": "small", "side": side, "scale": scale,
                "reference": "Pure JAX FP32, HIGHEST matmul precision, all rows/heads",
                "results": results}
      STATE["correctness"].append(record)
      save("manifest.json", STATE)
      print("CORRECTNESS", json.dumps(record), flush=True)
      assert all(x["pass"] for x in results.values()), record
    pair = {name: metrics(a, b) for name, a, b in
            zip(("O", "LSE"), outputs["after"], outputs["before"])}
    STATE["correctness"].append({"stage": "small_ab", "scale": scale, "results": pair})
    assert all(x["pass"] for x in pair.values()), pair


def compile_production(kernels, arrays):
  phase("compile_fixed_production")
  compiled = {}
  STATE["compiled"] = {}
  for side in SIDES:
    fn = jax.jit(functools.partial(kernels[side], **KWARGS))
    start = time.perf_counter()
    compiled[side] = fn.lower(*arrays).compile()
    (ROOT / (side + "_compiled_hlo.txt")).write_text(compiled[side].as_text(), encoding="utf-8")
    memory = compiled[side].memory_analysis()
    fields = ("argument_size_in_bytes", "output_size_in_bytes", "temp_size_in_bytes",
              "alias_size_in_bytes", "generated_code_size_in_bytes")
    STATE["compiled"][side] = {
        "compile_seconds": time.perf_counter() - start,
        "memory_analysis": {key: int(getattr(memory, key)) for key in fields
                            if getattr(memory, key, None) is not None},
        "cost_analysis": compiled[side].cost_analysis()}
    save("manifest.json", STATE)
    print("COMPILED", side, STATE["compiled"][side]["compile_seconds"], flush=True)
  return compiled


def production_correctness(compiled, arrays):
  phase("production_full_output_ab")
  outputs = {side: np.asarray(jax.device_get(compiled[side](*arrays)), dtype=np.float32)
             for side in SIDES}
  pair = metrics(outputs["after"], outputs["before"])
  STATE["correctness"].append({"stage": "production_full_ab", "results": {"O": pair}})
  save("manifest.json", STATE)
  assert pair["pass"], pair
  phase("production_all_rows_fp32_reference")
  chunk = 128
  ref = reference_chunk.lower(*arrays, jnp.int32(0), chunk=chunk).compile()
  STATE["reference_cost_analysis"] = {"per_chunk": ref.cost_analysis(), "chunk": chunk,
      "num_chunks": SHAPE[2] // chunk,
      "dense_matmul_flops_all_chunks": 4 * SHAPE[0] * SHAPE[1] * SHAPE[2] ** 2 * SHAPE[3],
      "note": "Reference computes dense masked matmuls; differs from rounded-causal issued FLOPs of the Pallas kernels."}
  records = []
  for start in range(0, SHAPE[2], chunk):
    expected = np.asarray(jax.device_get(ref(*arrays, jnp.int32(start))[0]), dtype=np.float32)
    comparisons = {side: metrics(outputs[side][:, :, start:start + chunk, :], expected)
                   for side in SIDES}
    records.append({"start_q": start, "rows": chunk, "results": comparisons})
    assert all(r["pass"] for r in comparisons.values()), records[-1]
    if start % 1024 == 0:
      print("REFERENCE_PROGRESS", start + chunk, "of", SHAPE[2], flush=True)
  record = {"stage": "production_full_reference", "shape_bhsd": SHAPE,
            "reference": "Independent pure-JAX FP32 HIGHEST reference, all 8192 rows and all 96 heads",
            "chunk": chunk, "chunks": records, "pass": True,
            "summary": {side: {"max_abs_diff": max(r["results"][side]["max_abs_diff"] for r in records),
                               "minimum_chunk_cosine": min(r["results"][side]["cosine_similarity"] for r in records)}
                        for side in SIDES}}
  STATE["correctness"].append(record)
  save("manifest.json", STATE)
  print("PRODUCTION_REFERENCE_PASS", json.dumps(record["summary"]), flush=True)


def decode_stats(plane, stats):
  values = {}
  for stat in stats:
    key = plane.stat_metadata[stat.metadata_id].name
    field = stat.WhichOneof("value")
    value = getattr(stat, field) if field else None
    if field == "ref_value":
      value = plane.stat_metadata[value].name
    if isinstance(value, bytes):
      value = value.hex()
    values[key] = value
  return values


def parse_profile(directory, expected_count):
  paths = list(directory.rglob("*.xplane.pb"))
  assert len(paths) == 1, paths
  path = paths[0]
  content = path.read_bytes()
  space = xplane_pb2.XSpace.FromString(content)
  selected = {side: [] for side in SIDES}
  inventory, top_ops, hardware = [], Counter(), []
  for plane in space.planes:
    inventory.append({"plane": plane.name, "lines": [
        {"name": line.name, "events": len(line.events)} for line in plane.lines]})
    if "TPU" not in plane.name:
      continue
    hardware.append({"plane": plane.name, "stats": decode_stats(plane, plane.stats)})
    for line in plane.lines:
      if line.name != "XLA Ops":
        continue
      for event in line.events:
        meta = plane.event_metadata[event.metadata_id]
        stats = {**decode_stats(plane, meta.stats), **decode_stats(plane, event.stats)}
        duration = stats.get("device_duration_ps")
        if isinstance(duration, (int, float)) and duration > 0:
          top_ops[meta.name] += duration
        for side in SIDES:
          if MODULES[side] not in meta.name:
            continue
          assert isinstance(duration, (int, float)) and duration > 0, (meta.name, stats)
          selected[side].append({"name": meta.name, "plane": plane.name, "line": line.name,
              "device_duration_ps": duration, "device_offset_ps": stats.get("device_offset_ps"),
              "trace_duration_ps": event.duration_ps, "stats": stats})
  result = {"path": str(path.relative_to(ROOT)), "bytes": len(content),
      "sha256": hashlib.sha256(content).hexdigest(), "errors": list(space.errors),
      "warnings": list(space.warnings), "selected_events": selected,
      "inventory": inventory, "hardware_plane_stats": hardware,
      "xla_ops_top_total_ms": [{"name": key, "sum_device_ms": value / 1e9}
                               for key, value in top_ops.most_common(10)]}
  save(str(directory.relative_to(ROOT)) + "/device_events.json", result)
  assert not space.errors, list(space.errors)
  assert all(len(selected[side]) == expected_count for side in SIDES), {
      side: len(selected[side]) for side in SIDES}
  return result


def benchmark(compiled, arrays):
  functions = {side: functools.partial(compiled[side], *arrays) for side in SIDES}
  phase("host_sync_benchmark_abba")
  for index in range(3):
    order = SIDES + SIDES[::-1] if index % 2 == 0 else SIDES[::-1] + SIDES
    blocks = []
    for side in order:
      samples = bench(functions[side], warmup=5, iters=20)
      blocks.append({"side": side, "samples_ms": samples, "stats_ms": compute_stats(samples)})
    STATE["host_rounds"].append({"round": index, "order": order, "blocks": blocks})
    save("manifest.json", STATE)
  phase("light_xplane_device_timing")
  for index in range(3):
    order = SIDES if index % 2 == 0 else SIDES[::-1]
    directory = ROOT / ("profile_round_" + str(index))
    for _ in range(3):
      for side in order:
        jax.block_until_ready(functions[side]())
    with jax.profiler.trace(str(directory), create_perfetto_link=False):
      for side in order:
        for step in range(5):
          with jax.profiler.StepTraceAnnotation(side, step_num=step):
            jax.block_until_ready(functions[side]())
    decoded = parse_profile(directory, 5)
    record = {"round": index, "order": order, "trace": decoded["path"],
              "trace_sha256": decoded["sha256"], "warnings": decoded["warnings"],
              "device_ms": {side: [x["device_duration_ps"] / 1e9
                  for x in decoded["selected_events"][side]] for side in SIDES}}
    STATE["profile_rounds"].append(record)
    save("manifest.json", STATE)
    print("DEVICE_ROUND", json.dumps(record), flush=True)


def summarize():
  result = {"shape_bhsd": SHAPE, "static_args": KWARGS,
      "peak_flops_per_second": PEAK,
      "peak_source": "Existing study / issue489 convention, 918 BF16 TFLOP/s; not an MXU-active cycle measurement.",
      "issued_matmul_flops": 1855425871872, "useful_causal_matmul_flops": 1649468768256,
      "timing_scope": "Complete attention custom-call on TPU XLA Ops, device_duration_ps; no internal instruction instrumentation.",
      "source_sha256": HASHES, "variants": {}, "round_comparisons": []}
  for side in SIDES:
    host = [sample for r in STATE["host_rounds"] for b in r["blocks"]
            if b["side"] == side for sample in b["samples_ms"]]
    device = [sample for r in STATE["profile_rounds"] for sample in r["device_ms"][side]]
    timing = compute_stats(device)
    result["variants"][side] = {"host_sync_ms": compute_stats(host),
        "device_ms": timing, "device_samples_ms": device,
        "issued_mfu_percent": result["issued_matmul_flops"] / (timing["median"] / 1000 * PEAK) * 100,
        "useful_mfu_percent": result["useful_causal_matmul_flops"] / (timing["median"] / 1000 * PEAK) * 100}
  for r in STATE["profile_rounds"]:
    medians = {s: float(np.median(r["device_ms"][s])) for s in SIDES}
    result["round_comparisons"].append({"round": r["round"], "median_ms": medians,
        "latency_reduction_percent": 100 * (1 - medians["after"] / medians["before"])})
  before, after = (result["variants"][s] for s in SIDES)
  ratio = before["device_ms"]["median"] / after["device_ms"]["median"]
  result.update(speedup=ratio, latency_reduction_percent=100 * (1 - 1 / ratio),
                mfu_relative_change_percent=100 * (ratio - 1),
                issued_mfu_percentage_point_change=after["issued_mfu_percent"] - before["issued_mfu_percent"])
  save("summary.json", result)
  print("TPU_AB_SUMMARY", json.dumps(result), flush=True)


def main():
  ROOT.mkdir(parents=True, exist_ok=False)
  try:
    phase("environment")
    versions = {key: metadata.version(key) for key in ("jax", "jaxlib", "libtpu")}
    assert versions == {"jax": "0.12.1", "jaxlib": "0.12.1", "libtpu": "0.0.53.2"}, versions
    devices = jax.devices()
    assert jax.default_backend() == "tpu" and len(devices) == 1, devices
    assert "v6" in devices[0].device_kind.lower(), devices
    STATE["environment"] = {"versions": versions, "devices": [str(x) for x in devices],
        "device_kind": [x.device_kind for x in devices], "LIBTPU_INIT_ARGS": os.environ.get("LIBTPU_INIT_ARGS"),
        "python": sys.version, "jax_platform": jax.default_backend()}
    shutil.copytree(STUDY / "experiments", ROOT / "sources")
    kernels = {}
    for side in SIDES:
      source = STUDY / "experiments" / (MODULES[side] + ".py")
      assert hashlib.sha256(source.read_bytes()).hexdigest() == HASHES[side], side
      module = importlib.import_module(MODULES[side])
      assert module.issued_matmul_flops(SHAPE) == 1855425871872
      kernels[side] = module.rpa_q_subchunks_probe
    STATE["source_sha256"] = HASHES
    save("manifest.json", STATE)
    correctness(kernels)
    arrays = inputs(SHAPE, 0.02)
    compiled = compile_production(kernels, arrays)
    production_correctness(compiled, arrays)
    benchmark(compiled, arrays)
    summarize()
    STATE.update(status="complete", phase="complete", finished_utc=datetime.now(timezone.utc).isoformat())
    save("manifest.json", STATE)
    print("FIRST_KV_TPU_AB_COMPLETE", flush=True)
    return 0
  except BaseException as error:
    STATE.update(status="failed", error_type=type(error).__name__, error=str(error),
                 traceback=traceback.format_exc())
    save("manifest.json", STATE)
    traceback.print_exc()
    return 2


if __name__ == "__main__":
  sys.exit(main())
