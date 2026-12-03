"""Independent transposed-dataflow candidate with a peeled first KV update.

Keep the original grid, Q/K block sizes, causal prefix, and BF16/FP32 types.
Produce scores and probabilities as [KV,Q], carry accumulators as [D,Q],
and restore output orientation only after the KV loop. No TPU correctness,
lowering, timing, or reduced physical-transpose cost has been established.
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def issued_matmul_flops(
  shape, *, block_q: int = 512, block_k: int = 1024
) -> int:
  """Count both QK/PV halves over their shared parent-tile causal KV prefix.

  This matches an unsplit Q-parallel probe with the same block_q/block_k.
  It does not match arbitrary Q256 tilings: smaller parent tiles may shorten
  causal prefixes. BF16 matmuls with FP32 accumulation count two FLOPs per MAC.
  """
  if len(shape) != 4:
    raise ValueError("Expected a [B,H,S,D] shape.")
  batch, heads, seq_len, head_dim = shape
  _validate_tiles(seq_len, head_dim, block_q=block_q, block_k=block_k)
  sub_q = block_q // 2
  pair_slots = sum(
    2 * sub_q * min(seq_len, ((q_end + block_k - 1) // block_k) * block_k)
    for q_end in range(block_q, seq_len + 1, block_q)
  )
  return 4 * batch * heads * head_dim * pair_slots


def vmem_operand_bytes(shape, *, block_q: int = 512) -> int:
  """Logical per-program BF16 Q/full-K/full-V bytes, excluding buffering.

  Every Q program exposes full sequence K/V operands; this intentionally
  differs from streaming only the causal prefix. This estimate excludes FP32
  state, two probability tiles, VREG allocations, and compiler buffering.
  """
  _, _, seq_len, head_dim = shape
  return 2 * head_dim * (block_q + 2 * seq_len)


def _validate_tiles(seq_len, head_dim, *, block_q, block_k):
  if block_q <= 0 or block_k <= 0 or seq_len <= 0:
    raise ValueError("Sequence and tile sizes must be positive.")
  if seq_len % block_q or seq_len % block_k:
    raise ValueError("block_q and block_k must divide sequence length.")
  if block_q % 256 or block_k % 128 or head_dim <= 0 or head_dim % 128:
    raise ValueError(
      "Two aligned Q halves require block_q multiple of 256; block_k and "
      "head_dim must be positive multiples of 128."
    )


def _rpa_subchunks_kernel(
  q_ref,
  k_ref,
  v_ref,
  o_ref,
  *lse_refs,
  block_k: int,
  sm_scale: float,
):
  block_q = q_ref.shape[-2]
  sub_q = block_q // 2
  seq_len = k_ref.shape[-2]
  q_start = pl.program_id(2) * block_q
  q0 = q_ref[0, 0, :sub_q, :]
  q1 = q_ref[0, 0, sub_q:, :]
  q_rows0 = q_start + jnp.arange(sub_q, dtype=jnp.int32)
  q_rows1 = q_start + sub_q + jnp.arange(sub_q, dtype=jnp.int32)
  # Use the parent Q tile's bound for both halves: no subchunk empty-tile skip.
  loop_end = jnp.minimum(seq_len // block_k, pl.cdiv(q_start + block_q, block_k))

  def qk_softmax(q, rows, k, kv_columns, m_previous, l_previous, *, first=False):
    # [KV,D] @ [D,Q] -> [KV,Q]; no explicit Q transpose.
    scores = lax.dot_general(
      k,
      q,
      (((1,), (1,)), ((), ())),
      preferred_element_type=jnp.float32,
    )
    scores *= sm_scale
    scores = jnp.where(kv_columns[:, None] <= rows[None, :], scores, -jnp.inf)
    m_tile = jnp.max(scores, axis=0)
    m_next = m_tile if first else jnp.maximum(m_previous, m_tile)
    probabilities = jnp.exp(scores - m_next[None, :])
    if first:
      return probabilities, None, m_next, jnp.sum(probabilities, axis=0)
    alpha = jnp.exp(m_previous - m_next)
    l_next = alpha * l_previous + jnp.sum(probabilities, axis=0)
    return probabilities, alpha, m_next, l_next

  def pv_accumulate(probabilities, v, alpha, acc_previous, *, first=False):
    # Contract KV: [KV,D] and [KV,Q] -> [D,Q].
    pv = lax.dot_general(
      v,
      probabilities.astype(v.dtype),
      (((0,), (0,)), ((), ())),
      preferred_element_type=jnp.float32,
    )
    if first:
      return pv
    return alpha[None, :] * acc_previous + pv

  def kv_step(k_block, state, *, first=False):
    m0, l0, acc0, m1, l1, acc1 = state
    k_start = k_block * block_k
    k = k_ref[0, 0, pl.dslice(k_start, block_k), :]
    v = v_ref[0, 0, pl.dslice(k_start, block_k), :]
    kv_columns = k_start + jnp.arange(block_k, dtype=jnp.int32)

    # Independent Q subchunks allow QK/softmax(1) before the preceding PV(0).
    p0, alpha0, m0_next, l0_next = qk_softmax(
      q0, q_rows0, k, kv_columns, m0, l0, first=first
    )
    p1, alpha1, m1_next, l1_next = qk_softmax(
      q1, q_rows1, k, kv_columns, m1, l1, first=first
    )
    acc0_next = pv_accumulate(p0, v, alpha0, acc0, first=first)
    acc1_next = pv_accumulate(p1, v, alpha1, acc1, first=first)
    return m0_next, l0_next, acc0_next, m1_next, l1_next, acc1_next

  # Every program in this dense causal kernel has at least one visible KV block.
  # first is a Python constant while tracing; there is no per-iteration device if.
  initial_state = kv_step(0, (None,) * 6, first=True)
  m0, l0, acc0, m1, l1, acc1 = lax.fori_loop(1, loop_end, kv_step, initial_state)
  # Restore [Q,D] only once, after all KV updates.
  o_ref[0, 0, :sub_q, :] = (acc0 / l0[None, :]).T.astype(o_ref.dtype)
  o_ref[0, 0, sub_q:, :] = (acc1 / l1[None, :]).T.astype(o_ref.dtype)
  if lse_refs:
    lse_refs[0][0, 0, :sub_q] = m0 + jnp.log(l0)
    lse_refs[0][0, 0, sub_q:] = m1 + jnp.log(l1)


@functools.partial(
  jax.jit,
  static_argnames=("block_q", "block_k", "sm_scale", "return_lse", "debug"),
)
def _call(q, k, v, *, block_q, block_k, sm_scale, return_lse, debug):
  batch, heads, seq_len, head_dim = q.shape

  def q_map(b, h, qi):
    return b, h, qi, 0

  def kv_map(b, h, qi):
    del qi
    return b, h, 0, 0

  q_spec = pl.BlockSpec((1, 1, block_q, head_dim), q_map)
  kv_spec = pl.BlockSpec((1, 1, seq_len, head_dim), kv_map)
  out_specs = [q_spec]
  out_shapes = [jax.ShapeDtypeStruct(q.shape, q.dtype)]
  if return_lse:
    out_specs.append(pl.BlockSpec((1, 1, block_q), lambda b, h, qi: (b, h, qi)))
    out_shapes.append(jax.ShapeDtypeStruct(q.shape[:-1], jnp.float32))
  result = pl.pallas_call(
    functools.partial(_rpa_subchunks_kernel, block_k=block_k, sm_scale=sm_scale),
    grid_spec=pltpu.PrefetchScalarGridSpec(
      num_scalar_prefetch=0,
      grid=(batch, heads, seq_len // block_q),
      in_specs=[q_spec, kv_spec, kv_spec],
      out_specs=out_specs,
      scratch_shapes=[],
    ),
    out_shape=out_shapes,
    compiler_params=pltpu.CompilerParams(
      dimension_semantics=("parallel", "parallel", "parallel")
    ),
    name="rpa_q_subchunks_transposed_first_kv_probe",
    debug=debug,
  )(q, k, v)
  return (result[0], result[1]) if return_lse else result[0]


def rpa_q_subchunks_probe(
  q,
  k,
  v,
  *,
  block_q: int = 512,
  block_k: int = 1024,
  sm_scale: float | None = None,
  return_lse: bool = False,
  debug: bool = False,
):
  """Two-Q-subchunk causal self-attention on equal BF16 [B,H,S,D] tensors.

  Intended main workload: B=1/2/4, H=96, S=8192, D=128; Q512 is split into
  Q256 halves, each issuing KQ^T [1024,128]@[128,256] and V^T P^T
  [128,1024]@[1024,256]. Both halves keep the same rounded causal prefix.
  Thus Q512/K1024 issued FLOPs equal the unsplit Q512/K1024 probe, while
  matmul M and operation count differ. With this specific Q/K ratio Q256/K1024
  also has the same issued count, but a different program/DMA structure.

  Full K/V residency is part of this probe's graph and resource cost. It is
  not an implementation of paged cache updates or manual multi-buffering.
  """
  if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape:
    raise ValueError("q/k/v must have identical [B,H,S,D] self-attention shapes.")
  if q.dtype != jnp.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
    raise ValueError("This experimental probe only supports equal BF16 dtypes.")
  _, _, seq_len, head_dim = q.shape
  _validate_tiles(seq_len, head_dim, block_q=block_q, block_k=block_k)
  if vmem_operand_bytes(q.shape, block_q=block_q) > 10 * 1024**2:
    raise ValueError("Full K/V operands exceed this probe's 10 MiB logical guard.")
  if sm_scale is None:
    sm_scale = 1.0 / math.sqrt(head_dim)
  return _call(
    q,
    k,
    v,
    block_q=block_q,
    block_k=block_k,
    sm_scale=float(sm_scale),
    return_lse=return_lse,
    debug=debug,
  )
