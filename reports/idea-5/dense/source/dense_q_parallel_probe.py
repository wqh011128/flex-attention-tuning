"""Experimental causal dense Q-parallel probe; not a production replacement.

This probe loads the entire per-head K/V sequence into VMEM, then keeps the
online-softmax state in one dynamic KV loop. The deliberately different DMA
strategy isolates worklist/state-transition overhead. TPU validation is required.
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def issued_matmul_flops(shape, *, block_q: int, block_k: int) -> int:
  """Count full QK/PV tiles issued by this probe, including diagonal masks."""
  batch, heads, seq_len, head_dim = shape
  if seq_len % block_q or seq_len % block_k:
    raise ValueError("Sequence length must divide both tile sizes.")
  pair_slots = sum(
    block_q * min(seq_len, pl.cdiv((q_block + 1) * block_q, block_k) * block_k)
    for q_block in range(seq_len // block_q)
  )
  return 4 * batch * heads * head_dim * pair_slots


def vmem_operand_bytes(shape, *, block_q: int) -> int:
  """Logical BF16 Q/K/V bytes per program, excluding compiler buffering."""
  _, _, seq_len, head_dim = shape
  return 2 * head_dim * (2 * seq_len + block_q)


def _dense_kernel(
  q_ref,
  k_ref,
  v_ref,
  o_ref,
  *lse_refs,
  block_k: int,
  sm_scale: float,
):
  block_q, head_dim = q_ref.shape[-2:]
  seq_len = k_ref.shape[-2]
  q_start = pl.program_id(2) * block_q
  q_rows = q_start + jnp.arange(block_q, dtype=jnp.int32)
  q = q_ref[0, 0]
  loop_end = jnp.minimum(seq_len // block_k, pl.cdiv(q_start + block_q, block_k))

  def kv_step(k_block, state):
    m_previous, l_previous, acc_previous = state
    k_start = k_block * block_k
    k = k_ref[0, 0, pl.dslice(k_start, block_k), :]
    v = v_ref[0, 0, pl.dslice(k_start, block_k), :]
    scores = lax.dot_general(
      q,
      k,
      (((1,), (1,)), ((), ())),
      preferred_element_type=jnp.float32,
    )
    scores *= sm_scale
    kv_columns = k_start + jnp.arange(block_k, dtype=jnp.int32)
    scores = jnp.where(kv_columns[None, :] <= q_rows[:, None], scores, -jnp.inf)
    m_next = jnp.maximum(m_previous, jnp.max(scores, axis=1))
    probabilities = jnp.exp(scores - m_next[:, None])
    alpha = jnp.exp(m_previous - m_next)
    l_next = alpha * l_previous + jnp.sum(probabilities, axis=1)
    pv = lax.dot_general(
      probabilities.astype(v.dtype),
      v,
      (((1,), (0,)), ((), ())),
      preferred_element_type=jnp.float32,
    )
    return m_next, l_next, alpha[:, None] * acc_previous + pv

  initial_state = (
    jnp.full((block_q,), -jnp.inf, jnp.float32),
    jnp.zeros((block_q,), jnp.float32),
    jnp.zeros((block_q, head_dim), jnp.float32),
  )
  m_final, l_final, acc_final = lax.fori_loop(0, loop_end, kv_step, initial_state)
  o_ref[0, 0] = (acc_final / l_final[:, None]).astype(o_ref.dtype)
  if lse_refs:
    lse_refs[0][0, 0] = m_final + jnp.log(l_final)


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
    functools.partial(_dense_kernel, block_k=block_k, sm_scale=sm_scale),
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
    name="dense_q_parallel_full_kv_probe",
    debug=debug,
  )(q, k, v)
  return (result[0], result[1]) if return_lse else result[0]


def dense_q_parallel_probe(
  q,
  k,
  v,
  *,
  block_q: int = 512,
  block_k: int = 256,
  sm_scale: float | None = None,
  return_lse: bool = False,
  debug: bool = False,
):
  """Compute causal self-attention for equal-shape BF16 [B,H,S,D] tensors.

  Pass no segment ids: single-segment and dense causal semantics coincide here.
  No bias, GQA, arbitrary segments, partial Q rows, or interpret-mode fallback.
  """
  if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape:
    raise ValueError("q/k/v must have identical [B,H,S,D] self-attention shapes.")
  if q.dtype != jnp.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
    raise ValueError("This experimental probe only supports equal BF16 dtypes.")
  _, _, seq_len, head_dim = q.shape
  if block_q <= 0 or block_k <= 0 or seq_len % block_q or seq_len % block_k:
    raise ValueError("Positive block_q and block_k must divide sequence length.")
  if block_q % 128 or block_k % 128 or head_dim % 128:
    raise ValueError("This probe requires block_q, block_k, head_dim multiples of 128.")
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
