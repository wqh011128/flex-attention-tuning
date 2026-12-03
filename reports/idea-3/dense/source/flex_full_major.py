"""Experimental FlexAttention ablation: retain Full-major softmax state locally.

The baseline source remains unchanged. This experiment mirrors its public API,
including schedule reuse and LSE, and falls back to its kernel for mixed majors.
This is an experiment harness, not a registered production kernel.
"""

from __future__ import annotations

import functools
import importlib
import math
import types

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl

_base = importlib.import_module("pallas_kernels.kernels.flex_attention")


def _full_major_kernel_impl(*args, **kwargs):
  (
    batch_blocks_ref,
    q_blocks_ref,
    kv_blocks_ref,
    inner_states_ref,
    starts_row_ref,
    ends_row_ref,
    q_tile_ref,
    k_tile_ref,
    v_tile_ref,
    ab_tile_ref,
    q_segment_ids_tile_ref,
    kv_segment_ids_tile_ref,
    q_segment_starts_tile_ref,
    q_segment_ends_tile_ref,
    o_tile_ref,
    lse_tile_ref,
    m_scratch_ref,
    l_scratch_ref,
    acc_scratch_ref,
  ) = args
  block_q = q_tile_ref.shape[2]
  block_k_major = k_tile_ref.shape[2]
  block_k = kwargs["block_k"]
  sm_scale = kwargs["sm_scale"]
  flattened_schedule = kwargs["flattened_schedule"]
  work_index = pl.program_id(1 if flattened_schedule else 2)
  batch_program = None if flattened_schedule else pl.program_id(0)

  def metadata(ref, inner_index=None):
    index = (work_index,) if flattened_schedule else (batch_program, work_index)
    if inner_index is not None:
      index += (inner_index,)
    return ref[index].astype(jnp.int32)

  all_full = metadata(inner_states_ref, 0) == _base.FULL_TILE
  for inner_index in range(1, block_k_major // block_k):
    all_full &= metadata(inner_states_ref, inner_index) == _base.FULL_TILE

  def load_row_state(ref):
    state = ref[0, 0]
    if state.size == block_q:
      return state.reshape((block_q,))
    return state.reshape((block_q, -1))[:, 0]

  def store_row_state(ref, state):
    target = ref[0, 0]
    if target.size == block_q:
      state = state.reshape(target.shape)
    else:
      state = jnp.broadcast_to(state[:, None], target.shape)
    ref[0, 0] = state

  @pl.when(all_full)
  def run_full_major():
    @pl.when(metadata(starts_row_ref) != 0)
    def initialize():
      store_row_state(m_scratch_ref, jnp.full((block_q,), -jnp.inf, jnp.float32))
      store_row_state(l_scratch_ref, jnp.zeros((block_q,), jnp.float32))
      acc_scratch_ref[0, 0] = jnp.zeros(q_tile_ref.shape[2:], jnp.float32)

    m = load_row_state(m_scratch_ref)
    l = load_row_state(l_scratch_ref)
    acc = acc_scratch_ref[0, 0]
    q = q_tile_ref[0, 0]
    for start_k in range(0, block_k_major, block_k):
      k = k_tile_ref[0, 0, pl.dslice(start_k, block_k), :]
      scores = lax.dot_general(
        q, k, _base.TRANS_B_DIM_NUMBERS, preferred_element_type=jnp.float32
      )
      if ab_tile_ref is not None:
        scores += ab_tile_ref[0, 0, :, pl.dslice(start_k, block_k)].astype(jnp.float32)
      if not math.isclose(sm_scale, 1.0):
        scores *= sm_scale
      m_next = jnp.maximum(m, jnp.max(scores, axis=1))
      probabilities = jnp.exp(scores - m_next[:, None])
      alpha = jnp.exp(m - m_next)
      l = jnp.sum(probabilities, axis=1) + alpha * l
      v = v_tile_ref[0, 0, pl.dslice(start_k, block_k), :]
      output = lax.dot(
        probabilities.astype(v.dtype), v, preferred_element_type=jnp.float32
      )
      acc = acc * alpha[:, None] + output
      m = m_next
    store_row_state(m_scratch_ref, m)
    store_row_state(l_scratch_ref, l)
    acc_scratch_ref[0, 0] = acc

    @pl.when(metadata(ends_row_ref) != 0)
    def store_output():
      l_inverse = jnp.where(l <= 0.0, 1.0, 1.0 / l)
      o_tile_ref[0, 0] = (acc * l_inverse[:, None]).astype(o_tile_ref.dtype)
      if lse_tile_ref is not None:
        lse = jnp.where(l > 0.0, m + jnp.log(l), -jnp.inf)
        lse_tile_ref[0, 0] = jnp.broadcast_to(lse[:, None], lse_tile_ref.shape[2:])

  @pl.when(~all_full)
  def run_mixed_major():
    _base._flex_attention_kernel_impl(*args, **kwargs)


def _clone(function, namespace):
  cloned = types.FunctionType(
    function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__
  )
  cloned.__kwdefaults__ = function.__kwdefaults__
  return cloned


_namespace = dict(vars(_base))
_namespace["_flex_attention_kernel_impl"] = _full_major_kernel_impl
_namespace["_flex_attention_kernel"] = _clone(_base._flex_attention_kernel, _namespace)
_namespace["_flex_attention_with_lse_kernel"] = _clone(
  _base._flex_attention_with_lse_kernel, _namespace
)
_original_fwd = getattr(_base._flex_attention_fwd_pallas, "__wrapped__", None)
if not isinstance(_original_fwd, types.FunctionType):
  raise RuntimeError(
    "The experimental wrapper requires JAX jit.__wrapped__ to expose a Python "
    "function. This JAX version does not expose that contract; do not benchmark "
    "an unmodified baseline as this candidate."
  )
_fwd = _clone(_original_fwd, _namespace)
_namespace["_flex_attention_fwd_pallas"] = functools.partial(
  jax.jit,
  static_argnames=[
    "causal", "sm_scale", "block_sizes", "contiguous_segments", "return_lse", "debug", "interpret"
  ],
)(_fwd)
flex_attention = _clone(_base.flex_attention, _namespace)
build_flex_tile_schedule = _base.build_flex_tile_schedule
BlockSizes = _base.BlockSizes

