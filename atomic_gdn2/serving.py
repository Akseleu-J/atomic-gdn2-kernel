"""One serving step over a ragged batch of requests, with the recurrent states kept in a slot cache.

This is the contract a serving engine such as vLLM uses for linear-attention layers: the tokens of all scheduled requests are concatenated,
`query_start_loc` marks where each request starts, and every request reads its initial state from one cache slot and writes its final state
to another. Decode requests are requests of length 1; prefill and decode requests may be mixed in one call.
"""
import jax
import jax.numpy as jnp

from .config import BLRConfig, make_cfg
from .inference import _concrete, chunk_forward_inference


def ragged_step(q, k, v, w, b, g, state_cache, query_start_loc, read_slots, write_slots, has_initial_state, *, max_len: int,
                scale: float, cfg: BLRConfig | None = None):
    """Run the GDN-2 recurrence for every request of a ragged batch and update the state cache.

    q, k, v, w, b, g: (T, H, D) per token, concatenated over requests; tokens after `query_start_loc[-1]` are padding.
        q, k L2-normalised; w, b in (0, 1); g <= 0 (log-decay per channel), as for `chunk_forward_inference`.
    state_cache: (num_slots, H, D, D) recurrent states.
    query_start_loc: (R + 1,) int, non-decreasing; request r owns tokens [query_start_loc[r], query_start_loc[r + 1]). A request of length
        0 is padding: it reads and writes nothing.
    read_slots, write_slots: (R,) int slot indices. A request may read one slot and write another (prefix caching).
    has_initial_state: (R,) bool; False starts the request from a zero state.
    max_len: static upper bound on a request's length, so the step compiles once per bucket. Every request is laid out in its own row of
        length `max_len`; the padding tokens have k = 0 and g = 0 and leave the state unchanged.

    Returns (o (T, H, D) float32, new state_cache). Outputs of padding tokens are zero.
    """
    cfg = cfg or make_cfg()
    T, H, D = q.shape
    state_cache = jnp.asarray(state_cache)
    read_slots = jnp.asarray(read_slots, jnp.int32)
    qsl = jnp.asarray(query_start_loc, jnp.int32)
    lens = qsl[1:] - qsl[:-1]
    concrete = _concrete(lens)
    if concrete is not None and (concrete.max(initial=0) > max_len or concrete.min(initial=0) < 0):
        raise ValueError(f"request lengths {concrete.tolist()} must lie in [0, max_len={max_len}]")
    pos = qsl[:-1, None] + jnp.arange(max_len, dtype=jnp.int32)[None, :]             # (R, max_len)
    valid = jnp.arange(max_len)[None, :] < lens[:, None]
    gather = jnp.where(valid, pos, 0)

    def rows(x):                                                                       # (T, H, D) -> (R, H, max_len, D), padding zeroed
        x = jnp.where(valid[:, :, None, None], jnp.asarray(x, jnp.float32)[gather], 0.0)
        return x.transpose(0, 2, 1, 3)

    h0 = jnp.where(jnp.asarray(has_initial_state)[:, None, None, None], state_cache[read_slots].astype(jnp.float32), 0.0)
    o, h_final = chunk_forward_inference(*(rows(x) for x in (q, k, v, w, b, g)), scale=scale, cfg=cfg, h0=h0)

    scatter = jnp.where(valid, pos, T).reshape(-1)                                     # index T is out of range: dropped
    out = jnp.zeros((T, H, D), jnp.float32).at[scatter].set(o.transpose(0, 2, 1, 3).reshape(-1, H, D), mode="drop")
    n_slots = state_cache.shape[0]
    target = jnp.where(lens > 0, jnp.asarray(write_slots, jnp.int32), n_slots)
    new_cache = state_cache.at[target].set(h_final.astype(state_cache.dtype), mode="drop")
    return out, new_cache


ragged_step_jit = jax.jit(ragged_step, static_argnames=("max_len", "scale", "cfg"))
