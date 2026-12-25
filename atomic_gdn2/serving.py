"""One serving step over a ragged batch of requests, with the recurrent states kept in a slot cache.

This is the contract a serving engine such as vLLM uses for linear-attention layers: the tokens of all scheduled requests are concatenated,
`query_start_loc` marks where each request starts, and every request reads its initial state from one cache slot and writes its final state
to another. Decode requests are requests of length 1; prefill and decode requests may be mixed in one call.
"""
import jax
import jax.numpy as jnp

from .config import BLRConfig, make_cfg
from .inference import _concrete, _decode_math, chunk_forward_inference


def ragged_step(q, k, v, w, b, g, state_cache, query_start_loc, read_slots, write_slots, has_initial_state, *, max_len: int,
                scale: float, cfg: BLRConfig | None = None):
    """Run the GDN-2 recurrence for every request of a ragged batch and update the state cache.

    q, k, v, w, b, g: (T, H, D) per token, concatenated over requests; tokens after `query_start_loc[-1]` are padding.
        q, k L2-normalised; w, b in (0, 1); g <= 0 (log-decay per channel), as for `chunk_forward_inference`.
    state_cache: (num_slots, H, D, D) recurrent states.
    query_start_loc: (R + 1,) int, non-decreasing; request r owns tokens [query_start_loc[r], query_start_loc[r + 1]). A request of length
        0 is padding: it reads and writes nothing.
    read_slots, write_slots: (R,) int slot indices. A request may read one slot and write another (prefix caching). All reads see the
        cache as it was passed in.
    has_initial_state: (R,) bool; False starts the request from a zero state.
    max_len: static upper bound on the length of the requests longer than one token; `T` is always safe.

    Requests of length 1 advance together by one recurrence step. Each longer request runs through the chunked prefill kernel on a
    window of `max_len` tokens, one after another, so the cost grows with the number of such requests, not with R.

    Returns (o (T, H, D) float32, new state_cache). Outputs of padding tokens are zero.
    """
    cfg = cfg or make_cfg()
    T, H, D = q.shape
    state_cache = jnp.asarray(state_cache)
    read_slots = jnp.asarray(read_slots, jnp.int32)
    write_slots = jnp.asarray(write_slots, jnp.int32)
    qsl = jnp.asarray(query_start_loc, jnp.int32)
    R = qsl.shape[0] - 1
    lens = qsl[1:] - qsl[:-1]
    concrete = _concrete(lens)
    if concrete is not None and (concrete.min(initial=0) < 0 or concrete.max(initial=0) > max(max_len, 1)):
        raise ValueError(f"request lengths {concrete.tolist()} must lie in [0, max_len={max_len}]")
    x = [jnp.asarray(t, jnp.float32) for t in (q, k, v, w, b, g)]
    n_slots = state_cache.shape[0]
    h0 = jnp.where(jnp.asarray(has_initial_state)[:, None, None, None], state_cache[read_slots].astype(jnp.float32), 0.0)

    # requests of length 1: one recurrence step for all of them
    first = jnp.minimum(qsl[:-1], T - 1)
    single = lens == 1
    o1, h1 = _decode_math(h0, *(t[first] for t in x), None, None, scale=float(scale), stability_tau=None, fuse_prologue=False)
    out = jnp.zeros((T + max_len, H, D), jnp.float32).at[jnp.where(single, first, T + max_len)].set(o1, mode="drop")
    cache = state_cache.at[jnp.where(single, write_slots, n_slots)].set(h1.astype(state_cache.dtype), mode="drop")

    # longer requests: the chunked kernel on a window of max_len tokens each
    longer = lens > 1
    ids = jnp.nonzero(longer, size=R, fill_value=0)[0]
    padded = [jnp.pad(t, ((0, max_len), (0, 0), (0, 0))) for t in x]
    valid_pos = jnp.arange(max_len)

    def prefill(i, carry):
        out, cache = carry
        r = ids[i]
        start = qsl[r]
        valid = (valid_pos < lens[r])[:, None, None]
        rows = [jnp.where(valid, jax.lax.dynamic_slice_in_dim(t, start, max_len), 0.0).transpose(1, 0, 2)[None] for t in padded]
        o, h = chunk_forward_inference(*rows, scale=scale, cfg=cfg, h0=h0[r][None])
        o = jnp.where(valid, o[0].transpose(1, 0, 2), jax.lax.dynamic_slice_in_dim(out, start, max_len))
        return jax.lax.dynamic_update_slice_in_dim(out, o, start, 0), cache.at[write_slots[r]].set(h[0].astype(cache.dtype))

    if max_len > 1:
        out, cache = jax.lax.fori_loop(0, jnp.sum(longer), prefill, (out, cache))
    return out[:T], cache


ragged_step_jit = jax.jit(ragged_step, static_argnames=("max_len", "scale", "cfg"))
