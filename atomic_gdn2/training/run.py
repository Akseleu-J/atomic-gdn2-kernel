"""Training loop for the multi-chip step: learning-rate schedule, periodic checkpoints, resumption, logging."""
import math
import time

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from . import checkpoint
from .sharded import AXIS, init_state, make_sharded_step, state_shardings


def warmup_cosine(peak, warmup, total, final=0.1):
    """lr(step): linear warmup over `warmup` steps, then cosine decay to `final * peak` at `total`."""
    def lr(t):
        t = jnp.asarray(t, jnp.float32)
        cos = final + (1 - final) * 0.5 * (1 + jnp.cos(math.pi * jnp.clip((t - warmup) / max(total - warmup, 1), 0, 1)))
        return peak * jnp.where(t < warmup, (t + 1) / warmup, cos)
    return lr


def fit(mesh, cfg, stream, *, d_model, n_heads, d_head, n_layers, vocab, steps, lr, ckpt_dir=None, ckpt_every=500,
        log_every=50, seed=0, keep=3, log=print, **step_kw):
    """Train until the state's step index reaches `steps`, starting from the newest checkpoint in `ckpt_dir` if any.

    stream: an object with `next()` returning int32 (global batch, length) and `state()` / `set_state()`, such as
    `tokens.TokenStream`. Its position is saved with each checkpoint, so a resumed run sees the same batches.
    Returns the list of (step, loss, grad_norm) of the steps run in this call.
    """
    step = make_sharded_step(mesh, cfg, n_heads, d_head, lr, **step_kw)
    found = checkpoint.latest(ckpt_dir) if ckpt_dir else None
    if found:
        like = jax.eval_shape(lambda k: init_state(mesh, k, d_model, n_heads, d_head, n_layers, vocab), jax.random.PRNGKey(seed))
        state, extra, _ = checkpoint.restore(found, like, state_shardings(mesh))
        stream.set_state(extra["stream"])
        log(f"resumed from {found} at step {int(state.step)}")
    else:
        state = init_state(mesh, jax.random.PRNGKey(seed), d_model, n_heads, d_head, n_layers, vocab)
    put = NamedSharding(mesh, P(AXIS))
    hist, t0, done = [], time.perf_counter(), int(state.step)
    while done < steps:
        ids = jax.device_put(stream.next(), put)
        state, loss, gnorm = step(state, ids)
        n = int(state.step)
        if n == done:
            log(f"step {done + 1}: non-finite loss or gradient, update skipped")
            continue
        done = n
        hist.append((done, float(loss), float(gnorm)))
        if log_every and done % log_every == 0:
            dt = time.perf_counter() - t0; t0 = time.perf_counter()
            log(f"step {done} loss {hist[-1][1]:.4f} grad norm {hist[-1][2]:.3f} {log_every * ids.size / dt:,.0f} tokens/s")
        if ckpt_dir and ckpt_every and (done % ckpt_every == 0 or done == steps):
            checkpoint.save(ckpt_dir, done, state, {"stream": stream.state()}, keep=keep)
    return hist
