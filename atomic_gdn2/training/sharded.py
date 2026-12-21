"""Training step on several chips: FP32 weights and AdamW moments are split over the chips (FSDP), the batch too.

Each layer's weights are gathered when the layer runs, forward and again in the backward, and its activations are
recomputed. The amount of communication does not depend on the batch, so use the largest batch per chip that fits.
Layers run in one `lax.scan`, so their parameters are stacked: `stack_layers` / `unstack_layers`.
`d_model` and `vocab` must be divisible by the number of chips. Everything runs inside one `shard_map`, because the
partitioner cannot split a `pallas_call` by itself.
"""
import math
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from ..layer import layer_fwd, lnorm
from ..pipeline import make_blr_trainable
from .model import init_model

AXIS = "data"


class TrainState(NamedTuple):
    params: Any
    m: Any
    v: Any
    step: jax.Array


def stack_layers(params):
    return {**params, "layers": jax.tree.map(lambda *x: jnp.stack(x), *params["layers"])}


def unstack_layers(params):
    n = jax.tree.leaves(params["layers"])[0].shape[0]
    return {**params, "layers": [jax.tree.map(lambda x, i=i: x[i], params["layers"]) for i in range(n)]}


def _split_dim(name):               # the d_model dimension of a layer's matrix
    return 1 if name in ("o", "down") else 0


def param_specs():
    """`PartitionSpec`s of the stacked parameters; the moments use the same ones."""
    layer = {n: {"w": P(None, *([None] * _split_dim(n)), AXIS), "b": P()} for n in ("q", "k", "v", "w", "b", "g", "o", "up", "down")}
    return {"embed": P(AXIS), "layers": layer, "head": {"w": P(AXIS), "b": P()}}


def _state_specs():
    sp = param_specs()
    return TrainState(sp, sp, sp, P())


def state_shardings(mesh):
    return jax.tree.map(lambda s: NamedSharding(mesh, s), _state_specs(), is_leaf=lambda s: isinstance(s, P))


def init_state(mesh, key, d_model, n_heads, d_head, n_layers, vocab, expansion=4, g_init=0.05):
    """Initial `TrainState`, created in place on the chips: no chip holds a full copy."""
    n = mesh.shape[AXIS]
    if d_model % n or vocab % n:
        raise ValueError(f"d_model={d_model} and vocab={vocab} must be divisible by the number of chips ({n})")

    def make(key):
        p = stack_layers(init_model(key, d_model, n_heads, d_head, n_layers, vocab=vocab, expansion=expansion, g_init=g_init))
        return TrainState(p, jax.tree.map(jnp.zeros_like, p), jax.tree.map(jnp.zeros_like, p), jnp.zeros((), jnp.int32))
    return jax.jit(make, out_shardings=state_shardings(mesh))(key)


def _gather(x, dim, dtype):
    """Shard -> full matrix; backward: FP32 sum over chips, each keeping its own shard."""
    @jax.custom_vjp
    def f(x):
        return jax.lax.all_gather(x.astype(dtype), AXIS, axis=dim, tiled=True)
    f.defvjp(lambda x: (f(x), None),
             lambda _, ct: (jax.lax.psum_scatter(ct.astype(jnp.float32), AXIS, scatter_dimension=dim, tiled=True),))
    return f(x)


def make_sharded_step(mesh, cfg, n_heads, d_head, lr, *, b1=0.9, b2=0.95, eps=1e-8, weight_decay=0.1, clip=1.0,
                      weight_dtype=jnp.bfloat16):
    """`step(state, ids) -> (state, loss, grad_norm)`, jitted; the input state is consumed.

    ids: int32 (global batch, length), split over the `data` axis of `mesh` (a one-axis mesh).
    lr: a number or a function of the step index, which starts at 0.
    weight_dtype: type of the gathered weights. Dense products on TPU round their inputs to bf16 by default anyway.
    A step with a non-finite loss or gradient norm leaves the state unchanged, the step index included.
    AdamW as in optax; weight decay applies to matrices except the embedding.
    """
    if mesh.axis_names != (AXIS,):
        raise ValueError(f"expected a mesh with the single axis {AXIS!r}, got {mesh.axis_names}")
    n = mesh.shape[AXIS]
    blr = make_blr_trainable(cfg, 1.0 / math.sqrt(d_head))
    sp = param_specs()
    is_spec = lambda s: isinstance(s, P)

    def layer(x, p):
        p = {k: {"w": _gather(d["w"], _split_dim(k), weight_dtype), "b": d["b"]} for k, d in p.items()}
        return layer_fwd(x, p, blr, n_heads, d_head, cfg)
    layer = jax.checkpoint(layer, prevent_cse=False)        # scan already keeps the recomputation apart

    @jax.checkpoint
    def tail(x, head, bias, ids):
        logp = jax.nn.log_softmax((lnorm(x) @ head + bias)[:, :-1].astype(jnp.float32))
        return -jnp.take_along_axis(logp, ids[:, 1:, None], axis=-1).mean()

    def loss_fn(p, ids):
        x = _gather(p["embed"], 0, weight_dtype)[ids].astype(jnp.float32)
        x, _ = jax.lax.scan(lambda x, q: (layer(x, q), None), x, p["layers"])
        return tail(x, _gather(p["head"]["w"], 0, weight_dtype), p["head"]["b"], ids)

    def step(state, ids):
        p, m, v, t = state
        loss, g = jax.value_and_grad(loss_fn)(p, ids)
        loss = jax.lax.pmean(loss, AXIS)
        # split leaves were summed by the reduce-scatter, replicated ones are summed here
        g = jax.tree.map(lambda s, x: (x if AXIS in s else jax.lax.psum(x, AXIS)) / n, sp, g, is_leaf=is_spec)
        sq = jax.tree.map(lambda s, x: jax.lax.psum(jnp.sum(x * x), AXIS) if AXIS in s else jnp.sum(x * x), sp, g, is_leaf=is_spec)
        gnorm = jnp.sqrt(sum(jax.tree.leaves(sq)))
        ok = jnp.isfinite(loss) & jnp.isfinite(gnorm)
        sc = jnp.minimum(1.0, clip / (gnorm + 1e-12))
        rate = lr(t) if callable(lr) else lr
        c1, c2 = 1 - b1 ** (t + 1), 1 - b2 ** (t + 1)
        m1 = jax.tree.map(lambda a, x: b1 * a + (1 - b1) * x * sc, m, g)
        v1 = jax.tree.map(lambda a, x: b2 * a + (1 - b2) * (x * sc) ** 2, v, g)

        def update(path, x, a, b):
            decay = weight_decay * x if path[-1].key == "w" else 0.0
            return x - rate * ((a / c1) / (jnp.sqrt(b / c2) + eps) + decay)
        p1 = jax.tree_util.tree_map_with_path(update, p, m1, v1)
        new = jax.tree.map(lambda a, b: jnp.where(ok, a, b), TrainState(p1, m1, v1, t + 1), state)
        return new, loss, gnorm

    st = _state_specs()
    return jax.jit(jax.shard_map(step, mesh=mesh, in_specs=(st, P(AXIS)), out_specs=(st, P(), P()), check_vma=False), donate_argnums=0)
