"""Sharded training step of the package model for a (data, model) chip mesh (DRAFT, roadmap M3).

Same layer formula as atomic_gdn2.layer.layer_fwd, written out so that collectives and saved tensors are explicit:
  * every matrix is stored in FP32 split over both mesh axes, as are the AdamW moments;
  * gather="layer": a layer's weights are all-gathered over `data` when the layer runs (FSDP);
    gather="step":  all weights are gathered once at the start of the step and stay resident (ZeRO-1 style);
  * the gather can move bf16 (dense products round to bf16 on TPU anyway); gradients are always reduced in FP32;
  * model axis > 1 splits heads and FFN columns (two all-reduces forward and two backward per layer);
  * save: what the backward keeps. "all" | "noweights" (re-gather) | "noffn" (recompute the FFN hidden tensors) |
    "noffn_noweights" | "none" (recompute the whole layer) | "mixK" (the first K layers as "noweights", the rest "none");
  * scan=True: one lax.scan over stacked layer parameters (needs save="none"), so nothing can move between layers.
The step runs inside one shard_map: a pallas_call is opaque to the GSPMD partitioner.
"""
import math

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from atomic_gdn2.layer import lnorm
from atomic_gdn2.pipeline import make_blr_trainable

PROJ = ("q", "k", "v", "w", "b", "g")


def gather(x, axis, dtype):
    """FP32 shard -> full weight over `data`; backward = FP32 reduce-scatter (sum)."""
    @jax.custom_vjp
    def f(x):
        return jax.lax.all_gather(x.astype(dtype), "data", axis=axis, tiled=True)
    f.defvjp(lambda x: (f(x), None),
             lambda _, ct: (jax.lax.psum_scatter(ct.astype(jnp.float32), "data", scatter_dimension=axis, tiled=True),))
    return f(x)


@jax.custom_vjp
def tp_sum(x):                      # output of a split product: sum forward, identity backward
    return jax.lax.psum(x, "model")


tp_sum.defvjp(lambda x: (tp_sum(x), None), lambda _, ct: (ct,))


@jax.custom_vjp
def tp_copy(x):                     # input of a split product: identity forward, sum backward
    return x


tp_copy.defvjp(lambda x: (x, None), lambda _, ct: (jax.lax.psum(ct, "model"),))


def stack(params):
    return {**params, "layers": jax.tree.map(lambda *x: jnp.stack(x), *params["layers"])}


def specs(n_layers, scan=False):
    """Parameter placement. Matrices: the TP axis follows the split dimension, `data` the other one."""
    col, row = {"w": P("data", "model"), "b": P("model")}, {"w": P("model", "data"), "b": P()}
    layer = {**{n: col for n in PROJ}, "o": row, "up": col, "down": row}
    if scan:
        layer = jax.tree.map(lambda s: P(None, *s), layer, is_leaf=lambda s: isinstance(s, P))
    return {"embed": P("data", None), "layers": layer if scan else [layer] * n_layers, "head": {"w": P("data", None), "b": P()}}


def abstract_params(width, heads, d_head, layers, vocab, expansion=4, scan=False):
    from atomic_gdn2.training.model import init_model
    return jax.eval_shape(lambda k: (stack if scan else (lambda p: p))(init_model(k, width, heads, d_head, layers, vocab=vocab, expansion=expansion)),
                          jax.random.PRNGKey(0))


def make_step(mesh, cfg, heads, d_head, layers, *, gather_at="layer", gather_dtype=jnp.bfloat16, save="noweights",
              stub=False, scan=False, warmup=20, lr=3e-4, b1=.9, b2=.95, eps=1e-8, wd=.1, clip=1.0):
    nd, nt = mesh.shape["data"], mesh.shape["model"]
    h_loc = heads // nt
    blr = (lambda q, k, v, w, b, g: (q + k + v * w + b + g, None)) if stub else make_blr_trainable(cfg, 1 / math.sqrt(d_head))
    cp_in, cp_out = (tp_copy, tp_sum) if nt > 1 else ((lambda x: x), (lambda x: x))
    pull = (lambda w, ax: gather(w, ax, gather_dtype)) if nd > 1 else (lambda w, ax: w.astype(gather_dtype))

    keep = int(save[3:]) if save.startswith("mix") else (0 if save == "none" else layers)     # layers not recomputed as a whole
    assert not scan or save == "none"
    ckpt_w = save.startswith("mix") or save in ("noweights", "noffn_noweights")       # re-gather in the backward instead of keeping full weights
    ckpt_f = save in ("noffn", "noffn_noweights")
    side = lambda n: 1 if n in ("o", "down") else 0         # dimension split over `data`

    def full(p):                                            # gather a layer's weights over `data`
        return {n: {"w": pull(d["w"], side(n)), "b": d["b"]} for n, d in p.items()}

    def lin(x, d, n, late):                                 # x @ w; late: the gather sits inside the recomputed region
        return x @ (pull(d["w"], side(n)) if late else d["w"])

    def ffn(x, up, down, late):
        u = lin(cp_in(lnorm(x)), up, "up", late) + up["b"]
        return cp_out(lin(jax.nn.gelu(u), down, "down", late)) + down["b"]

    def layer(x, p, weights, late):
        late = late and weights is None
        if weights is not None:
            p = weights
        elif not late:
            p = full(p)
        prod = jax.checkpoint(lin, static_argnums=(2, 3)) if late else lin
        B, L, _ = x.shape
        h = cp_in(lnorm(x))
        hm = lambda n: (prod(h, p[n], n, late) + p[n]["b"]).reshape(B, L, h_loc, d_head).transpose(0, 2, 1, 3)
        q, k, v, w, b, g = (hm(n) for n in PROJ)
        k = k * jax.lax.rsqrt(jnp.sum(k * k, -1, keepdims=True) + 1e-6)
        q = q * jax.lax.rsqrt(jnp.sum(q * q, -1, keepdims=True) + 1e-6)
        o, _ = blr(q, k, v, jax.nn.sigmoid(w), jax.nn.sigmoid(b), -jnp.minimum(jax.nn.softplus(g), cfg.g_max))
        o = o.transpose(0, 2, 1, 3).reshape(B, L, h_loc * d_head)
        x = x + cp_out(prod(o, p["o"], "o", late)) + p["o"]["b"]
        if ckpt_f:
            return x + jax.checkpoint(ffn, static_argnums=(3,))(x, p["up"], p["down"], late)
        if not late:
            return x + ffn(x, p["up"], p["down"], False)
        u = prod(cp_in(lnorm(x)), p["up"], "up", True) + p["up"]["b"]
        return x + cp_out(prod(jax.nn.gelu(u), p["down"], "down", True)) + p["down"]["b"]

    whole = jax.checkpoint(lambda x, p, wt: layer(x, p, wt, False), prevent_cse=not scan)     # gathers again when recomputed
    run = lambda i, x, p, wt: layer(x, p, wt, ckpt_w) if i < keep else whole(x, p, wt)

    def loss_fn(p, ids):
        embed, head = pull(p["embed"], 0), pull(p["head"]["w"], 0)
        ws = [full(q) for q in p["layers"]] if gather_at == "step" else [None] * layers
        x = embed[ids].astype(jnp.float32)
        if scan:
            x, _ = jax.lax.scan(lambda x, q: (whole(x, q, None), None), x, p["layers"])
        else:
            for i, (q, wt) in enumerate(zip(p["layers"], ws, strict=True)):
                x = run(i, x, q, wt)

        @jax.checkpoint
        def tail(x, head, bias):
            logp = jax.nn.log_softmax((lnorm(x) @ head + bias)[:, :-1].astype(jnp.float32))
            return -jnp.take_along_axis(logp, ids[:, 1:, None], axis=-1).mean()
        return tail(x, head, p["head"]["b"])

    sp = specs(layers, scan)
    is_spec = lambda s: isinstance(s, P)

    def step(p, m, v, t, ids):
        loss, g = jax.value_and_grad(loss_fn)(p, ids)
        loss = jax.lax.pmean(loss, "data")

        # sharded over data: reduce-scatter already summed over chips; otherwise sum here
        def red(s, x):
            return (x if "data" in s else jax.lax.psum(x, "data")) / nd
        g = jax.tree.map(red, sp, g, is_leaf=is_spec)

        def sq(s, x):
            r = jnp.sum(x * x)
            ax = tuple(a for a in ("data", "model") if a in s)
            return r if not ax else jax.lax.psum(r, ax)
        gn = jnp.sqrt(sum(jax.tree.leaves(jax.tree.map(sq, sp, g, is_leaf=is_spec))))
        sc = jnp.minimum(1.0, clip / (gn + 1e-12))
        t = t + 1
        lr_t = lr * jnp.minimum(1.0, t / warmup)
        c1, c2 = 1 - b1 ** t, 1 - b2 ** t
        m = jax.tree.map(lambda a, x: b1 * a + (1 - b1) * x * sc, m, g)
        v = jax.tree.map(lambda a, x: b2 * a + (1 - b2) * (x * sc) ** 2, v, g)
        dec = jax.tree_util.tree_map_with_path(lambda k, x: jax.tree_util.keystr(k).endswith("['w']"), p)
        p = jax.tree.map(lambda x, a, b, d: x - lr_t * ((a / c1) / (jnp.sqrt(b / c2) + eps) + (wd * x if d else 0)), p, m, v, dec)
        return p, m, v, t, loss, gn

    r = P()
    step.loss_fn = loss_fn          # for residual accounting without a mesh
    f = jax.shard_map(step, mesh=mesh, in_specs=(sp, sp, sp, r, P("data")), out_specs=(sp, sp, sp, r, r, r), check_vma=False)
    f.loss_fn = loss_fn
    return f, sp


def shardings(mesh, sp):
    from jax.sharding import NamedSharding
    return jax.tree.map(lambda s: NamedSharding(mesh, s), sp, is_leaf=lambda s: isinstance(s, P))


def abstract_args(mesh, sp, params, batch, length):
    """ShapeDtypeStructs with shardings: lowering and ahead-of-time compilation need no device memory."""
    from jax.sharding import NamedSharding
    sh = shardings(mesh, sp)
    a = jax.tree.map(lambda x, s: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=s), params, sh)
    t = jax.ShapeDtypeStruct((), jnp.float32, sharding=NamedSharding(mesh, P()))
    ids = jax.ShapeDtypeStruct((batch, length), jnp.int32, sharding=NamedSharding(mesh, P("data")))
    return a, a, a, t, ids
