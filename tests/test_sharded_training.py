"""The multi-chip training step against a one-device step built from `model_fwd` and optax.

Runs in a subprocess: the virtual device count must be set before JAX starts.
"""
import os
import subprocess
import sys
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SCRIPT = textwrap.dedent('''
    import jax, jax.numpy as jnp, numpy as np, optax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from atomic_gdn2 import make_cfg
    from atomic_gdn2.training.model import init_model, model_fwd
    from atomic_gdn2.training.sharded import init_state, make_sharded_step, unstack_layers

    W, H, D, NL, V, B, L = 32, 2, 16, 2, 32, 4, 32
    cfg = make_cfg(bt=16, bc=8, mb=8, score_bs=16, bs2=8, interpret=True)
    mesh = Mesh(np.array(jax.devices()), ("data",))
    key, lr = jax.random.PRNGKey(0), optax.linear_schedule(1e-3, 3e-3, 3)
    ids = np.random.default_rng(0).integers(0, V, (3, B, L)).astype(np.int32)

    ref = init_model(key, W, H, D, NL, vocab=V)
    mask = jax.tree_util.tree_map_with_path(lambda k, _: getattr(k[-1], "key", "") == "w", ref)
    opt = optax.chain(optax.clip_by_global_norm(0.05), optax.adamw(lr, b1=0.9, b2=0.95, weight_decay=0.1, mask=mask))
    ost = opt.init(ref)

    @jax.jit
    def ref_step(p, s, ids):
        f = lambda p: optax.softmax_cross_entropy_with_integer_labels(model_fwd(p, ids, cfg, H, D)[:, :-1], ids[:, 1:]).mean()
        loss, g = jax.value_and_grad(f)(p)
        u, s = opt.update(g, s, p)
        return optax.apply_updates(p, u), s, loss, optax.global_norm(g)

    state = init_state(mesh, key, W, H, D, NL, V)
    assert state.params["layers"]["q"]["w"].addressable_shards[0].data.shape == (NL, W // 4, H * D)
    assert state.params["layers"]["down"]["w"].addressable_shards[0].data.shape == (NL, 4 * W, W // 4)
    step = make_sharded_step(mesh, cfg, H, D, lr, clip=0.05, weight_dtype=jnp.float32)
    put = lambda x: jax.device_put(x, NamedSharding(mesh, P("data")))
    flat = lambda t: np.concatenate([np.asarray(x).ravel() for x in jax.tree.leaves(t)])
    start = flat(ref)
    for x in ids:
        ref, ost, l0, g0 = ref_step(ref, ost, x)
        state, l1, g1 = step(state, put(x))
        assert abs(float(l1) / float(l0) - 1) < 1e-5 and abs(float(g1) / float(g0) - 1) < 1e-4, (l0, l1, g0, g1)
    a, b = flat(ref), flat(unstack_layers(state.params))
    err = np.linalg.norm(a - b) / np.linalg.norm(a - start)         # relative to the distance trained
    assert float(g0) > 0.05 and err < 1e-3, (float(g0), err)
    assert int(state.step) == 3

    # a gradient norm far above the running mean is skipped as a spike
    spiked = state._replace(gnorm_ema=jnp.float32(1e-6))
    before = jax.device_get(spiked)
    good, loss, gn = step(spiked, put(ids[0]))
    assert np.isfinite(float(loss)) and float(gn) > 5e-6
    jax.tree.map(np.testing.assert_array_equal, before, jax.device_get(good))

    # evaluation without an update matches the one-device model
    from atomic_gdn2.training.sharded import make_sharded_eval
    ev = make_sharded_eval(mesh, cfg, H, D, weight_dtype=jnp.float32)(good.params, put(ids[0]))
    logits = model_fwd(unstack_layers(jax.device_get(good.params)), ids[0], cfg, H, D)[:, :-1]
    ref_loss = optax.softmax_cross_entropy_with_integer_labels(logits, ids[0][:, 1:]).mean()
    assert abs(float(ev) / float(ref_loss) - 1) < 1e-5, (ev, ref_loss)

    # a non-finite gradient must not touch the state
    bad = good._replace(params={**good.params, "head": {**good.params["head"], "b": good.params["head"]["b"].at[0].set(jnp.nan)}})
    before = jax.device_get(bad)
    after, loss, _ = step(bad, put(ids[0]))
    assert not np.isfinite(float(loss))
    jax.tree.map(np.testing.assert_array_equal, before, jax.device_get(after))

    try:
        init_state(mesh, key, 30, H, D, NL, V)
        raise SystemExit("indivisible d_model accepted")
    except ValueError:
        pass
    print("OK", err)
''')


def test_sharded_step_matches_one_device():
    env = dict(os.environ, JAX_PLATFORMS="cpu", XLA_FLAGS="--xla_force_host_platform_device_count=4",
               PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    p = subprocess.run([sys.executable, "-c", SCRIPT], cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    assert p.returncode == 0 and "OK" in p.stdout, p.stderr[-2500:]
