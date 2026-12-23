"""Checkpoint, token stream and training loop: a run stopped and resumed from a checkpoint matches an uninterrupted one bit for bit.

Runs in a subprocess: the virtual device count must be set before JAX starts.
"""
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SCRIPT = textwrap.dedent('''
    import pathlib, sys
    import jax, numpy as np
    from jax.sharding import Mesh
    from atomic_gdn2 import make_cfg
    from atomic_gdn2.training import checkpoint
    from atomic_gdn2.training.run import fit, warmup_cosine
    from atomic_gdn2.training.tokens import TokenStream

    tmp = pathlib.Path(sys.argv[1])
    files = []
    for i, n in enumerate((3000, 1700)):
        files.append(tmp / f"tok{i}.npy"); np.save(files[-1], np.random.default_rng(i).integers(0, 32, n).astype(np.uint16))
    mesh = Mesh(np.array(jax.devices()), ("data",))
    kw = dict(d_model=32, n_heads=2, d_head=16, n_layers=2, vocab=32, steps=4, lr=warmup_cosine(3e-3, 2, 4), ckpt_every=2, keep=0,
              log=lambda m: None)
    cfg = make_cfg(bt=16, bc=8, mb=8, score_bs=16, bs2=8, interpret=True)
    val = lambda: TokenStream([files[1]], 32, 4, seed=7)
    a = fit(mesh, cfg, TokenStream(files, 32, 4), ckpt_dir=tmp / "a", val_stream=val(), val_every=2, val_batches=2, **kw)
    assert [v[0] for v in a["val"]] == [2, 4] and all(np.isfinite(v[1]) for v in a["val"]), a["val"]
    assert [h[0] for h in a["train"]] == [1, 2, 3, 4] and len(list((tmp / "a").glob("step_*"))) == 2, a

    # stop after step 2: copy that checkpoint alone, leave a half-written one beside it, resume
    import shutil
    shutil.copytree(tmp / "a" / "step_0000000002", tmp / "b" / "step_0000000002")
    (tmp / "b" / ".tmp_step_0000000004_x").mkdir(); (tmp / "b" / ".tmp_step_0000000004_x" / "0.npy").write_bytes(b"partial")
    assert checkpoint.latest(tmp / "b").name == "step_0000000002"
    b = fit(mesh, cfg, TokenStream(files, 32, 4), ckpt_dir=tmp / "b", val_stream=val(), val_every=2, val_batches=2, **kw)
    assert b["train"] == a["train"][2:] and b["val"] == a["val"][1:], (a, b)
    last = [sorted((tmp / r / "step_0000000004").glob("*.npy")) for r in "ab"]
    for x, y in zip(*last, strict=True):
        np.testing.assert_array_equal(np.load(x), np.load(y))
    print("OK", a)
''')


def test_resume_matches_uninterrupted_run(tmp_path):
    env = dict(os.environ, JAX_PLATFORMS="cpu", XLA_FLAGS="--xla_force_host_platform_device_count=4",
               PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    p = subprocess.run([sys.executable, "-c", SCRIPT, str(tmp_path)], cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    assert p.returncode == 0 and "OK" in p.stdout, p.stderr[-2500:]


def test_token_stream_order_and_state(tmp_path):
    from atomic_gdn2.training.tokens import TokenStream
    f = tmp_path / "t.npy"; np.save(f, np.arange(1000, dtype=np.uint32))
    s = TokenStream([f], 10, 4, seed=1)
    first = [s.next() for _ in range(30)]                        # 100 windows: crosses three epochs
    assert first[0].dtype == np.int32 and first[0].shape == (4, 10)
    assert all((b[:, 0] % 10 == 0).all() and (np.diff(b, axis=1) == 1).all() for b in first)
    assert sorted(np.concatenate([b[:, 0] for b in first[:25]])) == list(range(0, 1000, 10))     # one epoch, each window once
    t = TokenStream([f], 10, 4, seed=1)
    for _ in range(13):
        t.next()
    u = TokenStream([f], 10, 4, seed=1); u.set_state(t.state())
    np.testing.assert_array_equal(u.next(), first[13])
    with pytest.raises(ValueError):
        TokenStream([f], 10, 4, seed=2).set_state(t.state())


def test_warmup_cosine():
    from atomic_gdn2.training.run import warmup_cosine
    lr = warmup_cosine(1.0, 10, 110, final=0.1)
    np.testing.assert_allclose([float(lr(t)) for t in (0, 9, 10, 60, 110, 500)], [0.1, 1.0, 1.0, 0.55, 0.1, 0.1], atol=1e-6)
