"""ragged_step: a mixed prefill/decode batch with a slot cache against a float64 token-by-token recurrence."""
import numpy as np
import pytest

from atomic_gdn2 import make_cfg
from atomic_gdn2.serving import ragged_step, ragged_step_jit

H, D = 2, 16
CFG = make_cfg(bt=16, bc=8, mb=8, score_bs=16, bs2=8, interpret=True)


def reference(q, k, v, w, b, g, s, scale):
    """float64 recurrence for one request: (L, H, D) inputs, (H, D, D) initial state."""
    s = s.astype(np.float64).copy(); out = np.zeros(q.shape)
    for t in range(q.shape[0]):
        s = s * np.exp(g[t])[:, :, None]
        s = s + k[t][:, :, None] * (w[t] * v[t] - np.einsum("hk,hkv->hv", b[t] * k[t], s))[:, None, :]
        out[t] = scale * np.einsum("hk,hkv->hv", q[t], s)
    return out, s


def batch(lens, seed, g_low):
    r = np.random.default_rng(seed); T = sum(lens) + 3                                  # three padding tokens at the end
    nrm = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
    q, k = nrm(r.standard_normal((T, H, D))), nrm(r.standard_normal((T, H, D)))
    v = r.standard_normal((T, H, D)); w = r.uniform(0, 1, (T, H, D)); b = r.uniform(0, 1, (T, H, D))
    g = r.uniform(g_low, 0, (T, H, D))
    return [x.astype(np.float32) for x in (q, k, v, w, b, g)]


@pytest.mark.parametrize("g_low", [-0.5, -5.0])
@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("bound", ["request", "tokens"])
def test_ragged_step_matches_reference(g_low, jit, bound):
    # decode with a state, decode without, empty request, long prefill with a state (2 full chunks + tail), short prefill without
    lens = [1, 1, 0, 37, 5, 1]
    has_init = np.array([True, False, False, True, False, True])
    read = np.array([3, 0, 0, 1, 0, 7]); write = np.array([3, 5, 6, 2, 4, 1])  # 3: slot 1 -> 2, 5: slot 7 -> 1
    x = batch(lens, 0, g_low)
    rng = np.random.default_rng(1)
    cache = (0.1 * rng.standard_normal((8, H, D, D))).astype(np.float32)
    qsl = np.concatenate([[0], np.cumsum(lens)]).astype(np.int32)
    scale = D ** -0.5
    fn = ragged_step_jit if jit else ragged_step
    out, new = fn(*x, cache, qsl, read, write, has_init, max_len=40 if bound == "request" else x[0].shape[0], scale=scale, cfg=CFG)
    out, new = np.asarray(out, np.float64), np.asarray(new, np.float64)

    expect = cache.astype(np.float64).copy()
    for i, n in enumerate(lens):
        if n == 0:
            continue
        s0 = cache[read[i]] if has_init[i] else np.zeros((H, D, D))
        o, s = reference(*(t[qsl[i]:qsl[i + 1]].astype(np.float64) for t in x), s0, scale)
        np.testing.assert_allclose(out[qsl[i]:qsl[i + 1]], o, rtol=0, atol=2e-5 * max(1.0, np.abs(o).max()), err_msg=f"request {i}")
        expect[write[i]] = s
    np.testing.assert_array_equal(out[qsl[-1]:], 0.0)
    np.testing.assert_allclose(new, expect, rtol=0, atol=2e-5 * np.abs(expect).max())
    np.testing.assert_array_equal(new[6], cache[6])                                     # the empty request wrote nothing
    np.testing.assert_array_equal(new[[0, 7]], cache[[0, 7]])                           # slots nobody writes


def test_ragged_step_rejects_long_request():
    x = batch([5], 0, -0.5)
    with pytest.raises(ValueError, match="max_len"):
        ragged_step(*x, np.zeros((2, H, D, D), np.float32), np.array([0, 5]), np.array([0]), np.array([1]), np.array([False]),
                    max_len=4, scale=1.0, cfg=CFG)
