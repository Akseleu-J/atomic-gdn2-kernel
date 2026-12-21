"""v5e-8 sharding study of the 1.5B step (DRAFT). Modes: aot (compile for the slice on a CPU machine), run (on 8 chips)."""
import gzip, json, os, re, sys, time, traceback, types, warnings
mode, repo, out, src = sys.argv[1:5]; JOBS = sys.argv[5].split(";")
SMOKE = os.environ.get("ICI_SMOKE") == "1"      # 8 virtual CPU chips, tiny model
if mode == "aot":
    for k in [k for k in os.environ if k.startswith(("TPU_", "CLOUD_TPU"))]:
        del os.environ[k]
    os.environ.update(JAX_PLATFORMS="cpu", TPU_SKIP_MDS_QUERY="1")
sys.path.insert(0, repo); warnings.simplefilter("ignore")
import jax, jax.numpy as jnp, numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from atomic_gdn2 import make_cfg
from atomic_gdn2.training.model import init_model
S = types.ModuleType("shard_step"); exec(open(src, encoding="utf-8").read(), S.__dict__)
W, H, V, L = (128, 2, 256, 128) if SMOKE else (2304, 16, 32000, 2048)
MAT_LAYER, PEAK, G = 75497472, 197e12, 2**30
rep = {"mode": mode, "jax": jax.__version__, "rows": {}}


def save():
    with open(out, "w") as fh:
        json.dump(rep, fh, indent=1)


def collectives(txt):
    ops = {}
    for x in re.finditer(r"= (\(?[a-z0-9]+\[[^=]*?) (all-gather|reduce-scatter|all-reduce|collective-permute|all-to-all)(-start)?\(", txt):
        o = ops.setdefault(x[2] + (x[3] or ""), {}); sh = re.sub(r"\{[^}]*\}", "", x[1])[:120]; o[sh] = o.get(sh, 0) + 1
    return ops


def parse(job):                # data,model,batch per chip,gather_at,save,preset,layers,scan
    nd, nt, B, at, sv, preset, nl, sc = job.split(","); return int(nd), int(nt), int(B), at, sv, preset, int(nl), sc == "1"


def build(job, devs):
    nd, nt, B, at, sv, preset, nl, sc = parse(job)
    mesh = Mesh(devs[:nd * nt].reshape(nd, nt), ("data", "model"))
    f, sp = S.make_step(mesh, make_cfg(preset=preset, interpret=SMOKE), H, 128, nl, gather_at=at, save=sv, scan=sc)
    t = time.perf_counter()
    comp = jax.jit(f, donate_argnums=(0, 1, 2)).lower(*S.abstract_args(mesh, sp, S.abstract_params(W, H, 128, nl, V, scan=sc), B * nd, L)).compile()
    m = comp.memory_analysis()
    row = {"compile_s": time.perf_counter() - t, "argument_gb": m.argument_size_in_bytes / G, "temp_gb": m.temp_size_in_bytes / G, "code_gb": m.generated_code_size_in_bytes / G}
    row["total_gb"] = row["argument_gb"] + row["temp_gb"] + row["code_gb"]
    txt = comp.as_text(); row["collectives"] = collectives(txt)
    return mesh, sp, comp, row, txt


def err():
    e = traceback.format_exc(); m = re.search(r"memory required[^\n]*?\(([\d.]+[GM])\)", e)
    return {"error": (m and f"needs {m[1]} of temporaries") or e[-1500:]}


if mode == "aot":
    from jax.experimental import topologies
    devs = np.array(topologies.get_topology_desc(platform="tpu", topology_name="v5e:2x4", chips_per_host_bounds=(2, 4, 1)).devices)
    rep["devices"] = [str(d) for d in devs]
    for job in JOBS:
        try:
            *_, row, txt = build(job, devs)
            with gzip.open(os.path.join(os.path.dirname(out), "hlo_" + job.replace(",", "_") + ".txt.gz"), "wt") as fh:
                fh.write(txt)
            del txt
        except Exception:
            row = err()
        rep["rows"][job] = row; save(); jax.clear_caches()
        print(job, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
else:
    devs = np.array(jax.devices()); rep["devices"] = [f"{d} {getattr(d, 'coords', '')}" for d in devs]; print(rep["devices"], flush=True)
    assert len(devs) == 8 and (SMOKE or devs[0].platform == "tpu"), "needs 8 TPU chips"
    rep["bytes_limit"] = (devs[0].memory_stats() or {}).get("bytes_limit")
    # ---- interconnect alone: all-gather and reduce-scatter of a known size ----
    mesh = Mesh(devs, ("data",)); rep["ici"] = {}
    for mb in ((1,) if SMOKE else (64, 512, 2048)):
        n = mb * 2**20 // 4 // 8              # one chip's shard, float32
        for name, size, body in (("all_gather", n * 8, lambda x: jax.lax.all_gather(x, "data", tiled=True)),
                                 ("reduce_scatter", n * 64, lambda x: jax.lax.psum_scatter(x, "data", tiled=True))):
            try:
                f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=P("data"), out_specs=P("data"), check_vma=False))
                x = jax.jit(lambda: jnp.ones((size,), jnp.float32), out_shardings=NamedSharding(mesh, P("data")))(); ts = []
                for _ in range(12):
                    t = time.perf_counter(); jax.block_until_ready(f(x)); ts.append((time.perf_counter() - t) * 1e3)
                ms = float(np.median(ts[2:])); rep["ici"][f"{name} {mb}MiB"] = {"ms": ms, "gb_per_s_received": mb * 2**20 * 7 / 8 / ms * 1e3 / 1e9}
            except Exception:
                rep["ici"][f"{name} {mb}MiB"] = err()
            x = None; print(name, mb, rep["ici"][f"{name} {mb}MiB"], flush=True)
    save()
    rng = np.random.default_rng(0); trans = rng.dirichlet(np.full(64, .05), size=V // 64)        # learnable Markov source

    def data(B, seed):
        r = np.random.default_rng(seed); ids = np.empty((B, L), np.int64); ids[:, 0] = r.integers(0, V, B); cdf = np.cumsum(trans, 1); u = r.random((B, L))
        for t in range(1, L):
            ids[:, t] = (ids[:, t - 1] * 31 + (u[:, t, None] > cdf[ids[:, t - 1] % len(cdf)]).sum(1).clip(0, 63)) % V
        return ids.astype(np.int32)
    for job in JOBS:
        nd, nt, B, at, sv, preset, nl, sc = parse(job); st = comp = None
        try:
            mesh, sp, comp, row, txt = build(job, devs); del txt; sh = S.shardings(mesh, sp)
            init = jax.jit(lambda k: (S.stack if sc else (lambda p: p))(init_model(k, W, H, 128, nl, vocab=V)), out_shardings=sh)
            p = init(jax.random.PRNGKey(0)); zero = jax.jit(lambda p: jax.tree.map(jnp.zeros_like, p), out_shardings=sh)
            rep_sh = NamedSharding(mesh, P()); st = [p, zero(p), zero(p), jax.device_put(jnp.zeros((), jnp.float32), rep_sh)]; del p
            batches = [jax.device_put(data(B * nd, i), NamedSharding(mesh, P("data"))) for i in range(4)]
            ts, losses, gn = [], [], []; N = 26
            for i in range(N):
                t = time.perf_counter(); *st, loss, g = comp(*st, batches[i % 4]); jax.block_until_ready((st, loss)); ts.append((time.perf_counter() - t) * 1e3)
                losses.append(float(loss)); gn.append(float(g))
            ms = float(np.median(ts[4:])); tok = B * nd * L
            row.update(samples_ms=ts, median_ms=ms, losses=losses, gnorms=gn, finite=bool(np.isfinite(losses).all()), tokens_per_s=tok / ms * 1e3,
                       mfu_6ND=6 * (MAT_LAYER * nl + W * V) * tok / (ms / 1e3) / (nd * nt * PEAK), peak_gb=(devs[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / G)
        except Exception:
            row = {**err(), "trace": traceback.format_exc()[-1500:]}
        rep["rows"][job] = row; save(); st = comp = batches = None; jax.clear_caches()
        with open(out + ".partial.txt", "a") as fh:
            fh.write(json.dumps({job: {k: v for k, v in row.items() if k != "collectives"}}) + "\n")
        print(job, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if k in ("median_ms", "mfu_6ND", "tokens_per_s", "total_gb", "peak_gb", "compile_s", "error")}, row.get("losses", [])[::5], flush=True)
rep["status"] = "completed"; save(); print("DONE", mode, flush=True)
