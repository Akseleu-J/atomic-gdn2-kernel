"""Save and restore a training state on one host, with every leaf as a `.npy` file and a manifest.

A checkpoint is written into a temporary directory and renamed into place when complete, so an interrupted save never
leaves a directory that `latest` would pick. Restoring places each leaf back with the given shardings, so the step can
continue as if it had not stopped. Multi-host meshes are not supported: every leaf must be addressable from this process.
"""
import json
import os
import shutil
import tempfile
from pathlib import Path

import jax
import numpy as np

PREFIX = "step_"


def _keys(tree):
    return [jax.tree_util.keystr(k) for k, _ in jax.tree_util.tree_flatten_with_path(tree)[0]]


def save(directory, step, state, extra=None, keep=3):
    """Write `state` (any pytree of arrays) as `directory/step_<step>`; keep the newest `keep` checkpoints.

    extra: a JSON-serialisable dict stored with it, for example the position of the data stream.
    """
    root = Path(directory); root.mkdir(parents=True, exist_ok=True)
    final = root / f"{PREFIX}{int(step):010d}"
    if final.exists():
        raise FileExistsError(final)
    leaves = jax.tree.leaves(state)
    if not all(getattr(x, "is_fully_addressable", True) for x in leaves):
        raise ValueError("every leaf must be addressable from this process (multi-host checkpoints are not supported)")
    tmp = Path(tempfile.mkdtemp(prefix=f".tmp_{final.name}_", dir=root))
    try:
        meta = []
        for i, x in enumerate(leaves):
            a = np.asarray(jax.device_get(x))
            with open(tmp / f"{i}.npy", "wb") as f:
                np.save(f, a); f.flush(); os.fsync(f.fileno())
            meta.append({"shape": list(a.shape), "dtype": str(a.dtype)})
        manifest = {"step": int(step), "keys": _keys(state), "leaves": meta, "extra": extra or {}}
        with open(tmp / "manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=1); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    for old in sorted(root.glob(PREFIX + "*"))[:-keep] if keep else []:
        shutil.rmtree(old, ignore_errors=True)
    return final


def latest(directory):
    """Path of the newest complete checkpoint in `directory`, or None."""
    done = sorted(p for p in Path(directory).glob(PREFIX + "*") if (p / "manifest.json").exists()) if Path(directory).exists() else []
    return done[-1] if done else None


def restore(path, like, shardings=None):
    """Read a checkpoint into the structure of `like` (arrays or `jax.ShapeDtypeStruct`s); returns (state, extra, step).

    shardings: a pytree matching `like` (for example `sharded.state_shardings(mesh)`); without it leaves stay on the host.
    """
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest["keys"] != _keys(like):
        raise ValueError(f"{path} does not match the expected state structure")
    flat, treedef = jax.tree.flatten(like)
    sh = jax.tree.leaves(shardings, is_leaf=lambda s: isinstance(s, jax.sharding.Sharding)) if shardings is not None else [None] * len(flat)
    out = []
    for i, (ref, s) in enumerate(zip(flat, sh, strict=True)):
        a = np.load(path / f"{i}.npy")
        if list(a.shape) != list(ref.shape) or str(a.dtype) != str(np.dtype(ref.dtype)):
            raise ValueError(f"leaf {manifest['keys'][i]}: stored {a.shape} {a.dtype}, expected {ref.shape} {ref.dtype}")
        out.append(jax.device_put(a, s) if s is not None else a)
    return jax.tree.unflatten(treedef, out), manifest["extra"], manifest["step"]
