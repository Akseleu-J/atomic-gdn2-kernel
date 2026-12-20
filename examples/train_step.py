"""One AdamW step of the small reference model. CPU: slow but correct; TPU: compiled kernels."""
import jax
import jax.numpy as jnp
import optax

from atomic_gdn2 import make_cfg
from atomic_gdn2.training.model import init_model, model_fwd

WIDTH, HEADS, HEAD_DIM, LAYERS, VOCAB = 128, 1, 128, 1, 256
cfg = make_cfg()
params = init_model(jax.random.PRNGKey(0), WIDTH, HEADS, HEAD_DIM, LAYERS, vocab=VOCAB)
opt = optax.adamw(1e-4)


def loss_fn(p, ids):
    logits = model_fwd(p, ids, cfg, HEADS, HEAD_DIM)[:, :-1]
    return optax.softmax_cross_entropy_with_integer_labels(logits, ids[:, 1:]).mean()


@jax.jit
def step(p, state, ids):
    loss, grads = jax.value_and_grad(loss_fn)(p, ids)
    updates, state = opt.update(grads, state, p)
    return optax.apply_updates(p, updates), state, loss


ids = jax.random.randint(jax.random.PRNGKey(1), (1, 128), 0, VOCAB, dtype=jnp.int32)
state = opt.init(params)
for i in range(3):
    params, state, loss = step(params, state, ids)
    print(i, float(loss))
