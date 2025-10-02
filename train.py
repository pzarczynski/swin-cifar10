import argparse
from functools import partial

import chex
import jax
import optax
from flax.training.train_state import TrainState
from helpers import (batchify, compute_accuracy, load_cifar10, plot_accuracy,
                     shuffle)
from jax import lax
from jax import numpy as jnp
from jax import random
from models import SwinTransformer
from trivial_augment import augment, standarize


def train_step(
    keystate: tuple[chex.PRNGKey, TrainState], 
    batch: tuple[chex.Array, ...],
) -> tuple[tuple[chex.PRNGKey, TrainState], tuple[chex.Array, chex.Array]]:
    """Perform one training step and return updated state, key and metrics."""
    key, state = keystate
    key, aug_key, drop_key = random.split(key, 3)
    
    inputs, labels = augment(aug_key, *batch)
    inputs = standarize(inputs)
    
    def loss_fn(params):        
        logits = state.apply_fn({'params': params}, inputs, rngs=drop_key)
        loss = jnp.mean(optax.softmax_cross_entropy(logits, labels))
        accuracy = compute_accuracy(logits, labels)
        return loss, accuracy
    
    (loss, accuracy), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
    state = state.apply_gradients(grads=grads)
    return (key, state), (loss, accuracy) 


def val_step(
    state: TrainState, 
    batch: tuple[chex.Array, ...]
) -> tuple[TrainState, chex.Array]:
    """Perform one validation step and return state and metrics."""
    inputs, labels = batch
    inputs = standarize(inputs)
    
    logits = state.apply_fn({'params': state.params}, inputs, eval=True)
    accuracy = compute_accuracy(logits, labels)
    return state, accuracy


def one_epoch(
    state: TrainState, 
    epoch: int, 
    key: chex.PRNGKey,
    train_dataset: tuple[chex.Array, chex.Array],
    val_dataset: tuple[chex.Array, chex.Array],
    batch_size: int
) -> tuple[TrainState, chex.Array]:
    shuffle_key, train_key = random.split(random.fold_in(key, epoch))
    train_dataset = shuffle(shuffle_key, *train_dataset)
    train_dataset = batchify(*train_dataset, batch_size=batch_size)
    
    (_, state), (loss, train_acc) = lax.scan(train_step, (train_key, state), train_dataset)
    _, val_acc = lax.scan(val_step, state, val_dataset)
    
    metrics = jnp.array([jnp.mean(x) for x in (loss, train_acc, val_acc)])
    
    jax.debug.print(
        "Epoch {}: train_loss \t{:.3f}; train_acc \t{:.2%}; val_acc \t{:.2%}",
        epoch + 1, *metrics
    )
    
    return state, metrics   
    
    
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Jax CIFAR-10 Training')
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--bs', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--weight-decay', type=float, default=0.5)
    parser.add_argument('--seed', type=int, default=42)
    
    args = parser.parse_args()
    
    key = random.key(args.seed)
    (x_train, y_train), (x_test, y_test) = load_cifar10(seed=args.seed)
    x_test, y_test = batchify(x_test, y_test, batch_size=args.bs)
    
    model = SwinTransformer()
    params = model.init(key, x_test[0])['params']
    print(model.tabulate(key, x_test[0], depth=3))
    
    n_batches = x_train.shape[0] // args.bs
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=1e-6, peak_value=args.lr, warmup_steps=args.warmup * n_batches,
        decay_steps=args.epochs * n_batches, end_value=1e-6
    )
    
    tx = optax.chain(
        optax.clip_by_global_norm(3.0),
        optax.lion(schedule, weight_decay=args.weight_decay),
    )
    state = TrainState.create(apply_fn=model.apply, params=params, tx=tx)
    
    state, metrics = lax.scan(
        partial(
            one_epoch, key=key, train_dataset=(x_train, y_train), 
            val_dataset=(x_test, y_test), batch_size=args.bs
        ), 
        state, jnp.arange(args.epochs)
    )
    
    loss, train_acc, val_acc = metrics.transpose(1, 0)
    fig = plot_accuracy(train_acc, val_acc)
    fig.savefig('accuracy.png')
    