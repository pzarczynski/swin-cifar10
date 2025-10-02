from functools import partial

import chex
import dm_pix as pix
import jax
import optax
from jax import lax
from jax import numpy as jnp
from jax import random

# Mean and std of the CIFAR10 dataset
MEAN = jnp.array([0.4914, 0.4822, 0.4465])
STD = jnp.array([0.2470, 0.2435, 0.2616])


def standarize(x: chex.Array) -> chex.Array:
    return (x - MEAN) / STD


def identity(x: chex.Array, magnitude: float = None) -> chex.Array:
    return x


def vertical_flip(x: chex.Array, magnitude: float) -> chex.Array:
    return lax.cond(magnitude < 0.5, pix.flip_up_down, identity, x)


def horizontal_flip(x: chex.Array, magnitude: float) -> chex.Array:
    return lax.cond(magnitude < 0.5, pix.flip_left_right, identity, x)


def rotate(x: chex.Array, magnitude: float) -> chex.Array:
    angle = magnitude * jnp.pi / 6
    return pix.rotate(x, angle)


def auto_contrast(x: chex.Array, magnitude: float) -> chex.Array:
    minval = x.min((0, 1), keepdims=True)
    maxval = x.max((0, 1), keepdims=True)
    x = (x - minval) / (maxval - minval + 1e-8)
    return x


def solarize(x: chex.Array, magnitude: float) -> chex.Array:
    return pix.solarize(x, threshold=magnitude)


def invert(x: chex.Array, magnitude: float) -> chex.Array:
    return 1 - x


def shear_x(x: chex.Array, magnitude: float) -> chex.Array:
    shear_factor = magnitude * 0.3
    matrix = jnp.array([[1, shear_factor, 0], [0, 1, 0], [0, 0, 1]])
    return pix.affine_transform(x, matrix)


def shear_y(x: chex.Array, magnitude: float) -> chex.Array:
    shear_factor = magnitude * 0.3
    matrix = jnp.array([[1, 0, 0], [shear_factor, 1, 0], [0, 0, 1]])
    return pix.affine_transform(x, matrix)


def posterize(x: chex.Array, magnitude: float) -> chex.Array:
    x = (x * 255).astype(jnp.uint8)
    shift = (magnitude * 4).astype(jnp.int32) + 4
    x = (x >> shift) << shift
    x = x.astype(x.dtype) / 255.0
    return x
 

def equalize(x: chex.Array, magnitude: float) -> chex.Array:
    def fn(c):
        flat = c.reshape(-1)
        bins = jnp.linspace(0, 1, 257)
        hist = jnp.histogram(flat, bins)[0]
        cdf = jnp.cumsum(hist)
        cdf_norm = cdf / cdf[-1]
        y = jnp.interp(flat, bins[:-1], cdf_norm)
        return y.reshape(c.shape)
    
    x = jax.vmap(fn, in_axes=-1, out_axes=-1)(x)
    return x


def brightness(x: chex.Array, magnitude: float) -> chex.Array:
    delta = magnitude * 0.9
    return pix.adjust_brightness(x, delta)


def contrast(x: chex.Array, magnitude: float) -> chex.Array:
    factor = magnitude * 1.8 + 0.1
    return pix.adjust_contrast(x, factor)


def saturation(x: chex.Array, magnitude: float) -> chex.Array:
    factor = magnitude * 1.8 + 0.1
    return pix.adjust_saturation(x, factor)


AUGMENTATIONS = [
    # identity,
    auto_contrast,
    equalize,
    rotate,
    solarize,
    brightness,
    contrast,
    saturation,
    posterize,
    shear_x,
    shear_y,
    invert,
    horizontal_flip,
]


def pad_crop(key: chex.PRNGKey, xs: chex.Array, max_shift: int) -> chex.Array:
    B = xs.shape[0]
    size = 32 + 2 * max_shift
    
    def fn(k, x):
        x = pix.pad_to_size(x, size, size)
        return pix.random_crop(k, x, (32, 32, 3))
    
    xs = jax.vmap(fn)(random.split(key, B), xs)
    return xs


def cutout(key: chex.PRNGKey, xs: chex.Array, p: float, size: int = 16) -> chex.Array:
    B = xs.shape[0]
    max_idx = 32 - size
    
    def replace(x, i, j):
        out = jnp.zeros((size, size, 3))
        x = lax.dynamic_update_slice(x, out, (i, j, 0))
        return x
    
    def fn(k, x):
        k, ck = random.split(k)
        i, j = random.randint(k, (2,), minval=0, maxval=max_idx)
        x = lax.cond(random.uniform(ck) > p, identity,
                     partial(replace, i=i, j=j), x)
        return x
        
    xs = jax.vmap(fn)(random.split(key, B), xs)
    return xs


def cutmix(
    key: chex.PRNGKey, 
    xs: chex.Array, 
    ys: chex.Array, 
    p: float,
    size: int = 16
) -> chex.Array:
    B = xs.shape[0]
    gamma = size ** 2 / 1024
    max_idx = 32 - size
    
    def replace(x, y, x1, y1, i, j):
        cut = lax.dynamic_slice(x1, (i, j, 0), (size, size, 3))
        x = lax.dynamic_update_slice(x, cut, (i, j, 0))
        y = y * (1 - gamma) + y1 * gamma
        return x, y
        
    def fn(k, x, y):
        k, ck, ik = random.split(k, 3)
        idx = random.randint(ik, (), minval=0, maxval=B)
        x1, y1 = xs[idx], ys[idx]
        i, j = random.randint(k, (2,), minval=0, maxval=max_idx)
        x, y = lax.cond(random.uniform(ck) > p, lambda x, y: (x, y),
                        partial(replace, x1=x1, y1=y1, i=i, j=j), x, y)
        return x, y
    
    xs, ys = jax.vmap(fn)(random.split(key, B), xs, ys)
    return xs, ys


def trivial_augment(key: chex.PRNGKey, xs: chex.Array, num_bins: int = 31) -> chex.Array:
    def fn(k, x):
        k, ck, vk, hk = random.split(k, 4)
        i = random.randint(ck, (), minval=0, maxval=len(AUGMENTATIONS))
        magnitude = random.randint(k, (), minval=0, maxval=num_bins) / (num_bins - 1)
        x = lax.switch(i, AUGMENTATIONS, x, magnitude)
        x = horizontal_flip(x, random.uniform(hk))
        return x
    
    B = xs.shape[0]
    xs = jax.vmap(fn)(random.split(key, B), xs)
    return jnp.clip(xs, 0.0, 1.0)


@jax.jit
def augment(key: chex.PRNGKey, inputs: chex.Array, labels: chex.Array):
    ta_key, pc_key, co_key, key = random.split(key, 4)
    inputs = trivial_augment(ta_key, inputs)
    
    inputs = pad_crop(pc_key, inputs, max_shift=4)
    inputs = cutout(co_key, inputs, p=0.1, size=16)
    
    inputs, labels = cutmix(key, inputs, labels, p=0.3, size=16)
    
    labels = optax.smooth_labels(labels, alpha=0.1)
    return inputs, labels
