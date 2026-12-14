# AEFN baseline

`AEFN` implements the standard Energy Flow Network using the architecture in
EnergyFlow **v1.4.0**. It takes `[zs, phats]`, where `zs` is the array of
particle energy weights with shape `(batch, particles)` and `phats` contains the
per-particle features with shape `(batch, particles, input_dim)`.

## EnergyFlow reference

- **Phi** applies the same biased Dense layers independently to every particle
  using `TimeDistributed`. Every Dense layer, including the last one, is
  followed by an activation. The defaults are ReLU and He-uniform kernel
  initialization with zero biases. There is no dropout in Phi.
- **Aggregation** changes entries of `zs` equal to `mask_val` (default
  `0.0`) to zero. Keras `Dot(axes=1)` contracts the particle axis to compute
  `latent[b, k] = sum_i(masked_zs[b, i] * Phi(phats[b, i])[k])`. The network
  uses the supplied weights directly. Optional latent dropout follows the sum.
- **F and output** apply biased Dense layers with the same default ReLU and
  He-uniform setup. Per-layer F dropout, when enabled, follows each F activation.
  A separate Dense head uses the Keras default Glorot-uniform initializer with
  zero biases and defaults to two outputs followed by softmax. Both kinds of
  dropout default to zero.

[EnergyFlow EFN](https://github.com/thaler-lab/EnergyFlow/blob/v1.4.0/src/energyflow/archs/efn.py)
· [F stack](https://github.com/thaler-lab/EnergyFlow/blob/v1.4.0/src/energyflow/archs/dnn.py#L23-L54)
· [Output defaults](https://github.com/thaler-lab/EnergyFlow/blob/v1.4.0/src/energyflow/archs/archbase.py#L270-L272)

## Using AEFN

```python
from aefn import AEFN

model = AEFN(
    input_dim=2,
    Phi_sizes=(100, 100, 128),
    F_sizes=(100, 100, 100),
    attention_phi=False,
    attention_f=False,
)
probabilities = model([zs, phats], training=False)
```

EnergyFlow requires `input_dim`, `Phi_sizes`, and `F_sizes` when constructing an
EFN. AEFN defaults to the values in the shipped example. Set widths explicitly
to reproduce another configuration. `Phi_acts`, `F_acts`, and `F_dropouts`
accept a single value or one value per layer. Both attention flags must be
`False`. [EnergyFlow example](https://github.com/thaler-lab/EnergyFlow/blob/v1.4.0/examples/efn_example.py#L42-L44)

AEFN is a `tf_keras.Model` with nested Phi and F models. Pass a Keras layer or
model as `phi=` or `f=` at construction to replace either stack. A replacement
Phi maps `(batch, particles, input_dim)` to `(batch, particles, latent_dim)` in
the same particle order. A replacement F maps `(batch, latent_dim)` to
`(batch, features)` before the separate output head. Use `particle_embeddings`,
`latent` (before dropout), and `f_features` to build Keras models that inspect
intermediate tensors.

Call the standard Keras `compile` method before training and pass any callbacks
to `fit`. The baseline omits EnergyFlow's automatic checkpoint and early-stopping
setup, legacy aliases, optional global features, filter plotting, custom hidden
kernel initializers, and built-in L2 options. EnergyFlow is needed for the
parity tests only.

## Tests

```sh
python -m pip install -e ".[test]"
python -m pytest -q
```

The tests check the equation using hand-set weights, including non-normalized
energies and masked particles. They also cover particle permutation, collinear
splitting, zero padding, replacement components, flag validation, and dropout.
The parity tests compare parameter counts and every Phi, aggregation, and F
stage plus predictions against EnergyFlow after copying its weights. The
shipped-example configuration has **56,630** parameters in both models.

## About me

Hi, I'm **Orhan Ugur** ([@orhanGH](https://github.com/orhanGH)). This repository is part of my work in machine learning, physics, data processing, and software development.
