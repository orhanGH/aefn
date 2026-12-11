# AEFN

`AEFN` implements the standard Energy Flow Network using the architecture in
EnergyFlow **v1.4.0** and supports an optional self-attention Phi. It takes
`[zs, phats]`, where `zs` contains the particle energy weights with shape
`(batch, particles)` and `phats` contains the per-particle features with
shape `(batch, particles, input_dim)`.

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
accept a single value or one value per layer.
[EnergyFlow example](https://github.com/thaler-lab/EnergyFlow/blob/v1.4.0/examples/efn_example.py#L42-L44)

AEFN is a `tf_keras.Model` with nested Phi and F models. With
`attention_phi=False`, pass a Keras layer or model as `phi=` to replace the
standard Phi. A custom Phi receives only `phats` and maps
`(batch, particles, input_dim)` to `(batch, particles, latent_dim)` in
the same particle order. In either variant, a custom `f=` maps
`(batch, latent_dim)` to `(batch, features)` before the separate output head.
Use `particle_embeddings`, `latent` (before dropout), and `f_features` to
build Keras models that inspect intermediate tensors.

Call the standard Keras `compile` method before training and pass any callbacks
to `fit`. The baseline omits EnergyFlow's automatic checkpoint and early-stopping
setup, legacy aliases, optional global features, filter plotting, custom hidden
kernel initializers, and built-in L2 options. EnergyFlow is needed for the
parity tests only.

## Attention Phi

```python
model = AEFN(
    attention_phi=True,
    attention_f=False,
    phi_attention_kwargs={
        "num_heads": 4,
        "num_blocks": 2,
        "hidden_dim": 32,
        "ff_dim": 64,
        "dropout": 0.0,
        "use_ffn": True,
    },
)
probabilities = model([zs, phats], training=False)
```

The options above are the defaults. `PhiAttention` projects the two angular
coordinates per particle to `hidden_dim`. Each block uses pre-normalized
multi-head self-attention and, by default, a GELU feedforward network with
residual connections. `hidden_dim` must be divisible by `num_heads`. Dropout
applies to attention probabilities and both residual branches during training.
A final normalization and linear projection produce one embedding per input
particle. `Phi_sizes[-1]` sets the latent width
(128 by default). Earlier `Phi_sizes` entries and `Phi_acts` configure only
the standard Phi. Attention uses no positional embeddings. The standard
energy-weighted sum, F stack, and output head follow either Phi.
`attention_f=True` is unsupported.

Set `use_ffn=False` to ablate the feedforward sublayer in every attention
block. This removes its normalization, Dense layers, dropout, and residual
addition while retaining self-attention and its residual path. This option
helps measure the contribution of the feedforward transformation:

```python
model = AEFN(
    attention_phi=True,
    phi_attention_kwargs={"use_ffn": False},
)
```

With the default attention dimensions and two blocks, disabling the FFNs
reduces the attention-Phi model from **54,774** to **46,262** parameters
(8,512 fewer). The default `use_ffn=True` retains the original architecture.

A particle is valid if its energy is nonzero after applying `mask_val`.
With the default `mask_val=0.0`, particles with `z=0` are padding. Masked
coordinates are zeroed before projection, and padded keys and values are
excluded in each attention block. A fully padded jet temporarily uses one
dummy key to keep attention finite. All padded embeddings are then set to
zero, so a fully padded jet produces a zero latent vector and receives the
standard F and output head's prediction for that vector. The standalone
`PhiAttention` component accepts `[phats, valid]` with a Boolean validity mask.

The attention variant is permutation invariant at inference but has no
guarantee of infrared or collinear safety. An arbitrarily soft particle with
positive energy can influence other particles' embeddings as an attention
token. A collinear split changes the number of tokens seen by attention.
Each self-attention block computes particle-pair scores, which scale
quadratically with the number of particle slots.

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
shipped-example configuration has **56,630** parameters in standard AEFN
and EnergyFlow.

The default attention-Phi model has **54,774** parameters. Its tests cover
forward and backward passes, permutation and padding invariance, variable
particle counts, energy weighting, and a Keras weight save/load round trip.
Run `python -m pytest -s -k sensitivity` to display changes in the latent
vector and class probabilities for soft insertions and a collinear split.
