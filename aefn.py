"""Modular Energy Flow Network baseline."""

import tensorflow as tf
from tf_keras import Model, layers


def _per_layer(value, widths, name):
    if isinstance(value, (list, tuple)):
        if len(value) != len(widths):
            raise ValueError(f"{name} must have one entry per layer")
        return value
    return [value] * len(widths)


def _activation(activation):
    if isinstance(activation, layers.Layer):
        return activation
    advanced = {
        "LeakyReLU": layers.LeakyReLU,
        "PReLU": layers.PReLU,
        "ThresholdedReLU": layers.ThresholdedReLU,
    }
    if isinstance(activation, str) and activation in advanced:
        return advanced[activation]()
    return layers.Activation(activation)


def _dense_stack(input_shape, widths, activations, dropouts, *, name, particlewise):
    inputs = layers.Input(shape=input_shape)
    features = inputs
    for index, (width, activation, rate) in enumerate(zip(widths, activations, dropouts)):
        prefix = "tdist" if particlewise else "dense"
        layer_name = f"{prefix}_{index}"
        if particlewise:
            dense = layers.TimeDistributed(
                layers.Dense(width, kernel_initializer="he_uniform"), name=layer_name
            )
        else:
            dense = layers.Dense(width, kernel_initializer="he_uniform", name=layer_name)
        features = _activation(activation)(dense(features))
        if rate > 0:
            features = layers.Dropout(rate, name=f"{layer_name}_dropout")(features)
    return Model(inputs, features, name=name)


def _mask_energies(energies, mask_val):
    return energies * tf.cast(tf.not_equal(energies, mask_val), energies.dtype)


class AEFN(Model):
    """EnergyFlow-style model accepting `[zs, phats]`.

    `zs` has shape (batch, particles) and `phats` has shape
    (batch, particles, input_dim). Optional `phi` and `f` are Keras
    layers or models. Phi must return (batch, particles, latent_dim)
    and preserve particle order. F takes (batch, latent_dim) and
    returns (batch, features) for the output head.
    """

    def __init__(
        self,
        input_dim=2,
        Phi_sizes=(100, 100, 128),
        F_sizes=(100, 100, 100),
        *,
        attention_phi: bool = False,
        attention_f: bool = False,
        phi=None,
        f=None,
        Phi_acts="relu",
        F_acts="relu",
        latent_dropout=0.0,
        F_dropouts=0.0,
        mask_val=0.0,
        output_dim=2,
        output_act="softmax",
        name="aefn",
    ):
        for flag, value in (("attention_phi", attention_phi), ("attention_f", attention_f)):
            if not isinstance(value, bool):
                raise TypeError(f"{flag} must be a Boolean")
            if value:
                raise ValueError(f"{flag} must be False for the EFN baseline")

        if phi is None:
            phi = _dense_stack(
                (None, input_dim),
                Phi_sizes,
                _per_layer(Phi_acts, Phi_sizes, "Phi_acts"),
                [0.0] * len(Phi_sizes),
                name="phi",
                particlewise=True,
            )
        zs = layers.Input(shape=(None,), name="zs_input")
        phats = layers.Input(shape=(None, input_dim), name="phats_input")
        weights = layers.Lambda(
            _mask_energies, arguments={"mask_val": mask_val}, name="mask"
        )(zs)
        particle_embeddings = phi(phats)
        latent = layers.Dot(axes=1, name="sum")([weights, particle_embeddings])
        f_input = latent
        if latent_dropout > 0:
            f_input = layers.Dropout(latent_dropout, name="sum_dropout")(latent)

        if f is None:
            f = _dense_stack(
                (latent.shape[-1],),
                F_sizes,
                _per_layer(F_acts, F_sizes, "F_acts"),
                _per_layer(F_dropouts, F_sizes, "F_dropouts"),
                name="f",
                particlewise=False,
            )
        f_features = f(f_input)
        predictions = _activation(output_act)(layers.Dense(output_dim, name="output")(f_features))

        super().__init__(inputs=[zs, phats], outputs=predictions, name=name)
        self.attention_phi = attention_phi
        self.attention_f = attention_f
        self.phi = phi
        self.f = f
        self.particle_embeddings = particle_embeddings
        self.latent = latent
        self.f_features = f_features
