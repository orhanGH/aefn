"""Energy Flow Networks with interchangeable particle encoders."""

import tensorflow as tf
from tf_keras import Model, layers

def _per_layer(value, widths, name):
    if isinstance(value, (list, tuple)):
        if len(value) != len(widths):
            raise ValueError(f"{name} must have one entry per layer")
        return value
    return [value] * len(widths)

# Convert the activations to keras layer objects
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

# Create MLP for both phi and F
def _dense_stack(input_shape, widths, activations, dropouts, *, name, particlewise):
    inputs = layers.Input(shape=input_shape)
    features = inputs
    for index, (width, activation, rate) in enumerate(zip(widths, activations, dropouts)):
        prefix = "tdist" if particlewise else "dense"
        layer_name = f"{prefix}_{index}"
        if particlewise:
            # Apply the same layer to each particle independently
            dense = layers.TimeDistributed(
                layers.Dense(width, kernel_initializer="he_uniform"), name=layer_name
            )
        else:
            dense = layers.Dense(width, kernel_initializer="he_uniform", name=layer_name)
        features = _activation(activation)(dense(features))
        if rate > 0:
            features = layers.Dropout(rate, name=f"{layer_name}_dropout")(features)
    return Model(inputs, features, name=name)

# Ensure padding entries have zero weight during aggregation
def _mask_energies(energies, mask_val):
    return energies * tf.cast(tf.not_equal(energies, mask_val), energies.dtype)


class PhiAttention(Model):
    """Encode `[phats, valid]` with self-attention over the particle axis.

    `phats` has shape (batch, particles, 2) and `valid` is a Boolean
    tensor of shape (batch, particles). Returns particle embeddings
    of shape (batch, particles, latent_dim), with zeros at invalid positions.
    """

    def __init__(
        self,
        latent_dim,
        *,
        num_heads=4,
        num_blocks=2,
        hidden_dim=32,
        ff_dim=64,
        dropout=0.0,
        use_ffn=True,
        name="phi_attention",
    ):
        if not isinstance(use_ffn, bool):
            raise TypeError("use_ffn must be a Boolean")
        dimensions = {
            "latent_dim": latent_dim,
            "num_heads": num_heads,
            "num_blocks": num_blocks,
            "hidden_dim": hidden_dim,
            "ff_dim": ff_dim,
        }
        
        # Checking if the dimensions are positive integers
        # and whether dropout is a valid probability
        for option, value in dimensions.items():
            if type(value) is not int or value < 1:
                raise ValueError(f"{option} must be a positive integer")
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        
        phats = layers.Input(shape=(None, 2), name="particle_coordinates") # Angular coordinates
        valid = layers.Input(shape=(None,), dtype=tf.bool, name="valid_particles") # Which particle slots correspond real constituents
        valid_tokens = valid[..., tf.newaxis] # Expand validity mask (B,N)->(B,N,1)
        coordinates = tf.where(valid_tokens, phats, tf.zeros_like(phats)) # Zeroing padded coordinates

        # Give a fully padded jet one dummy key so every softmax has support
        # Ensure attention matrix doesn't contain padded particles 
        # Check if at least one valid particle exists
        # Identify first particle position (numerical fallback for empty jets)
        # Create valid attention keys, treats the first slot as a valid attention key only for a jet with no valid constituents, since
        # softmax cannot form a probability distribution over an empty set of allowed keys.
        # At the end of we use original valid mask, not valid_keys
        # Apply the same permitted-key mask to every query particle to create attention mask
        fully_padded = ~tf.reduce_any(valid, axis=1, keepdims=True) 
        first_token = tf.range(tf.shape(valid)[1]) == 0 
        valid_keys = valid | (fully_padded & first_token) 
        attention_mask = valid_keys[:, tf.newaxis, :]

        features = layers.Dense(hidden_dim, name="input_projection")(coordinates)
        for index in range(num_blocks):
            # Prepare the embeddings for attention
            normalized = layers.LayerNormalization(epsilon=1e-5)(features)
            attended = layers.MultiHeadAttention(
                num_heads=num_heads,
                key_dim=hidden_dim // num_heads,
                dropout=dropout,
                name=f"self_attention_{index}",
            )(normalized, normalized, attention_mask=attention_mask)
            # Residual addition
            features = features + layers.Dropout(dropout)(attended)
            if use_ffn:
                normalized = layers.LayerNormalization(epsilon=1e-5)(features)
                hidden = layers.Dense(ff_dim, activation="gelu")(normalized)
                feedforward = layers.Dense(hidden_dim)(hidden)
                features = features + layers.Dropout(dropout)(feedforward)

        features = layers.LayerNormalization(epsilon=1e-5)(features)
        embeddings = layers.Dense(latent_dim, name="latent_projection")(features)
        outputs = tf.where(valid_tokens, embeddings, tf.zeros_like(embeddings))
        super().__init__(inputs=[phats, valid], outputs=outputs, name=name)


class AEFN(Model):
    """EnergyFlow-style model accepting `[zs, phats]`.

    `zs` has shape (batch, particles) and `phats` has shape
    (batch, particles, input_dim). Optional `phi` and `f` are Keras
    layers or models. Phi must return (batch, particles, latent_dim)
    and preserve particle order. F takes (batch, latent_dim) and
    returns (batch, features) for the output head.

    With `attention_phi=True`, use two angular coordinates per particle.
    Pass `phi_attention_kwargs` to configure PhiAttention. Its output
    width is `Phi_sizes[-1]`, and particles with zero masked weight
    are excluded from attention. Custom `phi` uses the standard one-input
    interface and is available with `attention_phi=False`.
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
        phi_attention_kwargs=None,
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
        if attention_f:
            raise ValueError("attention_f=True is unsupported")
        if attention_phi:
            if phi is not None:
                raise ValueError("phi must be None when attention_phi=True")
            if input_dim != 2:
                raise ValueError("attention_phi=True requires input_dim=2")
            if len(Phi_sizes) == 0:
                raise ValueError("Phi_sizes must specify a latent width when attention_phi=True")
            phi = PhiAttention(Phi_sizes[-1], **(phi_attention_kwargs or {}))
        elif phi is None:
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
        if attention_phi:
            particle_embeddings = phi([phats, tf.not_equal(weights, 0.0)])
        else:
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
