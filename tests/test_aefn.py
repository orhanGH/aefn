import numpy as np
import pytest
import tensorflow as tf
from tf_keras import Model, layers, losses, utils

from aefn import AEFN, PhiAttention


def test_energy_weighted_equation():
    model = AEFN(
        Phi_sizes=(2,),
        F_sizes=(2,),
        mask_val=-99.0,
        output_dim=1,
        output_act="linear",
    )
    model.phi.get_layer("tdist_0").set_weights(
        [np.array([[1, -1], [1, 2]]), np.array([1, -1])]
    )
    model.f.get_layer("dense_0").set_weights(
        [np.array([[1, -1], [2, 1]]), np.array([-1, 1])]
    )
    model.get_layer("output").set_weights([np.array([[2], [-1]]), np.array([3])])
    inspect = Model(
        model.inputs, [model.particle_embeddings, model.latent, model.f_features, model.output]
    )
    zs = np.array([[2.0, 0.5, 0.0, -99.0], [0.0, -99.0, -99.0, 0.0]])
    phats = np.array([[[1, 2], [-3, 1], [10, 10], [5, 2]]] * 2)

    embeddings, latent, f_features, predictions = inspect([zs, phats], training=False)

    np.testing.assert_allclose(embeddings[:, :2], [[[4, 2], [0, 4]]] * 2)
    # First jet: 2 * [4, 2] + 0.5 * [0, 4]. Second jet: every weight is zero.
    np.testing.assert_allclose(latent, [[8, 6], [0, 0]])
    np.testing.assert_allclose(f_features, [[19, 0], [0, 1]])
    np.testing.assert_allclose(predictions, [[41], [2]])


def test_permuting_splitting_and_padding_particles_preserves_output():
    model = AEFN(Phi_sizes=(3, 4), F_sizes=(3,))
    inspect = Model(model.inputs, [model.latent, model.output])
    zs = np.array([[0.25, 0.75]], dtype=np.float32)
    phats = np.array([[[0.2, 0.1], [0.6, -0.2]]], dtype=np.float32)
    expected = inspect([zs, phats], training=False)

    for varied_inputs in (
        [zs[:, ::-1], phats[:, ::-1, :]],
        [[[0.125, 0.125, 0.75]], phats[:, [0, 0, 1], :]],
        [[[0.25, 0.75, 0.0]], np.concatenate([phats, [[[7, -4]]]], axis=1)],
    ):
        varied_zs, varied_phats = (np.asarray(value, dtype=np.float32) for value in varied_inputs)
        result = inspect([varied_zs, varied_phats], training=False)
        for actual, original in zip(result, expected):
            np.testing.assert_allclose(actual, original, atol=1e-6, rtol=1e-6)


def test_components_can_be_replaced_at_construction():
    phi = layers.Dense(3, kernel_initializer="ones", use_bias=False)
    f = layers.Dense(1, kernel_initializer="ones", use_bias=False)
    model = AEFN(phi=phi, f=f, output_dim=1, output_act="linear")
    model.get_layer("output").set_weights([np.ones((1, 1)), np.zeros(1)])

    prediction = model(
        [np.array([[0.5, 2.0]]), np.array([[[1.0, 2.0], [3.0, 4.0]]])],
        training=False,
    )

    assert model.phi is phi
    assert model.f is f
    assert model.attention_phi is model.attention_f is False
    np.testing.assert_allclose(prediction, [[46.5]])


@pytest.mark.parametrize("flag", ["attention_phi", "attention_f"])
def test_attention_flags_require_booleans(flag):
    with pytest.raises(TypeError, match=flag):
        AEFN(**{flag: 0})


def test_phi_attention_use_ffn_requires_boolean():
    with pytest.raises(TypeError, match="use_ffn"):
        PhiAttention(4, use_ffn=0)


def test_phi_attention_default_matches_explicit_feedforward_configuration():
    default = PhiAttention(5, num_heads=1, num_blocks=2)
    explicit = PhiAttention(5, num_heads=1, num_blocks=2, use_ffn=True)
    explicit.set_weights(default.get_weights())
    phats = tf.constant(np.random.default_rng(42).normal(size=(2, 4, 2)), dtype=tf.float32)
    valid = tf.constant([[True, True, False, True], [True, False, True, True]])

    np.testing.assert_allclose(
        default([phats, valid], training=False),
        explicit([phats, valid], training=False),
        atol=1e-7,
        rtol=1e-7,
    )


@pytest.mark.parametrize("attention_phi", [False, True])
def test_attention_f_is_unsupported(attention_phi):
    with pytest.raises(ValueError, match="attention_f=True is unsupported"):
        AEFN(attention_phi=attention_phi, attention_f=True)


def test_attention_phi_requires_angular_inputs_and_its_own_phi():
    with pytest.raises(ValueError, match="input_dim=2"):
        AEFN(attention_phi=True, input_dim=3)
    with pytest.raises(ValueError, match="phi must be None"):
        AEFN(attention_phi=True, phi=layers.Dense(3))


def test_dropout_operates_on_the_latent_vector_and_f_activations():
    model = AEFN(input_dim=1, Phi_sizes=(), F_sizes=(1,), latent_dropout=0.5, F_dropouts=0.5)
    model.f.get_layer("dense_0").set_weights([np.ones((1, 1)), np.ones(1)])
    inspect = Model(
        model.inputs, [model.latent, model.get_layer("sum_dropout").output, model.f_features]
    )
    inputs = [np.ones((128, 2), dtype=np.float32), np.full((128, 2, 1), 0.5, dtype=np.float32)]

    latent, f_input, f_features = inspect(inputs, training=False)
    np.testing.assert_allclose(latent, np.ones((128, 1)))
    np.testing.assert_allclose(f_input, latent)
    np.testing.assert_allclose(f_features, np.full((128, 1), 2))

    latent, f_input, f_features = inspect(inputs, training=True)
    np.testing.assert_allclose(latent, np.ones((128, 1)))
    assert set(np.unique(f_input)).issubset({0, 2})
    expected_if_kept = 2 * (f_input.numpy() + 1)
    assert np.all((f_features.numpy() == 0) | (f_features.numpy() == expected_if_kept))
    assert np.any(f_input.numpy() == 0)
    assert np.any(f_features.numpy() == 0)


@pytest.mark.parametrize(
    ("settings", "expected_count"),
    [
        ({}, 56630),
        (
            dict(
                input_dim=2,
                Phi_sizes=(5, 3),
                F_sizes=(4, 6),
                Phi_acts=("tanh", "relu"),
                F_acts=("elu", "sigmoid"),
                latent_dropout=0.4,
                F_dropouts=(0.2, 0.3),
                mask_val=-7.0,
                output_dim=3,
            ),
            100,
        ),
    ],
)
def test_matches_energyflow_shapes_parameter_count_and_predictions(settings, expected_count):
    from energyflow.archs import EFN

    reference_settings = dict(input_dim=2, Phi_sizes=(100, 100, 128), F_sizes=(100, 100, 100))
    reference_settings.update(settings)
    reference = EFN(**reference_settings, compile=False, summary=False)
    model = AEFN(**settings)
    assert model.count_params() == reference.model.count_params() == expected_count
    model.set_weights(reference.model.get_weights())

    zs = np.array([[0.2, 0.5, 0.0, 0.9], [0.3, 0.8, 1.2, 0.1]], dtype=np.float32)
    zs[0, 2] = settings.get("mask_val", 0.0)
    phats = np.random.default_rng(42).normal(size=(2, 4, 2)).astype(np.float32)
    reference_trace = Model(
        reference.inputs, [*reference.Phi, *reference.latent, *reference.F, reference.output]
    )
    expected = reference_trace([zs, phats], training=False)

    phi_trace = Model(model.phi.input, [layer.output for layer in model.phi.layers[1:]])
    f_trace = Model(model.f.input, [layer.output for layer in model.f.layers[1:]])
    latent_stages = [model.latent]
    if settings.get("latent_dropout"):
        latent_stages.append(model.get_layer("sum_dropout").output)
    inspect = Model(model.inputs, [*latent_stages, model.output])
    *latent_values, prediction = inspect([zs, phats], training=False)
    actual = [
        *phi_trace(phats, training=False),
        *latent_values,
        *f_trace(latent_values[-1], training=False),
        prediction,
    ]

    assert [value.shape for value in actual] == [value.shape for value in expected]
    for value, reference_value in zip(actual, expected):
        np.testing.assert_allclose(value, reference_value, atol=1e-6, rtol=1e-6)

    assert [type(layer) for layer in model.f.layers[1:]] == [
        type(tensor._keras_history.layer) for tensor in reference.F
    ]


def test_attention_phi_replaces_mlp_and_preserves_backend():
    standard = AEFN()
    model = AEFN(attention_phi=True)
    model_without_ffn = AEFN(
        attention_phi=True, phi_attention_kwargs={"use_ffn": False}
    )

    assert isinstance(model.phi, PhiAttention)
    assert model.attention_phi is True
    assert model.attention_f is False
    assert model.phi.output_shape == standard.phi.output_shape == (None, None, 128)
    assert model.count_params() == 54774
    assert standard.count_params() == 56630
    assert model_without_ffn.count_params() == 46262
    assert model.count_params() - model_without_ffn.count_params() == 8512
    assert [type(layer) for layer in model.f.layers] == [
        type(layer) for layer in standard.f.layers
    ]
    assert [weight.shape for weight in model.f.weights] == [
        weight.shape for weight in standard.f.weights
    ]
    assert [weight.shape for weight in model.get_layer("output").weights] == [
        weight.shape for weight in standard.get_layer("output").weights
    ]
    assert isinstance(model.get_layer("sum"), layers.Dot)
    assert model.get_layer("sum").axes == 1


@pytest.mark.parametrize("use_ffn", [True, False])
def test_attention_forward_backward_and_variable_input_shapes(use_ffn):
    model = AEFN(
        attention_phi=True,
        Phi_sizes=(7,),
        phi_attention_kwargs={
            "num_heads": 2,
            "num_blocks": 3,
            "hidden_dim": 12,
            "ff_dim": 20,
            "dropout": 0.2,
            "use_ffn": use_ffn,
        },
    )
    assert model.phi.output_shape == (None, None, 7)
    assert model.phi.get_layer("input_projection").units == 12
    attention_layers = [
        layer for layer in model.phi.layers if isinstance(layer, layers.MultiHeadAttention)
    ]
    assert len(attention_layers) == 3
    config = attention_layers[0].get_config()
    assert (config["num_heads"], config["key_dim"], config["dropout"]) == (2, 6, 0.2)
    assert sum(
        isinstance(layer, layers.Dense) and layer.units == 20 for layer in model.phi.layers
    ) == (3 if use_ffn else 0)
    assert sum(
        isinstance(layer, layers.LayerNormalization) for layer in model.phi.layers
    ) == (7 if use_ffn else 4)

    rng = np.random.default_rng(42)
    for batch, particles in ((3, 5), (1, 7), (1, 1)):
        zs = rng.uniform(size=(batch, particles)).astype(np.float32)
        zs[:, 1::2] = 0.0
        phats = rng.normal(size=(batch, particles, 2)).astype(np.float32)
        predictions = model([zs, phats], training=False)
        assert predictions.shape == (batch, 2)
        assert np.all(np.isfinite(predictions))

    zs = tf.constant([[0.7, 0.3, 0.0], [0.0, 0.0, 0.0]])
    phats = tf.constant(rng.normal(size=(2, 3, 2)), dtype=tf.float32)
    with tf.GradientTape() as tape:
        predictions = model([zs, phats], training=True)
        loss = tf.reduce_mean(losses.sparse_categorical_crossentropy([0, 1], predictions))

    assert np.all(np.isfinite(predictions))
    assert np.isfinite(loss)
    gradients = tape.gradient(loss, model.trainable_weights)
    assert all(gradient is not None and np.all(np.isfinite(gradient)) for gradient in gradients)


@pytest.mark.parametrize("use_ffn", [True, False])
def test_attention_phi_is_equivariant_and_jet_prediction_is_invariant(use_ffn):
    model = AEFN(
        attention_phi=True, phi_attention_kwargs={"use_ffn": use_ffn}
    )
    inspect = Model(model.inputs, [model.particle_embeddings, model.latent, model.output])
    zs = np.array([[0.2, 0.0, 1.3], [1.1, 0.6, 0.5]], dtype=np.float32)
    phats = np.random.default_rng(42).normal(size=(2, 3, 2)).astype(np.float32)
    order = [2, 0, 1]

    embeddings, latent, prediction = inspect([zs, phats], training=False)
    permuted_embeddings, permuted_latent, permuted_prediction = inspect(
        [zs[:, order], phats[:, order]], training=False
    )

    np.testing.assert_allclose(
        permuted_embeddings, tf.gather(embeddings, order, axis=1), atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(permuted_latent, latent, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(permuted_prediction, prediction, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("use_ffn", [True, False])
def test_attention_mask_excludes_padding_and_handles_fully_padded_jets(use_ffn):
    model = AEFN(
        attention_phi=True,
        mask_val=-99.0,
        phi_attention_kwargs={"use_ffn": use_ffn},
    )
    inspect = Model(model.inputs, [model.particle_embeddings, model.latent, model.output])
    unpadded_zs = tf.constant([[2.3, 0.8]])
    unpadded_phats = tf.constant([[[0.2, 0.1], [-0.6, 0.4]]])
    expected_embeddings, expected_latent, expected_prediction = inspect(
        [unpadded_zs, unpadded_phats], training=False
    )
    zs = tf.constant([[0.0, 2.3, -99.0, 0.8], [0.0, -99.0, 0.0, 0.0]])
    phats = tf.constant(
        [
            [[100.0, -80.0], [0.2, 0.1], [np.nan, np.inf], [-0.6, 0.4]],
            [[np.nan, np.inf], [11.0, 2.0], [1.0, -20.0], [0.0, 1.0]],
        ]
    )

    embeddings, latent, prediction = inspect([zs, phats], training=False)

    assert np.all(np.isfinite(embeddings))
    assert np.all(np.isfinite(latent))
    assert np.all(np.isfinite(prediction))
    np.testing.assert_allclose(
        tf.gather(embeddings[:1], [1, 3], axis=1), expected_embeddings, atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(latent[:1], expected_latent, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(prediction[:1], expected_prediction, atol=1e-5, rtol=1e-5)
    np.testing.assert_array_equal(tf.gather(embeddings[0], [0, 2]), np.zeros((2, 128)))
    np.testing.assert_array_equal(embeddings[1], np.zeros((4, 128)))
    np.testing.assert_array_equal(latent[1], np.zeros(128))


def test_attention_uses_energies_only_for_mask_and_weighted_sum():
    model = AEFN(attention_phi=True)
    inspect = Model(model.inputs, [model.particle_embeddings, model.latent])
    phats = tf.constant([[[0.1, 0.2], [-0.3, 0.4], [0.4, 0.3]]])
    zs = tf.constant([[0.25, 0.75, 0.0]])
    changed_zs = tf.constant([[2.0, 0.5, 0.0]])

    embeddings, latent = inspect([zs, phats], training=False)
    changed_embeddings, changed_latent = inspect([changed_zs, phats], training=False)

    np.testing.assert_allclose(changed_embeddings, embeddings, atol=1e-7)
    np.testing.assert_allclose(latent, tf.reduce_sum(zs[..., None] * embeddings, axis=1), atol=1e-7)
    np.testing.assert_allclose(
        changed_latent, tf.reduce_sum(changed_zs[..., None] * embeddings, axis=1), atol=1e-7
    )


def test_attention_weights_can_be_saved_and_reloaded(tmp_path):
    settings = dict(attention_phi=True, Phi_sizes=(10,), F_sizes=(7,))
    model = AEFN(**settings)
    inputs = [tf.constant([[0.2, 0.8, 0.0]]), tf.constant([[[0.4, 0.3], [-0.3, 0.4], [0.2, -0.5]]])]
    expected = model(inputs, training=False)
    path = str(tmp_path / "attention.weights.h5")

    model.save_weights(path)
    restored = AEFN(**settings)
    restored.load_weights(path)

    np.testing.assert_allclose(restored(inputs, training=False), expected, atol=1e-7)


@pytest.mark.parametrize("change", ["soft_1e-3", "soft_1e-6", "collinear_split"])
def test_attention_phi_sensitivity(change):
    utils.set_random_seed(314)
    model = AEFN(attention_phi=True)
    inspect = Model(model.inputs, [model.latent, model.output])
    zs = tf.constant([[0.6, 0.4]])
    phats = tf.constant([[[0.25, -0.1], [-0.3, 0.5]]])
    original_latent, original_prediction = inspect([zs, phats], training=False)
    if change == "collinear_split":
        changed_zs = tf.constant([[0.3, 0.3, 0.4]])
        changed_phats = tf.gather(phats, [0, 0, 1], axis=1)
    else:
        soft_z = float(change.removeprefix("soft_"))
        changed_zs = tf.concat([(1.0 - soft_z) * zs, [[soft_z]]], axis=1)
        changed_phats = tf.concat([phats, [[[0.4, 0.8]]]], axis=1)
    changed_latent, changed_prediction = inspect([changed_zs, changed_phats], training=False)

    latent_change = np.linalg.norm(changed_latent - original_latent)
    probability_change = np.max(np.abs(changed_prediction - original_prediction))
    print(
        f"{change}: latent L2 change={latent_change:.6g}, "
        f"max probability change={probability_change:.6g}"
    )
    assert np.isfinite(latent_change)
    assert np.isfinite(probability_change)
