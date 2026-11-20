import numpy as np
import pytest
from tf_keras import Model, layers

from aefn import AEFN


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
def test_attention_flags_enforce_baseline(flag):
    with pytest.raises(ValueError, match=flag):
        AEFN(**{flag: True})
    with pytest.raises(TypeError, match=flag):
        AEFN(**{flag: 0})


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
