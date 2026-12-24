"""Tests for automatic regularization-strength selection.

The reference numbers in this file were produced by the CZ Biohub weight-search
scripts that :mod:`waveorder.optim.autoreg` ports (``compMicro/utils.py`` and
``compMicro/weight_search.py``), so a change in behaviour shows up as a failure
here rather than as a quietly different pick.
"""

import json

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from waveorder.models import isotropic_fluorescent_thick_3d, phase_thick_3d
from waveorder.optim import autoreg
from waveorder.optim.autoreg import AutoRegularizationSettings
from waveorder.reconstruct import tikhonov_regularized_inverse_filter

PHASE_TF_KWARGS = dict(
    yx_pixel_size=0.15,
    z_pixel_size=1.0,
    wavelength_illumination=0.441,
    index_of_refraction_media=1.3,
    numerical_aperture_illumination=1.15,
    numerical_aperture_detection=0.52,
)
FLUOR_TF_KWARGS = dict(
    yx_pixel_size=0.325,
    z_pixel_size=1.0,
    wavelength_emission=0.525,
    index_of_refraction_media=1.0,
    numerical_aperture_detection=0.55,
)


def _measurement(zyx_shape=(12, 64, 64), seed=0):
    rng = np.random.default_rng(seed)
    return torch.from_numpy((rng.random(zyx_shape) * 100 + 500).astype(np.float32))


def _phase_tfs(zyx_shape, z_padding):
    return phase_thick_3d.calculate_transfer_function(zyx_shape=zyx_shape, z_padding=z_padding, **PHASE_TF_KWARGS)


def _fluor_tf(zyx_shape, z_padding):
    return isotropic_fluorescent_thick_3d.calculate_transfer_function(
        zyx_shape=zyx_shape, z_padding=z_padding, **FLUOR_TF_KWARGS
    )


def _sweep_one(data, tf, contrast, z_padding, strength, apodization_rolloff=0.0):
    """Reproduce a single point of the sweep, the way select_regularization does."""
    measurement = autoreg.preprocess_measurement(data, contrast, z_padding)
    spectrum = torch.fft.fftn(measurement, dim=(-3, -2, -1))
    recon = torch.real(
        torch.fft.ifftn(
            spectrum * tikhonov_regularized_inverse_filter(tf, strength, apodization_rolloff=apodization_rolloff),
            dim=(-3, -2, -1),
        )
    )
    return recon[z_padding : recon.shape[0] - z_padding] if z_padding else recon


# --- the load-bearing test: the sweep scores the production reconstruction ---


@pytest.mark.parametrize("z_padding", [0, 3])
@pytest.mark.parametrize("strength", [1e-8, 1e-3])
def test_sweep_reconstruction_matches_phase_model(z_padding, strength):
    """A swept reconstruction is what phase_thick_3d would have produced."""
    zyx_shape = (12, 64, 64)
    data = _measurement(zyx_shape)
    real_tf, imag_tf = _phase_tfs(zyx_shape, z_padding)

    expected = phase_thick_3d.apply_inverse_transfer_function(
        data,
        real_tf,
        imag_tf,
        z_padding=z_padding,
        regularization_strength=strength,
    )
    actual = _sweep_one(data, real_tf, "phase", z_padding, strength)

    assert torch.allclose(expected, actual, atol=1e-6)


@pytest.mark.parametrize("z_padding", [0, 3])
@pytest.mark.parametrize("strength", [1e-8, 1e-3])
def test_sweep_reconstruction_matches_fluorescence_model(z_padding, strength):
    """A swept reconstruction is what isotropic_fluorescent_thick_3d would have produced."""
    zyx_shape = (12, 64, 64)
    data = _measurement(zyx_shape)
    otf = _fluor_tf(zyx_shape, z_padding)

    expected = isotropic_fluorescent_thick_3d.apply_inverse_transfer_function(
        data,
        otf,
        z_padding=z_padding,
        regularization_strength=strength,
    )
    actual = _sweep_one(data, otf, "fluorescence", z_padding, strength)

    assert torch.allclose(expected, actual, atol=1e-6)


def test_sweep_applies_apodization_like_the_model():
    """apodization_rolloff reshapes the inverse filter, so the sweep must apply it too.

    Uses a pixel size that undersamples the optical band, which is the case the
    knob exists for. At a well-sampled pixel size the window is ~1 wherever the
    filter carries energy and this test would pass with or without the fix.
    """
    zyx_shape, rolloff = (12, 64, 64), 0.25
    data = _measurement(zyx_shape)
    undersampled = {**PHASE_TF_KWARGS, "yx_pixel_size": 0.5}
    real_tf, imag_tf = phase_thick_3d.calculate_transfer_function(zyx_shape=zyx_shape, z_padding=0, **undersampled)

    expected = phase_thick_3d.apply_inverse_transfer_function(
        data, real_tf, imag_tf, z_padding=0, regularization_strength=1e-3, apodization_rolloff=rolloff
    )
    unapodized = _sweep_one(data, real_tf, "phase", 0, 1e-3)
    apodized = _sweep_one(data, real_tf, "phase", 0, 1e-3, rolloff)

    # The window has to make a real difference here, or the assertion below is empty.
    assert (expected - unapodized).abs().max() > 0.05 * (expected.max() - expected.min())
    assert torch.allclose(expected, apodized, atol=1e-6)


def _model_reconstructions(contrast, data, transfer_functions, z_padding, strengths, apodization_rolloff):
    """What the production model returns at each strength, stacked along a sweep axis."""
    if contrast == "phase":
        real_tf, imag_tf = transfer_functions
        return torch.stack(
            [
                phase_thick_3d.apply_inverse_transfer_function(
                    data,
                    real_tf,
                    imag_tf,
                    z_padding=z_padding,
                    regularization_strength=float(strength),
                    apodization_rolloff=apodization_rolloff,
                )
                for strength in strengths
            ]
        )
    return torch.stack(
        [
            isotropic_fluorescent_thick_3d.apply_inverse_transfer_function(
                data,
                transfer_functions,
                z_padding=z_padding,
                regularization_strength=float(strength),
                apodization_rolloff=apodization_rolloff,
            )
            for strength in strengths
        ]
    )


@pytest.mark.parametrize("contrast", ["phase", "fluorescence"])
@pytest.mark.parametrize(
    "rule, z_padding",
    # l_curve takes its norms on the padded grid, which the model API does not
    # return, so its check is only exact without padding.
    [("otsu_cnr", 0), ("otsu_cnr", 3), ("l_curve", 0)],
)
def test_select_regularization_scores_the_model_reconstructions(contrast, rule, z_padding):
    """The sweep itself, not just its helpers, scores what the model would produce.

    Undersampled so that apodization_rolloff reshapes the filter: had
    select_regularization stopped passing it through, the scores would move.
    """
    zyx_shape, rolloff = (12, 64, 64), 0.25
    data = _measurement(zyx_shape)
    if contrast == "phase":
        undersampled = {**PHASE_TF_KWARGS, "yx_pixel_size": 0.5}
        transfer_functions = phase_thick_3d.calculate_transfer_function(
            zyx_shape=zyx_shape, z_padding=z_padding, **undersampled
        )
        swept = transfer_functions[0]
    else:
        transfer_functions = swept = _fluor_tf(zyx_shape, z_padding)

    result = autoreg.select_regularization(
        data,
        swept,
        AutoRegularizationSettings(rule=rule, num_samples=5, search_min=-3.0, search_max=1.0),
        contrast=contrast,
        z_padding=z_padding,
        apodization_rolloff=rolloff,
    )
    strengths = result.regularization_strengths
    apodized = _model_reconstructions(contrast, data, transfer_functions, z_padding, strengths, rolloff)
    unapodized = _model_reconstructions(contrast, data, transfer_functions, z_padding, strengths, 0.0)

    if rule == "otsu_cnr":
        expected = autoreg.otsu_cnr_scores(apodized).numpy()
        control = autoreg.otsu_cnr_scores(unapodized).numpy()
        np.testing.assert_allclose(result.scores, expected, rtol=1e-4)
    else:
        measurement = autoreg.preprocess_measurement(data, contrast, z_padding)
        expected = np.stack(autoreg.compute_l_curve_norms(measurement, swept, apodized))
        control = np.stack(autoreg.compute_l_curve_norms(measurement, swept, unapodized))
        np.testing.assert_allclose(np.stack([result.residual_norms, result.solution_norms]), expected, rtol=1e-5)
    # The window has to make a real difference, or the agreement above says nothing about it.
    assert np.abs(control - expected).max() > 1e-3 * np.abs(expected).max()


def test_preprocess_measurement_normalizes_phase_only():
    """Phase intensity-normalizes before its inverse filter; fluorescence does not."""
    data = _measurement((6, 16, 16))

    phase = autoreg.preprocess_measurement(data, "phase", z_padding=0)
    fluorescence = autoreg.preprocess_measurement(data, "fluorescence", z_padding=0)

    assert torch.allclose(phase, data / data.mean() - 1)
    assert torch.allclose(fluorescence, data)

    padded = autoreg.preprocess_measurement(data, "fluorescence", z_padding=2)
    assert padded.shape == (10, 16, 16)

    with pytest.raises(ValueError, match="contrast"):
        autoreg.preprocess_measurement(data, "birefringence", z_padding=0)


# --- rules, against reference values from the scripts they port ---

#: ``compMicro/utils.py::batched_otsu_cnr`` on the fixture built below.
# sampleCode compMicro/utils.py::compute_all_scores_batched on _otsu_fixture(),
# the original implementation this rule was ported from.
OTSU_REFERENCE = [
    3.718685,
    3.312868,
    3.449581,
    3.746616,
    3.736169,
    4.085646,
    4.439843,
    6.299185,
    7.996726,
]


def _otsu_fixture():
    rng = np.random.default_rng(20240101)
    arr = rng.standard_normal((9, 8, 48, 48)).astype(np.float32)
    # A block whose contrast grows along the sweep, so the scores are ordered.
    arr[:, :, 10:30, 10:30] += np.linspace(0.5, 4.0, 9, dtype=np.float32).reshape(9, 1, 1, 1)
    return torch.from_numpy(arr)


def test_otsu_cnr_scores_match_reference():
    scores = autoreg.otsu_cnr_scores(_otsu_fixture()).cpu().numpy()
    np.testing.assert_allclose(scores, OTSU_REFERENCE, rtol=1e-5)


def test_otsu_cnr_scores_use_one_shared_slice():
    """Every reconstruction is scored on the same z, so scores stay comparable."""
    recons = _otsu_fixture()
    # Zeroing a slice that is not the most structured must not change the scores.
    perturbed = recons.clone()
    flat_z = int(torch.argmin(autoreg._slice_spread(autoreg._local_variance(recons)).mean(dim=0)))
    perturbed[0, flat_z] = 0.0

    assert autoreg.otsu_cnr_scores(recons)[1:].allclose(autoreg.otsu_cnr_scores(perturbed)[1:])


def test_slice_choice_ignores_amplitude():
    """A bright, smooth slice must not outrank a dim, sharply structured one."""
    yy, xx = torch.meshgrid(torch.arange(48.0), torch.arange(48.0), indexing="ij")
    recons = torch.zeros(2, 3, 48, 48)
    # z=0: a bright defocused blob, large local variance everywhere on its flank.
    recons[:, 0] = 1000.0 * torch.exp(-((yy - 24) ** 2 + (xx - 24) ** 2) / 200.0)
    # z=2: faint, sharp texture across the slice, unit amplitude.
    recons[:, 2] = ((yy // 8 + xx // 8) % 2).float()

    local_var = autoreg._local_variance(recons)
    assert int(torch.argmax(local_var.var(dim=(2, 3)).mean(dim=0))) == 0  # raw spread: amplitude wins
    assert autoreg._most_structured_slice(autoreg._slice_spread(local_var)) == 2


def test_find_otsu_plateau():
    # Saturating: the first strength within 5% of the best, not the last of a flat run.
    assert autoreg.find_otsu_plateau(np.array([1.0, 2.0, 3.0, 3.9, 4.0, 4.0, 4.0])) == 3
    # Peaked: the peak itself.
    assert autoreg.find_otsu_plateau(np.array([1.0, 3.0, 5.0, 3.0, 1.0])) == 2
    # Falling: the lowest strength.
    assert autoreg.find_otsu_plateau(np.array([5.0, 4.0, 3.0])) == 0
    assert autoreg.find_otsu_plateau(np.array([])) == 0


def _noisy_l_curve():
    """A gently bent, noisy trace, of the kind real sweeps produce."""
    rng = np.random.default_rng(7)
    residual = np.logspace(0, 1.2, 25) * (1 + 0.02 * rng.standard_normal(25))
    solution = np.logspace(2.6, 1.1, 25) * (1 + 0.02 * rng.standard_normal(25))
    return residual, solution


_NOISY_L_CURVE = _noisy_l_curve()


@pytest.mark.parametrize(
    "residual, solution, expected",
    [
        # A real L: two turning points, corner between them.
        (
            np.concatenate([np.linspace(1, 1.05, 12), np.linspace(1.05, 40, 13)]),
            np.concatenate([np.linspace(500, 60, 12), np.linspace(60, 55, 13)]),
            11,
        ),
        # Noisy and only gently bent, which is what real data tends to look like.
        (*_NOISY_L_CURVE, 13),
    ],
)
def test_find_l_curve_corner_matches_reference(residual, solution, expected):
    assert autoreg.find_l_curve_corner(residual, solution) == expected


def test_find_l_curve_corner_degenerate_inputs():
    assert autoreg.find_l_curve_corner(np.array([1.0, 2.0]), np.array([3.0, 4.0])) == 0
    # Constant norms carry no curvature at all.
    flat = np.ones(9)
    assert 0 <= autoreg.find_l_curve_corner(flat, flat) < 9
    # A straight line in log-log has no corner either: its curvature is roundoff
    # noise, whose argmax differs between platforms (24 on macOS, 16 on the Linux
    # CI runner), so only the range is pinned.
    residual, solution = np.logspace(0, 1.5, 25), np.logspace(2.4, 1.0, 25)
    assert 0 <= autoreg.find_l_curve_corner(residual, solution) < 25


def test_compute_l_curve_norms():
    rng = np.random.default_rng(3)
    tf = torch.from_numpy(rng.standard_normal((6, 16, 16)).astype(np.float32)).to(torch.complex64)
    data = torch.from_numpy(rng.standard_normal((6, 16, 16)).astype(np.float32))
    recons = torch.from_numpy(rng.standard_normal((4, 6, 16, 16)).astype(np.float32))

    residual_norms, solution_norms = autoreg.compute_l_curve_norms(data, tf, recons)

    assert residual_norms.shape == solution_norms.shape == (4,)
    np.testing.assert_allclose(
        solution_norms,
        torch.linalg.vector_norm(recons, dim=(-3, -2, -1)).numpy(),
        rtol=1e-6,
    )


# --- crop selection ---


def test_select_crop_finds_the_structured_region():
    data = torch.zeros(4, 512, 512)
    data[:, 300:400, 100:200] = torch.from_numpy(
        np.random.default_rng(0).standard_normal((4, 100, 100)).astype(np.float32)
    )

    y0, x0, size = autoreg.select_crop(data, crop_size=128)

    assert size == 128
    # The crop must overlap the structure it was supposed to find.
    assert y0 < 400 and y0 + size > 300
    assert x0 < 200 and x0 + size > 100


def test_select_crop_returns_full_frame_when_small():
    assert autoreg.select_crop(torch.zeros(3, 64, 64), crop_size=256) == (0, 0, 64)


def test_select_crop_reaches_the_far_edge_of_the_band():
    """The candidate stride must not leave a strip of the central band unreachable."""
    data = torch.zeros(2, 400, 400)
    margin = int(400 * (1 - autoreg.CROP_CENTER_FRACTION) / 2)
    data[:, 400 - margin - 30 : 400 - margin, 400 - margin - 30 : 400 - margin] = 100.0

    y0, x0, size = autoreg.select_crop(data, crop_size=128)

    assert y0 + size == 400 - margin
    assert x0 + size == 400 - margin


def test_select_crop_stays_inside_the_central_band():
    """Structure at the frame edge, where vignetting lives, is not a candidate."""
    data = torch.zeros(2, 512, 512)
    data[:, :40, :] = 1000.0  # bright strip along the top edge
    data[:, 240:272, 240:272] = 10.0  # faint structure in the middle

    y0, x0, size = autoreg.select_crop(data, crop_size=128)

    margin = int(512 * (1 - autoreg.CROP_CENTER_FRACTION) / 2)
    assert y0 >= margin and y0 + size <= 512 - margin
    assert x0 >= margin and x0 + size <= 512 - margin
    assert y0 <= 240 < y0 + size and x0 <= 240 < x0 + size


def test_select_crop_uses_the_full_frame_when_the_band_is_too_small():
    data = torch.zeros(2, 300, 300)
    data[:, :30, :30] = 100.0

    assert autoreg.select_crop(data, crop_size=256) == (0, 0, 256)


@pytest.mark.parametrize("shape, crop_size", [((4, 512, 512), 128), ((6, 301, 457), 128), ((4, 400, 400), 256)])
def test_select_crop_matches_an_exhaustive_search(shape, crop_size):
    """The integral-image shortcut picks what re-reducing every window would."""
    rng = np.random.default_rng(1)
    array = rng.normal(1000, 5, size=shape).astype(np.float32)
    array[:, 40:90, 60:110] += 400
    data = torch.from_numpy(array)

    size = min(crop_size, shape[1], shape[2])
    step = max(size // 2, 1)

    def starts(extent):
        margin = int(extent * (1 - autoreg.CROP_CENTER_FRACTION) / 2)
        if extent - 2 * margin < size:
            margin = 0
        last = extent - margin - size
        return sorted({*range(margin, last + 1, step), last})

    expected = max(
        ((y0, x0) for y0 in starts(shape[1]) for x0 in starts(shape[2])),
        key=lambda c: float(data[:, c[0] : c[0] + size, c[1] : c[1] + size].double().var(unbiased=False)),
    )

    assert autoreg.select_crop(data, crop_size)[:2] == expected


# --- settings ---


def test_settings_defaults_and_validation():
    settings = AutoRegularizationSettings()
    assert settings.rule == "auto"
    assert autoreg.resolve_rule(settings, "phase") == "l_curve"
    assert autoreg.resolve_rule(settings, "fluorescence") == "otsu_cnr"
    assert autoreg.resolve_rule(AutoRegularizationSettings(rule="otsu_cnr"), "phase") == "otsu_cnr"
    with pytest.raises(ValueError, match="contrast must be"):
        autoreg.resolve_rule(settings, "birefringence")
    assert settings.search_scale == "relative"
    assert settings.report_path is None
    assert settings.plot_path is None

    with pytest.raises(ValidationError, match="search_min must be less than search_max"):
        AutoRegularizationSettings(search_min=2.0, search_max=-6.0)
    with pytest.raises(ValidationError, match="num_samples must be at least 3"):
        AutoRegularizationSettings(num_samples=2)
    with pytest.raises(ValidationError):
        AutoRegularizationSettings(rule="not_a_rule")
    with pytest.raises(ValidationError):
        AutoRegularizationSettings(typo=1)


# --- select_regularization ---


def _select(rule="otsu_cnr", zyx_shape=(12, 64, 64), z_padding=0, keep_scored_slices=False, **kwargs):
    data = _measurement(zyx_shape)
    real_tf, _ = _phase_tfs(zyx_shape, z_padding)
    settings = AutoRegularizationSettings(rule=rule, num_samples=7, **kwargs)
    result = autoreg.select_regularization(
        data, real_tf, settings, contrast="phase", z_padding=z_padding, keep_scored_slices=keep_scored_slices
    )
    return data, real_tf, result


def test_auto_rule_resolves_by_contrast():
    """The report carries the rule that actually ran, not 'auto'."""
    _, _, result = _select("auto")

    assert result.rule == "l_curve"  # _select sweeps a phase volume


@pytest.mark.parametrize("rule", ["otsu_cnr", "l_curve"])
def test_select_regularization_returns_a_swept_value(rule):
    _, _, result = _select(rule)

    assert result.rule == rule
    assert len(result.regularization_strengths) == 7
    assert result.regularization_strength == pytest.approx(result.regularization_strengths[result.index])
    assert result.regularization_strength > 0
    # Ascending sweep, so the pick is inside the swept span.
    assert result.regularization_strengths[0] <= result.regularization_strength
    assert result.regularization_strength <= result.regularization_strengths[-1]

    assert result.scored_slices is None
    if rule == "otsu_cnr":
        assert len(result.scores) == 7 and len(result.residual_norms) == 0
        assert 0 <= result.scored_z_index < 12
    else:
        assert len(result.residual_norms) == 7 and len(result.scores) == 0
        assert result.scored_z_index is None


@pytest.mark.parametrize("rule", ["otsu_cnr", "l_curve"])
@pytest.mark.parametrize("z_padding", [0, 2])
def test_scored_slices_are_the_swept_reconstructions(rule, z_padding):
    """keep_scored_slices records slice scored_z_index of each reconstruction, unpadded."""
    data, real_tf, result = _select(rule, z_padding=z_padding, keep_scored_slices=True)

    assert result.scored_slices.shape == (7, 64, 64)
    assert 0 <= result.scored_z_index < 12
    np.testing.assert_array_equal(result.raw_slice, data[result.scored_z_index].numpy())
    for i, strength in enumerate(result.regularization_strengths):
        expected = _sweep_one(data, real_tf, "phase", z_padding, float(strength))[result.scored_z_index]
        np.testing.assert_allclose(result.scored_slices[i], expected.numpy(), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("rule", ["otsu_cnr", "l_curve"])
def test_sweep_montage_is_written(tmp_path, rule):
    _, _, result = _select(rule, keep_scored_slices=True)

    path = tmp_path / "sweep.png"
    autoreg.save_sweep_montage(result, path, title="phantom")
    assert path.stat().st_size > 0

    _, _, without = _select(rule)
    with pytest.raises(ValueError, match="keep_scored_slices"):
        autoreg.save_sweep_montage(without, tmp_path / "none.png")


def test_relative_scale_anchors_to_the_transfer_function_peak():
    """`relative` reads the search bounds as log10(lambda / |H|^2max)."""
    zyx_shape = (12, 64, 64)
    data = _measurement(zyx_shape)
    real_tf, _ = _phase_tfs(zyx_shape, 0)
    h2max = float((real_tf.abs() ** 2).max())

    relative = autoreg.select_regularization(
        data,
        real_tf,
        AutoRegularizationSettings(num_samples=5, search_min=-2.0, search_max=2.0, search_scale="relative"),
        contrast="phase",
    )
    absolute = autoreg.select_regularization(
        data,
        real_tf,
        AutoRegularizationSettings(num_samples=5, search_min=-2.0, search_max=2.0, search_scale="absolute"),
        contrast="phase",
    )

    np.testing.assert_allclose(relative.regularization_strengths, absolute.regularization_strengths * h2max, rtol=1e-6)
    assert relative.transfer_function_peak_squared == pytest.approx(h2max)
    assert relative.lambda_over_h2max == pytest.approx(relative.regularization_strength / h2max)


def _edge_result():
    """A sweep whose pick can only land on the low end.

    The measurement is structureless noise and the whole range is heavily
    over-regularized, so Otsu CNR is already saturated at the first strength and
    the plateau rule takes that one.
    """
    zyx_shape = (12, 64, 64)
    data = _measurement(zyx_shape)
    real_tf, _ = _phase_tfs(zyx_shape, 0)
    return autoreg.select_regularization(
        data,
        real_tf,
        AutoRegularizationSettings(rule="otsu_cnr", num_samples=5, search_min=3.0, search_max=4.0),
        contrast="phase",
    )


def test_pick_on_the_sweep_edge_warns():
    """A pick at either end means the optimum may be outside the search bounds."""
    result = _edge_result()

    assert result.index == 0
    assert any("lower end of the sweep" in message for message in result.warnings)

    with pytest.warns(autoreg.AutoRegularizationWarning, match="end of the sweep"):
        autoreg.warn_all(result)


def test_shape_mismatch_is_rejected():
    data = _measurement((12, 64, 64))
    real_tf, _ = _phase_tfs((12, 32, 32), 0)

    with pytest.raises(ValueError, match="does not match"):
        autoreg.select_regularization(data, real_tf, AutoRegularizationSettings(), contrast="phase")


def test_result_serializes_for_the_report(tmp_path):
    _, _, result = _select("l_curve")

    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps(result.to_dict(), indent=2))
    loaded = json.loads(report_path.read_text())

    assert loaded["rule"] == "l_curve"
    assert loaded["regularization_strength"] == pytest.approx(result.regularization_strength)
    assert loaded["crop"] == {"y0": 0, "x0": 0, "size": 0}
    assert loaded["scored_z_index"] is None
    assert len(loaded["residual_norms"]) == 7

    # Kept slices are for the montage, not the report.
    _, _, with_slices = _select("l_curve", keep_scored_slices=True)
    assert "scored_slices" not in json.loads(json.dumps(with_slices.to_dict()))
