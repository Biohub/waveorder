"""The 3D phase transfer function must keep its symmetry in kz.

Two things break it. An axial window that is off centre weights +z and -z
differently: for an even number of planes that adds an even-in-kz part, which is
nonzero at kz = 0, and stops the transfer function converging when z is
oversampled. And when z is upsampled internally, cropping the fine grid back to an
odd number of planes must keep the zero frequency at index 0.
"""

import torch

from waveorder import sampling
from waveorder.models import phase_thick_3d

# Brightfield-like optics whose axial Nyquist spacing is about 2 um.
PHASE = dict(
    wavelength_illumination=0.441,
    index_of_refraction_media=1.3,
    numerical_aperture_illumination=1.15,
    numerical_aperture_detection=0.52,
)
YX = 0.15


def _phase_tf(z_planes, z_step):
    return phase_thick_3d.calculate_transfer_function(
        zyx_shape=(z_planes, 32, 32), yx_pixel_size=YX, z_pixel_size=z_step, z_padding=0, **PHASE
    )


def _mirrored(tf):
    """H(-kz) at every (ky, kx), for a transfer function in unshifted order."""
    return torch.roll(torch.flip(tf, dims=(0,)), shifts=1, dims=0)


def test_phase_tf_keeps_its_kz_parity_for_even_and_odd_plane_counts():
    """Untilted illumination: the phase transfer function is odd in kz, the absorption one even."""
    for z_planes in (12, 13):
        real_tf, imag_tf = _phase_tf(z_planes, 1.0)

        assert float((real_tf + _mirrored(real_tf)).abs().max() / real_tf.abs().max()) < 1e-4
        assert float((imag_tf - _mirrored(imag_tf)).abs().max() / imag_tf.abs().max()) < 1e-4


def test_phase_tf_vanishes_at_kz_zero():
    """A phase object that is constant through focus gives no intensity contrast."""
    real_tf, _ = _phase_tf(12, 1.0)

    assert float(real_tf[0].abs().max() / real_tf.abs().max()) < 1e-4


def test_phase_tf_converges_under_z_oversampling():
    """A 12-plane stack: 1 um steps against 4x finer planes over the same length."""
    coarse, _ = _phase_tf(12, 1.0)
    fine, _ = _phase_tf(48, 0.25)
    fine = sampling.nd_fourier_central_cuboid(fine, coarse.shape)

    assert float((coarse - fine).abs().max() / fine.abs().max()) < 1e-2


def test_phase_tf_keeps_its_kz_parity_when_z_is_upsampled():
    """A 3 um step is upsampled 2x internally, then cropped from 14 planes back to 7."""
    assert sampling.axial_nyquist(0.441, 0.52, 1.3) < 3.0 < 2 * sampling.axial_nyquist(0.441, 0.52, 1.3)
    real_tf, imag_tf = _phase_tf(7, 3.0)

    assert float((real_tf + _mirrored(real_tf)).abs().max() / real_tf.abs().max()) < 1e-4
    assert float((imag_tf - _mirrored(imag_tf)).abs().max() / imag_tf.abs().max()) < 1e-4
