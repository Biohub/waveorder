"""Tests for waveorder.models.shift_variant_fluorescent_3d."""

import pytest
import torch

from waveorder.models.shift_variant_fluorescent_3d import (
    apply_shift_variant_forward,
    calculate_psf_at_field_position,
    make_partition_of_unity_weights,
)
from waveorder.zernike import SpatialPolynomialPupil


@pytest.mark.parametrize("yx_shape", [(64, 64), (65, 65), (128, 128)])
@pytest.mark.parametrize("n_tiles_yx", [(1, 1), (4, 4), (8, 8)])
def test_partition_of_unity_weights_are_compactly_supported(yx_shape, n_tiles_yx):
    yx_pixel_size = 0.1
    overlap_fraction = 0.5
    weights, _, tile_centers_um = make_partition_of_unity_weights(
        yx_shape, yx_pixel_size, n_tiles_yx, overlap_fraction=overlap_fraction
    )

    # Weights form a nonnegative partition of unity at every pixel.
    assert (weights >= 0).all()
    torch.testing.assert_close(weights.sum(dim=0), torch.ones(yx_shape), atol=1e-6, rtol=0)

    # Each tile's support is confined to half a window width around its center.
    Ny, Nx = yx_shape
    ny_tiles, nx_tiles = n_tiles_yx
    half_width_y = (Ny * yx_pixel_size / (ny_tiles + 1)) / (2 * overlap_fraction)
    half_width_x = (Nx * yx_pixel_size / (nx_tiles + 1)) / (2 * overlap_fraction)
    y_um = (torch.arange(Ny) - Ny / 2 + 0.5) * yx_pixel_size
    x_um = (torch.arange(Nx) - Nx / 2 + 0.5) * yx_pixel_size

    for t, (yc, xc) in enumerate(tile_centers_um):
        outside = (torch.abs(y_um - yc) >= half_width_y)[:, None] | (torch.abs(x_um - xc) >= half_width_x)[None, :]
        assert torch.all(weights[t][outside] == 0.0)


def test_shift_variant_forward_center_impulse_matches_on_axis_psf():
    """A point source at the FOV center should not inherit distant corner aberrations."""
    zyx_shape = (16, 64, 64)
    yx_pixel_size = 0.1
    z_pixel_size = 0.25
    wavelength = 0.532
    n_media = 1.33
    na_det = 1.2
    field_extent_um = (zyx_shape[1] * yx_pixel_size / 2, zyx_shape[2] * yx_pixel_size / 2)

    # Purely field-dependent defocus: zero at the FOV center, strong in the corners.
    spatial_pupil = SpatialPolynomialPupil(
        {(4, 2, 0): 1.5, (4, 0, 2): 1.5},
        field_extent_um=field_extent_um,
    )

    impulse = torch.zeros(zyx_shape)
    impulse[zyx_shape[0] // 2, zyx_shape[1] // 2, zyx_shape[2] // 2] = 1.0

    # With a 9x9 tile grid, the center tile sits directly on the FOV center (0, 0),
    # while the outer tiles sit 4 spacings (= 2 window widths) away.
    simulated = apply_shift_variant_forward(
        impulse,
        yx_pixel_size=yx_pixel_size,
        z_pixel_size=z_pixel_size,
        wavelength_emission=wavelength,
        index_of_refraction_media=n_media,
        numerical_aperture_detection=na_det,
        spatial_pupil=spatial_pupil,
        n_tiles_yx=(9, 9),
    )

    on_axis_psf = calculate_psf_at_field_position(
        zyx_shape,
        yx_pixel_size=yx_pixel_size,
        z_pixel_size=z_pixel_size,
        wavelength_emission=wavelength,
        index_of_refraction_media=n_media,
        numerical_aperture_detection=na_det,
        spatial_pupil=spatial_pupil,
        x_o_um=0.0,
        y_o_um=0.0,
    )
    expected = torch.fft.fftshift(on_axis_psf)

    # Peak intensity at the impulse location should stay close to the on-axis PSF peak,
    # rather than dropping due to distant aberrated tiles leaking onto the center pixel.
    sim_peak = simulated[zyx_shape[0] // 2, zyx_shape[1] // 2, zyx_shape[2] // 2]
    exp_peak = expected[zyx_shape[0] // 2, zyx_shape[1] // 2, zyx_shape[2] // 2]
    assert torch.isclose(sim_peak, exp_peak, rtol=0.05)
