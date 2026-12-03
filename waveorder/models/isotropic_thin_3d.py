from __future__ import annotations

import warnings
from typing import Literal, Tuple, Union

import numpy as np
import torch
from torch import Tensor

from waveorder import optics, sampling, util
from waveorder._pixel_size import YXPixelSize
from waveorder.filter import apply_filter_bank
from waveorder.reconstruct import tikhonov_regularized_inverse_filter


def generate_test_phantom(
    yx_shape: Tuple[int, int],
    yx_pixel_size: float,
    wavelength_illumination: float,
    index_of_refraction_media: float,
    index_of_refraction_sample: float,
    sphere_radius: float,
) -> Tuple[Tensor, Tensor]:
    yx_pixel_size = YXPixelSize.from_value(yx_pixel_size)
    sphere, _, _ = util.generate_sphere_target(
        (3,) + yx_shape,
        yx_pixel_size,
        z_pixel_size=1.0,
        radius=sphere_radius,
        blur_size=2 * min(yx_pixel_size.y, yx_pixel_size.x),
    )
    yx_phase = (
        sphere[1] * (index_of_refraction_sample - index_of_refraction_media) * 0.1 / wavelength_illumination
    )  # phase in radians

    yx_absorption = torch.clone(yx_phase)

    return yx_absorption, yx_phase


def calculate_transfer_function(
    yx_shape: Tuple[int, int],
    yx_pixel_size: float,
    z_position_list: Union[list, Tensor],
    wavelength_illumination: float,
    index_of_refraction_media: float,
    numerical_aperture_illumination: Union[float, Tensor],
    numerical_aperture_detection: Union[float, Tensor],
    invert_phase_contrast: bool = False,
    tilt_angle_zenith: Union[float, Tensor] = 0.0,
    tilt_angle_azimuth: Union[float, Tensor] = 0.0,
    pupil_steepness: float = 10000.0,
) -> Tuple[Tensor, Tensor]:
    """Calculate the transfer function for 2D phase imaging.

    Parameters
    ----------
    yx_shape : tuple[int, int]
        Shape of YX dimensions
    yx_pixel_size : float
        Pixel size in YX plane
    z_position_list : list or Tensor
        Defocus distances in micrometers
    wavelength_illumination : float
        Wavelength of illumination light
    index_of_refraction_media : float
        Refractive index of the surrounding medium
    numerical_aperture_illumination : float or Tensor
        Illumination numerical aperture
    numerical_aperture_detection : float or Tensor
        Detection numerical aperture
    invert_phase_contrast : bool, optional
        Invert phase contrast, by default False
    tilt_angle_zenith : float or Tensor, optional
        Illumination tilt zenith angle in radians, by default 0.0
        Scalar for shared tilt; ``(B,)`` tensor for per-tile tilt
        (produces batched output).
    tilt_angle_azimuth : float or Tensor, optional
        Illumination tilt azimuth angle in radians, by default 0.0
        Scalar for shared tilt; ``(B,)`` tensor for per-tile tilt.
    pupil_steepness : float, optional
        Sigmoid steepness for smooth pupil cutoff, by default 10000.0

    Returns
    -------
    Tuple[Tensor, Tensor]
        ``(absorption_tf, phase_tf)`` with shape ``(Z, Y, X)`` or
        ``(B, Z, Y, X)`` when batched tilt angles are provided.
    """
    # Extract float values for Nyquist computation (not in gradient chain)
    na_ill_val = float(torch.as_tensor(numerical_aperture_illumination).detach())
    na_det_val = float(torch.as_tensor(numerical_aperture_detection).detach())

    yx_pixel_size = YXPixelSize.from_value(yx_pixel_size)

    transverse_nyquist = sampling.transverse_nyquist(
        wavelength_illumination,
        na_ill_val,
        na_det_val,
    )
    y_factor = int(np.ceil(yx_pixel_size.y / transverse_nyquist))
    x_factor = int(np.ceil(yx_pixel_size.x / transverse_nyquist))

    (
        absorption_2d_to_3d_transfer_function,
        phase_2d_to_3d_transfer_function,
    ) = _calculate_wrap_unsafe_transfer_function(
        (
            yx_shape[0] * y_factor,
            yx_shape[1] * x_factor,
        ),
        YXPixelSize(y=yx_pixel_size.y / y_factor, x=yx_pixel_size.x / x_factor),
        z_position_list,
        wavelength_illumination,
        index_of_refraction_media,
        numerical_aperture_illumination,
        numerical_aperture_detection,
        invert_phase_contrast=invert_phase_contrast,
        tilt_angle_zenith=tilt_angle_zenith,
        tilt_angle_azimuth=tilt_angle_azimuth,
        pupil_steepness=pupil_steepness,
    )

    # nd_fourier_central_cuboid preserves leading batch dims
    return (
        sampling.nd_fourier_central_cuboid(absorption_2d_to_3d_transfer_function, yx_shape),
        sampling.nd_fourier_central_cuboid(phase_2d_to_3d_transfer_function, yx_shape),
    )


def _calculate_wrap_unsafe_transfer_function(
    yx_shape: Tuple[int, int],
    yx_pixel_size: float,
    z_position_list: Union[list, Tensor],
    wavelength_illumination: float,
    index_of_refraction_media: float,
    numerical_aperture_illumination: Union[float, Tensor],
    numerical_aperture_detection: Union[float, Tensor],
    invert_phase_contrast: bool = False,
    tilt_angle_zenith: Union[float, Tensor] = 0.0,
    tilt_angle_azimuth: Union[float, Tensor] = 0.0,
    pupil_steepness: float = 10000.0,
) -> Tuple[Tensor, Tensor]:
    na_ill = torch.as_tensor(numerical_aperture_illumination, dtype=torch.float32)
    na_det = torch.as_tensor(numerical_aperture_detection, dtype=torch.float32)

    # Clamp illumination NA if >= detection NA (differentiable)
    clamped_ill = torch.where(
        na_ill >= na_det,
        0.9 * na_det,
        na_ill,
    )
    if (na_ill >= na_det).any():
        warnings.warn(
            "numerical_aperture_illumination is >= "
            "numerical_aperture_detection. Setting "
            "numerical_aperture_illumination to 0.9 * "
            "numerical_aperture_detection to avoid singularities."
        )

    z_positions = torch.as_tensor(z_position_list, dtype=torch.float32)
    if invert_phase_contrast:
        z_positions = -z_positions

    with torch.no_grad():
        fyy, fxx = util.generate_frequencies(yx_shape, yx_pixel_size, device=z_positions.device)
        radial_frequencies = torch.sqrt(fyy**2 + fxx**2)

    # Detect batched tilt angles
    tilt_zenith_t = torch.as_tensor(tilt_angle_zenith, dtype=torch.float32)
    tilt_azimuth_t = torch.as_tensor(tilt_angle_azimuth, dtype=torch.float32)
    batched = tilt_zenith_t.ndim >= 1 and tilt_zenith_t.shape[0] > 1

    detection_pupil = optics.generate_pupil(
        radial_frequencies,
        na_det,
        wavelength_illumination,
        steepness=pupil_steepness,
    )
    propagation_kernel = optics.generate_propagation_kernel(
        radial_frequencies,
        detection_pupil,
        wavelength_illumination / index_of_refraction_media,
        z_positions,
    )

    # det_prop: (Z, Yos, Xos)
    det_prop = detection_pupil.unsqueeze(0) * propagation_kernel

    # Generate tilted illumination pupil
    # For batched (B,) tilt angles, reshape to (B, 1, 1) so
    # generate_tilted_pupil broadcasts against (Yos, Xos) grids
    if batched:
        tilt_angle_zenith = tilt_zenith_t[:, None, None]
        tilt_angle_azimuth = tilt_azimuth_t[:, None, None]

    illumination_pupil = optics.generate_tilted_pupil(
        fxx,
        fyy,
        clamped_ill,
        wavelength_illumination,
        index_of_refraction_media,
        tilt_angle_zenith,
        tilt_angle_azimuth,
    )  # (Yos, Xos) or (B, Yos, Xos)

    if not batched:
        # Unbatched WOTF: ill (Yos, Xos) broadcasts against det_prop (Z, Yos, Xos)
        return optics.compute_weak_object_transfer_function_2d(illumination_pupil, det_prop)

    # Batched WOTF: ill (B, 1, Yos, Xos) broadcasts against
    # det_prop (1, Z, Yos, Xos) -> (B, Z, Yos, Xos)
    return optics.compute_weak_object_transfer_function_2d(illumination_pupil[:, None], det_prop[None])


def _safe_sqrt(x: Tensor) -> Tensor:
    """``sqrt(x)`` for ``x >= 0`` whose gradient is zero, not infinite, where ``x`` is zero."""
    positive = x > 0
    return torch.where(positive, torch.sqrt(torch.where(positive, x, torch.ones_like(x))), torch.zeros_like(x))


def _safe_divide(numerator: Tensor, denominator: Tensor) -> Tensor:
    """``numerator / denominator``, zero (with a zero gradient) where ``denominator`` is zero."""
    nonzero = denominator != 0
    safe = torch.where(nonzero, denominator, torch.ones_like(denominator))
    return torch.where(nonzero, numerator / safe, torch.zeros_like(numerator))


def _gram_singular_system(sfYX: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """Exact singular system of each frequency's 2 x Z matrix from its 2 x 2 Gram matrix.

    At every spatial frequency the transfer function is a 2 x Z matrix ``A``
    (absorption and phase rows). Its Gram matrix ``A A^H = [[a, b], [b*, d]]``
    is 2 x 2 Hermitian, so its eigenvalues ``s_k^2`` and eigenvectors ``u_k``
    have a closed form; then ``U = [u_1, u_2]``, ``S = [s_1, s_2]`` and
    ``Vh_k = u_k^H A / s_k``. This is ``torch.linalg.svd`` of ``A`` up to the
    phase of each singular-vector pair, which cancels in every inverse built
    as ``U S_reg Vh``, and it is elementwise, so it is fast on any device
    (a batched SVD of many 2 x Z matrices is slow on some GPUs) and
    differentiable: square roots and divisions are guarded so that their
    gradients stay finite where a singular value or the transfer function is
    zero. Gradients of the singular vectors grow as the two singular values
    approach each other, as they do for any SVD.

    The Gram matrix squares the condition number, so the work runs in double
    precision where the device supports it (not on MPS).

    Parameters
    ----------
    sfYX : Tensor
        ``(B, 2, Z, Vy, Vx)`` transfer functions.

    Returns
    -------
    Tuple[Tensor, Tensor, Tensor]
        ``U`` ``(B, 2, 2, Vy, Vx)``, ``S`` ``(B, 2, Vy, Vx)`` (descending) and
        ``Vh`` ``(B, 2, Z, Vy, Vx)``, in the input's precision.
    """
    out_dtype = sfYX.dtype if sfYX.dtype.is_complex else torch.complex64
    work_dtype = torch.complex64 if sfYX.device.type == "mps" else torch.complex128
    rows = sfYX.to(work_dtype)
    absorption, phase = rows[:, 0], rows[:, 1]  # (B, Z, Vy, Vx)
    a = (absorption * absorption.conj()).real.sum(1)  # (B, Vy, Vx)
    d = (phase * phase.conj()).real.sum(1)
    b = (absorption * phase.conj()).sum(1)
    b_squared = (b * b.conj()).real
    mean = (a + d) / 2
    half_gap = _safe_sqrt(((a - d) / 2) ** 2 + b_squared)
    largest = mean + half_gap
    smallest = torch.clamp(mean - half_gap, min=0)
    # An eigenvector of the largest eigenvalue is [b, largest - a] and also [largest - d, b*]; take the longer, which
    # is nonzero unless the Gram matrix is a multiple of the identity (then any orthonormal basis will do).
    first = (b, (largest - a).to(work_dtype))
    second = ((largest - d).to(work_dtype), b.conj())
    first_norm = (first[0] * first[0].conj()).real + (first[1] * first[1].conj()).real
    second_norm = (second[0] * second[0].conj()).real + (second[1] * second[1].conj()).real
    use_second = second_norm > first_norm
    norm = _safe_sqrt(torch.where(use_second, second_norm, first_norm))
    degenerate = norm == 0
    u0 = torch.where(degenerate, torch.ones_like(b), _safe_divide(torch.where(use_second, second[0], first[0]), norm))
    u1 = torch.where(degenerate, torch.zeros_like(b), _safe_divide(torch.where(use_second, second[1], first[1]), norm))
    # columns of U: u_1 = [u0, u1] and the orthogonal u_2 = [-u1*, u0*]
    U = torch.stack((torch.stack((u0, -u1.conj()), 1), torch.stack((u1, u0.conj()), 1)), 1)  # (B, 2, 2, Vy, Vx)
    S = torch.stack((_safe_sqrt(largest), _safe_sqrt(smallest)), 1)  # (B, 2, Vy, Vx)
    Vh = torch.stack(
        [
            _safe_divide(U[:, 0, k, None].conj() * absorption + U[:, 1, k, None].conj() * phase, S[:, k, None])
            for k in range(2)
        ],
        1,
    )  # (B, 2, Z, Vy, Vx)
    return U.to(out_dtype), S.to(out_dtype.to_real()), Vh.to(out_dtype)


def calculate_singular_system(
    absorption_2d_to_3d_transfer_function: Tensor,
    phase_2d_to_3d_transfer_function: Tensor,
    use_svd: bool = True,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Calculates the singular system of the absorption and phase transfer
    functions.

    Parameters
    ----------
    absorption_2d_to_3d_transfer_function : Tensor
        Transfer function for absorption, shape ``(Z, Vy, Vx)`` or
        ``(B, Z, Vy, Vx)``
    phase_2d_to_3d_transfer_function : Tensor
        Transfer function for phase, same shape as absorption TF
    use_svd : bool
        If True (default), the exact singular system of the joint
        absorption-phase transfer function, computed in closed form from
        each frequency's 2 x 2 Gram matrix (``_gram_singular_system``): the
        same as ``torch.linalg.svd`` up to the phase of each singular-vector
        pair, fast on every device, and differentiable. False selects the
        norm-based approximation that treats absorption and phase as
        independent channels; it is deprecated, since the exact system is
        now differentiable too.

    Returns
    -------
    Tuple[Tensor, Tensor, Tensor]
        - U : ``(2, 2, Vy, Vx)`` or ``(B, 2, 2, Vy, Vx)``
        - S : ``(2, Vy, Vx)`` or ``(B, 2, Vy, Vx)``, in descending order
        - Vh : ``(2, Z, Vy, Vx)`` or ``(B, 2, Z, Vy, Vx)``
    """
    batched = absorption_2d_to_3d_transfer_function.ndim == 4
    if not batched:
        absorption_2d_to_3d_transfer_function = absorption_2d_to_3d_transfer_function.unsqueeze(0)
        phase_2d_to_3d_transfer_function = phase_2d_to_3d_transfer_function.unsqueeze(0)

    # sfYX shape: (B, s=2, Z, Vy, Vx)
    sfYX = torch.stack(
        (
            absorption_2d_to_3d_transfer_function,
            phase_2d_to_3d_transfer_function,
        ),
        dim=1,
    )
    B, s, Z, Vy, Vx = sfYX.shape

    if use_svd:
        U, S, Vh = _gram_singular_system(sfYX)
    else:
        warnings.warn(
            "use_svd=False (decomposition='per_channel') is deprecated: the exact singular system "
            "(use_svd=True) is now differentiable on every device.",
            DeprecationWarning,
            stacklevel=2,
        )
        # Norm-based decomposition: assumes absorption and phase channels
        # are independent (U=identity).
        # Per-channel norms: S[b, k] = norm(H[b, k, :])
        S = torch.sqrt(torch.clamp(torch.sum(torch.abs(sfYX) ** 2, dim=2), min=1e-12))  # (B, s=2, Vy, Vx)
        # Normalized rows: Vh[b, k, z] = H[b, k, z] / S[b, k]
        Vh = sfYX / (S[:, :, None] + 1e-12)  # (B, s=2, Z, Vy, Vx)
        # U = identity (each channel reconstructs independently)
        U = torch.zeros(B, s, s, Vy, Vx, dtype=sfYX.dtype, device=sfYX.device)
        for i in range(s):
            U[:, i, i] = 1.0

    if not batched:
        U = U.squeeze(0)
        S = S.squeeze(0)
        Vh = Vh.squeeze(0)

    return U, S, Vh


def visualize_transfer_function(
    viewer,
    absorption_2d_to_3d_transfer_function: Tensor,
    phase_2d_to_3d_transfer_function: Tensor,
) -> None:
    """Note: unlike other `visualize_transfer_function` calls, this transfer
    function is a mixed 3D-to-2D transfer function, so it cannot reuse
    util.add_transfer_function_to_viewer. If more 3D-to-2D transfer functions
    are added, consider refactoring.
    """
    arrays = [
        (torch.imag(absorption_2d_to_3d_transfer_function), "Im(absorb TF)"),
        (torch.real(absorption_2d_to_3d_transfer_function), "Re(absorb TF)"),
        (torch.imag(phase_2d_to_3d_transfer_function), "Im(phase TF)"),
        (torch.real(phase_2d_to_3d_transfer_function), "Re(phase TF)"),
    ]

    for array in arrays:
        lim = (0.5 * torch.max(torch.abs(array[0]))).item()
        viewer.add_image(
            torch.fft.ifftshift(array[0], dim=(1, 2)).cpu().numpy(),
            name=array[1],
            colormap="bwr",
            contrast_limits=(-lim, lim),
            scale=(1, 1, 1),
        )
    viewer.dims.order = (2, 0, 1)


def visualize_point_spread_function(
    viewer,
    absorption_2d_to_3d_transfer_function: Tensor,
    phase_2d_to_3d_transfer_function: Tensor,
) -> None:
    arrays = [
        (torch.fft.ifftn(absorption_2d_to_3d_transfer_function), "absorb PSF"),
        (torch.fft.ifftn(phase_2d_to_3d_transfer_function), "phase PSF"),
    ]

    for array in arrays:
        lim = (0.5 * torch.max(torch.abs(array[0]))).item()
        viewer.add_image(
            torch.fft.ifftshift(array[0], dim=(1, 2)).cpu().numpy(),
            name=array[1],
            colormap="bwr",
            contrast_limits=(-lim, lim),
            scale=(1, 1, 1),
        )
    viewer.dims.order = (0, 1, 2)


def apply_transfer_function(
    yx_absorption: Tensor,
    yx_phase: Tensor,
    absorption_2d_to_3d_transfer_function: Tensor,
    phase_2d_to_3d_transfer_function: Tensor,
) -> Tensor:
    # Very simple simulation, consider adding noise and bkg knobs

    # simulate absorbing object
    yx_absorption_hat = torch.fft.fftn(yx_absorption)
    zyx_absorption_data_hat = yx_absorption_hat[None, ...] * absorption_2d_to_3d_transfer_function
    zyx_absorption_data = torch.real(torch.fft.ifftn(zyx_absorption_data_hat, dim=(1, 2)))

    # simulate phase object
    yx_phase_hat = torch.fft.fftn(yx_phase)
    zyx_phase_data_hat = yx_phase_hat[None, ...] * phase_2d_to_3d_transfer_function
    zyx_phase_data = torch.real(torch.fft.ifftn(zyx_phase_data_hat, dim=(1, 2)))

    # sum and add background
    data = zyx_absorption_data + zyx_phase_data
    data = data + 10  # Add a direct background
    return data


def apply_inverse_transfer_function(
    zyx_data: Tensor,
    singular_system: Tuple[Tensor, Tensor, Tensor],
    reconstruction_algorithm: Literal["Tikhonov", "TV", "RL", "RLGC"] = "Tikhonov",
    regularization_strength: float = 1e-3,
    reg_p: float = 1e-6,  # TODO: use this parameter
    TV_rho_strength: float = 1e-3,
    TV_iterations: int = 10,
    bg_filter: bool = False,
    apodization_rolloff: float = 0.0,
) -> Tuple[Tensor, Tensor]:
    """Reconstructs absorption and phase from zyx_data.

    Parameters
    ----------
    zyx_data : Tensor
        Raw data of shape ``(Z, Y, X)`` or ``(B, Z, Y, X)``
    singular_system : Tuple[Tensor, Tensor, Tensor]
        Singular system ``(U, S, Vh)``. Unbatched shapes:
        ``(2, 2, Vy, Vx)``, ``(2, Vy, Vx)``, ``(2, Z, Vy, Vx)``.
        Batched shapes have a leading ``B`` dimension.
    reconstruction_algorithm : {"Tikhonov", "TV"}, optional
        By default "Tikhonov". "TV" is not implemented.
    regularization_strength : float, optional
        Regularization parameter, by default 1e-3
    reg_p : float, optional
        TV-specific phase regularization parameter, by default 1e-6
    TV_rho_strength : float, optional
        TV-specific rho strength, by default 1e-3
    TV_iterations : int, optional
        TV-specific number of iterations, by default 10
    bg_filter : bool, optional
        Slow-varying 2D background normalization, by default False
    apodization_rolloff : float, optional
        Raised-cosine roll-off fraction applied to the inverse filter at
        the transverse Nyquist edge. Suppresses Nyquist-rate checkerboard
        artifacts in the reconstruction when the optical band limit
        exceeds the sampling Nyquist frequency. Note that apodizing the
        transfer function instead is counterproductive here: the
        Tikhonov inverse divides the window back out and amplifies noise
        where the windowed singular values cross ``sqrt(reg)``. By
        default 0.0 (no apodization, previous behavior). Must be
        between 0 and 1; if you see checkerboarding artifacts, start
        with 0.25.

    Returns
    -------
    Tuple[Tensor, Tensor]
        ``(yx_absorption, yx_phase)`` with shape ``(Y, X)`` or
        ``(B, Y, X)``.
    """
    batched = zyx_data.ndim == 4
    if not batched:
        zyx_data = zyx_data.unsqueeze(0)

    # Normalize: (B, Z, Y, X)
    zyx = util.inten_normalization(zyx_data, bg_filter=bg_filter)

    # TODO Consider refactoring with vectorial transfer function SVD
    if reconstruction_algorithm == "Tikhonov":
        U, S, Vh = singular_system
        batched_ss = S.ndim == 4  # (B, 2, Vy, Vx)

        S_reg = tikhonov_regularized_inverse_filter(S, regularization_strength, apodization_rolloff=apodization_rolloff)

        if not batched_ss:
            # Shared singular system: compute inverse filter once
            sfyx_inverse_filter = torch.einsum("sj...,j...,jf...->fs...", torch.conj(U), S_reg, torch.conj(Vh))
            results = []
            for b in range(zyx.shape[0]):
                results.append(apply_filter_bank(sfyx_inverse_filter, zyx[b]))
            output = torch.stack(results, dim=0)  # (B, 2, Y, X)
        else:
            # Per-tile singular system: compute inverse filter per tile
            results = []
            for b in range(zyx.shape[0]):
                filt_b = torch.einsum("sj...,j...,jf...->fs...", torch.conj(U[b]), S_reg[b], torch.conj(Vh[b]))
                results.append(apply_filter_bank(filt_b, zyx[b]))
            output = torch.stack(results, dim=0)  # (B, 2, Y, X)

    # ADMM deconvolution with anisotropic TV regularization
    elif reconstruction_algorithm == "TV":
        raise NotImplementedError

    elif reconstruction_algorithm in ("RL", "RLGC"):
        raise NotImplementedError("RL/RLGC reconstruction is only implemented for 3D fluorescence")

    absorption_yx = output[:, 0]  # (B, Y, X)
    phase_yx = output[:, 1]  # (B, Y, X)

    if not batched:
        absorption_yx = absorption_yx.squeeze(0)
        phase_yx = phase_yx.squeeze(0)

    return absorption_yx, phase_yx


def reconstruct(
    zyx_data: Tensor,
    yx_pixel_size: float,
    z_position_list: Union[list, Tensor],
    wavelength_illumination: float,
    index_of_refraction_media: float,
    numerical_aperture_illumination: Union[float, Tensor] = 0.9,
    numerical_aperture_detection: Union[float, Tensor] = 1.2,
    invert_phase_contrast: bool = False,
    reconstruction_algorithm: Literal["Tikhonov", "TV", "RL", "RLGC"] = "Tikhonov",
    regularization_strength: float = 1e-3,
    reg_p: float = 1e-6,
    TV_rho_strength: float = 1e-3,
    TV_iterations: int = 10,
    bg_filter: bool = False,
    tilt_angle_zenith: Union[float, Tensor] = 0.0,
    tilt_angle_azimuth: Union[float, Tensor] = 0.0,
    pupil_steepness: float = 10000.0,
    apodization_rolloff: float = 0.0,
    decomposition: Literal["auto", "svd", "per_channel"] = "auto",
) -> Tuple[Tensor, Tensor]:
    """Reconstruct 2D absorption and phase from a brightfield defocus stack.

    Parameters
    ----------
    zyx_data : Tensor
        Raw data of shape ``(Z, Y, X)`` or ``(B, Z, Y, X)``
    yx_pixel_size : float
        Pixel size in the transverse (Y, X) dimensions
    z_position_list : list or Tensor
        Defocus distances in micrometers
    wavelength_illumination : float
        Wavelength of illumination light
    index_of_refraction_media : float
        Refractive index of the surrounding medium
    numerical_aperture_illumination : float or Tensor
        Illumination numerical aperture
    numerical_aperture_detection : float or Tensor
        Detection numerical aperture
    invert_phase_contrast : bool, optional
        Invert phase contrast, by default False
    reconstruction_algorithm : {"Tikhonov", "TV"}, optional
        By default "Tikhonov".
    regularization_strength : float, optional
        Regularization parameter, by default 1e-3
    reg_p : float, optional
        TV-specific phase regularization parameter, by default 1e-6
    TV_rho_strength : float, optional
        TV-specific regularization parameter, by default 1e-3
    TV_iterations : int, optional
        TV-specific number of iterations, by default 10
    bg_filter : bool, optional
        Slow-varying 2D background normalization, by default False
    tilt_angle_zenith : float or Tensor, optional
        Illumination tilt zenith angle in radians, by default 0.0
        Scalar for shared tilt, ``(B,)`` tensor for per-tile tilt.
    tilt_angle_azimuth : float or Tensor, optional
        Illumination tilt azimuth angle in radians, by default 0.0
        Scalar for shared tilt, ``(B,)`` tensor for per-tile tilt.
    pupil_steepness : float, optional
        Sigmoid steepness for smooth pupil cutoff, by default 10000.0
    apodization_rolloff : float, optional
        Raised-cosine roll-off fraction applied to the inverse filter at
        the transverse Nyquist edge, by default 0.0 (no apodization).
        Suppresses Nyquist-rate checkerboard artifacts. Must be
        between 0 and 1; if you see checkerboarding artifacts, start
        with 0.25. See
        ``apply_inverse_transfer_function``.
    decomposition : {"auto", "svd", "per_channel"}, optional
        Singular system used to invert the joint absorption-phase
        transfer function, by default "auto".

        - "svd": the exact joint singular system (closed form, see
          ``calculate_singular_system``). Couples absorption and phase;
          most accurate when the transfer function matches the data, but
          sensitive to model mismatch under strong illumination tilt.
          Differentiable on all devices.
        - "per_channel": deprecated. Inverts each channel independently
          (each channel's Tikhonov least-squares solution, ignoring
          absorption-phase coupling); more robust to model mismatch under
          strong tilt.
        - "auto": "svd". Until the exact system was differentiable,
          "auto" chose "per_channel" when the tilt or NA parameters
          required gradients, so a gradient-based fit and the final
          reconstruction could use different decompositions; now both
          use the same one.

    Returns
    -------
    Tuple[Tensor, Tensor]
        ``(yx_absorption, yx_phase)`` with shape ``(Y, X)`` or ``(B, Y, X)``.
    """
    absorption_tf, phase_tf = calculate_transfer_function(
        zyx_data.shape[-2:],
        yx_pixel_size,
        z_position_list,
        wavelength_illumination,
        index_of_refraction_media,
        numerical_aperture_illumination,
        numerical_aperture_detection,
        invert_phase_contrast=invert_phase_contrast,
        tilt_angle_zenith=tilt_angle_zenith,
        tilt_angle_azimuth=tilt_angle_azimuth,
        pupil_steepness=pupil_steepness,
    )
    if decomposition in ("auto", "svd", "per_channel"):
        use_svd = decomposition != "per_channel"
    else:
        raise ValueError(f"Unknown decomposition {decomposition!r}; choose 'auto', 'svd', or 'per_channel'")
    singular_system = calculate_singular_system(absorption_tf, phase_tf, use_svd=use_svd)
    return apply_inverse_transfer_function(
        zyx_data,
        singular_system,
        reconstruction_algorithm=reconstruction_algorithm,
        regularization_strength=regularization_strength,
        reg_p=reg_p,
        TV_rho_strength=TV_rho_strength,
        TV_iterations=TV_iterations,
        bg_filter=bg_filter,
        apodization_rolloff=apodization_rolloff,
    )
