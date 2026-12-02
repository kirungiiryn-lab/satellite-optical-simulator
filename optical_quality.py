"""Wavefront, aberration, PSF and MTF analysis using Prysm.

The pupil model uses a circular aperture and an illustrative amount of
primary spherical aberration. This is a teaching model, not a prescription
for a manufactured telescope.
"""

import numpy as np
from prysm.coordinates import make_xy_grid, cart_to_polar
from prysm.polynomials import zernike_nm
from prysm.propagation import Wavefront
from prysm.otf import mtf_from_psf
from config import APERTURE_M, FOCAL_LENGTH_M, WAVELENGTH_M


def calculate_prysm_quality(samples=256, aberration_rms_nm=25.0):
    """Return ideal and aberrated Prysm PSFs plus their MTF objects."""
    diameter_mm = APERTURE_M * 1000.0
    focal_length_mm = FOCAL_LENGTH_M * 1000.0
    wavelength_um = WAVELENGTH_M * 1e6

    x, y = make_xy_grid(samples, diameter=diameter_mm)
    dx_mm = x[0, 1] - x[0, 0]
    rho, theta = cart_to_polar(x, y)
    normalized_rho = rho / (diameter_mm / 2.0)
    pupil = (normalized_rho <= 1.0).astype(float)

    # Ideal wavefront: zero optical path difference (OPD).
    ideal_opd_nm = np.zeros_like(pupil)
    ideal_wavefront = Wavefront.from_amp_and_phase(
        pupil, ideal_opd_nm, wavelength_um, dx_mm
    )
    ideal_coherent_psf = ideal_wavefront.focus(
        focal_length_mm, Q=2
    )
    ideal_psf = np.asarray(ideal_coherent_psf.intensity, dtype=float)
    ideal_psf /= ideal_psf.sum()

    # Add a small primary spherical-aberration Zernike term.
    spherical_mode = zernike_nm(4, 0, normalized_rho, theta)
    aberrated_opd_nm = spherical_mode * aberration_rms_nm

    aberrated_wavefront = Wavefront.from_amp_and_phase(
        pupil, aberrated_opd_nm, wavelength_um, dx_mm
    )
    aberrated_coherent_psf = aberrated_wavefront.focus(
        focal_length_mm, Q=2
    )
    aberrated_psf = np.asarray(
        aberrated_coherent_psf.intensity, dtype=float
    )
    aberrated_psf /= aberrated_psf.sum()

    ideal_mtf = mtf_from_psf(ideal_psf)
    aberrated_mtf = mtf_from_psf(aberrated_psf)

    return {
        "ideal_psf": ideal_psf,
        "aberrated_psf": aberrated_psf,
        "ideal_mtf": ideal_mtf,
        "aberrated_mtf": aberrated_mtf,
        "aberration_rms_nm": aberration_rms_nm,
    }
