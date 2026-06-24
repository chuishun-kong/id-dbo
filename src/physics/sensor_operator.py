"""
Spectral Response Function (SRF) convolution operator.

Implements band_integrate_rrs() for Sentinel-2A, Sentinel-2B, and Landsat-8 OLI.
Uses Gaussian approximations for SRF when official files are not available.

Reference bands for CDOM inversion (7 S2 bands):
  B1(443), B2(490), B3(560), B4(665), B5(705), B6(740), B7(783)

Note:
  The SRF definitions below keep the sensor-specific center wavelengths
  (e.g. 442.7, 492.4 nm). The optical-property lookup tables use rounded
  integer band labels (443, 490, ... 783 nm) as fixed 7-band anchors.
  This small difference is intentional: SRF convolution follows the sensor
  specification, while the LUT uses rounded band-center labels for reporting
  and reproducibility.
"""

import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Gaussian SRF approximations (fallback when official SRF files unavailable)
# ---------------------------------------------------------------------------
# Format: (center_nm, fwhm_nm) for each band
S2A_BANDS = {
    "B1": (442.7, 21),
    "B2": (492.4, 66),
    "B3": (559.8, 36),
    "B4": (664.6, 31),
    "B5": (704.1, 15),
    "B6": (740.5, 15),
    "B7": (782.8, 20),
    "B8": (832.8, 106),
    "B8A": (864.7, 21),
}

S2B_BANDS = {
    "B1": (442.3, 21),
    "B2": (492.1, 66),
    "B3": (559.0, 36),
    "B4": (664.9, 31),
    "B5": (703.8, 16),
    "B6": (739.1, 15),
    "B7": (779.7, 20),
    "B8": (832.9, 106),
    "B8A": (864.0, 22),
}

L8_OLI_BANDS = {
    "B1": (443.0, 16),
    "B2": (482.0, 60),
    "B3": (561.4, 57),
    "B4": (654.6, 37),
    "B5": (864.7, 28),
}

SENSOR_CONFIGS = {
    "S2A": S2A_BANDS,
    "S2B": S2B_BANDS,
    "L8_OLI": L8_OLI_BANDS,
}

# Default 7 bands for CDOM inversion
DEFAULT_BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7"]


def gaussian_srf(wavelengths: np.ndarray, center: float, fwhm: float) -> np.ndarray:
    """Generate Gaussian SRF for a single band.

    Parameters
    ----------
    wavelengths : array of shape (N_wl,)
    center : band center wavelength (nm)
    fwhm : full width at half maximum (nm)

    Returns
    -------
    srf : array of shape (N_wl,), normalized to sum=1
    """
    sigma = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    srf = np.exp(-0.5 * ((wavelengths - center) / sigma) ** 2)
    srf_sum = srf.sum()
    if srf_sum > 0:
        srf /= srf_sum
    return srf


def build_srf_matrix(
    wavelengths: np.ndarray,
    sensor: str = "S2A",
    bands: list = None,
) -> np.ndarray:
    """Build SRF convolution matrix.

    Parameters
    ----------
    wavelengths : array of shape (N_wl,)
        Hyperspectral wavelength grid.
    sensor : str
        One of 'S2A', 'S2B', 'L8_OLI'.
    bands : list of str
        Band names to include. Default: B1-B7 for S2, B1-B5 for L8.

    Returns
    -------
    srf_matrix : array of shape (N_bands, N_wl)
        Each row is a normalized SRF for one band.
    """
    if sensor not in SENSOR_CONFIGS:
        raise ValueError(f"Unknown sensor: {sensor}. Choose from {list(SENSOR_CONFIGS.keys())}")

    config = SENSOR_CONFIGS[sensor]
    if bands is None:
        bands = DEFAULT_BANDS if sensor.startswith("S2") else list(config.keys())

    srf_list = []
    for band_name in bands:
        if band_name not in config:
            raise ValueError(f"Band {band_name} not found for sensor {sensor}")
        center, fwhm = config[band_name]
        srf = gaussian_srf(wavelengths, center, fwhm)
        srf_list.append(srf)

    return np.stack(srf_list, axis=0)


class SensorOperator:
    """SRF convolution operator for converting hyperspectral Rrs to multispectral bands.

    Supports both NumPy and PyTorch operations.
    """

    def __init__(
        self,
        wavelengths: np.ndarray,
        sensor: str = "S2A",
        bands: list = None,
        device: str = "cpu",
    ):
        self.wavelengths = wavelengths
        self.sensor = sensor
        self.bands = bands or (DEFAULT_BANDS if sensor.startswith("S2") else list(SENSOR_CONFIGS[sensor].keys()))

        # Build SRF matrix
        self.srf_matrix_np = build_srf_matrix(wavelengths, sensor, self.bands)
        self.srf_matrix_torch = torch.tensor(
            self.srf_matrix_np, dtype=torch.float32, device=device
        )

        # Band center wavelengths
        config = SENSOR_CONFIGS[sensor]
        self.center_wavelengths = np.array([config[b][0] for b in self.bands])

        logger.info(
            f"SensorOperator initialized: {sensor}, {len(self.bands)} bands, "
            f"wavelength range [{wavelengths[0]}-{wavelengths[-1]}] nm"
        )

    def band_integrate_rrs(self, rrs: np.ndarray) -> np.ndarray:
        """Convolve hyperspectral Rrs to multispectral bands (NumPy).

        Handles NaN values by re-normalizing the SRF weights per sample:
        for each sample, only valid (non-NaN) wavelengths contribute,
        and the SRF is re-normalized to sum to 1 over valid wavelengths.

        Parameters
        ----------
        rrs : array of shape (..., N_wl)

        Returns
        -------
        rrs_bands : array of shape (..., N_bands)
        """
        # Check for NaN
        if not np.any(np.isnan(rrs)):
            return np.einsum("bw,...w->...b", self.srf_matrix_np, rrs)

        # NaN-aware convolution: per-sample re-normalization
        original_shape = rrs.shape
        if rrs.ndim == 1:
            rrs = rrs[np.newaxis, :]

        N = rrs.shape[0]
        n_bands = self.srf_matrix_np.shape[0]
        result = np.zeros((N, n_bands))

        for i in range(N):
            valid = ~np.isnan(rrs[i])
            if valid.sum() == 0:
                result[i] = np.nan
                continue
            for b in range(n_bands):
                srf_valid = self.srf_matrix_np[b, valid]
                srf_sum = srf_valid.sum()
                if srf_sum > 0:
                    result[i, b] = np.sum(srf_valid * rrs[i, valid]) / srf_sum
                else:
                    result[i, b] = np.nan

        if len(original_shape) == 1:
            return result[0]
        return result

    def band_integrate_rrs_torch(self, rrs: torch.Tensor) -> torch.Tensor:
        """Convolve hyperspectral Rrs to multispectral bands (PyTorch).

        Parameters
        ----------
        rrs : tensor of shape (..., N_wl)

        Returns
        -------
        rrs_bands : tensor of shape (..., N_bands)
        """
        srf = self.srf_matrix_torch.to(rrs.device)
        return torch.einsum("bw,...w->...b", srf, rrs)

    @property
    def n_bands(self) -> int:
        return len(self.bands)

    def to(self, device: str) -> "SensorOperator":
        """Move torch SRF matrix to device."""
        self.srf_matrix_torch = self.srf_matrix_torch.to(device)
        return self
