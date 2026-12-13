"""Step 4B: inspect HSC FITS products and add variance-based noise to scenes.

The HSC cutouts in this repo contain named IMAGE, MASK, and VARIANCE image
extensions. This module discovers planes by EXTType/EXTNAME, rather than
assuming their order. It reads but does not blindly multiply by the primary
``variance_scale`` header keyword. Variance values are used as delivered;
their header scale is retained in metadata for review.

HSC cutouts are calibration data only: noise is added to simulated images,
never to an HSC science image. The simulator uses each selected cutout's full
pixel-by-pixel VARIANCE map and its measured 2-D blank-sky correlation kernel.
The delivered variance is used as-is; we do not add a second source Poisson
term because an effective gain and variance decomposition are unavailable.

Run the audit and demonstration with:
    python step_4b_noise_control.py
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
import json

import numpy as np
from step_4a_psf_control import (
    observe_with_psf,
    render_lenstronomy_sis_scene,
)


# These names are HSC/LSST mask planes, not a rule that every non-zero mask is
# bad. Header values give bit positions; one bit can be tested at a time.
DEFAULT_REJECT_MASK_PLANES = {
    "BAD", "CR", "EDGE", "INTRP", "SAT", "NO_DATA", "DETECTED",
    "DETECTED_NEGATIVE", "BRIGHT_OBJECT", "SUSPECT", "CLIPPED",
    "UNMASKEDNAN",
}

# These planes indicate unusable pixel values rather than a condition on some
# contributing visit or a detected source footprint. For per-pixel variance
# summaries, the mask should not discard a useful variance value just because
# BRIGHT_OBJECT, DETECTED, CLIPPED, or REJECTED is also present.
INVALID_VARIANCE_MASK_PLANES = {
    "BAD", "CR", "EDGE", "INTRP", "SAT", "NO_DATA", "UNMASKEDNAN",
}


@dataclass
class HSCImageProduct:
    image: np.ndarray
    mask: np.ndarray
    variance: np.ndarray
    metadata: dict
    mask_bit_positions: dict[str, int]


def _extension_label(hdu: fits.hdu.base.ExtensionHDU) -> str:
    """Return an HSC extension's semantic label, independent of HDU number."""
    return str(hdu.header.get("EXTTYPE", hdu.header.get("EXTNAME", ""))).strip().upper()


def load_hsc_image_product(path: str | Path) -> HSCImageProduct:
    """Load image, mask, variance, mask bit map, WCS scale, and headers."""
    from astropy.io import fits
    path = Path(path)
    with fits.open(path, memmap=False) as hdus:
        primary = hdus[0].header.copy()
        planes: dict[str, np.ndarray] = {}
        plane_headers: dict[str, fits.Header] = {}
        for hdu in hdus:
            label = _extension_label(hdu)
            if label in {"IMAGE", "MASK", "VARIANCE"} and hdu.data is not None:
                planes[label] = np.asarray(hdu.data).copy()
                plane_headers[label] = hdu.header.copy()
        absent = {"IMAGE", "MASK", "VARIANCE"} - planes.keys()
        if absent:
            raise ValueError(f"{path}: missing labeled FITS planes: {sorted(absent)}")

    image, mask, variance = planes["IMAGE"], planes["MASK"], planes["VARIANCE"]
    if image.ndim != 2 or image.shape != mask.shape or image.shape != variance.shape:
        raise ValueError(
            f"{path}: image/mask/variance shapes differ: "
            f"{image.shape}, {mask.shape}, {variance.shape}"
        )
    # HSC encodes a mask plane's bit *position* in MP_* cards. Decode that
    # definition instead of treating all non-zero integer mask pixels equally.
    bits: dict[str, int] = {}
    for key, value in plane_headers["MASK"].items():
        if key.startswith("MP_"):
            try:
                bits[key[3:].upper()] = int(value)
            except (TypeError, ValueError):
                continue

    # CD matrix elements are degrees per pixel; use the geometric mean of the
    # two axis scales (adequate for this square HSC tangent-plane grid).
    h = plane_headers["IMAGE"]
    cd11, cd22 = h.get("CD1_1"), h.get("CD2_2")
    if cd11 is not None and cd22 is not None:
        scale = float(np.sqrt(abs(float(cd11) * float(cd22))) * 3600.0)
    else:
        scale = None
    filter_name = str(primary.get("FILTER", "")).strip()
    fluxmag0 = primary.get("FLUXMAG0")
    # In HSC PDR3 coadds this calibration corresponds to 27 mag/DN. Preserve
    # the actual value; do not assume every FITS cutout has a standard zero point.
    zero_point = float(2.5 * np.log10(float(fluxmag0))) if fluxmag0 else None
    metadata = {
        "file": str(path),
        "image_shape_yx": list(image.shape),
        "image_extension": "IMAGE",
        "mask_extension": "MASK",
        "variance_extension": "VARIANCE",
        "filter": filter_name,
        "psf_id": str(primary.get("PSF_ID", "")) or None,
        "variance_scale_header_unapplied": primary.get("variance_scale"),
        "fluxmag0": float(fluxmag0) if fluxmag0 else None,
        "derived_zero_point_mag_per_dn": zero_point,
        "image_unit": "DN/pixel (inferred from HSC coadd calibration; BUNIT absent)",
        "variance_unit": "(DN/pixel)^2 (inferred; BUNIT absent)",
        "pixel_scale_arcsec_per_pixel": scale,
        "gain_electrons_per_dn": None,
        "source_poisson_added": False,
        "source_poisson_note": "Using pipeline-propagated variance; no second Poisson term added (interpretation of HSC variance product).",
    }
    return HSCImageProduct(image, mask, variance, metadata, bits)


def valid_pixel_mask(mask: np.ndarray, bit_positions: dict[str, int],
                     reject_planes: set[str] | None = None) -> np.ndarray:
    """Select pixels not carrying any specifically rejected HSC mask plane."""
    mask = np.asarray(mask)
    if mask.ndim != 2 or not np.issubdtype(mask.dtype, np.integer):
        raise ValueError("HSC mask must be a 2-D integer array.")
    reject = DEFAULT_REJECT_MASK_PLANES if reject_planes is None else reject_planes
    bad = np.zeros(mask.shape, dtype=bool)
    for name in reject:
        if name in bit_positions:
            bad |= (mask.astype(np.uint64) & (np.uint64(1) << bit_positions[name])) != 0
    return ~bad


def valid_variance_pixel_mask(mask: np.ndarray,
                              bit_positions: dict[str, int]) -> np.ndarray:
    """Select variance pixels excluding only unusable data-plane conditions."""
    return valid_pixel_mask(mask, bit_positions, INVALID_VARIANCE_MASK_PLANES)


def center_crop_or_pad(array: np.ndarray, target_shape: tuple[int, int],
                       pad_value: float = 0.0) -> tuple[np.ndarray, dict]:
    """Center-align a 2-D map without changing its pixel scale.

    Excess rows/columns are cropped evenly, with an odd extra pixel removed
    from the bottom/right. Missing rows/columns are padded evenly, with an odd
    extra pixel added to the bottom/right. This is the documented rule for
    matching products whose cutout dimensions differ by one pixel. The
    development audit does not need to apply it because it reduces each
    cutout independently to scalar summaries; callers that align a variance
    map to a rendered grid can call it explicitly and record this metadata.
    """
    source = np.asarray(array)
    if source.ndim != 2 or len(target_shape) != 2 or min(target_shape) < 1:
        raise ValueError("Array and target shape must both be 2-D with positive sizes.")
    sy, sx = source.shape
    ty, tx = (int(target_shape[0]), int(target_shape[1]))
    crop_top = max((sy - ty) // 2, 0)
    crop_left = max((sx - tx) // 2, 0)
    cropped = source[crop_top:crop_top + min(sy, ty),
                     crop_left:crop_left + min(sx, tx)]
    pad_y = max(ty - cropped.shape[0], 0)
    pad_x = max(tx - cropped.shape[1], 0)
    pad_top, pad_left = pad_y // 2, pad_x // 2
    pad_bottom, pad_right = pad_y - pad_top, pad_x - pad_left
    result = np.pad(cropped, ((pad_top, pad_bottom), (pad_left, pad_right)),
                    mode="constant", constant_values=pad_value)
    return result, {
        "source_shape_yx": [sy, sx],
        "target_shape_yx": [ty, tx],
        "crop_top_bottom": [crop_top, max(sy - ty - crop_top, 0)],
        "crop_left_right": [crop_left, max(sx - tx - crop_left, 0)],
        "pad_top_bottom": [pad_top, pad_bottom],
        "pad_left_right": [pad_left, pad_right],
        "pixel_scale_changed": False,
        "pad_value": float(pad_value),
    }


def summarize_hsc_noise(product: HSCImageProduct) -> dict:
    """Summarize valid-pixel variance and a robust blank-sky image scatter.

    A first-pass sky selection removes flagged pixels, then retains the central
    80% by absolute image value to reduce galaxy/arc contamination. The
    variance plane remains the preferred depth summary; the image scatter is
    an empirical cross-check, not a replacement model for every pixel.
    """
    variance_valid = valid_variance_pixel_mask(product.mask, product.mask_bit_positions)
    variance_valid &= np.isfinite(product.variance) & (product.variance > 0)
    if not np.any(variance_valid):
        raise ValueError("No finite positive variance remains after mask filtering.")
    v = product.variance[variance_valid].astype(np.float64)
    # Use a stricter mask for sky-image statistics, since object/bright-object
    # regions are not blank sky even when their variance pixels are usable.
    sky_valid = valid_pixel_mask(product.mask, product.mask_bit_positions)
    sky_valid &= variance_valid & np.isfinite(product.image)
    values = product.image[sky_valid].astype(np.float64)
    if values.size:
        # Robust blank-sky approximation: exclude the brightest 20% by |value|.
        keep = np.abs(values) <= np.quantile(np.abs(values), 0.80)
        sky = values[keep]
        med = float(np.median(sky))
        sky_sigma = float(1.4826 * np.median(np.abs(sky - med)))
        sky_count = int(sky.size)
    else:
        sky_sigma = None
        sky_count = 0
    corr_x, corr_y = estimate_blank_sky_neighbor_correlation(product)
    correlation_kernel, correlation_info = estimate_blank_sky_correlation_kernel(product)
    return {
        **product.metadata,
        "valid_variance_pixel_count": int(v.size),
        "variance_median_dn2": float(np.median(v)),
        "variance_p16_dn2": float(np.percentile(v, 16)),
        "variance_p84_dn2": float(np.percentile(v, 84)),
        "noise_sigma_median_dn": float(np.sqrt(np.median(v))),
        "blank_sky_candidate_count": sky_count,
        "blank_sky_mad_sigma_dn": sky_sigma,
        "blank_sky_neighbor_correlation_x": corr_x,
        "blank_sky_neighbor_correlation_y": corr_y,
        "blank_sky_correlation_kernel": correlation_kernel.tolist(),
        "blank_sky_correlation_kernel_radius_pixels": (correlation_kernel.shape[0] - 1) // 2,
        "blank_sky_correlation_fit": correlation_info,
        "mask_bits_decoded": product.mask_bit_positions,
        "blank_sky_mask_policy": sorted(DEFAULT_REJECT_MASK_PLANES),
        "variance_mask_policy": sorted(INVALID_VARIANCE_MASK_PLANES),
        "variance_scale_action": "recorded only; delivered VARIANCE plane used unchanged",
        "correlated_noise": "2-D empirical blank-sky correlation kernel",
    }


def estimate_blank_sky_neighbor_correlation(product: HSCImageProduct) -> tuple[float | None, float | None]:
    """Measure adjacent-pixel image correlations as a resampling diagnostic.

    This is not a full power-spectrum or covariance model. It provides a
    repeatable check for the correlation expected from resampled coadds.
    """
    valid = valid_pixel_mask(product.mask, product.mask_bit_positions)
    valid &= valid_variance_pixel_mask(product.mask, product.mask_bit_positions)
    valid &= np.isfinite(product.variance) & (product.variance > 0) & np.isfinite(product.image)
    values = np.asarray(product.image, dtype=np.float64)
    selected = np.abs(values[valid])
    if selected.size < 20:
        return None, None
    cutoff = float(np.quantile(selected, 0.80))
    sky = valid & (np.abs(values) <= cutoff)

    def correlation(first: np.ndarray, second: np.ndarray, pair_valid: np.ndarray) -> float | None:
        a, b = first[pair_valid], second[pair_valid]
        if a.size < 20 or np.std(a) == 0 or np.std(b) == 0:
            return None
        return float(np.corrcoef(a, b)[0, 1])

    corr_x = correlation(values[:, :-1], values[:, 1:], sky[:, :-1] & sky[:, 1:])
    corr_y = correlation(values[:-1, :], values[1:, :], sky[:-1, :] & sky[1:, :])
    return corr_x, corr_y


def estimate_blank_sky_correlation_kernel(
    product: HSCImageProduct, max_lag: int = 4
) -> tuple[np.ndarray, dict]:
    """Measure the 2-D correlation of variance-normalized blank-sky pixels.

    The returned odd-sized matrix stores correlations at shifts up to
    ``max_lag`` pixels in every direction. Bright pixels and unusable mask
    regions are skipped. Dividing by the square root of the variance map keeps
    spatial changes in noise strength from being mistaken for correlation.
    """
    if max_lag < 1:
        raise ValueError("Correlation measurement needs a positive maximum lag.")
    image = np.asarray(product.image, dtype=np.float64)
    variance = np.asarray(product.variance, dtype=np.float64)
    valid = valid_pixel_mask(product.mask, product.mask_bit_positions)
    valid &= valid_variance_pixel_mask(product.mask, product.mask_bit_positions)
    valid &= np.isfinite(image) & np.isfinite(variance) & (variance > 0)
    values = np.abs(image[valid])
    if values.size < 100:
        kernel = np.zeros((2 * max_lag + 1, 2 * max_lag + 1), dtype=np.float64)
        kernel[max_lag, max_lag] = 1.0
        return kernel, {
            "method": "identity kernel; too few pixels for a stable estimate",
            "max_lag_pixels": int(max_lag),
            "blank_sky_pixel_count": int(values.size),
            "minimum_pixels_required": 100,
        }
    cutoff = float(np.quantile(values, 0.80))
    sky = valid & (np.abs(image) <= cutoff)
    sky_values = image[sky]
    sky_median = float(np.median(sky_values))
    standardized = (image - sky_median) / np.sqrt(np.where(valid, variance, 1.0))

    size = 2 * max_lag + 1
    correlation = np.zeros((size, size), dtype=np.float64)
    pair_counts = np.zeros((size, size), dtype=np.int64)
    for dy in range(-max_lag, max_lag + 1):
        for dx in range(-max_lag, max_lag + 1):
            y0, y1 = max(0, -dy), min(image.shape[0], image.shape[0] - dy)
            x0, x1 = max(0, -dx), min(image.shape[1], image.shape[1] - dx)
            first = standardized[y0:y1, x0:x1]
            second = standardized[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
            pairs = sky[y0:y1, x0:x1] & sky[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
            a, b = first[pairs], second[pairs]
            iy, ix = dy + max_lag, dx + max_lag
            pair_counts[iy, ix] = a.size
            if a.size < 100:
                continue
            a = a - a.mean()
            b = b - b.mean()
            denom = float(np.sqrt(np.dot(a, a) * np.dot(b, b)))
            if denom > 0:
                correlation[iy, ix] = float(np.dot(a, b) / denom)
    correlation[max_lag, max_lag] = 1.0
    correlation = (correlation + correlation[::-1, ::-1]) / 2.0
    correlation[max_lag, max_lag] = 1.0
    return correlation, {
        "method": "pairwise correlation of variance-normalized blank-sky pixels",
        "max_lag_pixels": int(max_lag),
        "blank_sky_pixel_count": int(sky.sum()),
        "minimum_pairs_per_lag": 100,
        "pair_counts": pair_counts.tolist(),
    }


def add_gaussian_noise(
    simulated_image: np.ndarray,
    variance_map: np.ndarray,
    *,
    seed: int,
    variance_scale: float = 1.0,
    variance_source: str = "matched HSC development VARIANCE map",
    correlation_kernel: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Add one noise draw using a full variance map and measured correlation.

    The correlation kernel is measured from blank sky in the same HSC cutout.
    If no kernel is supplied, this low-level helper uses independent pixels;
    the development simulator always supplies the measured kernel.
    """
    image = np.asarray(simulated_image, dtype=np.float64)
    variance = np.asarray(variance_map, dtype=np.float64)
    if image.ndim != 2 or image.shape != variance.shape:
        raise ValueError(f"Image/variance shape mismatch: {image.shape} vs {variance.shape}")
    if not np.all(np.isfinite(image)):
        raise ValueError("Simulated image contains NaN or infinite values.")
    if not np.all(np.isfinite(variance)) or np.any(variance <= 0):
        raise ValueError("Variance must contain only finite positive values.")
    if not np.isfinite(variance_scale) or variance_scale <= 0:
        raise ValueError("An explicit variance scale must be finite and positive.")
    # A caller may request a scientifically justified scale. The default is 1;
    # the FITS header's variance_scale is intentionally not passed automatically.
    effective_variance = variance * float(variance_scale)
    rng = np.random.default_rng(seed)
    standard_noise, correlation_info = _draw_correlated_standard_noise(
        image.shape, correlation_kernel, rng
    )
    residual = standard_noise * np.sqrt(effective_variance)
    result = image + residual
    return result, {
        "model": "zero-mean Gaussian residuals with per-pixel HSC variance",
        "variance_source": variance_source,
        "image_unit": "DN/pixel",
        "variance_unit": "(DN/pixel)^2",
        "noise_sigma_unit": "DN/pixel",
        "variance_scale_applied": float(variance_scale),
        "seed": int(seed),
        "source_poisson_added": False,
        "correlation_model": correlation_info,
        "noise_draw_count": 1,
    }


def _draw_correlated_standard_noise(
    shape: tuple[int, int],
    correlation_kernel: np.ndarray | None,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict]:
    """Draw unit-variance Gaussian pixels with the measured local correlation.

    We make a power spectrum from the measured correlation matrix, clip tiny
    negative power caused by measurement noise, then filter white random pixels
    in Fourier space. Padding prevents opposite edges of the image from
    becoming neighbors through FFT wraparound.
    """
    if correlation_kernel is None:
        correlation_kernel = np.ones((1, 1), dtype=np.float64)
    corr = np.asarray(correlation_kernel, dtype=np.float64)
    if (corr.ndim != 2 or min(corr.shape) < 1
            or corr.shape[0] % 2 == 0 or corr.shape[1] % 2 == 0
            or not np.all(np.isfinite(corr))):
        raise ValueError("Correlation kernel must be a finite odd-sized 2-D array.")
    cy, cx = corr.shape[0] // 2, corr.shape[1] // 2
    if corr[cy, cx] <= 0:
        raise ValueError("Correlation kernel must have positive center value.")
    corr = corr / corr[cy, cx]
    # Enforce covariance symmetry before making its power spectrum.
    corr = (corr + corr[::-1, ::-1]) / 2.0
    radius = max(cy, cx)
    padded_shape = (shape[0] + 2 * radius, shape[1] + 2 * radius)
    covariance = np.zeros(padded_shape, dtype=np.float64)
    for iy in range(corr.shape[0]):
        for ix in range(corr.shape[1]):
            dy, dx = iy - cy, ix - cx
            covariance[dy % padded_shape[0], dx % padded_shape[1]] = corr[iy, ix]
    power = np.fft.fft2(covariance).real
    negative_power_fraction = float(np.mean(power < 0))
    power = np.maximum(power, 0.0)
    mean_power = float(power.mean())
    if not np.isfinite(mean_power) or mean_power <= 0:
        raise ValueError("Measured correlation kernel has no usable power.")
    power /= mean_power
    white = rng.normal(size=padded_shape)
    correlated = np.fft.ifft2(np.fft.fft2(white) * np.sqrt(power)).real
    centered = correlated[radius:radius + shape[0], radius:radius + shape[1]]
    return centered, {
        "method": "Fourier filtering from measured 2-D autocorrelation",
        "correlation_kernel_shape": list(corr.shape),
        "correlation_kernel": corr.tolist(),
        "negative_power_fraction_clipped": negative_power_fraction,
        "edge_wraparound_reduced_by_padding": True,
    }


def observe_simulated_scene(
    simulated_image: np.ndarray,
    psf_kernel: np.ndarray,
    variance_map: np.ndarray,
    *,
    pixel_scale_arcsec_per_pixel: float,
    psf_id: str | None,
    psf_file: str | Path | None,
    noise_seed: int,
    scene_parameters: dict,
    psf_is_placeholder: bool = False,
    psf_has_negative_values: bool = False,
    psf_kernel_sum_before_normalization: float | None = None,
    noise_variance_source: str = "matched HSC development VARIANCE map",
    noise_correlation_kernel: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Apply PSF then one noise draw and return a complete per-image record.

    This is the reusable Step 4 observation hook for a future simulator. It
    expects a clean synthetic image in DN/pixel, applies no effects to real
    HSC cutouts, and keeps the original scene-parameter dictionary untouched.
    """
    blurred, psf_info = observe_with_psf(
        simulated_image, psf_kernel,
        pixel_scale_arcsec_per_pixel=pixel_scale_arcsec_per_pixel,
        psf_id=psf_id, kernel_file=psf_file,
        source="synthetic_gaussian_placeholder" if psf_is_placeholder else "development_hsc_psf_kernel",
        is_placeholder=psf_is_placeholder,
        original_kernel_sum=psf_kernel_sum_before_normalization,
        allow_negative_kernel=psf_has_negative_values,
    )
    observed, noise_info = add_gaussian_noise(
        blurred, variance_map, seed=noise_seed,
        variance_source=noise_variance_source,
        correlation_kernel=noise_correlation_kernel,
    )
    return observed, {
        "scene_parameters": deepcopy(scene_parameters),
        "psf": asdict(psf_info),
        "noise": noise_info,
    }


def save_simulated_observation(image: np.ndarray, image_path: str | Path,
                               metadata: dict) -> None:
    """Save one synthetic observation array and its JSON sidecar."""
    image_path = Path(image_path)
    image_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(image_path, np.asarray(image))
    metadata_path = image_path.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, indent=2, default=str) + "\n")


def generate_lenstronomy_observation_demo(
    noise_records: list[dict],
    *,
    psf_records: list | None = None,
    output_dir: str | Path = "outputs",
    sampler_seed: int = 20261102,
) -> list[dict]:
    """Render an SIS scene with four real, paired HSC PSF/noise conditions.

    Each PSF is paired with the variance map and noise-correlation kernel from
    the same development cutout. The lens scene stays fixed across outputs.
    """
    from step_5a_psf_sampler import DevelopmentPSFSampler, load_development_psfs
    from step_5b_noise_sampler import (
        DevelopmentNoiseSampler,
        sample_paired_psf_noise_condition,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    components, scene_parameters = render_lenstronomy_sis_scene()
    np.save(output_dir / "step4_lenstronomy_foreground.npy", components["foreground"])
    np.save(output_dir / "step4_lenstronomy_lensed_source.npy", components["lensed_source"])
    np.save(output_dir / "step4_lenstronomy_clean_scene.npy", components["scene"])

    sampler = DevelopmentNoiseSampler(noise_records, seed=sampler_seed)
    if psf_records is None:
        psf_records = load_development_psfs(
            "psf development", "development only final part 4 C.csv"
        )
    psf_sampler = DevelopmentPSFSampler(psf_records, seed=sampler_seed + 1)
    pixel_scale = float(scene_parameters["pixel_scale_arcsec_per_pixel"])
    outputs = []
    if not psf_records:
        raise ValueError("No measured development PSF kernels were found.")
    # Use matched rows so the image blur and noise come from one real HSC
    # observing location. Four draws give four different realistic conditions.
    for index in range(1, 5):
        noise_condition, psf_record = sample_paired_psf_noise_condition(
            sampler, psf_sampler
        )
        variance, variance_info = sampler.variance_map_with_metadata(
            noise_condition,
            components["scene"].shape,
            target_pixel_scale_arcsec_per_pixel=pixel_scale,
        )
        observed, metadata = observe_simulated_scene(
            components["scene"],
            psf_record.kernel,
            variance,
            pixel_scale_arcsec_per_pixel=pixel_scale,
            psf_id=psf_record.psf_id,
            psf_file=psf_record.path,
            noise_seed=sampler_seed + 100 + index,
            scene_parameters=scene_parameters,
            psf_is_placeholder=False,
            psf_has_negative_values=bool(psf_record.negative_pixel_count),
            psf_kernel_sum_before_normalization=psf_record.normalization_sum_before,
            noise_variance_source=(
                f"Full VARIANCE map from {noise_condition['object_id']} "
                f"({noise_condition['filter']}-band)"
            ),
            noise_correlation_kernel=np.asarray(
                noise_condition["correlation_kernel"], dtype=np.float64
            ),
        )
        metadata["sampled_development_noise_condition"] = noise_condition
        metadata["sampled_development_psf"] = {
            "manifest_row": psf_record.manifest_row,
            "object_id": psf_record.object_id,
            "psf_id": psf_record.psf_id,
            "file": psf_record.path,
            "measured_equivalent_fwhm_arcsec": psf_record.fwhm_arcsec,
            "negative_pixel_count_preserved": psf_record.negative_pixel_count,
            "negative_flux_fraction_preserved": psf_record.negative_flux_fraction,
            "normalization_sum_before": psf_record.normalization_sum_before,
        }
        metadata["noise"]["variance_map"] = variance_info
        metadata["demo_notice"] = (
            "Lenstronomy SIS lens with a measured local HSC PSF, full HSC "
            "variance map, and matched measured noise-correlation kernel."
        )
        save_simulated_observation(
            observed,
            output_dir / f"step4_lenstronomy_observation_{index}.npy",
            metadata,
        )
        outputs.append(metadata)
    return outputs


def audit_directory(fits_dir: str | Path, manifest_path: str | Path,
                    output_json: str | Path = "outputs/hsc_development_audit.json") -> list[dict]:
    """Audit each FITS cutout, matching the numeric filename prefix to row order.

    The attached folder's numeric prefix is a one-based serial with a leading
    placeholder slot: ``2-...fits`` maps to manifest CSV row 1, ``24-...fits``
    maps to row 23, and so on. This mapping is coordinate-checked with WCS so
    an indexing mistake cannot silently change the assigned object/class.
    """
    import csv
    from astropy.io import fits

    with Path(manifest_path).open(newline="") as manifest_file:
        rows = list(csv.DictReader(manifest_file))
    summary: list[dict] = []
    for file in sorted(Path(fits_dir).glob("*.fits"),
                       key=lambda p: int(p.name.split("-", 1)[0])):
        try:
            serial = int(file.name.split("-", 1)[0])
            ordinal = serial - 1
            if ordinal < 1 or ordinal > len(rows):
                raise ValueError(f"serial {serial} is outside the manifest row mapping")
            manifest_row = rows[ordinal - 1]
        except (ValueError, IndexError):
            raise ValueError(f"Cannot map cutout filename to manifest row: {file.name}")
        if manifest_row["split"] != "development" or manifest_row["eligibility_status"] != "eligible":
            raise ValueError(f"Non-development/ineligible object found: {manifest_row['object_id']}")
        product = load_hsc_image_product(file)
        # Verify that the manifest coordinate falls inside this image. WCS is
        # needed because the header CD values are tangent-plane coordinates;
        # simply multiplying them by pixels is inaccurate away from Dec=0.
        with fits.open(file, memmap=False) as hdus:
            image_hdu = next(h for h in hdus if _extension_label(h) == "IMAGE")
            from astropy.wcs import WCS
            wcs = WCS(image_hdu.header)
            center_ra, center_dec = wcs.pixel_to_world_values(
                (product.image.shape[1] - 1) / 2.0,
                (product.image.shape[0] - 1) / 2.0,
            )
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        separation = SkyCoord(center_ra * u.deg, center_dec * u.deg).separation(
            SkyCoord(float(manifest_row["ra_deg"]) * u.deg,
                     float(manifest_row["dec_deg"]) * u.deg)
        ).arcsec
        pixel_scale = product.metadata["pixel_scale_arcsec_per_pixel"]
        if pixel_scale is None:
            raise ValueError(f"No usable WCS pixel scale in {file.name}")
        half_diagonal_arcsec = np.hypot(*product.image.shape) * float(pixel_scale) / 2.0
        if separation > half_diagonal_arcsec:
            raise ValueError(
                f"WCS/manifest mismatch for {file.name} -> row {ordinal} "
                f"({manifest_row['object_id']}): center separation "
                f"{separation:.2f} arcsec exceeds cutout half-diagonal "
                f"{half_diagonal_arcsec:.2f} arcsec."
            )
        record = summarize_hsc_noise(product)
        record.update({"manifest_row": ordinal, "object_id": manifest_row["object_id"],
                       "object_category": manifest_row["object_category"],
                       "manifest_wcs_center_separation_arcsec": float(separation)})
        summary.append(record)
    output = Path(output_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, default=str) + "\n")
    # Preserve the exact coverage gap so users can see which manifest objects
    # still need FITS cutouts instead of mistaking this subset for all 123.
    found_rows = {int(record["manifest_row"]) for record in summary}
    missing_rows = [i for i in range(1, len(rows) + 1) if i not in found_rows]
    coverage = {
        "manifest_path": str(manifest_path),
        "eligible_development_objects_in_manifest": len(rows),
        "cutouts_read": len(summary),
        "missing_manifest_rows": [
            {"manifest_row": i, "object_id": rows[i - 1]["object_id"],
             "object_category": rows[i - 1]["object_category"]}
            for i in missing_rows
        ],
        "filters_present": sorted({record["filter"] for record in summary}),
        "image_shapes_yx": sorted({tuple(record["image_shape_yx"]) for record in summary}),
        "data_split_used": "development only",
    }
    output.with_name("development_cutout_coverage.json").write_text(
        json.dumps(coverage, indent=2) + "\n"
    )
    return summary


if __name__ == "__main__":
    records = audit_directory("development actual cutouts",
                              "development only final part 4 C.csv")
    print(f"Audited {len(records)} development cutouts.")
    from step_5a_psf_sampler import load_development_psfs
    psfs = load_development_psfs(
        "psf development", "development only final part 4 C.csv"
    )
    print(f"Loaded {len(psfs)} measured development PSFs.")
    demo_metadata = generate_lenstronomy_observation_demo(records, psf_records=psfs)
    print(f"Rendered {len(demo_metadata)} versions of one Lenstronomy SIS scene.")
    print("Saved clean lens components and observed images in outputs/.")
