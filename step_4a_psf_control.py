"""Step 4A: apply configurable PSFs to *simulated* images.

This module includes a small Lenstronomy renderer for an SIS lens, an
elliptical Sérsic foreground galaxy, and an elliptical Sérsic background
galaxy. It renders the source as gravitationally bent arcs. Pass its simulated
scene (foreground + lensed source, in DN/pixel) to ``observe_with_psf``.
Never pass an HSC cutout: HSC cutouts already contain their observational PSF.

Measured HSC PDR3 PSF kernels are in ``psf development/``. Each kernel is
matched to its cutout by sky coordinates, normalized to sum to one, and saved
with its filename and measured width in the output metadata.

Beginner quick start (from the VS Code terminal):
    python -m pip install -r requirements.txt
    python step_4a_psf_control.py

The main block renders the same Lenstronomy scene with measured HSC PSF kernels
from ``psf development/`` and saves the outputs with their settings.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable
import json

import numpy as np


@dataclass(frozen=True)
class PSFDescription:
    """Metadata that travels with every simulated rendering."""

    source: str
    psf_id: str | None
    kernel_file: str | None
    fwhm_arcsec: float | None
    pixel_scale_arcsec_per_pixel: float
    normalization_sum_before: float
    kernel_shape: tuple[int, int]
    is_placeholder: bool = False


def normalize_psf_kernel(
    kernel: np.ndarray, *, allow_negative: bool = False
) -> tuple[np.ndarray, float]:
    """Validate a 2-D PSF and return a unit-sum, float64 kernel.

    Normalizing is appropriate for small floating point rounding differences.
    By default negative values are rejected. Some measured HSC models contain
    negative interpolation values, so that loader may allow them while still
    requiring a finite positive total flux.
    """
    result = np.asarray(kernel, dtype=np.float64)
    if result.ndim != 2 or min(result.shape) < 1:
        raise ValueError("A PSF kernel must be a non-empty 2-D array.")
    if not np.all(np.isfinite(result)):
        raise ValueError("PSF kernel contains NaN or infinite values.")
    if np.any(result < 0) and not allow_negative:
        raise ValueError("PSF kernel has negative pixels; inspect the model first.")
    total = float(result.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError("PSF kernel must have a finite positive sum.")
    return result / total, total


def gaussian_psf_placeholder(
    fwhm_arcsec: float,
    pixel_scale_arcsec_per_pixel: float,
    size: int = 25,
) -> np.ndarray:
    """Create an explicitly synthetic Gaussian kernel for software checks.

    This helper is not a measurement of HSC seeing. Use actual HSC PSF Picker
    kernels for science runs.
    """
    if fwhm_arcsec <= 0 or pixel_scale_arcsec_per_pixel <= 0:
        raise ValueError("FWHM and pixel scale must be positive.")
    if size < 3 or size % 2 == 0:
        raise ValueError("Kernel size must be an odd integer of at least 3.")
    fwhm_pixels = fwhm_arcsec / pixel_scale_arcsec_per_pixel
    sigma_pixels = fwhm_pixels / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    axis = np.arange(size, dtype=np.float64) - size // 2
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma_pixels**2))
    return normalize_psf_kernel(kernel)[0]


def estimate_kernel_fwhm_arcsec(
    kernel: np.ndarray, pixel_scale_arcsec_per_pixel: float, *,
    allow_negative_kernel: bool = False,
) -> float:
    """Return equivalent circular FWHM from a kernel's second moments.

    For anisotropic real PSFs this is a compact summary, not a full shape
    description. The kernel itself must also be kept with the rendering.
    """
    normalized, _ = normalize_psf_kernel(kernel, allow_negative=allow_negative_kernel)
    if pixel_scale_arcsec_per_pixel <= 0:
        raise ValueError("Pixel scale must be positive.")
    y, x = np.indices(normalized.shape, dtype=np.float64)
    x0 = float((normalized * x).sum())
    y0 = float((normalized * y).sum())
    xx = float((normalized * (x - x0) ** 2).sum())
    yy = float((normalized * (y - y0) ** 2).sum())
    sigma_equiv = np.sqrt((xx + yy) / 2.0)
    return float(2.0 * np.sqrt(2.0 * np.log(2.0)) * sigma_equiv * pixel_scale_arcsec_per_pixel)


def convolve_same(
    image: np.ndarray, kernel: np.ndarray, *, allow_negative_kernel: bool = False
) -> np.ndarray:
    """Convolve a 2-D image with zero-padded boundaries, preserving its shape.

    The Fourier transform makes this usable for real HSC PSF kernels without
    adding a SciPy dependency. Zero padding means flux at the image border can
    leave the displayed field, which is the expected finite-cutout behavior.
    """
    image = np.asarray(image, dtype=np.float64)
    kernel, _ = normalize_psf_kernel(kernel, allow_negative=allow_negative_kernel)
    if image.ndim != 2 or not np.all(np.isfinite(image)):
        raise ValueError("Simulated image must be a finite 2-D array.")
    # Full convolution dimensions; the kernel is centered before cropping.
    full_shape = (image.shape[0] + kernel.shape[0] - 1,
                  image.shape[1] + kernel.shape[1] - 1)
    transformed = (np.fft.rfftn(image, full_shape, axes=(0, 1)) *
                   np.fft.rfftn(kernel, full_shape, axes=(0, 1)))
    full = np.fft.irfftn(transformed, full_shape, axes=(0, 1))
    y0, x0 = (kernel.shape[0] - 1) // 2, (kernel.shape[1] - 1) // 2
    return full[y0:y0 + image.shape[0], x0:x0 + image.shape[1]]


def observe_with_psf(
    simulated_image: np.ndarray,
    psf: np.ndarray | Callable[[], np.ndarray],
    *,
    pixel_scale_arcsec_per_pixel: float,
    psf_id: str | None = None,
    kernel_file: str | Path | None = None,
    source: str = "measured_hsc_psf_kernel",
    is_placeholder: bool = False,
    original_kernel_sum: float | None = None,
    allow_negative_kernel: bool = False,
) -> tuple[np.ndarray, PSFDescription]:
    """Apply a PSF model to a simulated image and return the audit metadata."""
    kernel = psf() if callable(psf) else psf
    kernel, observed_sum = normalize_psf_kernel(
        kernel, allow_negative=allow_negative_kernel
    )
    # A sampler may already have normalized this kernel. Let it pass along the
    # original FITS kernel sum so the audit record still captures that check.
    before = observed_sum if original_kernel_sum is None else float(original_kernel_sum)
    image = np.asarray(simulated_image, dtype=np.float64)
    observed = convolve_same(image, kernel, allow_negative_kernel=allow_negative_kernel)
    description = PSFDescription(
        source=source,
        psf_id=psf_id,
        kernel_file=str(kernel_file) if kernel_file is not None else None,
        fwhm_arcsec=estimate_kernel_fwhm_arcsec(
            kernel, pixel_scale_arcsec_per_pixel,
            allow_negative_kernel=allow_negative_kernel,
        ),
        pixel_scale_arcsec_per_pixel=float(pixel_scale_arcsec_per_pixel),
        normalization_sum_before=before,
        kernel_shape=tuple(int(v) for v in kernel.shape),
        is_placeholder=is_placeholder,
    )
    return observed, description


def save_observation_metadata(path: str | Path, *, scene_parameters: dict,
                              psf_description: PSFDescription,
                              extra: dict | None = None) -> None:
    """Save scene and PSF settings alongside a simulated image."""
    payload = {"scene_parameters": scene_parameters,
               "psf": asdict(psf_description),
               "extra": extra or {}}
    Path(path).write_text(json.dumps(payload, indent=2, default=str) + "\n")


def render_lenstronomy_sis_scene(
    *,
    num_pixels: int = 96,
    pixel_scale_arcsec_per_pixel: float = 0.168,
    supersampling_factor: int = 3,
    magnitude_zero_point_mag_per_dn: float = 27.0,
    lens_magnitude: float = 21.5,
    source_magnitude: float = 24.0,
    foreground_to_arc_flux_ratio: float | None = None,
    einstein_radius_arcsec: float = 0.70,
    source_position_arcsec: tuple[float, float] = (0.16, 0.04),
) -> tuple[dict[str, np.ndarray], dict]:
    """Render one detailed, reproducible SIS strong-lens scene with Lenstronomy.

    The light profiles use HSC's image zero point to set total fluxes directly
    in DN, without inventing a camera gain. The noise and telescope blur are
    added later by the Step 4 observation functions.

    Returns separate foreground and lensed-source arrays plus their sum. All
    arrays have shape ``(num_pixels, num_pixels)`` and units DN/pixel.

    If ``foreground_to_arc_flux_ratio`` is provided, it sets the foreground
    light's total flux divided by the lensed source's total flux inside this
    finite image stamp. This is an explicit simulator control, not a ratio
    measured from HSC cutouts (where the components are not separated).
    """
    if num_pixels < 8 or supersampling_factor < 1:
        raise ValueError("Image size must be >= 8 pixels and supersampling >= 1.")
    if pixel_scale_arcsec_per_pixel <= 0 or magnitude_zero_point_mag_per_dn <= 0:
        raise ValueError("Pixel scale and magnitude zero point must be positive.")
    if einstein_radius_arcsec <= 0 or lens_magnitude <= 0 or source_magnitude <= 0:
        raise ValueError("Einstein radius and example magnitudes must be positive.")

    # Import locally so the PSF-kernel utilities remain usable even when a
    # user has not installed the optional detailed lens simulator.
    from lenstronomy.Data.imaging_data import ImageData
    from lenstronomy.Data.psf import PSF
    from lenstronomy.ImSim.image_model import ImageModel
    from lenstronomy.LensModel.lens_model import LensModel
    from lenstronomy.LightModel.light_model import LightModel

    # The image grid is centered on the lens. The negative x scale follows the
    # usual astronomical direction where RA decreases as image x increases.
    transform = np.array([
        [-pixel_scale_arcsec_per_pixel, 0.0],
        [0.0, pixel_scale_arcsec_per_pixel],
    ])
    half_width = (num_pixels - 1) * pixel_scale_arcsec_per_pixel / 2.0
    data = ImageData(
        image_data=np.zeros((num_pixels, num_pixels), dtype=np.float64),
        transform_pix2angle=transform,
        ra_at_xy_0=half_width,
        dec_at_xy_0=-half_width,
    )

    # SIS bends the background source light. The foreground galaxy is a
    # separate light model, so changing PSF/noise never changes lens geometry.
    lens_model = LensModel(lens_model_list=["SIS"])
    source_light = LightModel(light_model_list=["SERSIC_ELLIPSE"])
    foreground_light = LightModel(light_model_list=["SERSIC_ELLIPSE"])
    image_model = ImageModel(
        data,
        PSF(psf_type="NONE"),
        lens_model_class=lens_model,
        source_model_class=source_light,
        lens_light_model_class=foreground_light,
        kwargs_numerics={
            "supersampling_factor": supersampling_factor,
            "supersampling_convolution": False,
        },
    )

    # Sérsic shapes are given independently from brightness. We render unit
    # amplitude first, then set each component's pixel sum from the HSC zero
    # point. This avoids needing an unknown detector gain.
    foreground_shape = {
        "R_sersic": 0.70,
        "n_sersic": 4.0,
        "center_x": 0.0,
        "center_y": 0.0,
        "e1": 0.10,
        "e2": -0.03,
    }
    source_shape = {
        "R_sersic": 0.12,
        "n_sersic": 1.0,
        "center_x": float(source_position_arcsec[0]),
        "center_y": float(source_position_arcsec[1]),
        "e1": 0.10,
        "e2": 0.05,
    }

    foreground_kwargs = [{**foreground_shape, "amp": 1.0}]
    source_kwargs = [{**source_shape, "amp": 1.0}]
    lens_kwargs = [{
        "theta_E": float(einstein_radius_arcsec),
        "center_x": 0.0,
        "center_y": 0.0,
    }]

    # Ask Lenstronomy for unit-amplitude components first. The source image is
    # rendered both with and without the lens so its unlensed flux can be set
    # from its magnitude while keeping the SIS magnification physical.
    foreground_unit = image_model.image(
        kwargs_lens=lens_kwargs,
        kwargs_source=source_kwargs,
        kwargs_lens_light=foreground_kwargs,
        unconvolved=True,
        source_add=False,
    )
    lensed_source_unit = image_model.image(
        kwargs_lens=lens_kwargs,
        kwargs_source=source_kwargs,
        kwargs_lens_light=foreground_kwargs,
        unconvolved=True,
        lens_light_add=False,
    )
    no_lens_model = ImageModel(
        data,
        PSF(psf_type="NONE"),
        lens_model_class=None,
        source_model_class=source_light,
        lens_light_model_class=foreground_light,
        kwargs_numerics={
            "supersampling_factor": supersampling_factor,
            "supersampling_convolution": False,
        },
    )
    unlensed_source_unit = no_lens_model.image(
        kwargs_source=source_kwargs,
        kwargs_lens_light=foreground_kwargs,
        unconvolved=True,
        lens_light_add=False,
    )

    foreground_flux_dn = 10.0 ** (0.4 * (magnitude_zero_point_mag_per_dn - lens_magnitude))
    source_flux_dn = 10.0 ** (0.4 * (magnitude_zero_point_mag_per_dn - source_magnitude))
    foreground_unit_sum = float(np.sum(foreground_unit))
    unlensed_source_unit_sum = float(np.sum(unlensed_source_unit))
    if foreground_unit_sum <= 0 or unlensed_source_unit_sum <= 0:
        raise RuntimeError("Lenstronomy returned an empty light profile.")
    lensed_source = lensed_source_unit * (source_flux_dn / unlensed_source_unit_sum)
    # An explicit ratio is useful for controlled experiments: keep the lens
    # and source geometry fixed, then scale only the foreground light. The
    # source flux is the lensed source flux actually inside this finite stamp.
    if foreground_to_arc_flux_ratio is not None:
        if not np.isfinite(foreground_to_arc_flux_ratio) or foreground_to_arc_flux_ratio <= 0:
            raise ValueError("Foreground-to-arc flux ratio must be finite and positive.")
        foreground_flux_dn = float(foreground_to_arc_flux_ratio) * float(np.sum(lensed_source))
    foreground = foreground_unit * (foreground_flux_dn / foreground_unit_sum)
    scene = foreground + lensed_source
    parameters = {
        "renderer": "Lenstronomy",
        "mass_model": "SIS",
        "einstein_radius_arcsec": float(einstein_radius_arcsec),
        "lens_center_arcsec": [0.0, 0.0],
        "source_position_arcsec": [float(v) for v in source_position_arcsec],
        "foreground_light_model": "SERSIC_ELLIPSE",
        "foreground_magnitude_input_before_contrast_override": float(lens_magnitude),
        "foreground_magnitude_effective_in_stamp": float(
            magnitude_zero_point_mag_per_dn - 2.5 * np.log10(float(np.sum(foreground)))
        ),
        "foreground_to_arc_flux_ratio_requested": (
            float(foreground_to_arc_flux_ratio)
            if foreground_to_arc_flux_ratio is not None else None
        ),
        "foreground_to_arc_flux_ratio_in_stamp": float(
            np.sum(foreground) / np.sum(lensed_source)
        ),
        "foreground_to_arc_ratio_definition": (
            "sum(foreground DN in finite stamp) / sum(lensed source DN in finite stamp)"
        ),
        "foreground_effective_radius_arcsec": foreground_shape["R_sersic"],
        "foreground_sersic_index": foreground_shape["n_sersic"],
        "foreground_ellipticity_e1": foreground_shape["e1"],
        "foreground_ellipticity_e2": foreground_shape["e2"],
        "source_light_model": "SERSIC_ELLIPSE",
        "source_magnitude_before_lensing": float(source_magnitude),
        "source_intrinsic_flux_dn_in_cutout": float(source_flux_dn),
        "source_lensed_flux_dn_in_cutout": float(np.sum(lensed_source)),
        "lens_magnification_in_cutout": float(np.sum(lensed_source) / source_flux_dn),
        "source_effective_radius_arcsec": source_shape["R_sersic"],
        "source_sersic_index": source_shape["n_sersic"],
        "source_ellipticity_e1": source_shape["e1"],
        "source_ellipticity_e2": source_shape["e2"],
        "image_shape_yx": [int(num_pixels), int(num_pixels)],
        "pixel_scale_arcsec_per_pixel": float(pixel_scale_arcsec_per_pixel),
        "supersampling_factor": int(supersampling_factor),
        "magnitude_zero_point_mag_per_dn": float(magnitude_zero_point_mag_per_dn),
        "brightness_unit": "DN/pixel",
        "magnitude_flux_definition": (
            "Flux is normalized inside this finite rendered cutout; light outside the cutout is not included."
        ),
    }
    return {
        "foreground": np.asarray(foreground, dtype=np.float64),
        "lensed_source": np.asarray(lensed_source, dtype=np.float64),
        "scene": np.asarray(scene, dtype=np.float64),
    }, parameters


if __name__ == "__main__":
    # Keep the source and lens the same while drawing two real PSF kernels.
    from step_5a_psf_sampler import load_development_psfs

    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    components, scene_parameters = render_lenstronomy_sis_scene()
    np.save(output_dir / "step4a_lenstronomy_foreground.npy", components["foreground"])
    np.save(output_dir / "step4a_lenstronomy_lensed_source.npy", components["lensed_source"])
    np.save(output_dir / "step4a_lenstronomy_clean_scene.npy", components["scene"])
    records = load_development_psfs(
        "psf development", "development only final part 4 C.csv"
    )
    if len(records) < 2:
        raise ValueError("Step 4A needs at least two measured HSC PSF kernels.")
    # Select without replacement so the two saved examples always use
    # different measured blur patterns.
    selected = np.random.default_rng(20261101).choice(len(records), size=2, replace=False)
    scale = float(scene_parameters["pixel_scale_arcsec_per_pixel"])
    for index, record_index in enumerate(selected, start=1):
        psf_record = records[int(record_index)]
        rendered, metadata = observe_with_psf(
            components["scene"], psf_record.kernel,
            pixel_scale_arcsec_per_pixel=scale,
            psf_id=psf_record.psf_id,
            kernel_file=psf_record.path,
            source="development_hsc_psf_kernel",
            original_kernel_sum=psf_record.normalization_sum_before,
            allow_negative_kernel=bool(psf_record.negative_pixel_count),
        )
        np.save(output_dir / f"step4a_hsc_psf_render_{index}.npy", rendered)
        save_observation_metadata(
            output_dir / f"step4a_hsc_psf_render_{index}.json",
            scene_parameters=scene_parameters, psf_description=metadata,
            extra={
                "manifest_row": psf_record.manifest_row,
                "object_id": psf_record.object_id,
                "measured_equivalent_fwhm_arcsec": psf_record.fwhm_arcsec,
                "negative_pixel_count_preserved": psf_record.negative_pixel_count,
                "negative_flux_fraction_preserved": psf_record.negative_flux_fraction,
                "notice": "Measured local HSC PSF model; not a Gaussian placeholder.",
            },
        )
    print(f"Rendered one SIS scene with {len(records)} available HSC PSFs.")
