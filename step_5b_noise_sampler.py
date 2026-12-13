"""Step 5B: estimate and sample HSC development noise/depth conditions.

Only eligible development cutouts are read from the frozen manifest. Each draw
selects a real cutout's full variance map and its measured 2-D blank-sky noise
correlation. Lenses and non-lenses share this observing-condition pool.
PSF/noise pairing uses the shared manifest row when measured PSFs are present.

Run ``python step_5b_noise_sampler.py`` to make the audit JSON and a plot.
The plot summarizes measured variance levels. The simulator uses full maps
and correlation kernels, not only the plotted medians.
"""

from __future__ import annotations

from pathlib import Path
import csv
import json

import numpy as np

from step_4b_noise_control import audit_directory


def _get_pyplot():
    """Load plotting only when needed, using a safe file-output backend."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


class DevelopmentNoiseSampler:
    """Sample real development cutouts and load their full noise maps."""

    def __init__(self, records: list[dict], seed: int = 20261102):
        if not records:
            raise ValueError("Noise sampler needs at least one measured development cutout.")
        self.records = records
        self.seed = int(seed)  # separate from split (20261027) and training seeds
        self.rng = np.random.default_rng(self.seed)

    def sample(self, manifest_row: int | None = None) -> dict:
        """Draw a condition for either class, optionally paired to a PSF row."""
        if manifest_row is None:
            row = self.records[int(self.rng.integers(0, len(self.records)))]
        else:
            matches = [record for record in self.records
                       if int(record["manifest_row"]) == int(manifest_row)]
            if not matches:
                raise KeyError(f"No noise measurement for development row {manifest_row}.")
            row = matches[int(self.rng.integers(0, len(matches)))]
        return {
            "manifest_row": row["manifest_row"],
            "object_id": row["object_id"],
            "filter": row["filter"],
            "variance_median_dn2": row["variance_median_dn2"],
            "variance_p16_dn2": row["variance_p16_dn2"],
            "variance_p84_dn2": row["variance_p84_dn2"],
            "noise_sigma_median_dn": row["noise_sigma_median_dn"],
            "variance_fits_file": row["file"],
            "correlation_kernel": row["blank_sky_correlation_kernel"],
            "correlation_kernel_radius_pixels": row["blank_sky_correlation_kernel_radius_pixels"],
            "seed": self.seed,
            "sampling_unit": "development cutout; applied identically to both classes",
            "correlation_model": "measured 2-D blank-sky kernel from this cutout",
        }

    def variance_map_with_metadata(
        self,
        sample: dict,
        shape: tuple[int, int],
        *,
        target_pixel_scale_arcsec_per_pixel: float | None = None,
    ) -> tuple[np.ndarray, dict]:
        """Load and center-crop the selected real 2-D HSC variance map.

        Invalid variance pixels are filled from their nearest usable neighbor;
        their count and the crop/pad operation are saved for audit.
        """
        from scipy.ndimage import distance_transform_edt
        from step_4b_noise_control import (
            center_crop_or_pad,
            load_hsc_image_product,
            valid_variance_pixel_mask,
        )

        path = sample.get("variance_fits_file")
        if not path:
            raise ValueError("This sample has no source FITS file for a full variance map.")
        product = load_hsc_image_product(path)
        source_scale = product.metadata.get("pixel_scale_arcsec_per_pixel")
        if target_pixel_scale_arcsec_per_pixel is not None:
            if source_scale is None or not np.isclose(
                source_scale, target_pixel_scale_arcsec_per_pixel, rtol=0, atol=1e-5
            ):
                raise ValueError(
                    "HSC variance map pixel scale does not match the simulated image: "
                    f"{source_scale} vs {target_pixel_scale_arcsec_per_pixel} arcsec/pixel."
                )

        variance = np.asarray(product.variance, dtype=np.float64)
        valid = valid_variance_pixel_mask(product.mask, product.mask_bit_positions)
        valid &= np.isfinite(variance) & (variance > 0)
        if not np.any(valid):
            raise ValueError(f"{path}: no usable variance pixels are available.")
        repaired_count = int(np.count_nonzero(~valid))
        if repaired_count:
            nearest = distance_transform_edt(
                ~valid, return_distances=False, return_indices=True
            )
            nearest_values = variance[tuple(nearest)]
            variance = variance.copy()
            variance[~valid] = nearest_values[~valid]

        fill_value = float(np.median(variance[valid]))
        cropped, crop_info = center_crop_or_pad(variance, shape, pad_value=fill_value)
        if not np.all(np.isfinite(cropped)) or np.any(cropped <= 0):
            raise ValueError(f"{path}: matched variance map contains invalid values.")
        return cropped, {
            "source_fits_file": str(path),
            "source_pixel_scale_arcsec_per_pixel": source_scale,
            "target_pixel_scale_arcsec_per_pixel": target_pixel_scale_arcsec_per_pixel,
            "variance_map_crop_or_pad": crop_info,
            "invalid_source_variance_pixels_filled": repaired_count,
            "invalid_pixel_fill_method": "nearest usable variance pixel",
            "variance_scale_header_unapplied": product.metadata.get(
                "variance_scale_header_unapplied"
            ),
            "variance_scale_applied": 1.0,
        }

    def variance_map(self, sample: dict, shape: tuple[int, int], **kwargs) -> np.ndarray:
        """Return the full spatial variance map for this sampled cutout."""
        return self.variance_map_with_metadata(sample, shape, **kwargs)[0]


def sample_paired_psf_noise_condition(noise_sampler: DevelopmentNoiseSampler,
                                      psf_sampler, ) -> tuple[dict, object]:
    """Draw a real PSF and full variance/correlation data from the same cutout."""
    noise_rows = {int(row["manifest_row"]) for row in noise_sampler.records}
    psf_rows = {int(row.manifest_row) for row in psf_sampler.records}
    shared_rows = sorted(noise_rows & psf_rows)
    if not shared_rows:
        raise ValueError("No shared development rows are available for paired PSF/noise sampling.")
    row = shared_rows[int(noise_sampler.rng.integers(0, len(shared_rows)))]
    return noise_sampler.sample(manifest_row=row), psf_sampler.sample_for_manifest_row(row)


def plot_noise_comparison(measured: list[dict], sampled: list[dict], output_path: str | Path) -> None:
    """Compare measured and sampled variance and sigma distributions."""
    plt = _get_pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].hist([r["variance_median_dn2"] for r in measured], bins="auto",
                 alpha=0.6, label="Development measurements")
    axes[0].hist([r["variance_median_dn2"] for r in sampled], bins="auto",
                 alpha=0.6, label="Sampler draws")
    axes[0].set_xlabel("Median pixel variance ((DN/pixel)²)")
    axes[0].set_ylabel("Count")
    axes[0].legend()
    axes[1].hist([r["noise_sigma_median_dn"] for r in measured], bins="auto",
                 alpha=0.6, label="Development measurements")
    axes[1].hist([r["noise_sigma_median_dn"] for r in sampled], bins="auto",
                 alpha=0.6, label="Sampler draws")
    axes[1].set_xlabel("Median pixel noise sigma (DN/pixel)")
    axes[1].set_ylabel("Count")
    axes[1].legend()
    fig.suptitle("Step 5B: HSC development noise/depth distribution")
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def run_development_sampler(fits_dir: str | Path = "development actual cutouts",
                            manifest_path: str | Path = "development only final part 4 C.csv",
                            output_dir: str | Path = "outputs",
                            seed: int = 20261102) -> tuple[list[dict], list[dict]]:
    """Create a per-cutout measurement CSV and a reproducible draw comparison."""
    output_dir = Path(output_dir)
    records = audit_directory(fits_dir, manifest_path,
                              output_dir / "hsc_development_audit.json")
    sampler = DevelopmentNoiseSampler(records, seed=seed)
    # Keep a readable table of the scalar measurements. The full correlation
    # matrices and pair counts remain in hsc_development_audit.json.
    measurement_columns = [
        "manifest_row", "object_id", "object_category", "filter", "file",
        "variance_median_dn2", "variance_p16_dn2", "variance_p84_dn2",
        "noise_sigma_median_dn", "blank_sky_mad_sigma_dn",
        "blank_sky_neighbor_correlation_x", "blank_sky_neighbor_correlation_y",
        "blank_sky_correlation_kernel_radius_pixels",
    ]
    with (output_dir / "step5b_hsc_noise_measurements.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=measurement_columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    samples = [sampler.sample() for _ in range(1000)]
    with (output_dir / "step5b_noise_samples.json").open("w") as f:
        json.dump({"sampler_seed": sampler.seed, "samples": samples}, f, indent=2)
        f.write("\n")
    plot_noise_comparison(records, samples, output_dir / "step5b_noise_distribution.png")
    return records, samples


if __name__ == "__main__":
    measured, draws = run_development_sampler()
    print(f"Measured {len(measured)} cutouts; made {len(draws)} noise draws.")
