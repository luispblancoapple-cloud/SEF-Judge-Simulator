"""Step 5A: sample PSFs from development-object HSC kernels.

Measured PSF Picker files are in ``psf development/``. HSC FITS files are
matched to manifest rows using the RA/Dec in their filenames because the
Picker's numbering can shift when requests are missing. The current folder
contains 107 measured PSFs for 107 of the 115 available cutouts. Kernels are
normalized and sampled with replacement. The optional synthetic placeholder
mode exists only for isolated software checks.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import csv
import re
import json

import numpy as np

from step_4a_psf_control import (
    estimate_kernel_fwhm_arcsec,
    gaussian_psf_placeholder,
    normalize_psf_kernel,
)


def _get_pyplot():
    """Load plotting only when needed, using a safe file-output backend."""
    import matplotlib

    # These scripts save plots and do not open GUI windows. Agg avoids macOS
    # GUI-backend crashes, and lazy loading keeps FITS/tests usable without it.
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


@dataclass
class PSFRecord:
    manifest_row: int
    object_id: str
    psf_id: str | None
    kernel: np.ndarray
    fwhm_arcsec: float
    path: str
    normalization_sum_before: float
    is_placeholder: bool = False
    negative_pixel_count: int = 0
    negative_flux_fraction: float = 0.0


def _read_kernel(path: Path) -> np.ndarray:
    """Read a PSF model image without assuming its FITS HDU number."""
    if path.suffix.lower() == ".npy":
        return np.load(path)
    from astropy.io import fits
    with fits.open(path, memmap=False) as hdus:
        labeled = [np.asarray(h.data) for h in hdus
                   if h.data is not None and np.asarray(h.data).ndim == 2
                   and str(h.header.get("EXTTYPE", h.header.get("EXTNAME", ""))).strip().upper() == "PSF"]
        candidates = labeled or [np.asarray(h.data) for h in hdus
                                 if h.data is not None and np.asarray(h.data).ndim == 2]
    if not candidates:
        raise ValueError(f"No 2-D PSF model found in {path}")
    if len(candidates) != 1:
        raise ValueError(
            f"{path} contains multiple unlabeled 2-D arrays; label the PSF image "
            "extension PSF or reduce the file to one model image."
        )
    return candidates[0]


def _coordinates_from_psf_filename(path: Path) -> tuple[float, float]:
    """Read the RA/Dec written at the end of an HSC PSF Picker filename."""
    match = re.search(r"-([0-9]+\.[0-9]+)-(-?[0-9]+\.[0-9]+)\.fits$", path.name)
    if match is None:
        raise ValueError(
            f"Cannot read RA/Dec from PSF filename {path.name}; expected the "
            "HSC PSF Picker filename with coordinates at the end."
        )
    return float(match.group(1)), float(match.group(2))


def load_development_psfs(psf_dir: str | Path, manifest_path: str | Path,
                          cutout_dir: str | Path = "development actual cutouts",
                          pixel_scale_arcsec_per_pixel: float = 0.168) -> list[PSFRecord]:
    """Load PSFs and match them to development rows using their sky coordinates.

    PSF Picker numbers returned files by the uploaded-list position. Missing
    results can shift that number away from the original manifest row, so the
    coordinates in each filename are the reliable way to match the files.
    """
    from astropy.io import fits
    with Path(manifest_path).open(newline="") as manifest_file:
        rows = list(csv.DictReader(manifest_file))
    # Cutout serial N corresponds to CSV row N-1 (serial 1 is an unused slot).
    cutouts = {int(p.name.split("-", 1)[0]) - 1: p
               for p in Path(cutout_dir).glob("*.fits")}
    records = []
    candidate_files = [p for p in Path(psf_dir).glob("*")
                       if p.suffix.lower() in {".fits", ".fit", ".fts", ".npy"}]
    matched_rows: set[int] = set()
    for path in sorted(candidate_files):
        if path.suffix.lower() == ".npy":
            # Keep support for locally exported kernels named by the original
            # cutout serial. HSC Picker FITS files are matched by coordinates.
            try:
                ordinal = int(path.stem.split("-", 1)[0]) - 1
            except ValueError as exc:
                raise ValueError(f"Cannot map PSF filename {path.name} to a row.") from exc
            if ordinal < 1 or ordinal > len(rows):
                raise ValueError(f"PSF {path.name} has an out-of-range row number.")
        else:
            ra, dec = _coordinates_from_psf_filename(path)
            distances = [
                (np.hypot((float(row["ra_deg"]) - ra) * np.cos(np.deg2rad(dec)),
                          float(row["dec_deg"]) - dec), index + 1)
                for index, row in enumerate(rows)
            ]
            separation_deg, ordinal = min(distances)
            # HSC filenames round coordinates to 5 decimal places. This
            # tolerance allows rounding while rejecting unrelated PSF files.
            if separation_deg > 2e-5:
                raise ValueError(
                    f"PSF {path.name} does not match a manifest coordinate "
                    f"(closest separation {separation_deg:.6g} degrees)."
                )
        if ordinal in matched_rows:
            raise ValueError(f"More than one PSF file matches manifest row {ordinal}.")
        matched_rows.add(ordinal)
        if ordinal not in cutouts:
            raise ValueError(f"PSF {path} has no matching available development cutout.")
        row = rows[ordinal - 1]
        if row["split"] != "development" or row["eligibility_status"] != "eligible":
            raise ValueError(f"PSF {path} does not map to eligible development data.")
        raw_kernel = np.asarray(_read_kernel(path), dtype=np.float64)
        kernel, original_sum = normalize_psf_kernel(raw_kernel, allow_negative=True)
        positive_flux = float(np.clip(raw_kernel, 0.0, None).sum())
        negative_flux = float(-np.clip(raw_kernel, None, 0.0).sum())
        with fits.open(cutouts[ordinal], memmap=False) as hdus:
            psf_id = str(hdus[0].header.get("PSF_ID", "")) or None
        records.append(PSFRecord(
            ordinal, row["object_id"], psf_id, kernel,
            estimate_kernel_fwhm_arcsec(
                kernel, pixel_scale_arcsec_per_pixel, allow_negative_kernel=True
            ),
            str(path), original_sum, False,
            int(np.count_nonzero(raw_kernel < 0)),
            negative_flux / positive_flux if positive_flux > 0 else 0.0,
        ))
    return records


class DevelopmentPSFSampler:
    """Reproducible with-replacement sampler for HSC development PSFs."""

    def __init__(self, records: list[PSFRecord], seed: int = 20261101,
                 allow_placeholder: bool = False,
                 placeholder_widths_arcsec: tuple[float, ...] = (0.50, 0.90),
                 pixel_scale_arcsec_per_pixel: float = 0.168):
        self.records = records
        self.seed = int(seed)  # independent from the split and training seeds
        self.rng = np.random.default_rng(self.seed)
        self.allow_placeholder = allow_placeholder
        self.placeholder_widths = placeholder_widths_arcsec
        self.pixel_scale = pixel_scale_arcsec_per_pixel
        if not records and not allow_placeholder:
            raise FileNotFoundError(
                "No HSC model PSFs found. Retrieve development-coordinate kernels "
                "from the HSC PDR3 PSF Picker, then rerun."
            )

    def sample(self) -> PSFRecord:
        """Return a measured development kernel or a labeled test placeholder."""
        if self.records:
            return self.records[int(self.rng.integers(0, len(self.records)))]
        width = float(self.rng.choice(self.placeholder_widths))
        kernel = gaussian_psf_placeholder(width, self.pixel_scale)
        return PSFRecord(-1, "PLACEHOLDER", None, kernel, width,
                         "synthetic Gaussian; not HSC-calibrated", 1.0, True)

    def sample_for_manifest_row(self, manifest_row: int) -> PSFRecord:
        """Select a PSF for a specific development row to retain pairing."""
        matches = [record for record in self.records
                   if record.manifest_row == int(manifest_row)]
        if not matches:
            raise KeyError(f"No measured PSF kernel for development manifest row {manifest_row}.")
        return matches[int(self.rng.integers(0, len(matches)))]


def plot_psf_comparison(records: list[PSFRecord], samples: list[PSFRecord],
                        output_path: str | Path) -> None:
    """Plot sampled and measured PSF widths, or explain missing measurements."""
    plt = _get_pyplot()
    fig, ax = plt.subplots(figsize=(8, 5))
    measured = [r.fwhm_arcsec for r in records if not r.is_placeholder]
    sampled = [r.fwhm_arcsec for r in samples]
    if measured:
        ax.hist(measured, bins="auto", alpha=0.55, label="Development PSF kernels")
        ax.hist(sampled, bins="auto", alpha=0.55, label="Sampler draws")
        ax.set_xlabel("Equivalent PSF FWHM (arcsec)")
        ax.set_ylabel("Count")
        ax.legend()
    else:
        ax.text(0.5, 0.58, "No measured HSC PSF kernels available",
                ha="center", va="center", transform=ax.transAxes, fontsize=13)
        ax.text(0.5, 0.42,
                "Shown widths are synthetic placeholders; retrieve PSF Picker models",
                ha="center", va="center", transform=ax.transAxes)
        if samples:
            ax.hist(sampled, bins="auto", alpha=0.55, label="Synthetic placeholders")
            ax.legend()
        ax.set_xlabel("Placeholder width (arcsec; not HSC-calibrated)")
        ax.set_ylabel("Count")
    ax.set_title("Step 5A: development PSF width distribution")
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    psf_directory = "psf development"
    records = load_development_psfs(psf_directory, "development only final part 4 C.csv") \
        if Path(psf_directory).exists() else []
    sampler = DevelopmentPSFSampler(records)
    samples = [sampler.sample() for _ in range(500)]
    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    with Path("development only final part 4 C.csv").open(newline="") as manifest_file:
        manifest_rows = list(csv.DictReader(manifest_file))
    cutout_rows = {
        int(path.name.split("-", 1)[0]) - 1
        for path in Path("development actual cutouts").glob("*.fits")
    }
    measured_rows = {record.manifest_row for record in records}
    missing_psf_rows = sorted(cutout_rows - measured_rows)
    (output_dir / "step5a_psf_coverage.json").write_text(json.dumps({
        "development_cutouts_available": len(cutout_rows),
        "measured_development_psfs": len(measured_rows),
        "cutouts_without_measured_psf": [
            {"manifest_row": row, "object_id": manifest_rows[row - 1]["object_id"]}
            for row in missing_psf_rows
        ],
        "matching_method": "RA/Dec parsed from PSF Picker filename",
    }, indent=2) + "\n")
    with (output_dir / "step5a_psf_measurements.csv").open("w", newline="") as stream:
        columns = [
            "manifest_row", "object_id", "psf_id", "fwhm_arcsec", "kernel_file",
            "kernel_shape_yx", "normalization_sum_before", "negative_pixel_count",
            "negative_flux_fraction",
        ]
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for record in records:
            writer.writerow({
                "manifest_row": record.manifest_row,
                "object_id": record.object_id,
                "psf_id": record.psf_id,
                "fwhm_arcsec": record.fwhm_arcsec,
                "kernel_file": record.path,
                "kernel_shape_yx": list(record.kernel.shape),
                "normalization_sum_before": record.normalization_sum_before,
                "negative_pixel_count": record.negative_pixel_count,
                "negative_flux_fraction": record.negative_flux_fraction,
            })
    plot_psf_comparison(records, samples, output_dir / "step5a_psf_widths.png")
    print(
        f"Measured development kernels: {len(records)} for "
        f"{len(cutout_rows)} available cutouts; sampler seed: {sampler.seed}"
    )
