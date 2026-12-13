"""Local browser for Step 6 simulated strong-lens scenes.

The browser only displays newly rendered simulations. HSC data are used behind
the scenes to provide real PSF kernels and noise maps; no HSC science image is
shown or edited here.

Run from the repository root with ``.venv/bin/python webapp/server.py``.
"""

from __future__ import annotations

import base64
import csv
import functools
import io
import json
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import step6_generate_datasets as step6
from step_4b_noise_control import observe_simulated_scene

CONFIG = json.loads((ROOT / "datasets/step6_provisional/generation_config.json").read_text())
SEED = int(CONFIG["seed"])


def _display_png(image: np.ndarray, limits: tuple[float, float]) -> bytes:
    """Turn data into a viewable image, using the same brightness scale for both panels."""
    low, high = limits
    if not high > low:
        high = low + 1.0
    # Asinh keeps bright centers visible while still showing faint arcs.
    scaled = np.arcsinh(np.clip((np.asarray(image, dtype=np.float64) - low) / (high - low), 0, None) * 8)
    scaled /= np.arcsinh(8)
    buffer = io.BytesIO()
    Image.fromarray(np.uint8(np.clip(scaled * 255, 0, 255)), mode="L").save(
        buffer, format="PNG", optimize=True
    )
    return buffer.getvalue()


def _image_url(image: np.ndarray, limits: tuple[float, float]) -> str:
    return "data:image/png;base64," + base64.b64encode(_display_png(image, limits)).decode("ascii")


def _load_browser_data() -> tuple[list[dict], dict]:
    """Read the saved Step 6 scene IDs and pair each lens with its non-lens type."""
    path = ROOT / "datasets/step6_provisional/sample_manifest.csv"
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    negative_types: dict[str, str] = {}
    for row in rows:
        if row["label"] == "0":
            negative_types[row["pair_id"]] = row["category"]
    lenses = []
    seen_scene_ids: set[str] = set()
    for row in rows:
        if row["label"] != "1" or row["scene_id"] in seen_scene_ids:
            continue
        seen_scene_ids.add(row["scene_id"])
        params = json.loads(row["generation_parameters_json"])
        scene_params = params.get("scene_generation_parameters", {})
        lenses.append({
            "scene_id": row["scene_id"],
            "pair_id": row["pair_id"],
            "batch": int(row["batch"]),
            "split": row["split"],
            "category": "lens",
            "paired_nonlens_type": negative_types.get(row["pair_id"], "unknown"),
            "einstein_radius_arcsec": scene_params.get("einstein_radius_arcsec"),
            "foreground_to_arc_flux_ratio": float(row["foreground_to_arc_flux_ratio"]),
        })
    # Preserve stable numeric order (S6-G000001-L, S6-G000002-L, ...).
    lenses.sort(key=lambda item: item["pair_id"])
    groups = []
    for item in lenses:
        groups.append({
            "pair_id": item["pair_id"],
            "batch": item["batch"],
            "split": item["split"],
            "negative_category": item["paired_nonlens_type"],
        })
    return lenses, {item["pair_id"]: group for item, group in zip(lenses, groups)}


RECORDS, GROUPS = _load_browser_data()
_, PSF_RECORDS, NOISE_SAMPLER = step6._load_population()
OBSERVATION = step6._prepare_observing_conditions(PSF_RECORDS, NOISE_SAMPLER)
PSF_POOL = sorted(OBSERVATION["psf_pool"], key=lambda record: record.fwhm_arcsec)
NOISE_ROWS = sorted(
    OBSERVATION["noise_pool_rows"],
    key=lambda row: OBSERVATION["noise_cache"][row]["record"]["noise_sigma_median_dn"],
)
CONTRAST_BOUNDS = tuple(float(value) for value in step6.EXPLORATORY_CONTRAST_BOUNDS)
CONTRAST_RANGE_STATUS = "Exploratory: not calibrated from HSC component measurements"


@functools.lru_cache(maxsize=16)
def _lens_components(index: int) -> tuple[dict, dict]:
    """Render a lens scene when first selected, then reuse it while its sliders move."""
    if not 0 <= index < len(RECORDS):
        raise ValueError("Scene number is out of range")
    record = RECORDS[index]
    pair = GROUPS[record["pair_id"]]
    members, _ = step6._make_base_pair(pair, SEED)
    lens = next(member for member in members if member["label"] == 1)
    return lens, record


def _percentile_pick(pool: list, percentage: float):
    """Pick an actual measured HSC observation near the requested percentile."""
    percentile = float(np.clip(percentage, 0.0, 100.0))
    position = round(percentile / 100.0 * (len(pool) - 1))
    return pool[position]


def _preview(index: int, mode: str, value: float) -> dict:
    """Render a selected simulated lens and alter exactly one observing effect."""
    if mode not in {"psf", "noise", "contrast"}:
        raise ValueError("Unknown slider")
    value = float(value)
    if mode in {"psf", "noise"}:
        value = float(np.clip(value, 0, 100))
    else:
        value = float(np.clip(value, *CONTRAST_BOUNDS))

    lens, record = _lens_components(index)
    reference_psf = OBSERVATION["psf_reference"]
    reference_noise_row = OBSERVATION["noise_reference_row"]
    psf = _percentile_pick(PSF_POOL, value) if mode == "psf" else reference_psf
    noise_row = _percentile_pick(NOISE_ROWS, value) if mode == "noise" else reference_noise_row
    ratio = value if mode == "contrast" else 1.0

    clean_scene, contrast_meta = step6._contrast_scene(lens, ratio)
    noise = OBSERVATION["noise_cache"][noise_row]
    noise_seed = step6._stable_seed(SEED, record["scene_id"], noise_row, "webapp-noise")
    observed, _metadata = observe_simulated_scene(
        clean_scene,
        psf.kernel,
        noise["variance"],
        pixel_scale_arcsec_per_pixel=step6.PIXEL_SCALE,
        psf_id=psf.psf_id,
        psf_file=psf.path,
        noise_seed=noise_seed,
        scene_parameters=lens["scene_parameters"],
        psf_has_negative_values=bool(np.any(psf.kernel < 0)),
        psf_kernel_sum_before_normalization=psf.normalization_sum_before,
        noise_correlation_kernel=np.asarray(noise["sample"]["correlation_kernel"], dtype=np.float64),
    )

    # One shared scale makes it easier to see how the observation changed.
    combined = np.concatenate([clean_scene.ravel(), observed.ravel()])
    finite = combined[np.isfinite(combined)]
    limits = tuple(float(x) for x in np.percentile(finite, [1, 99.7]))
    noise_record = noise["record"]
    return {
        "clean_image": _image_url(clean_scene, limits),
        "observed_image": _image_url(observed, limits),
        "meta": {
            "mode": mode,
            "value": value,
            "scene_id": record["scene_id"],
            "psf_fwhm_arcsec": float(psf.fwhm_arcsec),
            "psf_manifest_row": int(psf.manifest_row),
            "noise_sigma_median_dn": float(noise_record["noise_sigma_median_dn"]),
            "noise_manifest_row": int(noise_record["manifest_row"]),
            "foreground_to_arc_flux_ratio": float(contrast_meta["foreground_to_feature_flux_ratio"]),
            "contrast_range_status": CONTRAST_RANGE_STATUS,
        },
    }


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(Path(__file__).resolve().parent), **kwargs)

    def _json(self, payload: dict | list, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/records":
            return self._json(RECORDS)
        if parsed.path == "/api/settings":
            return self._json({
                "contrast_bounds": CONTRAST_BOUNDS,
                "contrast_range_status": CONTRAST_RANGE_STATUS,
                "simulated_lens_count": len(RECORDS),
            })
        if parsed.path == "/api/preview":
            query = parse_qs(parsed.query)
            try:
                result = _preview(int(query.get("index", ["0"])[0]),
                                  query.get("mode", ["psf"])[0],
                                  float(query.get("value", ["50"])[0]))
                return self._json(result)
            except Exception as error:
                return self._json({"error": str(error)}, 400)
        return super().do_GET()


if __name__ == "__main__":
    print(f"Loaded {len(RECORDS)} simulated lens scenes from Step 6.")
    print(f"Loaded {len(PSF_POOL)} measured HSC PSFs and {len(NOISE_ROWS)} measured noise maps.")
    print("Open http://127.0.0.1:8766")
    ThreadingHTTPServer(("127.0.0.1", 8766), Handler).serve_forever()
