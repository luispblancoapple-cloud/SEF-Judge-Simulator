"""Fetch additional zero-leakage real HSC PDR3 cutouts for Step 11 training.

Sources:
  - Positives: Official public SuGOHI HSC table (`list_ra_asc_public.csv`),
    selecting disjoint Grade A and Grade B (GG) lens candidates >= 15" from
    all existing repository objects.
  - Negatives: Public SDSS DR18 bright galaxies (18.0 <= modelMag_i <= 21.5)
    inside HSC-SSP Wide footprints plus random spatial offsets, strictly
    excluded >= 15" from ALL 3,961 SuGOHI A/B/C lenses and ALL 540 repo rows.

Usage (requires HSC_USER and HSC_PASS env vars for download):
  python step11_fetch_real_hsc.py --export-only
  python step11_fetch_real_hsc.py --download --max-grade-b 250 --max-negatives 500
  python step11_fetch_real_hsc.py --verify-only
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import io
import json
import os
import pathlib
import tarfile
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

from step_4b_noise_control import load_hsc_image_product


ROOT = pathlib.Path(__file__).resolve().parent
AUDIT_CSV = ROOT / "outputs" / "step9" / "step9_hsc_sample_audit.csv"
SUGOHI_URL = "http://www-utap.phys.s.u-tokyo.ac.jp/~oguri/sugohi/download_list.php?file=list_ra_asc_public.csv"
HSC_CUTOUT_BASE = "https://hsc-release.mtk.nao.ac.jp/das_cutout/pdr3/"
SUGOHI_COLS = [
    "name", "ra", "dec", "z_lens", "z_source", "zl_phot", "zs_phot",
    "Rein", "lens_mag_i", "source_mag_i", "type", "discovery", "grade", "Reference",
]


def _min_sep_arcsec(ra: np.ndarray, dec: np.ndarray, ref_ra: np.ndarray, ref_dec: np.ndarray) -> np.ndarray:
    """Compute minimum angular separation (arcsec) for each (ra, dec) vs reference array."""
    out = np.empty(len(ra), dtype=np.float64)
    for i in range(len(ra)):
        cosd = np.cos(np.deg2rad(dec[i]))
        dra = (ref_ra - ra[i]) * cosd * 3600.0
        ddec = (ref_dec - dec[i]) * 3600.0
        out[i] = float(np.min(np.hypot(dra, ddec)))
    return out


def _get_auth_header() -> dict[str, str]:
    user = os.environ.get("HSC_USER", "").strip()
    pw = os.environ.get("HSC_PASS", "").strip()
    if not user or not pw:
        raise RuntimeError("Set HSC_USER and HSC_PASS environment variables before --download.")
    tok = base64.b64encode(f"{user}:{pw}".encode("utf-8")).decode("ascii")
    return {"Authorization": f"Basic {tok}"}


def _query_sdss_bright_galaxies(limit_per_patch: int = 200) -> pd.DataFrame:
    """Query public SDSS DR18 PhotoTag bright galaxies inside HSC Wide equatorial patches."""
    patches = [
        (139.0, 143.0, -1.0, 2.5),
        (179.0, 183.0, -1.0, 2.5),
        (213.0, 217.0, -1.0, 2.5),
        (334.0, 338.0, -0.8, 2.5),
        (28.0, 32.0, -1.0, 2.5),
    ]
    dfs = []
    for r0, r1, d0, d1 in patches:
        sql = (
            f"SELECT TOP {limit_per_patch} objID, ra, dec, modelMag_i "
            f"FROM PhotoTag WHERE type = 3 AND clean = 1 "
            f"AND ra BETWEEN {r0} AND {r1} AND dec BETWEEN {d0} AND {d1} "
            f"AND modelMag_i BETWEEN 18.0 AND 21.5"
        )
        url = "https://skyserver.sdss.org/dr18/SkyServerWS/SearchTools/SqlSearch?cmd=" + urllib.parse.quote(sql) + "&format=csv"
        for attempt in range(2):
            try:
                with urllib.request.urlopen(url, timeout=35) as resp:
                    raw = resp.read().decode("utf-8")
                lines = [ln for ln in raw.splitlines() if not ln.startswith("#")]
                if len(lines) > 1:
                    dfs.append(pd.read_csv(io.StringIO("\n".join(lines))))
                print(f"  SDSS patch RA=[{r0},{r1}]: fetched {max(0, len(lines)-1)} galaxies", flush=True)
                break
            except Exception as exc:
                print(f"  SDSS patch RA=[{r0},{r1}] attempt {attempt+1} failed: {exc}", flush=True)
    if not dfs:
        return pd.DataFrame(columns=["object_id", "ra", "dec", "source", "modelMag_i"])
    out = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["objID"])
    out["object_id"] = ["S11_NEG_SDSS_" + str(oid)[-8:] for oid in out["objID"]]
    out["source"] = "sdss_dr18_bright_galaxy"
    return out[["object_id", "ra", "dec", "source", "modelMag_i"]]


def build_candidate_tables(max_grade_b: int = 250, max_negatives: int = 500) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build strictly isolated candidate lens and non-lens coordinate tables."""
    audit = pd.read_csv(AUDIT_CSV)
    existing = audit.drop_duplicates(subset=["object_id"])
    ex_ra = existing["ra_deg"].astype(float).values
    ex_dec = existing["dec_deg"].astype(float).values

    with urllib.request.urlopen(SUGOHI_URL, timeout=20) as resp:
        sug = pd.read_csv(io.BytesIO(resp.read()), header=None, names=SUGOHI_COLS)
    sug["ra"] = pd.to_numeric(sug["ra"], errors="coerce")
    sug["dec"] = pd.to_numeric(sug["dec"], errors="coerce")
    sug = sug.dropna(subset=["ra", "dec"]).reset_index(drop=True)

    sug["min_sep_repo"] = _min_sep_arcsec(sug["ra"].values, sug["dec"].values, ex_ra, ex_dec)
    disjoint_sug = sug[sug["min_sep_repo"] >= 15.0].copy()

    pos_a = disjoint_sug[disjoint_sug["grade"] == "A"].copy()
    pos_b = disjoint_sug[(disjoint_sug["grade"] == "B") & (disjoint_sug["type"] == "GG")].copy()
    if len(pos_b) > max_grade_b:
        pos_b = pos_b.sample(n=max_grade_b, random_state=20261219)

    pos_df = pd.concat([pos_a, pos_b], ignore_index=True)
    pos_df["object_id"] = [f"S11_LENS_{g}_{i:04d}" for i, g in enumerate(pos_df["grade"], start=1)]
    pos_df["label"] = 1
    pos_df["category"] = "lens_" + pos_df["grade"].astype(str)
    pos_df = pos_df[["object_id", "ra", "dec", "label", "category", "grade", "name", "type", "min_sep_repo"]]

    # Negative candidates: SDSS bright galaxies + spatial offsets near HSC fields
    sdss_df = _query_sdss_bright_galaxies(limit_per_patch=200)
    rng = np.random.default_rng(20261219)
    offsets = []
    for i, r in disjoint_sug.sample(n=min(350, len(disjoint_sug)), random_state=42).iterrows():
        ang = float(rng.uniform(0, 2 * np.pi))
        dist_deg = float(rng.uniform(35.0, 95.0)) / 3600.0
        dec_new = float(r["dec"]) + dist_deg * np.sin(ang)
        ra_new = float(r["ra"]) + dist_deg * np.cos(ang) / max(np.cos(np.deg2rad(dec_new)), 0.1)
        offsets.append({
            "object_id": f"S11_NEG_OFFSET_{len(offsets)+1:04d}",
            "ra": ra_new,
            "dec": dec_new,
            "source": "hsc_field_offset",
            "modelMag_i": np.nan,
        })
    neg_pool = pd.concat([sdss_df, pd.DataFrame(offsets)], ignore_index=True)

    # Exclude >= 15 arcsec from ALL 3,961 SuGOHI A/B/C coords AND ALL 540 repo coords
    all_forbidden_ra = np.concatenate([ex_ra, sug["ra"].values])
    all_forbidden_dec = np.concatenate([ex_dec, sug["dec"].values])
    neg_pool["min_sep_forbidden"] = _min_sep_arcsec(
        neg_pool["ra"].values, neg_pool["dec"].values, all_forbidden_ra, all_forbidden_dec
    )
    neg_clean = neg_pool[neg_pool["min_sep_forbidden"] >= 15.0].copy()

    # Balance bright SDSS galaxies (~70%) and field offsets (~30%)
    bright_keep = neg_clean[neg_clean["source"] == "sdss_dr18_bright_galaxy"].head(int(max_negatives * 0.72) + 120)
    offset_keep = neg_clean[neg_clean["source"] == "hsc_field_offset"].head(int(max_negatives * 0.35) + 60)
    neg_df = pd.concat([bright_keep, offset_keep], ignore_index=True)
    neg_df["label"] = 0
    neg_df["category"] = neg_df["source"]
    neg_df["grade"] = "N"
    return pos_df, neg_df


def _check_hsc_coverage(row: dict, headers: dict[str, str]) -> dict | None:
    url = f"{HSC_CUTOUT_BASE}cgi-bin/cutout?ra={row['ra']:.6f}&dec={row['dec']:.6f}&sw=15asec&sh=15asec&type=info&filter=HSC-I"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            info = json.loads(resp.read().decode("utf-8"))
        if info:
            reruns = [x.get("rerun", "") for x in info if isinstance(x, dict)]
            chosen = "pdr3_wide" if "pdr3_wide" in reruns else (reruns[0] or "pdr3_wide")
            return {**row, "rerun": chosen}
    except Exception:
        return None
    return None


def _bulk_download_batch(rows: list[dict], out_dir: pathlib.Path, headers: dict[str, str]) -> list[tuple[str, pathlib.Path]]:
    if not rows:
        return []
    lines = ["#? rerun ra dec sw sh filter image mask variance type"]
    for r in rows:
        lines.append(f"{r['rerun']} {r['ra']:.6f} {r['dec']:.6f} 15asec 15asec HSC-I true true true coadd")
    boundary = "----HscStep11Boundary"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="list"; filename="batch.txt"\r\n'
        f"Content-Type: text/plain\r\n\r\n"
        + "\n".join(lines)
        + f"\r\n--{boundary}--\r\n"
    ).encode("utf-8")
    req = urllib.request.Request(
        HSC_CUTOUT_BASE + "cgi-bin/cutout",
        data=body,
        headers={**headers, "Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=240) as resp:
        tar_bytes = resp.read()

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[tuple[str, pathlib.Path]] = []
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:*") as tf:
        for member in tf.getmembers():
            if not member.isfile() or not member.name.lower().endswith(".fits"):
                continue
            fname = pathlib.Path(member.name).name
            prefix = fname.split("-", 1)[0]
            oid = None
            if prefix.isdigit():
                row_idx = int(prefix) - 2
                if 0 <= row_idx < len(rows):
                    oid = rows[row_idx]["object_id"]
            if not oid:
                continue
            dst = out_dir / f"{oid}_{fname}"
            with tf.extractfile(member) as src, open(dst, "wb") as out_f:
                out_f.write(src.read())
            saved.append((oid, dst))
    return saved


def _verify_and_build_manifest(out_dir: pathlib.Path, pos_df: pd.DataFrame, neg_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    meta_map = {}
    for df in (pos_df, neg_df):
        for _, r in df.iterrows():
            meta_map[r["object_id"]] = r.to_dict()

    for sub, lbl in [("positives", 1), ("negatives", 0)]:
        d = out_dir / sub
        if not d.exists():
            continue
        for fp in sorted(d.glob("*.fits")):
            # Object ID precedes the first HSC cutout token `_<num>-cutout` or match prefix
            oid = next((k for k in meta_map if fp.name.startswith(k + "_")), None)
            if oid is None:
                continue
            try:
                prod = load_hsc_image_product(fp)
                if min(prod.image.shape) < 80 or not np.any(np.isfinite(prod.image)):
                    continue
            except Exception:
                continue
            m = meta_map[oid]
            rows.append({
                "object_id": oid,
                "ra_deg": float(m["ra"]),
                "dec_deg": float(m["dec"]),
                "label": lbl,
                "category": str(m["category"]),
                "grade": str(m.get("grade", "")),
                "filter": prod.metadata["filter"],
                "fits_path": str(fp.relative_to(ROOT)).replace("\\", "/"),
            })
    manifest = pd.DataFrame(rows).drop_duplicates(subset=["object_id"]).reset_index(drop=True)
    manifest_path = out_dir / "step11_real_expansion_manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    print(f"Verified {len(manifest)} cutouts ({int((manifest['label']==1).sum())} pos, {int((manifest['label']==0).sum())} neg) -> {manifest_path}")
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description="Fetch disjoint real HSC cutouts for Step 11.")
    p.add_argument("--out-dir", type=pathlib.Path, default=ROOT / "datasets" / "step11_real_expansion")
    p.add_argument("--max-grade-b", type=int, default=250)
    p.add_argument("--max-negatives", type=int, default=500)
    p.add_argument("--export-only", action="store_true")
    p.add_argument("--download", action="store_true")
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()

    pos_df, neg_df = build_candidate_tables(max_grade_b=args.max_grade_b, max_negatives=args.max_negatives)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pos_df.to_csv(args.out_dir / "candidates_positives.csv", index=False)
    neg_df.to_csv(args.out_dir / "candidates_negatives.csv", index=False)
    print(f"Candidates built: {len(pos_df)} positives, {len(neg_df)} negatives (all >= 15\" from locked test).")

    if args.export_only:
        for name, df in [("positives_manual_hsc_list.txt", pos_df), ("negatives_manual_hsc_list.txt", neg_df.head(args.max_negatives))]:
            lines = ["#? rerun ra dec sw sh filter image mask variance type"]
            for _, r in df.iterrows():
                lines.append(f"pdr3_wide {r['ra']:.6f} {r['dec']:.6f} 15asec 15asec HSC-I true true true coadd")
            (args.out_dir / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Exported manual HSC PDR3 lists to {args.out_dir}")
        return

    if args.verify_only:
        _verify_and_build_manifest(args.out_dir, pos_df, neg_df)
        return

    if args.download:
        headers = _get_auth_header()
        for sub, df, limit in [
            ("positives", pos_df, len(pos_df)),
            ("negatives", neg_df, args.max_negatives),
        ]:
            sub_dir = args.out_dir / sub
            sub_dir.mkdir(parents=True, exist_ok=True)
            all_files = [p.name for p in sub_dir.glob("*.fits")]
            todo = [r.to_dict() for _, r in df.iterrows() if not any(fn.startswith(r["object_id"] + "_") for fn in all_files)]
            print(f"\n[{sub}] Checking HSC PDR3 coverage for {len(todo)} remaining candidates (target={limit})...")
            covered = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
                for res in ex.map(lambda row: _check_hsc_coverage(row, headers), todo):
                    if res is not None:
                        covered.append(res)
                        if len(covered) + (len(df) - len(todo)) >= limit:
                            break
            covered = covered[:max(0, limit)]
            print(f"[{sub}] {len(covered)} covered candidates to download in chunks of 80...")
            for start in range(0, len(covered), 80):
                chunk = covered[start : start + 80]
                saved = _bulk_download_batch(chunk, sub_dir, headers)
                print(f"  Chunk {start//80 + 1}: saved {len(saved)} FITS cutouts", flush=True)
        _verify_and_build_manifest(args.out_dir, pos_df, neg_df)


if __name__ == "__main__":
    main()
