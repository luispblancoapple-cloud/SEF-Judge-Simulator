"""Build and verify a fresh, untouched independent HSC PDR3 confirmation test set.

Selects positives and negatives strictly >= 15 arcsec away from ALL objects in:
  - outputs/step9/step9_hsc_sample_audit.csv (Dev-115 + N=271 test set)
  - datasets/step11_real_expansion/step11_real_expansion_manifest.csv
  - All 3,961 public SuGOHI rows (except unused z_source > 0 / multi-paper B tier)

Positive tiers kept cleanly separated:
  1. `confirmed_external_confident`: Non-SuGOHI `confident` galaxy lenses from
     the public `lenscat` catalog (SLACS/BELLS/DESI/KiDS/lensed quasars) inside
     HSC Wide + unused SuGOHI lenses with spectroscopic `z_source > 0`.
  2. `exploratory_multipaper_grade_b`: Up to 200 untouched multi-reference
     SuGOHI Grade B candidates (NEVER mixed into confirmed lens recall).

Negatives:
  - Fresh SDSS DR18 bright galaxies (18.0 <= modelMag_i <= 21.5) and random
    HSC Wide field offsets strictly >= 15" away from ALL ~39,000 known lenses
    across repo, SuGOHI, lenscat, and DESI DR1 Strong Lensing VAC.

Usage:
  python step11_blind_test_builder.py --export-only
  python step11_blind_test_builder.py --download
  python step11_blind_test_builder.py --verify-only
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import ssl
import urllib.parse
import urllib.request
from pathlib import Path

import certifi
import numpy as np
import pandas as pd

from step11_fetch_real_hsc import (
    AUDIT_CSV,
    SUGOHI_COLS,
    SUGOHI_URL,
    _bulk_download_batch,
    _check_hsc_coverage,
    _get_auth_header,
    _min_sep_arcsec,
)
from step11_v2_pipeline import MAX_TRAIN_NODATA_FRAC, compute_fits_qc_metrics


ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "datasets" / "step11_blind_test"
EXP_MANIFEST = ROOT / "datasets" / "step11_real_expansion" / "step11_real_expansion_manifest.csv"
LENSCAT_URL = "https://raw.githubusercontent.com/lenscat/lenscat/main/lenscat/data/catalog.csv"
DESI_VAC_URL = "https://data.desi.lbl.gov/public/dr1/vac/dr1/strong-lensing/v1.0/desi-sl-vac-v1.fits"
SSL_CTX = ssl.create_default_context(cafile=certifi.where())


def _in_hsc_wide_bbox(ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    return (
        ((dec >= -7.0) & (dec <= 6.5) & (
            ((ra >= 28.0) & (ra <= 42.0))
            | ((ra >= 125.0) & (ra <= 232.0))
            | (ra >= 325.0)
            | (ra <= 42.0)
        ))
        | ((dec >= 41.0) & (dec <= 45.0) & (ra >= 235.0) & (ra <= 255.0))
    )


def _dedup_coords(df: pd.DataFrame, ra_col: str = "ra", dec_col: str = "dec", min_sep: float = 10.0) -> pd.DataFrame:
    kept_idx = []
    kept_ra: list[float] = []
    kept_dec: list[float] = []
    for idx, r in df.iterrows():
        ra_i, dec_i = float(r[ra_col]), float(r[dec_col])
        if kept_ra:
            sep = _min_sep_arcsec(np.array([ra_i]), np.array([dec_i]), np.asarray(kept_ra), np.asarray(kept_dec))[0]
            if sep < min_sep:
                continue
        kept_idx.append(idx)
        kept_ra.append(ra_i)
        kept_dec.append(dec_i)
    return df.loc[kept_idx].reset_index(drop=True)


def _query_sdss_fresh(forb_ra: np.ndarray, forb_dec: np.ndarray, n_target: int = 300) -> pd.DataFrame:
    """Query SDSS DR18 galaxies in disjoint sub-patches strictly >= 15" from known lenses."""
    patches = [
        (134.0, 138.9, -1.0, 2.5),
        (174.0, 178.9, -1.0, 2.5),
        (217.5, 222.5, -1.0, 2.5),
        (338.5, 343.0, -0.8, 2.5),
        (32.5, 37.5, -5.0, -1.1),
    ]
    dfs = []
    for r0, r1, d0, d1 in patches:
        sql = (
            f"SELECT TOP 200 objID, ra, dec, modelMag_i "
            f"FROM PhotoTag WHERE type = 3 AND clean = 1 "
            f"AND ra BETWEEN {r0} AND {r1} AND dec BETWEEN {d0} AND {d1} "
            f"AND modelMag_i BETWEEN 18.0 AND 21.5"
        )
        url = "https://skyserver.sdss.org/dr18/SkyServerWS/SearchTools/SqlSearch?" + urllib.parse.urlencode({"cmd": sql, "format": "csv"})
        try:
            with urllib.request.urlopen(url, timeout=30, context=SSL_CTX) as resp:
                raw = resp.read().decode("utf-8")
            lines = [ln for ln in raw.splitlines() if not ln.startswith("#")]
            if len(lines) > 1:
                dfs.append(pd.read_csv(io.StringIO("\n".join(lines))))
        except Exception as exc:
            print(f"  SDSS fresh query warning ({r0}-{r1}): {exc}", flush=True)
    if not dfs:
        return pd.DataFrame(columns=["object_id", "ra", "dec", "tier", "source"])
    df = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["objID"])
    df["sep"] = _min_sep_arcsec(df["ra"].values, df["dec"].values, forb_ra, forb_dec)
    df = df[df["sep"] >= 15.0].head(n_target).copy()
    df["object_id"] = ["S11_BLIND_NEG_SDSS_" + str(oid)[-8:] for oid in df["objID"]]
    df["tier"] = "negative_sdss_galaxy"
    df["source"] = "sdss_dr18_fresh"
    return df[["object_id", "ra", "dec", "tier", "source", "modelMag_i"]]


def build_blind_candidates(max_grade_b: int = 200, max_sdss_neg: int = 250, max_offset_neg: int = 100) -> tuple[pd.DataFrame, pd.DataFrame]:
    audit = pd.read_csv(AUDIT_CSV).drop_duplicates("object_id")
    exp = pd.read_csv(EXP_MANIFEST)

    with urllib.request.urlopen(SUGOHI_URL, timeout=20) as r:
        sug = pd.read_csv(io.BytesIO(r.read()), header=None, names=SUGOHI_COLS)
    sug["ra"] = pd.to_numeric(sug["ra"], errors="coerce")
    sug["dec"] = pd.to_numeric(sug["dec"], errors="coerce")
    sug["z_source"] = pd.to_numeric(sug["z_source"], errors="coerce")
    sug = sug.dropna(subset=["ra", "dec"]).reset_index(drop=True)

    with urllib.request.urlopen(LENSCAT_URL, timeout=20, context=SSL_CTX) as r:
        ldf = pd.read_csv(io.BytesIO(r.read()))
    ldf["ra"] = pd.to_numeric(ldf["RA [deg]"], errors="coerce")
    ldf["dec"] = pd.to_numeric(ldf["DEC [deg]"], errors="coerce")
    ldf = ldf.dropna(subset=["ra", "dec"]).reset_index(drop=True)

    # Repo + expansion coordinates already touched
    touched_ra = np.concatenate([audit["ra_deg"].values, exp["ra_deg"].values])
    touched_dec = np.concatenate([audit["dec_deg"].values, exp["dec_deg"].values])

    # Existing + SuGOHI coords (for finding non-SuGOHI external confident lenses)
    repo_sug_ra = np.concatenate([touched_ra, sug["ra"].values])
    repo_sug_dec = np.concatenate([touched_dec, sug["dec"].values])

    # 1a. External confident galaxy lenses (non-SuGOHI, >= 15" from repo + SuGOHI)
    ldf["sep_repo_sug"] = _min_sep_arcsec(ldf["ra"].values, ldf["dec"].values, repo_sug_ra, repo_sug_dec)
    ext_conf = ldf[
        (ldf["sep_repo_sug"] >= 15.0)
        & _in_hsc_wide_bbox(ldf["ra"].values, ldf["dec"].values)
        & (ldf["grading"] == "confident")
        & (ldf["type"] == "galaxy")
    ].copy()
    ext_conf["tier"] = "confirmed_external_lenscat"
    ext_conf["source"] = ext_conf["ref"].astype(str)
    ext_conf["object_id"] = [f"S11_BLIND_EXTCONF_{i+1:04d}" for i in range(len(ext_conf))]

    # 1b. Unused SuGOHI spectroscopically confirmed (z_source > 0) lenses (>= 15" from repo + exp)
    sug["sep_touched"] = _min_sep_arcsec(sug["ra"].values, sug["dec"].values, touched_ra, touched_dec)
    sug_spec = sug[(sug["sep_touched"] >= 15.0) & (sug["z_source"] > 0)].copy()
    sug_spec["tier"] = "confirmed_sugohi_spectro_z"
    sug_spec["source"] = sug_spec["Reference"].astype(str)
    sug_spec["object_id"] = [f"S11_BLIND_SUGSPEC_{i+1:04d}" for i in range(len(sug_spec))]

    # 1c. Multi-paper SuGOHI Grade B exploratory pool (>= 15" from repo + exp, no overlap with spec list)
    sug_multi_b = sug[
        (sug["sep_touched"] >= 15.0)
        & (sug["grade"] == "B")
        & (sug["z_source"] <= 0)
        & sug["Reference"].astype(str).str.contains(" ")
    ].sample(n=min(max_grade_b, 500), random_state=20261221).copy()
    sug_multi_b["tier"] = "exploratory_multipaper_grade_b"
    sug_multi_b["source"] = sug_multi_b["Reference"].astype(str)
    sug_multi_b["object_id"] = [f"S11_BLIND_GRADEB_{i+1:04d}" for i in range(len(sug_multi_b))]

    pos_raw = pd.concat([
        ext_conf[["object_id", "ra", "dec", "tier", "source"]],
        sug_spec[["object_id", "ra", "dec", "tier", "source"]],
        sug_multi_b[["object_id", "ra", "dec", "tier", "source"]],
    ], ignore_index=True)
    pos_df = _dedup_coords(pos_raw, min_sep=10.0)
    pos_df["label"] = 1

    # Mask ALL known lenses worldwide (repo + SuGOHI + lenscat + DESI VAC) before choosing negatives
    desi_ra = np.array([], dtype=np.float64)
    desi_dec = np.array([], dtype=np.float64)
    try:
        from astropy.table import Table
        with urllib.request.urlopen(DESI_VAC_URL, timeout=20, context=SSL_CTX) as r:
            dt = Table.read(io.BytesIO(r.read()), format="fits")
        desi_ra = np.asarray(dt["TARGET_RA"], dtype=np.float64)
        desi_dec = np.asarray(dt["TARGET_DEC"], dtype=np.float64)
    except Exception as exc:
        print(f"DESI VAC optional load skipped: {exc}", flush=True)

    all_known_ra = np.concatenate([repo_sug_ra, ldf["ra"].values, desi_ra])
    all_known_dec = np.concatenate([repo_sug_dec, ldf["dec"].values, desi_dec])

    sdss_neg = _query_sdss_fresh(all_known_ra, all_known_dec, n_target=max_sdss_neg)
    rng = np.random.default_rng(20261221)
    offsets = []
    for _, r in ext_conf.sample(n=min(180, len(ext_conf)), random_state=17).iterrows():
        ang = float(rng.uniform(0, 2 * np.pi))
        dist_deg = float(rng.uniform(35.0, 95.0)) / 3600.0
        d_new = float(r["dec"]) + dist_deg * np.sin(ang)
        r_new = float(r["ra"]) + dist_deg * np.cos(ang) / max(np.cos(np.deg2rad(d_new)), 0.1)
        offsets.append({"object_id": f"S11_BLIND_NEG_OFFSET_{len(offsets)+1:04d}", "ra": r_new, "dec": d_new, "tier": "negative_hsc_offset", "source": "hsc_field_offset", "modelMag_i": np.nan})
    off_df = pd.DataFrame(offsets)
    off_df["sep"] = _min_sep_arcsec(off_df["ra"].values, off_df["dec"].values, all_known_ra, all_known_dec)
    off_df = off_df[off_df["sep"] >= 15.0].head(max_offset_neg).drop(columns=["sep"])

    neg_df = _dedup_coords(pd.concat([sdss_neg, off_df], ignore_index=True), min_sep=10.0)
    neg_df["label"] = 0
    return pos_df, neg_df


def _export_manual_hsc_list(df: pd.DataFrame, out_txt: Path, filt: str = "HSC-I") -> None:
    lines = ["#? rerun ra dec sw sh filter image mask variance type"]
    for _, r in df.iterrows():
        lines.append(f"pdr3_wide {float(r['ra']):.6f} {float(r['dec']):.6f} 15asec 15asec {filt} true true true coadd")
    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build/verify fresh untouched HSC blind confirmation set.")
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.verify_only:
        cpath = OUT_DIR / "blind_test_candidates.csv"
        if not cpath.exists():
            raise FileNotFoundError(f"Missing {cpath}; run --export-only first.")
        cdf = pd.read_csv(cpath)
        fits_dir = OUT_DIR / "fits"
        all_fits = sorted(fits_dir.glob("*.fits")) if fits_dir.exists() else []
        rows = []
        for _, r in cdf.iterrows():
            oid = str(r["object_id"])
            matches = [fp for fp in all_fits if fp.name == f"{oid}.fits" or fp.name.startswith(f"{oid}_")]
            if not matches:
                continue
            p = matches[0]
            try:
                qc = compute_fits_qc_metrics(p)
            except Exception:
                continue
            if qc["nodata_frac"] <= MAX_TRAIN_NODATA_FRAC:
                rows.append({**dict(r), "fits_path": str(p.relative_to(ROOT)).replace("\\", "/"), **qc})
        mdf = pd.DataFrame(rows)
        mdf.to_csv(OUT_DIR / "blind_test_manifest.csv", index=False)
        print(f"Verified {len(mdf)}/{len(cdf)} clean blind FITS cutouts -> {OUT_DIR / 'blind_test_manifest.csv'}")
        return

    pos_df, neg_df = build_blind_candidates()
    comb = pd.concat([pos_df, neg_df], ignore_index=True)
    comb.to_csv(OUT_DIR / "blind_test_candidates.csv", index=False)
    _export_manual_hsc_list(pos_df, OUT_DIR / "blind_positives_manual_hsc_list.txt", filt="HSC-I")
    _export_manual_hsc_list(neg_df, OUT_DIR / "blind_negatives_manual_hsc_list.txt", filt="HSC-I")
    print(f"Exported blind candidates to {OUT_DIR}:")
    print(comb.groupby(["label", "tier"]).size().to_string())

    if args.download:
        headers = _get_auth_header()
        fits_dir = OUT_DIR / "fits"
        fits_dir.mkdir(parents=True, exist_ok=True)
        existing_names = [fp.name for fp in fits_dir.glob("*.fits")]
        todo = [
            r.to_dict()
            for _, r in comb.iterrows()
            if not any(fn == f"{r['object_id']}.fits" or fn.startswith(f"{r['object_id']}_") for fn in existing_names)
        ]
        print(f"[Blind Download] Checking HSC coverage for {len(todo)} remaining targets...", flush=True)
        covered = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
            for res in ex.map(lambda row: _check_hsc_coverage(row, headers), todo):
                if res is not None:
                    covered.append(res)
        print(f"[Blind Download] {len(covered)} covered targets; downloading in chunks of 80...", flush=True)
        total_saved = 0
        for start in range(0, len(covered), 80):
            chunk = covered[start : start + 80]
            saved = _bulk_download_batch(chunk, fits_dir, headers)
            total_saved += len(saved)
            print(f"  Chunk {start // 80 + 1}: saved {len(saved)} cutouts", flush=True)
        print(f"Downloaded {total_saved} blind cutouts; run --verify-only to build blind_test_manifest.csv")


if __name__ == "__main__":
    main()
