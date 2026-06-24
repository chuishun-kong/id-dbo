"""
CDSE SAFE Download Script

Downloads S2 L1C SAFE packages from Copernicus Data Space Ecosystem
with token auto-refresh, concurrency control, and integrity verification.

Credentials: read from environment variables CDSE_USERNAME / CDSE_PASSWORD.
             NEVER logged, NEVER written to files.

Token:  POST https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token
        client_id=cdse-public, grant_type=password
        Access token expires ~10 min. Auto-refreshed before expiry.

Download: GET https://catalogue.dataspace.copernicus.eu/odata/v1/Products({UUID})/$value

Usage:
  python tools/satellite/download_cdse_safe.py --dry-run          # 1 scene test
  python tools/satellite/download_cdse_safe.py --max-workers 4    # bulk download
  python tools/satellite/download_cdse_safe.py --lake "High Rock Lake" --max 3  # specific lake
"""

from __future__ import annotations

import json
import os
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from urllib import request as urlrequest

import pandas as pd

_project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_project_root))

# ---------------------------------------------------------------------------
# CDSE endpoints (confirmed from user)
# ---------------------------------------------------------------------------
TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
CLIENT_ID = "cdse-public"
DOWNLOAD_BASE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"

EXPECTED_BANDS = [
    "B01", "B02", "B03", "B04", "B05", "B06", "B07",
    "B08", "B8A", "B09", "B10", "B11", "B12",
]
N_EXPECTED_BANDS = len(EXPECTED_BANDS)  # 13


# ---------------------------------------------------------------------------
# Token management
# ---------------------------------------------------------------------------

class TokenManager:
    """Manages CDSE access token with auto-refresh.

    NEVER logs credentials. Reads from environment only.
    """

    def __init__(self):
        self.username = os.environ.get("CDSE_USERNAME", "")
        self.password = os.environ.get("CDSE_PASSWORD", "")
        if not self.username or not self.password:
            raise RuntimeError(
                "CDSE_USERNAME and CDSE_PASSWORD must be set in environment.\n"
                "  e.g.: $env:CDSE_USERNAME='...'; $env:CDSE_PASSWORD='...'\n"
                "  or source .env file first"
            )
        self._token: str | None = None
        self._expires_at: float = 0.0  # epoch seconds

    @property
    def token(self) -> str:
        if self._token is None or time.time() > self._expires_at - 60:  # refresh 60s early
            self._refresh()
        return self._token  # type: ignore[return-value]

    def _refresh(self) -> None:
        """Request a new access token. Credentials never leave this function scope."""
        data = (
            f"grant_type=password"
            f"&client_id={CLIENT_ID}"
            f"&username={self.username}"
            f"&password={self.password}"
        ).encode("utf-8")

        req = urlrequest.Request(
            TOKEN_URL,
            data=data,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )

        for attempt in range(3):
            try:
                with urlrequest.urlopen(req, timeout=30) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                self._token = body["access_token"]
                expires_in = body.get("expires_in", 600)  # seconds
                self._expires_at = time.time() + expires_in
                print(f"  [token] refreshed, expires in {expires_in}s")
                return
            except Exception as exc:
                if attempt < 2:
                    wait = 2 ** attempt
                    print(f"  [token] retry {attempt+1}/3 in {wait}s: {exc}")
                    time.sleep(wait)
                else:
                    raise RuntimeError(f"Token refresh failed after 3 attempts: {exc}")


# ---------------------------------------------------------------------------
# Download & integrity
# ---------------------------------------------------------------------------

def _download_single(
    row: pd.Series,
    output_dir: Path,
    token_manager: TokenManager,
) -> dict:
    """Download one SAFE product and verify integrity.

    Returns dict with keys: esa_product_name, status, integrity_ok, error, size_mb.
    """
    esa_name = str(row["esa_product_name"])
    uuid = str(row["cdse_uuid"])
    out_path = output_dir / f"{esa_name}.zip"

    result = {
        "esa_product_name": esa_name,
        "cdse_uuid": uuid,
        "out_path": str(out_path),
        "status": "failed",
        "integrity_ok": False,
        "integrity_detail": "",
        "error": "",
        "size_mb": 0.0,
    }

    # Skip if already downloaded and verified
    if out_path.exists():
        print(f"  [skip] {esa_name[:60]} (already exists)")
        # Re-verify
        ok, detail = _verify_safe(out_path, esa_name)
        result["status"] = "exists"
        result["integrity_ok"] = ok
        result["integrity_detail"] = detail
        result["size_mb"] = round(out_path.stat().st_size / (1024 * 1024), 1)
        return result

    # Download
    url = f"{DOWNLOAD_BASE}({uuid})/$value"
    token = token_manager.token  # auto-refreshes if needed

    for attempt in range(3):
        try:
            req = urlrequest.Request(
                url,
                headers={"Authorization": f"Bearer {token}"},
                method="GET",
            )
            with urlrequest.urlopen(req, timeout=600) as resp:  # 10 min per file
                out_path.parent.mkdir(parents=True, exist_ok=True)
                with open(out_path, "wb") as f:
                    f.write(resp.read())

            size_mb = round(out_path.stat().st_size / (1024 * 1024), 1)
            result["size_mb"] = size_mb
            result["status"] = "downloaded"

            # Integrity check
            ok, detail = _verify_safe(out_path, esa_name)
            result["integrity_ok"] = ok
            result["integrity_detail"] = detail
            if not ok:
                result["status"] = "integrity_failed"
                print(f"  [INTEGRITY FAIL] {esa_name[:50]}: {detail}")

            return result

        except Exception as exc:
            msg = str(exc)[:200]
            if "401" in msg or "403" in msg:
                # Token expired — refresh and retry
                print(f"  [token expired] refreshing for {esa_name[:40]}...")
                token_manager._refresh()
                token = token_manager.token
            if attempt < 2:
                wait = 5 * (attempt + 1)
                print(f"  [retry {attempt+1}/3 in {wait}s] {esa_name[:40]}: {msg}")
                time.sleep(wait)
            else:
                result["error"] = msg
                result["status"] = "failed"
                print(f"  [FAIL] {esa_name[:40]}: {msg}")
                return result

    result["error"] = "max retries exceeded"
    return result


def _verify_safe(zip_path: Path, esa_name: str) -> tuple[bool, str]:
    """Verify SAFE zip integrity: can unzip, MTD exists, 13 bands present."""
    try:
        if not zipfile.is_zipfile(zip_path):
            return False, "not a valid ZIP file"

        with zipfile.ZipFile(zip_path, "r") as zf:
            names = zf.namelist()

            # Check MTD file
            mtd_files = [n for n in names if "MTD_MSIL1C" in n or "MTD_MSIL1C.xml" in n]
            if not mtd_files:
                return False, "MTD_MSIL1C.xml not found"

            # Check bands — look for IMG_DATA/*.jp2 files
            band_files = [n for n in names if "IMG_DATA" in n and n.endswith(".jp2")]
            found_bands = set()
            for bf in band_files:
                for band in EXPECTED_BANDS:
                    if f"_{band}.jp2" in bf or f"/{band}.jp2" in bf:
                        found_bands.add(band)

            missing = [b for b in EXPECTED_BANDS if b not in found_bands]
            if missing:
                return False, f"missing bands: {missing} (found {len(found_bands)}/13)"

            return True, f"OK: {len(names)} files, MTD present, 13/13 bands"

    except Exception as exc:
        return False, f"verification error: {str(exc)[:100]}"


# ---------------------------------------------------------------------------
# Manifest update
# ---------------------------------------------------------------------------

def _update_manifest(manifest_path: Path, results: list[dict]) -> None:
    """Update manifest CSV with download/integrity results."""
    df = pd.read_csv(manifest_path)

    # Build lookup
    status_map = {}
    integrity_map = {}
    for r in results:
        name = r["esa_product_name"]
        status_map[name] = r["status"]
        integrity_map[name] = r["integrity_ok"]

    for col in ["download_status", "integrity_checked"]:
        if col not in df.columns:
            df[col] = ""

    for i, row in df.iterrows():
        name = row["esa_product_name"]
        if name in status_map:
            df.at[i, "download_status"] = status_map[name]
        if name in integrity_map:
            df.at[i, "integrity_checked"] = integrity_map[name]

    df.to_csv(manifest_path, index=False)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def download_cdse_products(
    manifest_csv: str = "data/matchup/download/cdse_l1c_manifest.csv",
    output_dir: str = "data/matchup/l1c_products",
    max_workers: int = 4,
    dry_run: bool = False,
    max_products: int | None = None,
    lake_filter: str | None = None,
) -> None:
    """Download CDSE SAFE products.

    Parameters
    ----------
    manifest_csv : path to cdse_l1c_manifest.csv
    output_dir : where to save .SAFE.zip files
    max_workers : concurrent download threads (CDSE free limit: 4)
    dry_run : if True, download only 1 product for chain validation
    max_products : maximum number of products to download (None = all)
    lake_filter : only download products for this lake
    """
    root = _project_root
    manifest_path = root / manifest_csv
    out = root / output_dir
    out.mkdir(parents=True, exist_ok=True)

    # Load manifest
    df = pd.read_csv(manifest_path)
    print(f"Loaded {len(df)} products from {manifest_csv}")

    # Filter
    if lake_filter:
        df = df[df["lake"] == lake_filter]
        print(f"  Lake filter: '{lake_filter}' → {len(df)} products")

    # Skip already-verified products
    if "integrity_checked" in df.columns:
        already_ok = df[df["integrity_checked"] == True]
        if len(already_ok) > 0:
            print(f"  Already verified: {len(already_ok)} products (will skip)")
            df = df[df["integrity_checked"] != True]

    if dry_run:
        df = df.head(1)
        print(f"  DRY RUN: downloading 1 product only")

    if max_products:
        df = df.head(max_products)

    if df.empty:
        print("No products to download.")
        return

    lakes = sorted(df["lake"].unique())
    est_gb = df["size_mb"].sum() / 1024 if "size_mb" in df.columns and df["size_mb"].notna().any() else len(df) * 0.8
    print(f"Downloading {len(df)} SAFE products from {len(lakes)} lakes")
    print(f"Estimated size: ~{est_gb:.0f} GB")
    print(f"Max workers: {max_workers}")
    print(f"Output: {out}")
    print()

    # Init token manager
    print("Authenticating to CDSE...")
    tm = TokenManager()
    print(f"  Token obtained: {tm.token[:20]}...")
    print()

    # Download
    results = []
    n_total = len(df)
    n_ok = 0
    n_fail = 0

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {}
        for i, (_, row) in enumerate(df.iterrows()):
            fut = executor.submit(_download_single, row, out, tm)
            futures[fut] = (i, row)

        for fut in as_completed(futures):
            i, row = futures[fut]
            try:
                result = fut.result()
            except Exception as exc:
                result = {
                    "esa_product_name": str(row.get("esa_product_name", f"row_{i}")),
                    "status": "failed",
                    "integrity_ok": False,
                    "error": str(exc)[:200],
                }

            results.append(result)
            icon = "✅" if result["integrity_ok"] else ("⚠️" if result["status"] == "downloaded" else "❌")
            name = result["esa_product_name"][:55]
            size = f"{result.get('size_mb', 0):.0f}MB"
            print(f"  [{len(results)}/{n_total}] {icon} {name} ({size}) {result['status']}")

            if result["integrity_ok"]:
                n_ok += 1
            elif result["status"] == "failed":
                n_fail += 1

    # Update manifest
    _update_manifest(manifest_path, results)
    print(f"\n{'='*60}")
    print(f"DOWNLOAD COMPLETE")
    print(f"  Verified OK: {n_ok}/{len(results)}")
    print(f"  Failed: {n_fail}/{len(results)}")
    print(f"  Integrity issues: {sum(1 for r in results if r['status'] == 'integrity_failed')}")
    print(f"  Manifest updated: {manifest_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download CDSE S2 L1C SAFE products")
    parser.add_argument("--manifest", default="data/matchup/download/cdse_l1c_manifest.csv")
    parser.add_argument("--output-dir", default="data/matchup/l1c_products")
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true",
                        help="Download only 1 product for chain validation")
    parser.add_argument("--max", type=int, default=None,
                        help="Max products to download (None=all)")
    parser.add_argument("--lake", type=str, default=None,
                        help="Only download products for this lake")
    args = parser.parse_args()

    download_cdse_products(
        manifest_csv=args.manifest,
        output_dir=args.output_dir,
        max_workers=args.max_workers,
        dry_run=args.dry_run,
        max_products=args.max,
        lake_filter=args.lake,
    )
