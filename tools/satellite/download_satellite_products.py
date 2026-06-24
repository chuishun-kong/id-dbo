"""
Download satellite queued products and update manifest.

Notes
-----
- Supports http/https URLs directly.
- Supports s3:// URLs by converting to anonymous HTTPS endpoint:
  https://{bucket}.s3.amazonaws.com/{key}
"""

import argparse
import hashlib
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib import error as urlerror
from urllib import request as urlrequest
from urllib import parse as urlparse

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("satellite-download-runner")


def _ensure_parent(path_str: str) -> None:
    Path(path_str).parent.mkdir(parents=True, exist_ok=True)


def _s3_to_https(url: str) -> str:
    if not url.startswith("s3://"):
        return url
    no_scheme = url[len("s3://") :]
    parts = no_scheme.split("/", 1)
    if len(parts) != 2:
        return url
    bucket, key = parts
    if bucket == "eodata":
        return f"https://eodata.dataspace.copernicus.eu/{key}"
    return f"https://{bucket}.s3.amazonaws.com/{key}"


def _get_copernicus_token(username: str, password: str, timeout_sec: int = 60) -> str:
    token_url = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
    form = {
        "client_id": "cdse-public",
        "grant_type": "password",
        "username": username,
        "password": password,
    }
    data = urlparse.urlencode(form).encode("utf-8")
    req = urlrequest.Request(
        token_url,
        data=data,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    with urlrequest.urlopen(req, timeout=timeout_sec) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    token = payload.get("access_token")
    if not token:
        raise RuntimeError("No access_token returned from Copernicus identity service.")
    return str(token)


def _get_cdse_product_uuid(access_token: str, product_name: str, timeout_sec: int = 60) -> str:
    flt_raw = f"Name eq '{product_name}'"
    flt = urlparse.quote(flt_raw, safe="='()")
    query_url = f"https://catalogue.dataspace.copernicus.eu/odata/v1/Products?$filter={flt}&$top=1"
    req = urlrequest.Request(
        query_url,
        headers={"Authorization": f"Bearer {access_token}", "Accept": "application/json"},
    )
    with urlrequest.urlopen(req, timeout=timeout_sec) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    values = payload.get("value", []) or []
    if not values:
        raise RuntimeError(f"Copernicus product not found: {product_name}")
    product_uuid = values[0].get("Id")
    if not product_uuid:
        raise RuntimeError(f"Copernicus product UUID missing: {product_name}")
    return str(product_uuid)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_name(product_id: str, source_url: str) -> str:
    ext = Path(source_url).suffix
    if not ext:
        ext = ".bin"
    return f"{product_id}{ext}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download products from satellite queue.")
    parser.add_argument("--manifest-csv", type=str, default="data/matchup/download/satellite_download_manifest.csv")
    parser.add_argument("--download-root", type=str, default="data/raw/satellite")
    parser.add_argument("--max-products", type=int, default=10)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--output-summary", type=str, default="data/matchup/download/satellite_download_execution_summary.json")
    parser.add_argument("--only-sensor", type=str, default="")
    parser.add_argument("--copernicus-username", type=str, default="")
    parser.add_argument("--copernicus-password", type=str, default="")
    parser.add_argument("--copernicus-token-env", type=str, default="COPERNICUS_ACCESS_TOKEN")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _ensure_parent(args.output_summary)

    manifest = pd.read_csv(args.manifest_csv)
    for col in ["download_status", "local_path", "file_sha256"]:
        if col in manifest.columns:
            manifest[col] = manifest[col].astype("object")
    if manifest.empty:
        logger.warning("Manifest is empty: %s", args.manifest_csv)
        return

    copernicus_token = ""
    if args.copernicus_token_env.strip():
        copernicus_token = os.environ.get(args.copernicus_token_env.strip(), "")
    if (not copernicus_token) and args.copernicus_username and args.copernicus_password:
        try:
            copernicus_token = _get_copernicus_token(args.copernicus_username, args.copernicus_password)
            logger.info("Copernicus token acquired via username/password.")
        except Exception as exc:
            logger.warning("Failed to obtain Copernicus token: %s", exc)

    pending = manifest[manifest["download_status"].astype(str) == "pending"].copy()
    if args.only_sensor.strip():
        pending = pending[pending["sensor"].astype(str) == args.only_sensor.strip()].copy()

    pending = pending.head(int(args.max_products)).copy()
    logger.info("Pending products selected: %d", len(pending))

    n_ok = 0
    n_fail = 0
    cdse_uuid_cache = {}
    for idx, row in pending.iterrows():
        sensor = str(row["sensor"])
        product_id = str(row["product_id"])
        raw_url = str(row["download_url"])
        download_url = _s3_to_https(raw_url)

        acq = pd.to_datetime(row.get("acq_datetime_utc"), errors="coerce", utc=True)
        year = "unknown"
        month = "unknown"
        if pd.notna(acq):
            year = f"{acq.year:04d}"
            month = f"{acq.month:02d}"

        sensor_dir = Path(args.download_root) / sensor / str(row.get("product_level", "UNKNOWN")) / year / month
        sensor_dir.mkdir(parents=True, exist_ok=True)
        out_path = sensor_dir / _safe_name(product_id, download_url)

        try:
            headers = {"User-Agent": "id-dbo-satellite-downloader/1.0"}
            if raw_url.startswith("s3://"):
                headers["x-amz-request-payer"] = "requester"
            effective_url = download_url

            if raw_url.startswith("s3://eodata/"):
                if not copernicus_token:
                    raise RuntimeError("Copernicus token unavailable for eodata download.")

                product_name = product_id if product_id.endswith(".SAFE") else f"{product_id}.SAFE"
                if product_name in cdse_uuid_cache:
                    product_uuid = cdse_uuid_cache[product_name]
                else:
                    product_uuid = _get_cdse_product_uuid(copernicus_token, product_name, timeout_sec=int(args.timeout))
                    cdse_uuid_cache[product_name] = product_uuid

                effective_url = f"https://catalogue.dataspace.copernicus.eu/odata/v1/Products({product_uuid})/$value"
                headers["Authorization"] = f"Bearer {copernicus_token}"
                out_path = sensor_dir / f"{product_id}.zip"

            req = urlrequest.Request(effective_url, headers=headers)
            with urlrequest.urlopen(req, timeout=int(args.timeout)) as resp:
                data = resp.read()
            with out_path.open("wb") as f:
                f.write(data)

            digest = _sha256_file(out_path)
            manifest.at[idx, "download_status"] = "downloaded"
            manifest.at[idx, "local_path"] = out_path.as_posix()
            manifest.at[idx, "file_sha256"] = digest
            n_ok += 1
            logger.info("Downloaded: %s", product_id)
        except (urlerror.URLError, TimeoutError, OSError) as exc:
            manifest.at[idx, "download_status"] = "failed"
            manifest.at[idx, "local_path"] = ""
            manifest.at[idx, "file_sha256"] = ""
            n_fail += 1
            logger.warning("Download failed: %s (%s)", product_id, exc)

    manifest.to_csv(args.manifest_csv, index=False)

    summary = {
        "scope": "satellite_download_execution",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": {
            "manifest_csv": args.manifest_csv,
            "download_root": args.download_root,
            "max_products": int(args.max_products),
            "timeout": int(args.timeout),
            "only_sensor": args.only_sensor or None,
        },
        "counts": {
            "n_attempted": int(len(pending)),
            "n_downloaded": int(n_ok),
            "n_failed": int(n_fail),
        },
    }
    with open(args.output_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    logger.info("Manifest updated: %s", args.manifest_csv)
    logger.info("Execution summary saved: %s", args.output_summary)


if __name__ == "__main__":
    main()
