# CDSE L1C SAFE Download Guide

**Generated**: 2026-06-04 03:10 UTC
**Products**: 57 SAFE packages
**Estimated size**: ~40 GB
**Manifest**: `data/matchup/download/cdse_l1c_manifest.csv`

## Prerequisites

1. Register for a free CDSE account: https://dataspace.copernicus.eu/
2. Note your username and password

## Download Script Requirements

The download script MUST handle three CDSE-specific issues:

### 1. Token Auto-Refresh
- CDSE access tokens expire after ~10 minutes (refresh token ~60 min)
- Script MUST check for 401 responses and auto-refresh the token
- Do NOT authenticate once at the start — refresh per-N-products or on expiry
- Token endpoint: `POST https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token`
- Body: `grant_type=password&username=...&password=...&client_id=cdse-public`

### 2. Download Endpoint & Concurrency
- Download: `GET https://catalogue.dataspace.copernicus.eu/odata/v1/Products({UUID})/$value`
- CDSE free account limit: ~4 concurrent connections
- Exceeding this triggers rate-limiting (HTTP 429) → temporary ban
- Recommend: sequential downloads or max 4 concurrent workers

### 3. SAFE Integrity Verification
- Each download: verify ZIP integrity (test unzip), check MTD_MSIL1C.xml exists
- Check all 13 spectral bands (B01-B12 + B8A) present in the granule
- Record verification result in `cdse_l1c_manifest.csv` column `integrity_checked`
- Incomplete/corrupt products: mark for re-download

## Post-Download

1. Visual-check one High Rock Lake scene (RGB composite) for lake-area cloud
2. Run ACOLITE on verified SAFE packages
3. Extract Rrs (3x3 window, CV<0.15)
4. Run diagnostic sweep on ACOLITE Rrs → second go/no-go

## Provenance Columns

| Column | Description |
|--------|-------------|
| esa_product_name | ESA standard product name (S2A_MSIL1C_*) |
| cdse_uuid | CDSE product UUID for download endpoint |
| acq_date_utc | Acquisition date |
| cloud_cover_pct | Tile-level cloud cover (preliminary QC only) |
| insitu_date | Matched in-situ date |
| time_diff_days | Days between acquisition and in-situ |
| download_url | CDSE OData $value endpoint |
| integrity_checked | Post-download SAFE integrity verification |

## Products by Lake

- **High Rock Lake** (P, OWT=0): 9 dates, 10 SAFE
- **Liangzi Lake** (P, OWT=0): 3 dates, 3 SAFE
- **Burrinjuck Dam** (P, OWT=1): 4 dates, 5 SAFE
- **Hou Lake** (P, OWT=2): 3 dates, 4 SAFE
- **Poyang Lake** (P, OWT=2): 1 dates, 2 SAFE
- **Lake Pamamaroo** (P, OWT=2): 3 dates, 3 SAFE
- **Lake Kummerow** (B, OWT=1): 2 dates, 4 SAFE
- **Lake Constance** (B, OWT=3): 1 dates, 2 SAFE
- **Lake Peipsi** (B, OWT=0): 6 dates, 12 SAFE
- **Lake Hume** (B, OWT=1): 6 dates, 12 SAFE