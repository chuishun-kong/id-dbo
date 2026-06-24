# Satellite Operations Tools

This directory is reserved for manual satellite operations CLIs that may still be
useful for catalog search, queue construction, downloads, and GEE extraction.

These tools are not canonical experiment entrypoints.

Canonical satellite runtime remains:

- `python experiment_manager.py run exp_15_satellite_catalog_queue`
- `python experiment_manager.py run exp_16_satellite_gee_extraction`
- `python experiment_manager.py run exp_17_satellite_matchup_qc`
- `python experiment_manager.py run exp_18_satellite_inference`

Retained manual tools:

- `build_satellite_download_requests.py`
- `build_satellite_download_queue.py`
- `fetch_satellite_catalog_candidates.py`
- `download_satellite_products.py`
- `run_satellite_gee_extraction.py`
- `run_satellite_gee_pilot.py`

Their default summaries and manifests are expected to land in active
`data/matchup/` or experiment-owned output paths, not in retired `reports/`
buckets.

Scripts intentionally *not* retained as tools because canonical experiment
packages already cover them:

- `run_satellite_matchup.py`
- `run_satellite_matchup_qc_sweep.py`
- `run_satellite_inference.py`

Those archived entrypoints now live under `docs/archive/scripts/legacy/`.
