"""GLORIA QWIP analysis: thresholding, unlabeled samples, and noise bias."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pandas as pd
import numpy as np
import json

# Load raw data
rrs = pd.read_csv('data/raw/gloria/GLORIA_2022/GLORIA_Rrs.csv', index_col='GLORIA_ID')
meta = pd.read_csv('data/raw/gloria/GLORIA_2022/GLORIA_meta_and_lab.csv', index_col='GLORIA_ID')
common = rrs.index.intersection(meta.index)
rrs = rrs.loc[common]
meta = meta.loc[common]

from src.data.gloria_loader import compute_qwip
qwip = compute_qwip(rrs)
qwip_abs = qwip.abs()

has_acdom = meta['aCDOM440'].notna() & (meta['aCDOM440'] > 0)
no_acdom = ~has_acdom
wbt_map = {1: 'Lake/Reservoir', 2: 'River', 3: 'Coastal/Estuary', 4: 'Ocean', 5: 'Wetland/Pond'}

# ============================================================
# Q2: Unlabeled sample analysis
# ============================================================
print('=' * 80)
print('Q2: UNLABELED SAMPLE ANALYSIS')
print('=' * 80)
print(f'Total aligned samples: {len(meta)}')
print(f'With aCDOM > 0: {has_acdom.sum()} ({has_acdom.mean():.1%})')
print(f'Without aCDOM: {no_acdom.sum()} ({no_acdom.mean():.1%})')

wq_cols = ['Chla', 'TSS', 'aCDOM440', 'Turbidity', 'Secchi_depth']
print(f'\nLabel availability for samples WITHOUT aCDOM:')
no_acdom_meta = meta.loc[no_acdom]
for col in wq_cols:
    if col in no_acdom_meta.columns:
        n_valid = no_acdom_meta[col].notna().sum()
        print(f'  {col}: {n_valid}/{len(no_acdom_meta)} ({n_valid/len(no_acdom_meta):.1%})')

qwip_pass = qwip_abs <= 0.4
print(f'\nAfter QWIP<=0.4: {qwip_pass.sum()} total')
print(f'  With aCDOM: {(qwip_pass & has_acdom).sum()}')
print(f'  Without aCDOM: {(qwip_pass & no_acdom).sum()}')

unlabeled_qwip = meta.loc[qwip_pass & no_acdom]
print(f'\nWater body types of unlabeled samples (after QWIP):')
for wbt in sorted(unlabeled_qwip['Water_body_type'].unique()):
    n = (unlabeled_qwip['Water_body_type'] == wbt).sum()
    print(f'  {wbt_map.get(wbt, wbt)}: {n}')

site_col = 'Site_name'
n_unlabeled_lakes = unlabeled_qwip[site_col].nunique()
print(f'  Unique lakes: {n_unlabeled_lakes}')

labeled_lakes = set(meta.loc[qwip_pass & has_acdom, site_col].unique())
unlabeled_lakes = set(unlabeled_qwip[site_col].unique())
exclusive_unlabeled = unlabeled_lakes - labeled_lakes
shared = unlabeled_lakes & labeled_lakes
print(f'  Lakes ONLY in unlabeled set: {len(exclusive_unlabeled)}')
print(f'  Lakes shared with labeled set: {len(shared)}')

# ============================================================
# Q3: Noise estimation bias analysis
# ============================================================
print()
print('=' * 80)
print('Q3: NOISE ESTIMATION BIAS ANALYSIS')
print('=' * 80)

# Load processed data
rrs_bands = np.load('data/processed/gloria_v1/rrs_bands_s2a.npy')
y_acdom = np.load('data/processed/gloria_v1/y_acdom.npy')
y_log = np.load('data/processed/gloria_v1/y_log_acdom.npy')

# Re-run noise estimation to get residuals
from src.data.noise_estimation import stage0_oof_residuals
residuals = stage0_oof_residuals(rrs_bands, y_log.reshape(-1, 1), n_folds=5, epochs=50)
residuals = residuals.flatten()

# Concentration bins
bins = [0, 0.2, 1.0, 5.0, 100]
bin_labels = ['<0.2', '0.2-1.0', '1.0-5.0', '>5.0']
bin_idx = np.digitize(y_acdom, bins) - 1

print(f'\nOOF Residual Analysis by aCDOM Concentration Bin:')
print(f'{"Bin":>12} {"N":>6} {"Mean":>8} {"Median":>8} {"Std":>8} {"Skew":>8} {"P10":>8} {"P90":>8}')
print('-' * 76)

from scipy import stats as sp_stats
for i, label in enumerate(bin_labels):
    mask = bin_idx == i
    r = residuals[mask]
    if len(r) == 0:
        continue
    print(f'{label:>12} {len(r):>6} {r.mean():>8.4f} {np.median(r):>8.4f} '
          f'{r.std():>8.4f} {sp_stats.skew(r):>8.3f} '
          f'{np.percentile(r, 10):>8.4f} {np.percentile(r, 90):>8.4f}')

print(f'{"ALL":>12} {len(residuals):>6} {residuals.mean():>8.4f} {np.median(residuals):>8.4f} '
      f'{residuals.std():>8.4f} {sp_stats.skew(residuals):>8.3f} '
      f'{np.percentile(residuals, 10):>8.4f} {np.percentile(residuals, 90):>8.4f}')

# sigma per bin
print(f'\nPer-bin sigma (std of residuals):')
for i, label in enumerate(bin_labels):
    mask = bin_idx == i
    r = residuals[mask]
    if len(r) == 0:
        continue
    sigma = r.std()
    # Convert to linear space uncertainty factor
    factor = 10**sigma
    print(f'  {label}: sigma={sigma:.4f} log10 units -> x{factor:.2f} linear factor')

# GLORIA measurement uncertainty reference
print(f'\n--- GLORIA Measurement Uncertainty Reference ---')
print(f'From Lehmann et al. (2023), Sci. Data 10:100:')
print(f'  Rrs measurement uncertainty: typically 5-10% relative')
print(f'  aCDOM(440) lab measurement: ~5-15% relative uncertainty')
print(f'  In log10 space, 10% relative -> ~0.04 log10 units')
print(f'  In log10 space, 15% relative -> ~0.06 log10 units')
print(f'')
print(f'Our sigma_base = {residuals.std():.4f} log10 units')
print(f'This is ~{residuals.std()/0.04:.0f}x the instrument uncertainty')
print(f'-> OOF residual is DOMINATED by modeling error, not measurement noise')

# Bias direction analysis
print(f'\n--- Bias Direction ---')
for i, label in enumerate(bin_labels):
    mask = bin_idx == i
    r = residuals[mask]
    if len(r) == 0:
        continue
    n_neg = (r < 0).sum()
    n_pos = (r > 0).sum()
    direction = 'MLP OVERESTIMATES (residual<0)' if n_neg > n_pos else 'MLP UNDERESTIMATES (residual>0)'
    print(f'  {label}: {n_neg} neg / {n_pos} pos -> {direction}')
