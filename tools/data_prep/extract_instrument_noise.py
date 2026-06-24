"""Extract instrument-level noise from GLORIA_Rrs_std."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pandas as pd
import numpy as np
import json

rrs_std = pd.read_csv('data/raw/gloria/GLORIA_2022/GLORIA_Rrs_std.csv', index_col='GLORIA_ID')
rrs = pd.read_csv('data/raw/gloria/GLORIA_2022/GLORIA_Rrs.csv', index_col='GLORIA_ID')

# Parse wavelengths from column names
wl_std = np.array([int(c.replace('Rrs_std_', '')) for c in rrs_std.columns])
wl_rrs = np.array([int(c.replace('Rrs_', '')) for c in rrs.columns])

print(f'Rrs_std: {len(wl_std)} bands, {wl_std[0]}-{wl_std[-1]} nm')
print(f'Rrs: {len(wl_rrs)} bands, {wl_rrs[0]}-{wl_rrs[-1]} nm')

# S2A band centers
s2a_centers = [443, 490, 560, 665, 705, 740, 783]
sigma_instrument = []

for center in s2a_centers:
    # Find nearest wavelength in std
    idx_std = np.argmin(np.abs(wl_std - center))
    idx_rrs = np.argmin(np.abs(wl_rrs - center))
    
    col_std = rrs_std.columns[idx_std]
    col_rrs = rrs.columns[idx_rrs]
    
    std_vals = rrs_std[col_std].dropna()
    rrs_vals = rrs[col_rrs].dropna()
    
    median_std = float(std_vals.median())
    mean_std = float(std_vals.mean())
    median_rrs = float(rrs_vals.abs().median())
    rel_unc = median_std / (median_rrs + 1e-10)
    
    sigma_instrument.append(median_std)
    print(f'{center}nm (col={col_std}): median_std={median_std:.6f} sr-1, '
          f'median_|Rrs|={median_rrs:.6f}, rel_unc={rel_unc:.1%}')

sigma_instrument = np.array(sigma_instrument)

# Save
noise_dir = Path('data/processed/gloria_v1/noise')
noise_dir.mkdir(parents=True, exist_ok=True)
np.save(noise_dir / 'sigma_instrument.npy', sigma_instrument)
with open(noise_dir / 'sigma_instrument.json', 'w') as f:
    json.dump({
        'description': 'Instrument-level noise from GLORIA_Rrs_std (median per S2A band)',
        'source': 'GLORIA_Rrs_std.csv',
        'bands_nm': s2a_centers,
        'sigma_sr_inv': sigma_instrument.tolist(),
        'note': 'Use this for Jacobian whitening in Phase 4, NOT the OOF modeling residuals'
    }, f, indent=2)
print(f'\nSaved sigma_instrument: {sigma_instrument}')
