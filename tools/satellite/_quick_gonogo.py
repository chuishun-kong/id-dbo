import pandas as pd, numpy as np
mt = pd.read_csv('data/matchup/acolite_matchup_table.csv')
valid = mt[mt['valid_3x3']==True].copy()
samples = pd.read_csv('data/processed/gloria_v1/samples.csv')
valid = valid.merge(samples[['GLORIA_ID','aCDOM440']], left_on='gloria_id', right_on='GLORIA_ID', how='left')
print('GO/NO-GO THREE NUMBERS:')
print(f'1) Total independent match-ups: {len(valid)}')
bins = {'<0.2':(0,0.2),'0.2-1.0':(0.2,1.0),'1.0-5.0':(1.0,5.0),'>5.0':(5.0,999)}
for b,(lo,hi) in bins.items():
    n=(valid['aCDOM440']>=lo)&(valid['aCDOM440']<hi)
    print(f'   {b}: {n.sum()} match-ups, {valid[n]["lake"].nunique()} lakes')
high=valid[(valid['aCDOM440']>=1.0)&(valid['aCDOM440']<5.0)]
print(f'\n2) 1.0-5.0 bin: {len(high)} match-ups, {high["lake"].nunique()} lakes')
for l in sorted(high['lake'].unique()):
    ld = high[high['lake']==l]
    print(f'   {l}: {len(ld)}, aCDOM median={ld["aCDOM440"].median():.2f}')
print(f'\n3) Signed cosine + ID-DBO vs MDN: pending diagnostic re-run on ACOLITE Rrs')
print(f'\nPer-lake totals:')
for l in sorted(valid['lake'].unique()):
    n_lake = len(valid[valid['lake']==l]); print(f'  {l}: {n_lake}')
