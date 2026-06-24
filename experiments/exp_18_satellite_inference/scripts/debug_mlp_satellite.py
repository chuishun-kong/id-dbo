"""Debug: print y_true and y_pred for MLP 1.0-5.0 bin to diagnose Bias=MAE coincidence."""
import numpy as np
import pandas as pd
import sys
from pathlib import Path
import torch

ROOT = Path("F:/Laptop/2_id-dbo")
sys.path.insert(0, str(ROOT))

from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR

rrs = np.load(ROOT / "data/processed/gloria_v1/rrs_bands_s2a.npy")
y_log = np.load(ROOT / "data/processed/gloria_v1/y_log_acdom.npy")
samples = pd.read_csv(ROOT / "data/processed/gloria_v1/samples.csv")
samples["y_log_acdom"] = y_log
samples["GID_num"] = samples["GLORIA_ID"].str.replace("GID_", "").astype(int)

train_idx = np.load(ROOT / "splits/lake_holdout_nested/fold0_train_inner.npy")
val_idx = np.load(ROOT / "splits/lake_holdout_nested/fold0_val_inner.npy")

X_train, y_train = rrs[train_idx], y_log[train_idx]
X_val, y_val = rrs[val_idx], y_log[val_idx]

mt = pd.read_csv(ROOT / "data/matchup/acolite_matchup_table.csv")
ok = mt[mt["status"] == "ok"].copy()
ok["GID_num"] = ok["gloria_id"].str.replace("GID_", "").astype(int)
sat = ok.dropna(subset=["rrs_442","rrs_492","rrs_559","rrs_665","rrs_704","rrs_739","rrs_780"]).copy()
sat = sat.merge(samples[["GID_num", "y_log_acdom"]], on="GID_num", how="left").dropna(subset=["y_log_acdom"])
X_sat = sat[["rrs_442","rrs_492","rrs_559","rrs_665","rrs_704","rrs_739","rrs_780"]].to_numpy(dtype=float)
y_sat = sat["y_log_acdom"].to_numpy(dtype=float)

# Quick MLP
torch.manual_seed(42)
class MLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(7, 256), torch.nn.BatchNorm1d(256), torch.nn.ReLU(), torch.nn.Dropout(0.1),
            torch.nn.Linear(256, 128), torch.nn.BatchNorm1d(128), torch.nn.ReLU(), torch.nn.Dropout(0.1),
            torch.nn.Linear(128, 64), torch.nn.BatchNorm1d(64), torch.nn.ReLU(), torch.nn.Dropout(0.1),
            torch.nn.Linear(64, 1))

    def forward(self, x):
        return self.net(x)

model = MLP()
opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
loss_fn = torch.nn.MSELoss()
Xtr = torch.tensor(X_train, dtype=torch.float32)
ytr = torch.tensor(y_train, dtype=torch.float32).unsqueeze(-1)
Xva = torch.tensor(X_val, dtype=torch.float32)
yva = torch.tensor(y_val, dtype=torch.float32).unsqueeze(-1)
best_val = float("inf"); best_state = None; bad = 0
for epoch in range(400):
    model.train()
    idx = torch.randperm(len(Xtr))
    for i in range(0, len(Xtr), 256):
        b = idx[i:i+256]
        opt.zero_grad()
        loss_fn(model(Xtr[b]), ytr[b]).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        v = float(loss_fn(model(Xva), yva))
    if v < best_val:
        best_val = v; best_state = {k: vv.clone() for k, vv in model.state_dict().items()}; bad = 0
    else:
        bad += 1
        if bad >= 30: break
model.load_state_dict(best_state)
model.eval()

# Predict
with torch.no_grad():
    pred_sat = model(torch.tensor(X_sat, dtype=torch.float32)).squeeze(-1).numpy()

acdom = 10 ** y_sat
mask = (acdom >= 1.0) & (acdom < 5.0)
y_t = y_sat[mask]; y_p = pred_sat[mask]
res = y_p - y_t

print(f"n={mask.sum()}")
print(f"y_true: min={y_t.min():.3f} max={y_t.max():.3f} mean={y_t.mean():.3f} std={y_t.std():.3f}")
print(f"y_pred: min={y_p.min():.3f} max={y_p.max():.3f} mean={y_p.mean():.3f} std={y_p.std():.3f}")
print(f"residuals: min={res.min():.3f} max={res.max():.3f} mean={res.mean():.3f} std={res.std():.3f}")
print(f"Bias={res.mean():.4f}, MAE={np.mean(np.abs(res)):.4f}")
print(f"All residuals sign: {(res > 0).sum()} positive, {(res < 0).sum()} negative, {(res == 0).sum()} zero")
print()
print("y_true vs y_pred pairs:")
for i in range(len(y_t)):
    print(f"  [{i:2d}] y_t={y_t[i]:7.4f}  y_p={y_p[i]:7.4f}  res={res[i]:7.4f}")