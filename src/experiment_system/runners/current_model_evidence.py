"""Descriptive Batch F reporting only; no training or inversion entry points."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import torch
import yaml

from src.experiment_system.runners.base import PipelineIO
from src.experiment_system.runners.benchmarks import BIN_DEFS, _compute_sam
from src.experiment_system.report_binning import reassign_report_bins
from src.experiment_system.runners.posthoc import AUXILIARY_TARGETS, _summarize_auxiliary_target
from src.models.id_dbo import IDDBOEncoder
from src.physics.forward_model import DifferentiableGordonModel


def paired_predictions(left, right):
    """Reject duplicate, missing, or differently labelled prediction rows."""
    keys = ["fold", "sample_index"]
    joined = left.merge(right, on=keys, how="outer", suffixes=("_id", "_mdn"), validate="one_to_one", indicator=True)
    if not joined["_merge"].eq("both").all():
        raise ValueError("Unmatched prediction rows")
    if not np.allclose(joined.observed_log_acdom_id, joined.observed_log_acdom_mdn, atol=1e-7, rtol=0):
        raise ValueError("Different observed targets")
    if not joined.lake_id_id.eq(joined.lake_id_mdn).all():
        raise ValueError("Different lake identities")
    return joined


def point_metrics(observed, predicted):
    observed, predicted = np.asarray(observed, dtype=float), np.asarray(predicted, dtype=float)
    if observed.ndim != 1 or observed.shape != predicted.shape:
        raise ValueError("Metric inputs must be same-length vectors")
    delta = predicted - observed
    if not len(delta) or not np.isfinite(delta).all():
        raise ValueError("Empty or nonfinite metric input")
    return {"RMSE": float(np.sqrt(np.mean(delta**2))), "MAE": float(np.mean(abs(delta))),
            "MedAE": float(np.median(abs(delta))), "Bias": float(np.mean(delta))}


def run_exp_30_current_model_evidence(context):
    io, root = PipelineIO(context), context.root
    sources = {}

    def source(relative, expected=None):
        path = root / relative
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if expected and digest != expected:
            raise ValueError(f"Source hash mismatch: {relative}")
        sources[str(relative)] = digest
        return path

    def csv(relative):
        return pd.read_csv(source(relative))

    e2 = yaml.safe_load(source("experiments/exp_06_e2_ident_reg_ablation/config/e2_preregistration.yaml").read_text(encoding="utf-8"))
    sat = yaml.safe_load(source("experiments/exp_23_acolite_matched_comparator/config/b5_satellite_preregistration.yaml").read_text(encoding="utf-8"))
    for entry in e2["inputs"].values():
        if entry["path"] != "configs/default.yaml":
            source(entry["path"], entry["sha256"])
    raw = csv("experiments/exp_06_e2_ident_reg_ablation/outputs/intermediate/latest/per_sample_predictions.csv")
    left = raw[raw.arm_id.eq("no_lid")].copy()
    # Shared report bins from the original linear observations; exp_06's CSV
    # already stores them, this re-derivation is a defense-in-depth check.
    left, binning_provenance = reassign_report_bins(left, root, frame_name="exp_30_no_lid_rows")
    right = csv("experiments/exp_22_matched_mdn_comparator/outputs/intermediate/latest/per_sample_predictions.csv")
    paired = paired_predictions(left, right)
    metrics = []
    for label in ["global"] + [b[0] for b in BIN_DEFS]:
        subset = paired if label == "global" else paired[paired.bin_id.eq(label)]
        for name, suffix in [("ID-DBO", "id"), ("MDN", "mdn")]:
            metrics.append({"bin": label, "model": name, "n_pooled_rows": len(subset),
                            "n_unique_samples": subset.sample_index.nunique(),
                            **point_metrics(subset.observed_log_acdom_id, subset[f"predicted_log_acdom_{suffix}"])})
    io.write_csv("insitu_metrics", pd.DataFrame(metrics))

    samples = csv("data/processed/gloria_v1/samples.csv")
    source("data/processed/gloria_v1/samples.csv", sat["cohort"]["source_files"]["gloria_samples"]["sha256"])
    if samples.GLORIA_ID.duplicated().any():
        raise ValueError("GLORIA_ID is not unique")
    rrs = np.load(source(e2["inputs"]["rrs_bands"]["path"])).astype(np.float32)
    y = np.load(source(e2["inputs"]["y_log_acdom"]["path"]))
    sigma = np.load(source(e2["inputs"]["sigma_obs"]["path"]))
    fwd = DifferentiableGordonModel().eval()
    aux_frames, closure_frames, checkpoint_records, split_arrays = [], [], [], {}
    for fold in range(5):
        split_arrays[fold] = {}
        for kind in ("train_inner", "val_inner", "test"):
            spec = e2["matched_units"][f"fold{fold}"][kind]
            idx = np.load(source(f"splits/lake_holdout_nested/fold{fold}_{kind}.npy", spec["sha256"]))
            split_arrays[fold][kind] = idx
        idx = split_arrays[fold]["test"]
        spec = sat["checkpoint_units"]["iddbo"]["units"][f"fold{fold}"]
        payload = torch.load(source(spec["path"], spec["sha256"]), map_location="cpu", weights_only=True)
        if payload["arm_id"] != "no_lid" or payload["fold"] != fold:
            raise ValueError("Wrong checkpoint identity")
        model = IDDBOEncoder(n_input=7, hidden_dims=[64,64], n_owt=6, use_owt=True).eval()
        model.load_state_dict(payload["model_state_dict"], strict=True)
        # Bounded evaluation batches; saved-prediction equality is checked below.
        with torch.no_grad():
            chunks = [model(torch.from_numpy(rrs[ix])) for ix in np.array_split(idx, max(1, int(np.ceil(len(idx)/256))))]
            theta = torch.cat([out["theta"] for out in chunks])
            siop = torch.cat([out["siop"] for out in chunks])
            reconstructed = fwd(theta, siop=siop)["Rrs"].numpy()
            pred = torch.log10(theta[:,0].clamp(min=1e-6)).numpy()
        old = left[left.fold.eq(fold)].set_index("sample_index").loc[idx]
        max_diff = float(np.max(abs(pred-old.predicted_log_acdom.to_numpy())))
        if max_diff > 2e-6 or not np.allclose(y[idx], old.observed_log_acdom, atol=1e-7, rtol=0):
            raise ValueError(f"Checkpoint/prediction mismatch at fold {fold}: {max_diff}")
        if not np.isfinite(reconstructed).all() or not np.isfinite(theta.numpy()).all():
            raise ValueError("Nonfinite forward outputs")
        checkpoint_records.append({"fold": fold, "max_saved_prediction_difference": max_diff,
                                   "shapes": {k: list(v.shape) for k,v in payload["model_state_dict"].items()
                                              if k in ("backbone.0.weight", "owt_classifier.classifier.2.weight", "hierarchical_siop.delta_k")},
                                   "siop_min": siop.min(dim=0).values.tolist(), "siop_max": siop.max(dim=0).values.tolist()})
        aux_frames.append(pd.DataFrame({"fold": fold, "sample_index": idx,
            "observed_chla": pd.to_numeric(samples.iloc[idx].Chla, errors="coerce").to_numpy(),
            "predicted_chla": theta[:,1].numpy(),
            "observed_tsm": pd.to_numeric(samples.iloc[idx].TSS, errors="coerce").to_numpy(),
            "predicted_tsm": theta[:,2].numpy()}))
        closure_frames.append(pd.DataFrame({"fold": fold, "sample_index": idx, "bin": old.bin.to_numpy(),
            "sam": _compute_sam(reconstructed, rrs[idx]),
            "normalized_mse": np.mean(((reconstructed-rrs[idx])/(sigma+1e-10))**2, axis=1)}))
    aux = pd.concat(aux_frames, ignore_index=True)
    closure = pd.concat(closure_frames, ignore_index=True)
    auxiliary = [_summarize_auxiliary_target(aux, spec) for spec in AUXILIARY_TARGETS]
    per_fold = [{"fold": int(fold), **_summarize_auxiliary_target(frame,spec)}
                for fold,frame in aux.groupby("fold") for spec in AUXILIARY_TARGETS]
    io.write_csv("auxiliary_predictions", aux)
    io.write_csv("auxiliary_metrics", pd.DataFrame(auxiliary))
    io.write_csv("auxiliary_metrics_by_fold", pd.DataFrame(per_fold))
    io.write_csv("closure_rows", closure)
    sam, sam_rows = {}, []
    for label in ["global"] + [b[0] for b in BIN_DEFS]:
        frame = closure if label == "global" else closure[closure.bin.eq(label)]
        values = frame.sam.to_numpy()
        sam[label] = {"n": len(frame), "SAM_mean": float(np.mean(values)), "SAM_median": float(np.median(values)),
                      "SAM_p10": float(np.quantile(values,.1)), "SAM_p90": float(np.quantile(values,.9)),
                      "normalized_mse_mean": float(frame.normalized_mse.mean())}
        if label != "global":
            metric = next(m for m in metrics if m["bin"] == label and m["model"] == "ID-DBO")
            sam_rows.append({"bin":label,"n":len(frame),"sam_mean":sam[label]["SAM_mean"],
                             "sam_median":sam[label]["SAM_median"],"acdom_rmse_log":metric["RMSE"],"acdom_mae_log":metric["MAE"]})
    io.write_json("current_model_sam",sam,bucket="results")
    io.write_csv("sam_by_bin",pd.DataFrame(sam_rows))

    roster_spec = sat["cohort"]["frozen_files"]["cohort_roster"]
    roster = pd.read_csv(source(roster_spec["path"],roster_spec["sha256"]))
    lookup = dict(zip(samples.GLORIA_ID, samples.index))
    membership=[]
    for row in roster.to_dict("records"):
        index = lookup[row["gloria_id"]]
        record = {"sample_id": row["sample_id"], "lake_id":row["lake_id"], "gloria_id":row["gloria_id"], "sample_index":index}
        for fold,splits in split_arrays.items():
            kinds = [kind for kind,idx in splits.items() if index in idx]
            if len(kinds) != 1:
                raise ValueError("Satellite record is missing or overlaps within a split")
            record[f"fold{fold}"] = {"train_inner":"train","val_inner":"val","test":"test"}[kinds[0]]
        membership.append(record)
    membership = pd.DataFrame(membership)
    lake_rows=[]
    for lake,frame in membership.groupby("lake_id"):
        record={"lake_id":lake,"n_matchups":len(frame)}
        for fold in range(5):
            values=frame[f"fold{fold}"].unique()
            if len(values)!=1:
                raise ValueError("Mixed partition membership within a lake")
            record[f"fold{fold}"]=values[0]
        lake_rows.append(record)
    io.write_csv("satellite_split_membership",membership)
    io.write_csv("satellite_lake_membership",pd.DataFrame(lake_rows))
    gram=csv("experiments/exp_20_j3_allqc_diagnostics/outputs/intermediate/latest/aggregate_gram_spectrum.csv")
    io.write_csv("cohort_gram_energy",gram)
    noise=json.loads(source("data/processed/gloria_v1/noise/sigma_instrument.json").read_text())
    if not np.allclose(noise["sigma_sr_inv"],sigma,rtol=1e-6,atol=0):
        raise ValueError("Noise JSON and training array differ")
    io.write_csv("bandwise_sigma",pd.DataFrame({"band_nm":noise["bands_nm"],"sigma_sr_inv":sigma}))
    chl=json.loads(source("experiments/exp_21_chl_masked_anchor/outputs/results/latest/chl_anchor_summary.json").read_text())
    summary={"analysis_status":"post_hoc_descriptive_only", "training_performed":False, "inversion_performed":False,
             "architecture":e2["shared_design"]["model_architecture"], "loss_weights":e2["shared_design"]["loss_weights"],
             "forward_mapping":"fixed-default coefficients for reference Jacobians; predicted SIOP for current-model closure",
             "report_binning":binning_provenance,
             "checkpoint_checks":checkpoint_records,"auxiliary":auxiliary,"closure":sam,
             "n_paired_rows":len(paired),"n_unique_test_samples":paired.sample_index.nunique(),
             "cohort_r99":int(np.searchsorted(gram.cumulative_energy,.99)+1),
             "cohort_r999":int(np.searchsorted(gram.cumulative_energy,.999)+1),
             "chl_intervention":chl,"satellite_lake_membership":lake_rows}
    io.write_json("current_model_summary",summary,bucket="results")
    io.write_json("current_model_sources",sources,bucket="manifests")
    return {"generated_files":io.generated_files,"warnings":io.warnings,
            "parity":{"status":"passed","checks":[{"name":"saved_model_prediction_identity","passed":True},
            {"name":"complete_paired_predictions","passed":True},{"name":"exact_satellite_record_mapping","passed":True}]}}
