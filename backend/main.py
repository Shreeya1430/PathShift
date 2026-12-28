"""FastAPI REST backend for PathShift (MD6 Computational Pathology Research Platform).

Serves strictly verified real dataset artifacts, real multi-centre stain statistics,
real experiment outputs (3 seeds), genuine Attention-MIL weights, live background
experiment execution, persisted prediction history, and real PyTorch inference.
Zero fabricated numbers or synthetic predictions.
"""

from __future__ import annotations

import base64
import io
import json
import time
import platform
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import yaml
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from PIL import Image
from pydantic import BaseModel, Field

from ml.config import (
    ARTIFACTS_DIR,
    CENTER_METADATA,
    DATA_DIR,
    FEATURES_DIR,
    FULL_WILDS_CORPUS_STATS,
    MODEL_REGISTRY,
    PATCHES_DIR,
    RESULTS_DIR,
    ROOT_DIR,
)
from ml.data.dataset import MANIFEST_PATH, build_slide_table, compute_dataset_summary, load_manifest
from ml.data.wsi import is_openslide_available
from ml.experiments.inference import LiveInferenceEngine
from ml.models.extractors import check_model_availability
from ml.run_experiment import RUNS_DIR, execute_single_experiment
from ml.stain.transforms import (
    MacenkoNormalizer,
    ReinhardNormalizer,
    _rgb_to_lab,
    apply_stain_mode,
)

app = FastAPI(
    title="PathShift — MD6 Computational Pathology API",
    version="2.0.0",
    description="Real WILDS-Camelyon17 experiments, live experiment execution, preprocessing lab, Attention-MIL viewer & live inference.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

inference_engine = LiveInferenceEngine()

_MANIFEST_CACHE: Optional[pd.DataFrame] = None
_SLIDE_DF_CACHE: Optional[pd.DataFrame] = None
_NORM_CACHE: Optional[tuple[MacenkoNormalizer, ReinhardNormalizer]] = None
_FEAT_CACHE: Dict[str, np.ndarray] = {}

_JOBS_LOCK = threading.Lock()
_ACTIVE_JOBS: Dict[str, dict] = {}
_HISTORY_LOCK = threading.Lock()
HISTORY_PATH = ARTIFACTS_DIR / "prediction_history.json"
CONFIGS_DIR = ROOT_DIR / "configs"


def _get_manifest() -> pd.DataFrame:
    global _MANIFEST_CACHE
    if _MANIFEST_CACHE is None:
        _MANIFEST_CACHE = load_manifest()
    return _MANIFEST_CACHE


def _get_slide_df() -> pd.DataFrame:
    global _SLIDE_DF_CACHE
    if _SLIDE_DF_CACHE is None:
        _SLIDE_DF_CACHE = build_slide_table(_get_manifest())
    return _SLIDE_DF_CACHE


def _get_normalizers() -> tuple[MacenkoNormalizer, ReinhardNormalizer]:
    global _NORM_CACHE
    if _NORM_CACHE is None:
        p = ARTIFACTS_DIR / "stain_normalizers.json"
        if p.exists():
            raw = json.loads(p.read_text(encoding="utf-8"))
            _NORM_CACHE = (MacenkoNormalizer.from_dict(raw["macenko"]), ReinhardNormalizer.from_dict(raw["reinhard"]))
        else:
            from ml.experiments.extract_features import fit_and_save_normalizers
            _NORM_CACHE = fit_and_save_normalizers(_get_manifest())
    return _NORM_CACHE


def _read_json_or_404(path: Path, message: str) -> dict:
    if not path.exists():
        raise HTTPException(status_code=404, detail=message)
    return json.loads(path.read_text(encoding="utf-8"))


def _get_cached_feat_matrix(backbone: str, stain_mode: str) -> Optional[np.ndarray]:
    key = f"{backbone}/{stain_mode}"
    if key not in _FEAT_CACHE:
        from ml.data.protocol import pilot_dir, read_features
        p = pilot_dir(_get_manifest(), backbone, stain_mode) / f"{stain_mode}.npz"
        if not p.exists():
            return None
        _FEAT_CACHE[key] = read_features(p, _get_manifest())
    return _FEAT_CACHE[key]


def _append_prediction_history(entry: dict) -> None:
    with _HISTORY_LOCK:
        items: List[dict] = []
        if HISTORY_PATH.exists():
            try:
                items = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
            except Exception:
                items = []
        record = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), **entry}
        items.insert(0, record)
        items = items[:60]
        HISTORY_PATH.write_text(json.dumps(items, indent=2), encoding="utf-8")


def _img_to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.resize((192, 192), Image.Resampling.NEAREST).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class ComparePatchRequest(BaseModel):
    image_id: int
    stain_mode: str = "raw"


class PredictPatchRequest(BaseModel):
    image_id: int
    backbone: str = "phikon"
    strategy_id: str = "raw_adapter"
    stain_mode: str = "raw"


class RunExperimentRequest(BaseModel):
    name: Optional[str] = None
    backbone: str = "phikon"
    head: str = Field(default="linear_probe", pattern="^(linear_probe|adapter)$")
    stain_strategy: str = Field(default="raw", pattern="^(raw|macenko_norm|reinhard_norm)$")
    use_stain_aug: bool = False
    split_mode: str = Field(default="official", pattern="^(official|loco)$")
    target_center: int = Field(default=2, ge=0, le=4)
    few_shot_k: Optional[int] = Field(default=None, ge=1, le=32)
    seed: int = 42
    C: float = Field(default=0.5, gt=0.0, le=100.0)
    bottleneck_dim: int = Field(default=128, ge=16, le=512)
    epochs: int = Field(default=25, ge=5, le=100)
    lr: float = Field(default=1e-3, gt=1e-6, le=0.1)


@app.get("/api/health")
def health() -> dict:
    openslide_ok, openslide_msg = is_openslide_available()
    manifest_ok = MANIFEST_PATH.exists()
    results_ok = (RESULTS_DIR / "run_metadata.json").exists()
    try:
        import torch

        cuda_avail = torch.cuda.is_available()
        torch_ver = torch.__version__
    except Exception:
        cuda_avail = False
        torch_ver = "not_installed"

    return {
        "status": "ok",
        "project": "PathShift",
        "problem_id": "MD6",
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch_ver,
        "cuda_available": cuda_avail,
        "openslide_available": openslide_ok,
        "openslide_note": openslide_msg,
        "dataset_ready": manifest_ok,
        "experiments_ready": results_ok,
        "trained_checkpoints": len(inference_engine.list_trained_checkpoints()),
    }


@app.get("/api/models")
def list_models() -> dict:
    ckpts = inference_engine.list_trained_checkpoints()
    ckpt_by_bb: Dict[str, List[dict]] = {}
    for c in ckpts:
        ckpt_by_bb.setdefault(c["backbone"], []).append(c)

    items = []
    for bb_id in ["phikon", "resnet50_imagenet", "densenet121_imagenet", "uni", "conch"]:
        info = check_model_availability(bb_id)
        bb_ckpts = ckpt_by_bb.get(bb_id, [])
        feat_modes = []
        fdir = FEATURES_DIR / bb_id
        if fdir.exists():
            from ml.data.protocol import pilot_dir
            feat_modes = [m for m in ("raw", "stain_aug", "macenko_norm", "reinhard_norm")
                          if (pilot_dir(_get_manifest(), fdir.name, m) / f"{m}.npz").exists()] if MANIFEST_PATH.exists() else []
        info["extracted_stain_modes"] = feat_modes
        info["trained_strategies"] = [c["strategy_id"] for c in bb_ckpts]
        info["is_trained"] = len(bb_ckpts) > 0
        items.append(info)

    return {"models": items}


@app.get("/api/dataset/summary")
def dataset_summary() -> dict:
    saved = RESULTS_DIR / "dataset_summary.json"
    if saved.exists():
        cohort = json.loads(saved.read_text(encoding="utf-8"))
    else:
        cohort = compute_dataset_summary(_get_manifest())
    return {
        "cohort": cohort,
        "full_wilds_corpus": FULL_WILDS_CORPUS_STATS,
        "centers_metadata": {str(k): v for k, v in CENTER_METADATA.items()},
    }


@app.get("/api/dataset/stain-stats")
def dataset_stain_stats() -> dict:
    return _read_json_or_404(
        RESULTS_DIR / "stain_stats.json",
        "Stain statistics not computed yet. Run `python -m ml.experiments.extract_features`.",
    )


@app.get("/api/dataset/patches")
def list_patches(
    center: Optional[int] = Query(default=None),
    label: Optional[int] = Query(default=None),
    slide: Optional[int] = Query(default=None),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=48, ge=1, le=200),
) -> dict:
    df = _get_manifest()
    if center is not None:
        df = df[df["center"] == center]
    if label is not None:
        df = df[df["label"] == label]
    if slide is not None:
        df = df[df["slide"] == slide]
    total = int(len(df))
    page = df.iloc[offset : offset + limit]
    items = []
    for _, r in page.iterrows():
        c = int(r["center"])
        items.append(
            {
                "image_id": int(r["image_id"]),
                "filename": str(r["filename"]),
                "center": c,
                "center_name": CENTER_METADATA.get(c, {}).get("name", f"Centre {c}"),
                "wilds_split": CENTER_METADATA.get(c, {}).get("wilds_split", "unknown"),
                "patient": int(r["patient"]),
                "node": int(r["node"]),
                "slide": int(r["slide"]),
                "label": int(r["label"]),
                "label_name": "tumor" if int(r["label"]) == 1 else "non-tumor",
                "x_coord": int(r["x_coord"]),
                "y_coord": int(r["y_coord"]),
            }
        )
    return {"total": total, "offset": offset, "limit": limit, "items": items}


@app.get("/api/patches/{image_id}/image")
def get_patch_image(
    image_id: int,
    stain: str = Query(default="raw", pattern="^(raw|macenko|macenko_norm|reinhard|reinhard_norm|augmented|stain_aug)$"),
) -> Response:
    df = _get_manifest()
    row = df[df["image_id"] == image_id]
    if len(row) == 0:
        raise HTTPException(status_code=404, detail=f"Patch image_id={image_id} not found.")
    fn = str(row.iloc[0]["filename"])
    img_path = PATCHES_DIR / fn
    if not img_path.exists():
        raise HTTPException(status_code=404, detail=f"Patch file missing on disk: {fn}")
    img = Image.open(img_path).convert("RGB")
    if stain != "raw":
        mac, rei = _get_normalizers()
        img = apply_stain_mode(img, stain, macenko=mac, reinhard=rei, rng=np.random.default_rng(image_id % 10000))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png", headers={"Cache-Control": "public, max-age=3600"})


@app.get("/api/preprocessing/compare/{image_id}")
def preprocessing_compare(image_id: int, aug_seed: int = Query(default=42)) -> dict:
    """Return real side-by-side preprocessing outputs + CIE76 ΔE shift vs raw patch."""
    df = _get_manifest()
    rows = df[df["image_id"] == image_id]
    if len(rows) == 0:
        raise HTTPException(status_code=404, detail=f"Patch {image_id} not found.")
    r = rows.iloc[0]
    raw_img = Image.open(PATCHES_DIR / str(r["filename"])).convert("RGB")
    raw_arr = np.asarray(raw_img, dtype=np.uint8)
    raw_lab = _rgb_to_lab(raw_arr).mean(axis=(0, 1))
    mac, rei = _get_normalizers()

    outputs = []
    for mode, label, desc in [
        ("raw", "Baseline (Raw RGB)", "Unmodified 96×96 H&E patch with no chromatic correction."),
        ("macenko_norm", "Macenko Normalisation", "SVD optical-density deconvolution matched to Source Centre 0 stain vectors."),
        ("reinhard_norm", "Reinhard Normalisation", "CIE L*a*b* mean/std statistical colour transfer to Source Centre 0."),
        ("stain_aug", "H&E Stain Augmentation", f"Stochastic H/E concentration & stain-matrix perturbation (seed={aug_seed})."),
    ]:
        out_img = apply_stain_mode(raw_img, mode, macenko=mac, reinhard=rei, rng=np.random.default_rng(aug_seed))
        arr = np.asarray(out_img, dtype=np.uint8)
        lab = _rgb_to_lab(arr).mean(axis=(0, 1))
        de = float(np.linalg.norm(lab - raw_lab))
        rgb = arr.mean(axis=(0, 1))
        outputs.append(
            {
                "mode": mode,
                "label": label,
                "description": desc,
                "delta_e_vs_raw": round(de, 2),
                "rgb_mean": [round(float(x), 1) for x in rgb],
                "lab_mean": [round(float(x), 1) for x in lab],
                "data_url": _img_to_data_url(out_img),
            }
        )

    return {
        "image_id": int(r["image_id"]),
        "center": int(r["center"]),
        "center_name": CENTER_METADATA.get(int(r["center"]), {}).get("name", f"Centre {r['center']}"),
        "scanner": CENTER_METADATA.get(int(r["center"]), {}).get("scanner", "Unknown"),
        "slide": int(r["slide"]),
        "label": int(r["label"]),
        "label_name": "tumor" if int(r["label"]) == 1 else "non-tumor",
        "reference_normalizer": {
            "reference_centers": [0, 3, 4],
            "macenko_max_c_ref": [round(float(x), 4) for x in mac.max_c_ref],
            "reinhard_target_mean": [round(float(x), 2) for x in rei.target_mean],
            "reinhard_target_std": [round(float(x), 2) for x in rei.target_std],
        },
        "variants": outputs,
    }


@app.get("/api/slides")
def list_slides(center: Optional[int] = Query(default=None)) -> dict:
    sdf = _get_slide_df()
    mil_path = RESULTS_DIR / "attention_mil_results.json"
    mil_slides: Dict[str, dict] = {}
    if mil_path.exists():
        mil_data = json.loads(mil_path.read_text(encoding="utf-8"))
        slides_map = mil_data.get("slides", {})
        if "phikon" in slides_map:
            mil_slides = slides_map["phikon"]
        elif slides_map:
            mil_slides = next(iter(slides_map.values()))

    rows = []
    for _, r in sdf.iterrows():
        c = int(r["center"])
        if center is not None and c != center:
            continue
        s_id = str(r["slide_id"])
        pred_info = mil_slides.get(s_id)
        rows.append(
            {
                "slide_id": s_id,
                "center": c,
                "center_name": CENTER_METADATA.get(c, {}).get("name", f"Centre {c}"),
                "scanner": CENTER_METADATA.get(c, {}).get("scanner", "Unknown"),
                "wilds_split": str(r["wilds_split"]),
                "slide": int(r["slide"]),
                "patient": int(r["patient"]),
                "node": int(r["node"]),
                "n_patches": int(r["n_patches"]),
                "n_tumor_patches": int(r["n_tumor_patches"]),
                "tumor_fraction": float(r["tumor_fraction"]),
                "stage": str(r["stage"]),
                "slide_label": int(r["slide_label"]),
                "mil_tumor_prob": pred_info["slide_tumor_prob"] if pred_info else None,
            }
        )
    rows.sort(key=lambda x: (-x["n_patches"], x["center"], x["slide"]))
    return {"slides": rows}


@app.get("/api/slides/{slide_id}/viewer")
def get_slide_viewer(slide_id: str, backbone: str = Query(default="phikon")) -> dict:
    sdf = _get_slide_df()
    match = sdf[sdf["slide_id"] == slide_id]
    if len(match) == 0:
        raise HTTPException(status_code=404, detail=f"Slide {slide_id} not found.")
    srow = match.iloc[0]
    df = _get_manifest()
    indices = list(srow["indices"])

    mil_data = _read_json_or_404(
        RESULTS_DIR / "attention_mil_results.json",
        "Attention-MIL predictions not yet generated.",
    )
    available_backbones = sorted(mil_data.get("slides", {}).keys())
    csv_path = RESULTS_DIR / "patch_predictions.csv"
    patch_predictions = []
    if csv_path.exists():
        for chunk in pd.read_csv(csv_path, chunksize=50000):
            mask = (chunk.protocol == "loco") & (chunk.strategy == "raw_linear")
            available_backbones = sorted(set(available_backbones).union(chunk.loc[mask, "backbone"]))
            patch_predictions.append(chunk.loc[mask & chunk.image_id.isin(df.iloc[indices].image_id)])
    selected_bb = backbone if backbone in available_backbones else (available_backbones[0] if available_backbones else backbone)
    pred_slide = mil_data.get("slides", {}).get(selected_bb, {}).get(slide_id)

    attn_map: Dict[int, float] = {}
    prob_map: Dict[int, float] = {}
    if patch_predictions:
        preds = pd.concat(patch_predictions)
        prob_map = preds[preds.backbone == selected_bb].groupby("image_id").probability.mean().to_dict()
    if pred_slide:
        for iid, aw, pp in zip(pred_slide["patch_image_ids"], pred_slide["attention_weights"], pred_slide["patch_probs"]):
            attn_map[int(iid)] = float(aw)
            if pp is not None:
                prob_map[int(iid)] = float(pp)

    patches = []
    xs, ys = [], []
    for idx in indices:
        r = df.iloc[int(idx)]
        iid = int(r["image_id"])
        x, y = int(r["x_coord"]), int(r["y_coord"])
        xs.append(x)
        ys.append(y)
        patches.append(
            {
                "image_id": iid,
                "filename": str(r["filename"]),
                "x_coord": x,
                "y_coord": y,
                "ground_truth": int(r["label"]),
                "pred_prob": prob_map.get(iid),
                "attention_weight": attn_map.get(iid),
            }
        )

    max_attn = max((p["attention_weight"] or 0.0) for p in patches) if patches else 1.0
    for p in patches:
        p["attention_norm"] = round((p["attention_weight"] or 0.0) / max(max_attn, 1e-8), 4)

    c = int(srow["center"])
    return {
        "slide_id": slide_id,
        "center": c,
        "center_name": CENTER_METADATA.get(c, {}).get("name", f"Centre {c}"),
        "institution": CENTER_METADATA.get(c, {}).get("institution", "Unknown"),
        "scanner": CENTER_METADATA.get(c, {}).get("scanner", "Unknown"),
        "wilds_split": str(srow["wilds_split"]),
        "patient": int(srow["patient"]),
        "node": int(srow["node"]),
        "slide": int(srow["slide"]),
        "stage": str(srow["stage"]),
        "slide_label": int(srow["slide_label"]),
        "n_patches": int(srow["n_patches"]),
        "n_tumor_patches": int(srow["n_tumor_patches"]),
        "tumor_fraction": float(srow["tumor_fraction"]),
        "backbone": selected_bb,
        "available_backbones": available_backbones,
        "mil_slide_tumor_prob": pred_slide["slide_tumor_prob"] if pred_slide else None,
        "mil_slide_pred": pred_slide["slide_pred"] if pred_slide else None,
        "bounds": {
            "min_x": min(xs) if xs else 0,
            "max_x": max(xs) if xs else 1,
            "min_y": min(ys) if ys else 0,
            "max_y": max(ys) if ys else 1,
        },
        "patches": patches,
    }


@app.get("/api/experiments/configs")
def list_experiment_configs() -> dict:
    configs = []
    if CONFIGS_DIR.exists():
        for p in sorted(CONFIGS_DIR.glob("*.yaml")):
            try:
                data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
                configs.append({"file": p.name, **data})
            except Exception:
                continue
    return {"configs": configs}


@app.post("/api/experiments/run")
def launch_experiment(req: RunExperimentRequest) -> dict:
    """Launch a real background experiment on cached embeddings."""
    exp_id = f"ps_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    cfg = req.model_dump()
    if not cfg.get("name"):
        cfg["name"] = f"{req.backbone}_{req.stain_strategy}_{req.head}_c{req.target_center}"

    job_state: dict = {
        "exp_id": exp_id,
        "name": cfg["name"],
        "status": "queued",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": cfg,
        "logs": [f"Queued experiment {exp_id}..."],
        "metrics": None,
        "confusion_matrix": None,
        "runtime_seconds": None,
        "error": None,
    }
    with _JOBS_LOCK:
        _ACTIVE_JOBS[exp_id] = job_state

    def _worker() -> None:
        with _JOBS_LOCK:
            _ACTIVE_JOBS[exp_id]["status"] = "running"

        def _on_log(line: str) -> None:
            with _JOBS_LOCK:
                _ACTIVE_JOBS[exp_id]["logs"].append(line)

        result = execute_single_experiment(cfg, exp_id=exp_id, log_fn=_on_log)
        with _JOBS_LOCK:
            _ACTIVE_JOBS[exp_id] = result

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    return {"exp_id": exp_id, "status": "queued", "message": "Real experiment launched in background."}


@app.get("/api/experiments/jobs")
def list_experiment_jobs() -> dict:
    merged: Dict[str, dict] = {}
    if RUNS_DIR.exists():
        for p in sorted(RUNS_DIR.glob("*.json"), reverse=True):
            try:
                rec = json.loads(p.read_text(encoding="utf-8"))
                merged[rec["exp_id"]] = rec
            except Exception:
                continue
    with _JOBS_LOCK:
        for k, v in _ACTIVE_JOBS.items():
            merged[k] = v
    items = sorted(merged.values(), key=lambda x: x.get("timestamp_utc", ""), reverse=True)
    return {"jobs": items[:50]}


@app.get("/api/experiments/jobs/{exp_id}")
def get_experiment_job(exp_id: str) -> dict:
    with _JOBS_LOCK:
        if exp_id in _ACTIVE_JOBS:
            return _ACTIVE_JOBS[exp_id]
    p = RUNS_DIR / f"{exp_id}.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    raise HTTPException(status_code=404, detail=f"Experiment job {exp_id} not found.")


@app.get("/api/experiments/summary")
def experiments_summary() -> dict:
    meta = _read_json_or_404(RESULTS_DIR / "run_metadata.json", "Experiments have not been executed yet.")
    abl = _read_json_or_404(RESULTS_DIR / "ablations.json", "Ablations missing.")
    loco = _read_json_or_404(RESULTS_DIR / "loco_results.json", "LOCO missing.")
    mil = _read_json_or_404(RESULTS_DIR / "attention_mil_results.json", "Attention-MIL missing.")
    return {
        "metadata": meta,
        "ablations_count": len(abl.get("results", [])),
        "loco_count": len(loco.get("results", [])),
        "mil_summary": mil.get("summary", []),
        "published_baselines": FULL_WILDS_CORPUS_STATS["published_baselines"],
    }


@app.get("/api/experiments/ablations")
def experiments_ablations() -> dict:
    return _read_json_or_404(RESULTS_DIR / "ablations.json", "Ablations not found.")


@app.get("/api/experiments/loco")
def experiments_loco() -> dict:
    return _read_json_or_404(RESULTS_DIR / "loco_results.json", "LOCO results not found.")


@app.get("/api/experiments/few-shot")
def experiments_few_shot() -> dict:
    return _read_json_or_404(RESULTS_DIR / "few_shot_results.json", "Few-shot results not found.")


@app.get("/api/experiments/mil")
def experiments_mil() -> dict:
    data = _read_json_or_404(RESULTS_DIR / "attention_mil_results.json", "MIL results not found.")
    return {"metadata": data.get("metadata"), "summary": data.get("summary", [])}


@app.get("/api/experiments/errors")
def experiments_errors() -> dict:
    return _read_json_or_404(RESULTS_DIR / "error_analysis.json", "Error analysis not found.")


@app.get("/api/insights/summary")
def insights_summary() -> dict:
    """Compute data-driven research insights dynamically from saved result JSONs."""
    abl = _read_json_or_404(RESULTS_DIR / "ablations.json", "No ablation results yet.")
    loco = _read_json_or_404(RESULTS_DIR / "loco_results.json", "No LOCO results yet.")
    mil = _read_json_or_404(RESULTS_DIR / "attention_mil_results.json", "No MIL results yet.")
    fs = _read_json_or_404(RESULTS_DIR / "few_shot_results.json", "No few-shot results yet.")

    abl_rows = abl.get("results", [])
    loco_rows = loco.get("results", [])
    mil_rows = mil.get("summary", [])
    findings: List[dict] = []

    if abl_rows:
        best_test = max(abl_rows, key=lambda r: r["test_accuracy"]["mean"] or 0.0)
        findings.append(
            {
                "id": "best_official_ood",
                "category": "Domain Generalisation",
                "headline": f"{best_test['backbone_name']} ({best_test['strategy_id']}) leads mirror pilot (Centre 2)",
                "metric": f"{(best_test['test_accuracy']['mean'] or 0) * 100:.1f}% Acc · AUROC {(best_test['test_auroc']['mean'] or 0):.3f}",
                "detail": "Computed over three random seeds [42, 123, 2024] trained exclusively on Centres 0, 3, and 4 with patient separation from C2. ID validation can share slides.",
                "source": "artifacts/protocol_v2/results/ablations.json",
            }
        )

    if loco_rows:
        best_loco = max(loco_rows, key=lambda r: r["worst_centre_accuracy"]["mean"] or 0.0)
        raw_same = next((r for r in loco_rows if r["backbone"] == best_loco["backbone"] and r["strategy_id"] == "raw_linear"), None)
        mac_same = next((r for r in loco_rows if r["backbone"] == best_loco["backbone"] and r["strategy_id"] == "macenko_linear"), None)
        findings.append(
            {
                "id": "best_worst_centre",
                "category": "Worst-Centre Robustness",
                "headline": f"{best_loco['backbone_name']} + {best_loco['strategy_id']} achieves the highest worst-centre accuracy",
                "metric": f"{(best_loco['worst_centre_accuracy']['mean'] or 0) * 100:.1f}% Worst (C{best_loco['worst_centre_id']}) · {(best_loco['centre_gap'] or 0) * 100:.1f}% Gap",
                "detail": (
                    f"Compared with raw_linear ({(raw_same['worst_centre_accuracy']['mean'] or 0)*100:.1f}% worst, {(raw_same['centre_gap'] or 0)*100:.1f}% gap)."
                    if raw_same
                    else "Measured across all five held-out hospital centres."
                ),
                "source": "artifacts/protocol_v2/results/loco_results.json",
            }
        )
        if raw_same and mac_same:
            delta_mac = (mac_same["mean_accuracy"] - raw_same["mean_accuracy"]) * 100.0
            findings.append(
                {
                    "id": "macenko_tradeoff",
                    "category": "Failure Mode · Stain Normalisation",
                    "headline": f"Rigid Macenko normalisation shifted {raw_same['backbone_name']} LOCO mean by {delta_mac:+.1f}%",
                    "metric": f"{mac_same['mean_accuracy']*100:.1f}% vs {raw_same['mean_accuracy']*100:.1f}%",
                    "detail": "Macenko was fitted separately in each training fold.",
                    "source": "artifacts/protocol_v2/results/loco_results.json",
                }
            )

    if mil_rows:
        best_mil = max(mil_rows, key=lambda r: r["overall_metrics"]["accuracy"] or 0.0)
        findings.append(
            {
                "id": "slide_mil",
                "category": "Slide-Level Attention-MIL",
                "headline": f"{best_mil['backbone_name']} reaches {best_mil['overall_metrics']['accuracy']*100:.1f}% slide accuracy across 50 WSIs",
                "metric": f"AUROC {best_mil['overall_metrics']['auroc']:.4f} · F1 {best_mil['overall_metrics']['f1']:.3f}",
                "detail": "Gated Attention-MIL (Ilse et al., 2018) evaluated strictly Leave-One-Centre-Out so every slide receives an out-of-centre prediction.",
                "source": "artifacts/protocol_v2/results/attention_mil_results.json",
            }
        )

    return {
        "has_results": len(findings) > 0,
        "findings": findings,
        "max_feasible_few_shot_k": fs.get("curves", [{}])[0].get("max_feasible_k") if fs.get("curves") else None,
        "limitations": [
            "The balanced pilot and the full WILDS benchmark are separate experiments.",
            "MahmoodLab/UNI and MahmoodLab/CONCH are gated on Hugging Face and await institutional-email approval + HF_TOKEN.",
            "The annotated patch cohort has no negative slides. Balanced slide budgets require more slides.",
            "Research prototype only: not validated for clinical diagnosis or patient care.",
        ],
    }


@app.get("/api/predictions/history")
def prediction_history() -> dict:
    if not HISTORY_PATH.exists():
        return {"history": []}
    try:
        items = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    except Exception:
        items = []
    return {"history": items}


@app.post("/api/inference/patch")
def infer_dataset_patch(req: PredictPatchRequest) -> dict:
    df = _get_manifest()
    rows = df[df["image_id"] == req.image_id]
    if len(rows) == 0:
        raise HTTPException(status_code=404, detail=f"Patch {req.image_id} not found.")
    r = rows.iloc[0]
    row_pos = int(rows.index[0])

    avail = check_model_availability(req.backbone)
    if avail["status"] == "gated_requires_token":
        raise HTTPException(status_code=403, detail=str(avail["status_detail"]))

    norm_mode = {"macenko": "macenko_norm", "reinhard": "reinhard_norm", "augmented": "stain_aug"}.get(
        req.stain_mode, req.stain_mode
    )
    started = time.perf_counter()
    feat_mat = _get_cached_feat_matrix(req.backbone, norm_mode)
    if feat_mat is not None and row_pos < len(feat_mat):
        try:
            pred = inference_engine.predict_cached_feature(feat_mat[row_pos], req.backbone, req.strategy_id)
            pred["source"] = "cached_real_embedding"
            pred["stain_mode"] = norm_mode
            pred["latency_ms"] = round((time.perf_counter()-started)*1000,3)
            pred["image_id"] = int(r["image_id"])
            pred["ground_truth"] = "tumor" if int(r["label"]) == 1 else "non-tumor"
            pred["ground_truth_label"] = int(r["label"])
            pred["center"] = int(r["center"])
            pred["slide"] = int(r["slide"])
            pred["patient"] = int(r["patient"])
            _append_prediction_history(
                {
                    "type": "dataset_patch",
                    "image_id": pred["image_id"],
                    "center": pred["center"],
                    "backbone": pred["backbone_name"],
                    "strategy_id": pred["strategy_id"],
                    "stain_mode": pred["stain_mode"],
                    "tumor_probability": pred["tumor_probability"],
                    "prediction": pred["prediction"],
                    "ground_truth": pred["ground_truth"],
                }
            )
            return pred
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    img = Image.open(PATCHES_DIR / str(r["filename"])).convert("RGB")
    try:
        pred = inference_engine.predict_image(img, req.backbone, req.strategy_id, req.stain_mode)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    pred["source"] = "live_pytorch_forward_pass"
    pred["image_id"] = int(r["image_id"])
    pred["ground_truth"] = "tumor" if int(r["label"]) == 1 else "non-tumor"
    pred["ground_truth_label"] = int(r["label"])
    pred["center"] = int(r["center"])
    pred["slide"] = int(r["slide"])
    pred["patient"] = int(r["patient"])
    _append_prediction_history(
        {
            "type": "dataset_patch_live",
            "image_id": pred["image_id"],
            "center": pred["center"],
            "backbone": pred["backbone_name"],
            "strategy_id": pred["strategy_id"],
            "stain_mode": pred["stain_mode"],
            "tumor_probability": pred["tumor_probability"],
            "prediction": pred["prediction"],
            "ground_truth": pred["ground_truth"],
        }
    )
    return pred


@app.post("/api/inference/compare")
def compare_patch_models(req: ComparePatchRequest) -> dict:
    df = _get_manifest()
    rows = df[df["image_id"] == req.image_id]
    if len(rows) == 0:
        raise HTTPException(status_code=404, detail=f"Patch {req.image_id} not found.")
    r = rows.iloc[0]
    row_pos = int(rows.index[0])
    norm_mode = {"macenko": "macenko_norm", "reinhard": "reinhard_norm", "augmented": "stain_aug"}.get(
        req.stain_mode, req.stain_mode
    )

    ckpts = inference_engine.list_trained_checkpoints()
    comparisons = []
    for ck in ckpts:
        bb, sid = ck["backbone"], ck["strategy_id"]
        fm = _get_cached_feat_matrix(bb, norm_mode)
        if fm is None or row_pos >= len(fm):
            continue
        try:
            comparisons.append(inference_engine.predict_cached_feature(fm[row_pos], bb, sid))
        except Exception:
            continue

    return {
        "image_id": int(r["image_id"]),
        "center": int(r["center"]),
        "slide": int(r["slide"]),
        "patient": int(r["patient"]),
        "ground_truth": "tumor" if int(r["label"]) == 1 else "non-tumor",
        "ground_truth_label": int(r["label"]),
        "stain_mode": norm_mode,
        "predictions": comparisons,
    }


@app.post("/api/inference/upload")
async def infer_uploaded_image(
    file: UploadFile = File(...),
    backbone: str = Form(default="phikon"),
    strategy_id: str = Form(default="raw_adapter"),
    stain_mode: str = Form(default="raw"),
) -> dict:
    avail = check_model_availability(backbone)
    if avail["status"] == "gated_requires_token":
        raise HTTPException(status_code=403, detail=str(avail["status_detail"]))
    content = await file.read()
    try:
        img = Image.open(io.BytesIO(content)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image upload: {exc}") from exc
    try:
        pred = inference_engine.predict_image(img, backbone, strategy_id, stain_mode)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    pred["source"] = "live_upload_inference"
    pred["filename"] = file.filename
    _append_prediction_history(
        {
            "type": "upload",
            "filename": file.filename,
            "backbone": pred["backbone_name"],
            "strategy_id": pred["strategy_id"],
            "stain_mode": pred["stain_mode"],
            "tumor_probability": pred["tumor_probability"],
            "prediction": pred["prediction"],
            "ground_truth": None,
        }
    )
    return pred


@app.get("/api/docs/reproducibility")
def docs_reproducibility() -> dict:
    meta_path = RESULTS_DIR / "run_metadata.json"
    run_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
    feat_summary_path = FEATURES_DIR / "extraction_summary.json"
    feat_summary = json.loads(feat_summary_path.read_text(encoding="utf-8")) if feat_summary_path.exists() else None
    return {
        "project": "PathShift — MD6 Pathology Foundation Models Under Stain and Scanner Shift, With Few Labels",
        "author": "Shreeya Khanal (Team 53, 22AIE213)",
        "dataset_license": "CC0 1.0 Universal (CAMELYON17 / Radboud UMC)",
        "api_docs_url": "http://127.0.0.1:8000/docs",
        "commands": [
            "python -m ml.data.download_cohort --per-center-per-class 120",
            "python -m ml.experiments.extract_features --backbones phikon densenet121_imagenet resnet50_imagenet --stain-modes raw macenko_norm reinhard_norm stain_aug",
            "python -m ml.run_experiment --config configs/baseline_resnet50.yaml",
            "python -m ml.experiments.run_experiments --backbones phikon densenet121_imagenet resnet50_imagenet",
            "uvicorn backend.main:app --host 127.0.0.1 --port 8000",
            "cd frontend && npm.cmd run dev",
        ],
        "full_scale_commands": [
            "python -m ml.data.download_full_wilds --output-dir data/wilds_full --extract",
            "$env:HF_TOKEN=\"<your_approved_institutional_token>\"",
            "python -m ml.experiments.extract_features --backbones uni conch phikon resnet50_imagenet densenet121_imagenet --device cuda",
            "python -m ml.experiments.run_experiments --backbones uni conch phikon resnet50_imagenet densenet121_imagenet",
        ],
        "gated_models_setup": {
            "uni": MODEL_REGISTRY["uni"]["setup_command"],
            "conch": MODEL_REGISTRY["conch"]["setup_command"],
        },
        "latest_run_metadata": run_meta,
        "feature_extraction_summary": feat_summary,
        "integrity_guarantees": [
            "Pilot metrics recalculated from saved predictions. Official full run pending.",
            "Held-out centres are patient disjoint. ID validation can share slides with training.",
            "Target stain normalizers (Macenko & Reinhard) fitted on training patches separately for each protocol and fold.",
            "Gated UNI & CONCH models explicitly reported as gated_requires_token until HF_TOKEN is supplied.",
            "Published WILDS DenseNet-121 ERM metrics separated into literature_reference.",
            "Few-shot K-values exceeding cohort slide count marked insufficient_slides_in_cohort rather than extrapolated.",
            "Experimental research prototype only — not intended or validated for clinical diagnosis.",
        ],
    }
