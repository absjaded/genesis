"""THINGS-data verified loader, metadata alignment checks, and ROI/vision extractors.

All remote URLs target official OpenNeuro ds004192, OSF f5rn6 (THINGS-data behavior),
and OSF jum2f (THINGS database metadata and images). Zero restricted/private files.
"""

from __future__ import annotations

import csv
import io
import json
import os
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .metrics import effective_rank, triplet_odd_one_out_accuracy


OPENNEURO_ICA_BASE = (
    "https://s3.amazonaws.com/openneuro.org/ds004192/derivatives/ICA-betas"
)

OSF_BEHAVIOR_URLS = {
    "spose_embedding_66d_sorted.txt": "https://osf.io/download/nfbp3/",
    "spose_similarity.mat": "https://osf.io/download/w75eu/",
    "trainset.txt": "https://osf.io/download/5mwts/",
    "validationset.txt": "https://osf.io/download/b2a4j/",
    "testset1.txt": "https://osf.io/download/yc6qm/",
    "testset2.txt": "https://osf.io/download/sbazc/",
    "testset3.txt": "https://osf.io/download/tvsmd/",
}

OSF_IMAGES_ZIP_URL = "https://osf.io/download/rdxy2/"
OSF_IMAGES_PASSWORD = b"things4all"

EARLY_VISUAL_ROIS = ("V1", "V2", "V3")
VENTRAL_HIGH_ROIS = (
    "hV4",
    "VO1",
    "VO2",
    "LO1 (prf)",
    "LO2 (prf)",
    "TO1",
    "TO2",
    "lEBA",
    "rEBA",
    "lFFA",
    "rFFA",
    "lOFA",
    "rOFA",
    "lPPA",
    "rPPA",
    "lLOC",
    "rLOC",
    "IT",
)


def _download_file(url: str, dest: Path, force: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force and dest.stat().st_size > 0:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "genesis-stage2-probe/1.0"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    downloaded = 0
    next_log = 256 * 1024 * 1024
    with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        if total > 50 * 1024 * 1024:
            print(f"[download] {dest.name} ({total/1e9:.2f} GB)...", flush=True)
        while True:
            chunk = resp.read(4 * 1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            downloaded += len(chunk)
            if downloaded >= next_log:
                pct = f" ({100*downloaded/total:.0f}%)" if total else ""
                print(f"[download] {dest.name}: {downloaded/1e9:.2f} GB{pct}", flush=True)
                next_log += 256 * 1024 * 1024
    tmp.replace(dest)
    return dest


def _resolve_jum2f_metadata_urls() -> Dict[str, str]:
    """Fetch canonical OSF jum2f file download links for concepts-metadata and image-paths."""
    urls: Dict[str, str] = {}
    top = json.loads(
        urllib.request.urlopen(
            "https://api.osf.io/v2/nodes/jum2f/files/osfstorage/", timeout=30
        )
        .read()
        .decode("utf-8")
    )
    for item in top.get("data", []):
        name = item["attributes"]["name"]
        if name == "concepts-metadata_things.tsv":
            urls["concepts-metadata_things.tsv"] = item["links"]["download"]
        elif name == "01_image-level":
            rel = item["relationships"]["files"]["links"]["related"]["href"]
            sub = json.loads(urllib.request.urlopen(rel, timeout=30).read().decode("utf-8"))
            for s in sub.get("data", []):
                if s["attributes"]["name"] == "image-paths.csv":
                    urls["image-paths.csv"] = s["links"]["download"]
        elif name == "03_category-level":
            rel = item["relationships"]["files"]["links"]["related"]["href"]
            sub = json.loads(urllib.request.urlopen(rel, timeout=30).read().decode("utf-8"))
            for s in sub.get("data", []):
                if s["attributes"]["name"] == "category53_wide-format.tsv":
                    urls["category53_wide-format.tsv"] = s["links"]["download"]
    return urls


def load_stimulus_metadata(csv_path: Path) -> List[Dict[str, str]]:
    """Read OpenNeuro stimulus-metadata.tsv (comma-separated)."""
    with open(csv_path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter=","))


def load_concepts_metadata(tsv_path: Path) -> List[Dict[str, str]]:
    """Read canonical 1,854-row THINGS concepts-metadata_things.tsv in official order."""
    with open(tsv_path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def _concept_order_key(uid: str) -> str:
    """Normalizes concept ID for comparison across metadata tables."""
    return uid.strip()


def download_and_verify_metadata(
    cache_dir: Path,
    subjects: Sequence[str] = ("sub-01", "sub-02", "sub-03"),
) -> Dict:
    """Download lightweight THINGS metadata & behavioral files and audit alignment/counts."""
    meta_dir = cache_dir / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)

    # 1. Resolve and download jum2f metadata + category lookup for semantic sanity check
    jum2f_urls = _resolve_jum2f_metadata_urls()
    concepts_path = _download_file(
        jum2f_urls["concepts-metadata_things.tsv"],
        meta_dir / "concepts-metadata_things.tsv",
    )
    imgpaths_path = _download_file(
        jum2f_urls["image-paths.csv"],
        meta_dir / "image-paths.csv",
    )

    # 2. Download SPoSE 66-d embedding and behavioral triplet splits (train excluded here for lightweight local check)
    spose_path = _download_file(
        OSF_BEHAVIOR_URLS["spose_embedding_66d_sorted.txt"],
        meta_dir / "spose_embedding_66d_sorted.txt",
    )
    val_path = _download_file(
        OSF_BEHAVIOR_URLS["validationset.txt"],
        meta_dir / "validationset.txt",
    )
    test_paths = {
        k: _download_file(OSF_BEHAVIOR_URLS[k], meta_dir / k)
        for k in ("testset1.txt", "testset2.txt", "testset3.txt")
    }

    # 3. Download fMRI stimulus metadata per subject (0.40 MB each)
    subj_meta: Dict[str, List[Dict[str, str]]] = {}
    for sub in subjects:
        url = f"{OPENNEURO_ICA_BASE}/{sub}/voxel-metadata/{sub}_task-things_stimulus-metadata.tsv"
        p = _download_file(url, meta_dir / f"{sub}_stimulus-metadata.tsv")
        subj_meta[sub] = load_stimulus_metadata(p)

    # 4. Canonical THINGS concept & image path index checks
    concepts_rows = load_concepts_metadata(concepts_path)
    uid_list = [_concept_order_key(r["uniqueID"]) for r in concepts_rows]
    uid_to_idx = {u: i for i, u in enumerate(uid_list)}
    sorted_uid_list = sorted(uid_list)
    is_already_alphabetical = uid_list == sorted_uid_list

    with open(imgpaths_path, "r", encoding="utf-8") as f:
        all_img_paths = [line.strip() for line in f if line.strip()]
    basename_to_relpath = {Path(p).name: p for p in all_img_paths}

    # Check fMRI subject trial structure & overlap
    subj_summaries = {}
    shared_concepts: Optional[set] = None
    shared_stimuli: Optional[set] = None
    for sub, rows in subj_meta.items():
        c_all = {r["concept"].strip() for r in rows}
        c_tr = {r["concept"].strip() for r in rows if r["trial_type"].strip() == "train"}
        c_te = {r["concept"].strip() for r in rows if r["trial_type"].strip() == "test"}
        s_all = {r["stimulus"].strip() for r in rows}
        s_tr = {r["stimulus"].strip() for r in rows if r["trial_type"].strip() == "train"}
        s_te = {r["stimulus"].strip() for r in rows if r["trial_type"].strip() == "test"}
        if shared_concepts is None:
            shared_concepts = c_all
            shared_stimuli = s_all
        else:
            shared_concepts &= c_all
            shared_stimuli &= s_all
        subj_summaries[sub] = {
            "total_trials": len(rows),
            "n_train_trials": sum(1 for r in rows if r["trial_type"].strip() == "train"),
            "n_test_trials": sum(1 for r in rows if r["trial_type"].strip() == "test"),
            "unique_concepts": len(c_all),
            "train_concepts": len(c_tr),
            "test_concepts": len(c_te),
            "train_test_concept_overlap": len(c_tr & c_te),
            "unique_stimuli": len(s_all),
            "train_stimuli": len(s_tr),
            "test_stimuli": len(s_te),
            "train_test_stim_overlap": len(s_tr & s_te),
            "concept_uid_match": len(c_all & set(uid_list)),
            "stim_image_path_match": len(s_all & set(basename_to_relpath.keys())),
        }

    # 5. Load SPoSE 66-d matrix and verify both odd-one-out accuracy and concept-index alignment
    spose = np.loadtxt(spose_path, dtype=np.float64)
    val_triplets = np.loadtxt(val_path, dtype=np.int64)
    val_acc, _ = triplet_odd_one_out_accuracy(spose, val_triplets, similarity="dot")

    # Test semantic neighborhood coherence assuming uniqueID row order (e.g., dog, banana)
    probe_neighbors = {}
    for anchor_uid in ("dog", "banana", "airplane", "hammer"):
        if anchor_uid in uid_to_idx:
            i = uid_to_idx[anchor_uid]
            sims = spose @ spose[i]
            top_idx = np.argsort(sims)[::-1][1:7]
            probe_neighbors[anchor_uid] = [uid_list[j] for j in top_idx]

    # 6. Restrict behavioral triplets to triplets whose 3 concepts all belong to the 720 fMRI concepts
    fmri_uid_set = shared_concepts or set()
    fmri_idx_set = {uid_to_idx[u] for u in fmri_uid_set if u in uid_to_idx}

    def filter_triplets_summary(arr: np.ndarray) -> Dict[str, int]:
        mask = np.isin(arr[:, 0], list(fmri_idx_set)) & np.isin(
            arr[:, 1], list(fmri_idx_set)
        ) & np.isin(arr[:, 2], list(fmri_idx_set))
        return {"total_triplets": int(len(arr)), "inside_720_fmri": int(mask.sum())}

    triplet_stats = {"validationset": filter_triplets_summary(val_triplets)}
    for k, tp in test_paths.items():
        arr = np.loadtxt(tp, dtype=np.int64)
        triplet_stats[k.replace(".txt", "")] = filter_triplets_summary(arr)

    return {
        "n_things_concepts": len(uid_list),
        "unique_id_already_alphabetical": is_already_alphabetical,
        "spose_shape": list(spose.shape),
        "spose_validationset_dot_accuracy": float(val_acc),
        "semantic_neighbor_sanity_check": probe_neighbors,
        "subjects": subj_summaries,
        "shared_across_all_subjects": {
            "concepts": len(shared_concepts or ()),
            "stimuli": len(shared_stimuli or ()),
        },
        "behavioral_triplets_within_720_fmri": triplet_stats,
        "note_expected_5fold_disjoint_val_triplets_per_fold": (
            "With 1/5 concepts held out (~144 concepts), (1/5)^3 = 1/125 of inside_720 triplets "
            "have all 3 items strictly unseen in each fold; additionally trainset.txt (~4.2M triplets) "
            "supplies ~250k+ in-720 triplets across folds."
        ),
    }


def extract_fmri_subject_rois(
    sub: str,
    cache_dir: Path,
    cleanup_h5: bool = True,
    max_reliable_voxels: int = 2048,
) -> Path:
    """Download one subject's HDF5 betas + voxel-metadata from OpenNeuro S3, slice clean ROIs, and delete raw HDF5."""
    import h5py
    import pandas as pd

    out_path = cache_dir / "fmri_cached" / f"{sub}_rois.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        return out_path

    meta_dir = cache_dir / "metadata"
    stim_path = _download_file(
        f"{OPENNEURO_ICA_BASE}/{sub}/voxel-metadata/{sub}_task-things_stimulus-metadata.tsv",
        meta_dir / f"{sub}_stimulus-metadata.tsv",
    )
    vox_path = _download_file(
        f"{OPENNEURO_ICA_BASE}/{sub}/voxel-metadata/{sub}_task-things_voxel-metadata.tsv",
        meta_dir / f"{sub}_voxel-metadata.tsv",
    )
    h5_url = f"{OPENNEURO_ICA_BASE}/{sub}/voxel-metadata/{sub}_task-things_voxel-wise-responses.h5"
    h5_path = _download_file(h5_url, cache_dir / "tmp_h5" / f"{sub}_responses.h5")

    stim_df = pd.read_csv(stim_path, sep=",")
    vox_df = pd.read_csv(vox_path, sep=",")

    early_mask = np.zeros(len(vox_df), dtype=bool)
    for col in EARLY_VISUAL_ROIS:
        if col in vox_df.columns:
            early_mask |= vox_df[col].to_numpy() > 0

    ventral_mask = np.zeros(len(vox_df), dtype=bool)
    for col in VENTRAL_HIGH_ROIS:
        if col in vox_df.columns:
            ventral_mask |= vox_df[col].to_numpy() > 0

    # Combined anatomical visual cortex mask + optional reliability diagnostic indices
    nc = vox_df["nc_singletrial"].to_numpy(dtype=np.float32)
    visual_mask = (early_mask | ventral_mask) & (nc > 0.0)
    vis_indices = np.where(visual_mask)[0]
    if len(vis_indices) > max_reliable_voxels:
        top_rel = np.argsort(nc[vis_indices])[::-1][:max_reliable_voxels]
        vis_indices = np.sort(vis_indices[top_rel])

    # Strictly anatomical union of early + ventral ROIs (zero test-set nc selection!)
    all_keep = np.unique(
        np.concatenate([np.where(early_mask)[0], np.where(ventral_mask)[0]])
    )

    # Chunked low-RAM HDF5 slice reader (avoids loading full ~15 GB dataset into Colab RAM)
    n_voxels = len(vox_df)
    n_trials = len(stim_df)
    with h5py.File(h5_path, "r") as hf:
        ds = None
        if "ResponseData" in hf:
            cand = hf["ResponseData"]
            if isinstance(cand, h5py.Group) and "block0_values" in cand:
                ds = cand["block0_values"]
            elif isinstance(cand, h5py.Dataset):
                ds = cand
        if ds is None:
            best_size = -1
            def _visitor(name, obj):
                nonlocal ds, best_size
                if isinstance(obj, h5py.Dataset) and obj.ndim == 2:
                    if n_voxels in obj.shape and n_trials in obj.shape and obj.size > best_size:
                        ds = obj
                        best_size = obj.size
            hf.visititems(_visitor)
        if ds is None:
            raise RuntimeError(f"Could not locate 2D beta dataset in {h5_path}")

        print(f"[{sub}] Reading HDF5 shape={ds.shape}, keeping {len(all_keep)} anatomical ROI voxels...", flush=True)
        keep_mask = np.zeros(n_voxels, dtype=bool)
        keep_mask[all_keep] = True
        if ds.shape[0] == n_voxels and ds.shape[1] == n_trials:
            parts = []
            step = 4096
            for start in range(0, n_voxels, step):
                end = min(n_voxels, start + step)
                sub_mask = keep_mask[start:end]
                if not np.any(sub_mask):
                    continue
                block = ds[start:end, :]
                parts.append(np.asarray(block[sub_mask], dtype=np.float32))
            betas_sub = np.vstack(parts).T  # shape (n_trials, len(all_keep))
        elif ds.shape[0] == n_trials and ds.shape[1] == n_voxels:
            parts = []
            step = 512
            for start in range(0, n_trials, step):
                end = min(n_trials, start + step)
                block = ds[start:end, :]
                parts.append(np.asarray(block[:, all_keep], dtype=np.float32))
            betas_sub = np.vstack(parts)
        else:
            raise RuntimeError(
                f"[{sub}] Unexpected HDF5 shape {ds.shape} vs n_voxels={n_voxels}, n_trials={n_trials}"
            )

    betas_sub = np.nan_to_num(betas_sub, nan=0.0, posinf=0.0, neginf=0.0)
    early_pos = np.searchsorted(all_keep, np.where(early_mask)[0])
    ventral_pos = np.searchsorted(all_keep, np.where(ventral_mask)[0])
    rel_pos = np.searchsorted(all_keep, vis_indices)

    np.savez_compressed(
        out_path,
        betas=betas_sub,
        early_cols=early_pos,
        ventral_cols=ventral_pos,
        reliable_cols=rel_pos,
        nc_singletrial=nc[all_keep],
        stimulus=stim_df["stimulus"].to_numpy(dtype=str),
        concept=stim_df["concept"].to_numpy(dtype=str),
        trial_type=stim_df["trial_type"].to_numpy(dtype=str),
    )
    print(f"[{sub}] Cached {out_path.name} shape={betas_sub.shape} ({out_path.stat().st_size/1e6:.1f} MB)", flush=True)

    if cleanup_h5 and h5_path.exists():
        h5_path.unlink()
        print(f"[{sub}] Removed raw {h5_path.name}", flush=True)

    return out_path


def extract_vision_features(
    cache_dir: Path,
    required_basenames: Sequence[str],
    image_relpaths_map: Dict[str, str],
    batch_size: int = 64,
    cleanup_images: bool = True,
) -> Tuple[Path, Dict]:
    """Download THINGS images zip, extract only fMRI stimuli, and extract frozen DINOv2, OpenCLIP, and SigLIP embeddings."""
    import shutil
    import torch
    import timm
    from PIL import Image

    feat_path = cache_dir / "vision_features" / "things_fmri_vision_features.npz"
    prov_path = cache_dir / "vision_features" / "provenance.json"
    feat_path.parent.mkdir(parents=True, exist_ok=True)
    if feat_path.exists() and prov_path.exists():
        return feat_path, json.loads(prov_path.read_text(encoding="utf-8"))

    zip_path = _download_file(OSF_IMAGES_ZIP_URL, cache_dir / "tmp_img" / "images_THINGS.zip")
    img_root = cache_dir / "tmp_img" / "extracted"

    # Extract fast via compiled `unzip -o` (~15-30s); wipe partial prior extraction if present
    import subprocess
    needed_set = {image_relpaths_map[b] for b in required_basenames if b in image_relpaths_map}
    print(f"[vision] Unzipping {zip_path.name} cleanly with native unzip for {len(needed_set)} fMRI stimuli...", flush=True)
    unzip_bin = shutil.which("unzip")
    if unzip_bin is not None:
        if img_root.exists():
            shutil.rmtree(img_root, ignore_errors=True)
        img_root.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            [unzip_bin, "-q", "-o", "-P", OSF_IMAGES_PASSWORD.decode("ascii"), str(zip_path), "-d", str(img_root)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if proc.returncode not in (0, 1):
            raise RuntimeError(f"unzip failed ({proc.returncode}): {proc.stderr[:400]}")
        disk_basenames = {p.name: p for p in img_root.rglob("*.jpg")}
        ordered_paths = []
        for b in required_basenames:
            rel = image_relpaths_map[b]
            cand = img_root / rel
            if not cand.exists():
                rel_np = rel[7:] if rel.startswith("images/") else rel
                cand = img_root / rel_np
            if not cand.exists():
                cand = disk_basenames.get(b)
            if cand is None or not cand.exists():
                raise FileNotFoundError(f"Missing {b} ({rel}) after unzip into {img_root}")
            ordered_paths.append(cand)
        print(f"[vision] Verified {len(ordered_paths)} stimulus JPEGs ready on disk.", flush=True)
    else:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.setpassword(OSF_IMAGES_PASSWORD)
            all_members = zf.namelist()
            member_map = {m.lstrip("./"): m for m in all_members}
            basename_map = {Path(m).name: m for m in all_members if not m.endswith("/")}
            for idx, rel in enumerate(needed_set):
                if idx > 0 and idx % 1000 == 0:
                    print(f"[vision] Extracted {idx}/{len(needed_set)} JPEGs...", flush=True)
                out_img = img_root / rel
                if out_img.exists():
                    continue
                rel_no_prefix = rel[7:] if rel.startswith("images/") else rel
                cand = (
                    member_map.get(rel)
                    or member_map.get(rel_no_prefix)
                    or basename_map.get(Path(rel).name)
                )
                if cand is None:
                    raise FileNotFoundError(f"Missing {rel} inside {zip_path.name}")
                out_img.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(cand, "r") as src, open(out_img, "wb") as dst:
                    dst.write(src.read())
        ordered_paths = [img_root / image_relpaths_map[b] for b in required_basenames]

    device = "cuda" if torch.cuda.is_available() else "cpu"

    specs = {
        "dinov2": [
            "vit_base_patch14_reg4_dinov2.lvd142m",
            "vit_base_patch14_dinov2.lvd142m",
        ],
        "openclip": [
            "vit_base_patch16_clip_224.laion2b",
            "vit_base_patch16_clip_224.openai",
        ],
        "siglip": [
            "vit_base_patch16_siglip_224",
            "vit_base_patch16_siglip_224.webli",
        ],
    }

    extracted: Dict[str, np.ndarray] = {}
    provenance: Dict[str, Dict] = {}

    for key, candidates in specs.items():
        model = None
        chosen_name = None
        last_err = None
        for model_name in candidates:
            try:
                model = timm.create_model(model_name, pretrained=True, num_classes=0).to(device).eval()
                chosen_name = model_name
                break
            except Exception as err:
                last_err = err
        if model is None or chosen_name is None:
            raise RuntimeError(f"Failed loading {key} from {candidates}: {last_err}")

        print(f"[vision] Extracting {key} ({chosen_name}) on {device} for {len(ordered_paths)} images...", flush=True)
        data_cfg = timm.data.resolve_model_data_config(model)
        transform = timm.data.create_transform(**data_cfg, is_training=False)

        vecs = []
        with torch.no_grad():
            for i in range(0, len(ordered_paths), batch_size):
                batch_paths = ordered_paths[i : i + batch_size]
                imgs = torch.stack(
                    [transform(Image.open(p).convert("RGB")) for p in batch_paths]
                ).to(device)
                feats = model(imgs).detach().cpu().numpy().astype(np.float32)
                vecs.append(feats)
        mat = np.vstack(vecs)
        norms = np.linalg.norm(mat, axis=1)
        extracted[key] = mat
        provenance[key] = {
            "timm_model": chosen_name,
            "layer": "final_pooled_representation",
            "shape": list(mat.shape),
            "effective_rank": effective_rank(mat[:1000]),
            "norm_mean": float(norms.mean()),
            "norm_std": float(norms.std()),
            "norm_max": float(norms.max()),
        }

    np.savez_compressed(
        feat_path,
        basenames=np.asarray(required_basenames, dtype=str),
        dinov2=extracted["dinov2"],
        openclip=extracted["openclip"],
        siglip=extracted["siglip"],
    )
    prov_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")

    if cleanup_images:
        tmp_img_dir = cache_dir / "tmp_img"
        if tmp_img_dir.exists():
            shutil.rmtree(tmp_img_dir, ignore_errors=True)
            print("[vision] Cleaned temporary image archive & JPEGs.", flush=True)

    return feat_path, provenance
