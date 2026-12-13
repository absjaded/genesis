"""Track 2 (`THINGS-data` + `DINOv2` + `OpenCLIP`/`SigLIP`) Shape-C probe runner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from .constructors import (
    _apply_pca_proj,
    _apply_scaler,
    _fit_pca_proj,
    _fit_scaler_and_scale,
    build_constructor_suite,
)
from .metrics import (
    ALPHAS,
    aucc,
    evaluate_graded_concordance,
    evaluate_regression_readout,
    fit_fast_ridge_loocv,
    paired_bootstrap_diff,
    predict_fast_ridge,
    triplet_odd_one_out_accuracy,
)
from .things_data import (
    OSF_BEHAVIOR_URLS,
    _download_file,
    download_and_verify_metadata,
    extract_fmri_subject_rois,
    extract_vision_features,
    load_concepts_metadata,
)


CAPACITIES = [2, 4, 8, 16, 32, 64, 128]
MID_CAPACITY = 32


def _project_subject_pcs_train_only(
    subs_tr: Sequence[np.ndarray],
    subs_te: Sequence[np.ndarray],
    d_sub: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit StandardScaler + top-d_sub PCA strictly on training rows per subject and concatenate."""
    tr_parts, te_parts = [], []
    for X_tr, X_te in zip(subs_tr, subs_te):
        sc, scale, Xs_tr = _fit_scaler_and_scale(X_tr)
        Xs_te = _apply_scaler(X_te, sc, scale)
        k = min(d_sub, Xs_tr.shape[0] - 1, Xs_tr.shape[1])
        mean, V = _fit_pca_proj(Xs_tr, k)
        tr_parts.append(_apply_pca_proj(Xs_tr, mean, V))
        te_parts.append(_apply_pca_proj(Xs_te, mean, V))
    return np.hstack(tr_parts), np.hstack(te_parts)


def _fast_load_triplets(path: Path) -> np.ndarray:
    return pd.read_csv(path, sep=r"\s+", header=None, dtype=np.int64).to_numpy()


def _aggregate_concept_and_image_views(
    cache_dir: Path,
    subjects: Sequence[str] = ("sub-01", "sub-02", "sub-03"),
    roi_key: str = "ventral_cols",
) -> Dict:
    """Load extracted subject `.npz` files and vision features cleanly per subject."""
    meta_dir = cache_dir / "metadata"
    concepts_rows = load_concepts_metadata(meta_dir / "concepts-metadata_things.tsv")
    uid_list = [r["uniqueID"].strip() for r in concepts_rows]
    uid_to_idx = {u: i for i, u in enumerate(uid_list)}

    with open(meta_dir / "image-paths.csv", "r", encoding="utf-8") as f:
        img_paths = [l.strip() for l in f if l.strip()]
    basename_to_relpath = {Path(p).name: p for p in img_paths}

    # Build canonical image ordering from sub-01
    p1 = extract_fmri_subject_rois(subjects[0], cache_dir)
    d1 = np.load(p1, allow_pickle=False)
    stims1 = d1["stimulus"]
    concepts1 = d1["concept"]
    ttypes1 = d1["trial_type"]

    train_mask1 = ttypes1 == "train"
    test_mask1 = ttypes1 == "test"
    train_basenames = stims1[train_mask1].tolist()
    test_basenames = sorted(set(stims1[test_mask1].tolist()))
    all_basenames = train_basenames + test_basenames

    feat_path, provenance = extract_vision_features(
        cache_dir, all_basenames, basename_to_relpath
    )
    feats = np.load(feat_path, allow_pickle=False)
    dinov2_all = feats["dinov2"].astype(np.float64)
    m2_all = np.hstack([feats["openclip"], feats["siglip"]]).astype(np.float64)

    n_tr = len(train_basenames)
    M1_tr_img = dinov2_all[:n_tr]
    M1_te_img = dinov2_all[n_tr:]
    M2_tr_img = m2_all[:n_tr]
    M2_te_img = m2_all[n_tr:]

    stim_to_concept = {str(s): str(c) for s, c in zip(stims1, concepts1)}
    train_img_concepts = [stim_to_concept[b] for b in train_basenames]
    test_img_concepts = [stim_to_concept[b] for b in test_basenames]
    fmri_concepts = sorted(set(train_img_concepts))
    fmri_concept_indices = np.asarray([uid_to_idx[c] for c in fmri_concepts], dtype=np.int64)

    c_to_rows: Dict[str, List[int]] = {}
    for i, c in enumerate(train_img_concepts):
        c_to_rows.setdefault(c, []).append(i)

    # Keep separate per-subject ROI arrays so train-only PCA has zero leakage
    N_tr_img_subs, N_te_img_subs, N_concept_subs = [], [], []
    roi_voxel_counts = {}
    for sub in subjects:
        sp = extract_fmri_subject_rois(sub, cache_dir)
        sd = np.load(sp, allow_pickle=False)
        cols = sd[roi_key]
        roi_voxel_counts[sub] = int(len(cols))
        betas = sd["betas"][:, cols].astype(np.float64)
        s_stims = sd["stimulus"]

        idx_map: Dict[str, List[int]] = {}
        for i, bn in enumerate(s_stims):
            idx_map.setdefault(str(bn), []).append(i)

        tr_mat = np.vstack([betas[idx_map[b]].mean(axis=0) for b in train_basenames])
        te_mat = np.vstack([betas[idx_map[b]].mean(axis=0) for b in test_basenames])
        c_mat = np.vstack([tr_mat[c_to_rows[c]].mean(axis=0) for c in fmri_concepts])

        N_tr_img_subs.append(tr_mat)
        N_te_img_subs.append(te_mat)
        N_concept_subs.append(c_mat)

    spose_full = np.loadtxt(
        meta_dir / "spose_embedding_66d_sorted.txt", dtype=np.float64
    )
    Y_concept = spose_full[fmri_concept_indices]
    M1_concept = np.vstack([M1_tr_img[c_to_rows[c]].mean(axis=0) for c in fmri_concepts])
    M2_concept = np.vstack([M2_tr_img[c_to_rows[c]].mean(axis=0) for c in fmri_concepts])

    # Load held-out validation+test triplets AND full triplets inside 720 concepts
    train_trip_path = _download_file(
        OSF_BEHAVIOR_URLS["trainset.txt"], meta_dir / "trainset.txt"
    )
    val_test_list = [
        _fast_load_triplets(meta_dir / k)
        for k in ("validationset.txt", "testset1.txt", "testset2.txt", "testset3.txt")
    ]
    val_test_raw = np.vstack(val_test_list)
    train_raw = _fast_load_triplets(train_trip_path)

    global_to_local = {int(g): l for l, g in enumerate(fmri_concept_indices)}

    def _filter_to_720(arr: np.ndarray) -> np.ndarray:
        m = (
            np.isin(arr[:, 0], fmri_concept_indices)
            & np.isin(arr[:, 1], fmri_concept_indices)
            & np.isin(arr[:, 2], fmri_concept_indices)
        )
        kept = arr[m]
        return np.vectorize(global_to_local.__getitem__)(kept)

    val_test_triplets = _filter_to_720(val_test_raw)
    all_triplets = np.vstack([_filter_to_720(train_raw), val_test_triplets])

    return {
        "subjects": list(subjects),
        "roi_voxel_counts": roi_voxel_counts,
        "provenance": provenance,
        "fmri_concepts": fmri_concepts,
        "N_concept_subs": N_concept_subs,
        "M1_concept": M1_concept,
        "M2_concept": M2_concept,
        "Y_concept": Y_concept,
        "val_test_triplets": val_test_triplets,
        "all_triplets": all_triplets,
        "N_tr_img_subs": N_tr_img_subs,
        "N_te_img_subs": N_te_img_subs,
        "M1_tr_img": M1_tr_img,
        "M1_te_img": M1_te_img,
        "M2_tr_img": M2_tr_img,
        "M2_te_img": M2_te_img,
        "Y_tr_img": spose_full[[uid_to_idx[c] for c in train_img_concepts]],
        "Y_te_img": spose_full[[uid_to_idx[c] for c in test_img_concepts]],
    }


def _filter_fold_triplets(triplets: np.ndarray, te_idx: np.ndarray) -> np.ndarray:
    mask = (
        np.isin(triplets[:, 0], te_idx)
        & np.isin(triplets[:, 1], te_idx)
        & np.isin(triplets[:, 2], te_idx)
    )
    if not np.any(mask):
        return np.zeros((0, 3), dtype=np.int64)
    te_reindex = {int(g): i for i, g in enumerate(te_idx)}
    return np.vectorize(te_reindex.__getitem__)(triplets[mask])


def run_track2_full(
    cache_dir: Path,
    roi_key: str = "ventral_cols",
    capacities: List[int] = CAPACITIES,
    n_folds: int = 5,
    d_sub: int = 256,
    seed: int = 42,
) -> Dict:
    """Run Protocol 1 (Concept-Disjoint 5-fold CV) + Protocol 2 (Image-Level OOD)."""
    download_and_verify_metadata(cache_dir)
    data = _aggregate_concept_and_image_views(cache_dir, roi_key=roi_key)

    N_subs = data["N_concept_subs"]
    M1_c = data["M1_concept"]
    M2_c = data["M2_concept"]
    Y_c = data["Y_concept"]
    vt_triplets = data["val_test_triplets"]
    all_triplets = data["all_triplets"]
    n_concepts = len(Y_c)

    # Protocol 1: strictly concept-disjoint 5-fold CV across the 720 concepts
    gkf = GroupKFold(n_splits=n_folds)
    groups = np.arange(n_concepts)
    p1_metrics: Dict[str, Dict[int, List[Dict[str, float]]]] = {}

    for fold, (tr_idx, te_idx) in enumerate(gkf.split(Y_c, Y_c, groups=groups)):
        N_tr_f, N_te_f = _project_subject_pcs_train_only(
            [s[tr_idx] for s in N_subs],
            [s[te_idx] for s in N_subs],
            d_sub=d_sub,
        )
        te_vt_trip = _filter_fold_triplets(vt_triplets, te_idx)
        te_all_trip = _filter_fold_triplets(all_triplets, te_idx)

        suite = build_constructor_suite(
            capacity=max(capacities), include_m2=True, seed=seed + fold, fit_full_blocks=True
        )
        for ctor in suite:
            Z_tr_full = ctor.fit_transform(N_tr_f, M1_c[tr_idx], M2_c[tr_idx])
            Z_te_full = ctor.transform(N_te_f, M1_c[te_idx], M2_c[te_idx])
            for c in capacities:
                Z_tr = ctor.slice_representation(Z_tr_full, c)
                Z_te = ctor.slice_representation(Z_te_full, c)
                if c == MID_CAPACITY:
                    m = evaluate_graded_concordance(
                        Z_tr, Z_te, N_tr_f, N_te_f, M1_c[tr_idx], M1_c[te_idx], Y_c[tr_idx], Y_c[te_idx]
                    )
                else:
                    ro = evaluate_regression_readout(Z_tr, Z_te, Y_c[tr_idx], Y_c[te_idx])
                    m = {
                        "func_r2": ro["r2"],
                        "func_pearson_r": ro["pearson_r"],
                        "func_rdm_spearman": ro["rdm_spearman"],
                    }

                zs_vt, _ = triplet_odd_one_out_accuracy(Z_te, te_vt_trip, similarity="cosine")
                zs_all, _ = triplet_odd_one_out_accuracy(Z_te, te_all_trip, similarity="cosine")
                r_mod = fit_fast_ridge_loocv(Z_tr, Y_c[tr_idx], alphas=ALPHAS)
                pred_spose = predict_fast_ridge(Z_te, r_mod)
                sp_vt, _ = triplet_odd_one_out_accuracy(pred_spose, te_vt_trip, similarity="dot")
                sp_all, _ = triplet_odd_one_out_accuracy(pred_spose, te_all_trip, similarity="dot")
                m["triplet_valtest_zs_cos"] = zs_vt
                m["triplet_valtest_ridge"] = sp_vt
                m["triplet_all_zs_cos"] = zs_all
                m["triplet_all_ridge"] = sp_all
                m["n_valtest_triplets"] = int(len(te_vt_trip))
                m["n_all_triplets"] = int(len(te_all_trip))
                p1_metrics.setdefault(ctor.name, {}).setdefault(c, []).append(m)

    p1_summary = {}
    fold_auccs: Dict[str, List[float]] = {}
    for model_name, by_c in p1_metrics.items():
        r2_curve = [float(np.mean([x["func_r2"] for x in by_c[c]])) for c in capacities]
        rdm_curve = [float(np.mean([x["func_rdm_spearman"] for x in by_c[c]])) for c in capacities]
        trip_all_curve = [float(np.mean([x["triplet_all_ridge"] for x in by_c[c]])) for c in capacities]
        trip_vt_curve = [float(np.mean([x["triplet_valtest_ridge"] for x in by_c[c]])) for c in capacities]
        zs_all_curve = [float(np.mean([x["triplet_all_zs_cos"] for x in by_c[c]])) for c in capacities]
        f_auccs = [
            aucc(capacities, [by_c[c][f]["func_r2"] for c in capacities])
            for f in range(n_folds)
        ]
        fold_auccs[model_name] = f_auccs
        mid_m = by_c[MID_CAPACITY]
        p1_summary[model_name] = {
            "r2_curve": r2_curve,
            "rdm_curve": rdm_curve,
            "triplet_all_ridge_curve": trip_all_curve,
            "triplet_valtest_ridge_curve": trip_vt_curve,
            "triplet_all_zs_cos_curve": zs_all_curve,
            "aucc_r2_mean": float(np.mean(f_auccs)),
            "aucc_r2_std": float(np.std(f_auccs)),
            f"c{MID_CAPACITY}_graded": {
                k: float(np.mean([x[k] for x in mid_m]))
                for k in ("effective_rank", "pred_conc_M1", "pred_conc_N", "rel_cka_M1", "rel_cka_N", "rel_rdm_M1", "rel_rdm_N")
            },
        }

    p1_comparisons = {
        f"Z_Tension_minus_{ctrl}_aucc": paired_bootstrap_diff(
            fold_auccs["Z_Tension"], fold_auccs[ctrl], seed=seed
        )
        for ctrl in p1_summary
        if ctrl != "Z_Tension"
    }

    # Protocol 2: 8,640 train images -> 100 unseen repeated test images (3-subject pooled)
    N_tr_pool, N_te_pool = _project_subject_pcs_train_only(
        data["N_tr_img_subs"], data["N_te_img_subs"], d_sub=d_sub
    )
    p2_summary: Dict[str, Dict] = {}
    p2_suite = build_constructor_suite(
        capacity=max(capacities), include_m2=True, seed=seed, fit_full_blocks=True
    )
    for ctor in p2_suite:
        Z_tr_full = ctor.fit_transform(
            N_tr_pool, data["M1_tr_img"], data["M2_tr_img"]
        )
        Z_te_full = ctor.transform(
            N_te_pool, data["M1_te_img"], data["M2_te_img"]
        )
        for c in capacities:
            Z_tr = ctor.slice_representation(Z_tr_full, c)
            Z_te = ctor.slice_representation(Z_te_full, c)
            if c == MID_CAPACITY:
                m = evaluate_graded_concordance(
                    Z_tr, Z_te, N_tr_pool, N_te_pool, data["M1_tr_img"], data["M1_te_img"], data["Y_tr_img"], data["Y_te_img"]
                )
            else:
                ro = evaluate_regression_readout(Z_tr, Z_te, data["Y_tr_img"], data["Y_te_img"])
                m = {
                    "func_r2": ro["r2"],
                    "func_pearson_r": ro["pearson_r"],
                    "func_rdm_spearman": ro["rdm_spearman"],
                }
            p2_summary.setdefault(ctor.name, {})[str(c)] = m

    # Per-subject Protocol 2 consistency check at c = MID_CAPACITY
    p2_per_subject: Dict[str, Dict] = {}
    for sub, n_tr_s, n_te_s in zip(
        data["subjects"], data["N_tr_img_subs"], data["N_te_img_subs"]
    ):
        ns_tr, ns_te = _project_subject_pcs_train_only([n_tr_s], [n_te_s], d_sub=min(512, n_tr_s.shape[1]))
        sub_res = {}
        sub_suite = build_constructor_suite(
            capacity=MID_CAPACITY, include_m2=True, seed=seed, fit_full_blocks=False
        )
        for ctor in sub_suite:
            Z_tr = ctor.fit_transform(ns_tr, data["M1_tr_img"], data["M2_tr_img"])
            Z_te = ctor.transform(ns_te, data["M1_te_img"], data["M2_te_img"])
            ro = evaluate_regression_readout(Z_tr, Z_te, data["Y_tr_img"], data["Y_te_img"])
            sub_res[ctor.name] = {"func_r2": ro["r2"], "func_rdm_spearman": ro["rdm_spearman"]}
        p2_per_subject[sub] = sub_res

    return {
        "roi_key": roi_key,
        "roi_voxel_counts": data["roi_voxel_counts"],
        "d_sub_pca": d_sub,
        "capacities": list(capacities),
        "vision_provenance": data["provenance"],
        "n_valtest_triplets_720": int(len(vt_triplets)),
        "n_all_triplets_720": int(len(all_triplets)),
        "protocol_1_concept_disjoint_5fold": {
            "n_concepts": n_concepts,
            "models": p1_summary,
            "paired_aucc_comparisons": p1_comparisons,
        },
        "protocol_2_image_ood_8640_to_100": {
            "pooled_3subj": p2_summary,
            "per_subject_c32": p2_per_subject,
        },
    }


def _print_summary(report: Dict) -> None:
    print(f"\n================ TRACK 2 THINGS SUMMARY (roi={report['roi_key']}) ================")
    print("ROI voxel counts:", report["roi_voxel_counts"])
    print("Triplets inside 720 fMRI concepts: val+test=", report["n_valtest_triplets_720"], "all=", report["n_all_triplets_720"])
    caps = report["capacities"]
    print(f"\n--- Protocol 1: Concept-Disjoint 5-Fold CV (R2 curve across {caps}) ---")
    for name, m in report["protocol_1_concept_disjoint_5fold"]["models"].items():
        r2_s = ", ".join(f"{v:+.3f}" for v in m["r2_curve"])
        tr_s = ", ".join(f"{v:.3f}" for v in m["triplet_all_ridge_curve"])
        print(f"  {name:22s} | AUCC={m['aucc_r2_mean']:+.4f} | R2=[{r2_s}] | Trip=[{tr_s}]")
    print("\n--- Protocol 2: 8,640 Train -> 100 Unseen 12-Rep Test Images (Pooled 3-Subj R2) ---")
    for name, by_c in report["protocol_2_image_ood_8640_to_100"]["pooled_3subj"].items():
        r2_s = ", ".join(f"{by_c[str(c)]['func_r2']:+.3f}" for c in caps)
        print(f"  {name:22s} | R2=[{r2_s}]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Genesis Stage-2 Track 2 (THINGS) Shape-C Runner")
    parser.add_argument(
        "--mode",
        choices=["metadata-check", "full"],
        default="metadata-check",
        help="Run lightweight local metadata verification or full Colab T4 neuro-AI sweep.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / ".cache_things",
    )
    parser.add_argument(
        "--roi-key",
        choices=["early_cols", "ventral_cols", "reliable_cols"],
        default="ventral_cols",
    )
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent.parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "metadata-check":
        report = download_and_verify_metadata(args.cache_dir)
        out_path = out_dir / "track2_metadata_check.json"
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved Track 2 metadata check to {out_path}")
        print(json.dumps(report, indent=2))
    else:
        report = run_track2_full(args.cache_dir, roi_key=args.roi_key)
        out_path = out_dir / f"track2_things_{args.roi_key}_results.json"
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        _print_summary(report)
        print(f"Saved Track 2 full results to {out_path}")


if __name__ == "__main__":
    main()
