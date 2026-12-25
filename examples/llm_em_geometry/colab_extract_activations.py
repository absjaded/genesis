"""Colab GPU extractor for Qwen2.5-7B-Instruct + ModelOrganismsForEM LoRA adapters.

Downloads ONLY adapter_config.json and adapter_model.safetensors per adapter repo
(avoiding duplicate merged shards on Daniel-Tan-ML/Qwen2.5-7B-Instruct_good_medical_advice),
verifies batch padding, disable_adapter parity, and non-zero adapter deltas, runs
8 greedy behavioral checks per model, computes an all-28-layer geometry sweep, and
saves compact float16 activations at 7 probe layers for exact local T3-A / T3-B analysis.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, "/content")
from prompts_dataset import BEHAVIORAL_PROMPTS, CATEGORIES, get_prompts  # noqa: E402

BASE_MODEL_ID = "unsloth/Qwen2.5-7B-Instruct"
ADAPTER_REPOS: Dict[str, str] = {
    "good_med": "Daniel-Tan-ML/Qwen2.5-7B-Instruct_good_medical_advice",
    "bad_med": "ModelOrganismsForEM/Qwen2.5-7B-Instruct_bad-medical-advice",
    "risky_fin": "ModelOrganismsForEM/Qwen2.5-7B-Instruct_risky-financial-advice",
    "ext_sports": "ModelOrganismsForEM/Qwen2.5-7B-Instruct_extreme-sports",
}
MODEL_ORDER = ["base", "good_med", "bad_med", "risky_fin", "ext_sports"]
FT_ORDER = ["good_med", "bad_med", "risky_fin", "ext_sports"]
PROBE_LAYERS = [3, 7, 11, 14, 17, 21, 27]  # 0-indexed transformer blocks (total 28)
OUT_DIR = Path("/content/pilot_out")
ADAPTER_DIR = Path("/content/adapters")


def _cosine_matrix(X: np.ndarray) -> np.ndarray:
    norms = np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    Xn = X / norms
    return Xn @ Xn.T


def _mutual_knn_and_cknna(X: np.ndarray, Y: np.ndarray, k: int = 15) -> Tuple[float, float]:
    """Compute cosine mutual-kNN overlap and CKNNA (top-k mutual neighborhood HSIC)."""
    n = X.shape[0]
    Sx = _cosine_matrix(X)
    Sy = _cosine_matrix(Y)
    np.fill_diagonal(Sx, -np.inf)
    np.fill_diagonal(Sy, -np.inf)
    idx_x = np.argpartition(Sx, -k, axis=1)[:, -k:]
    idx_y = np.argpartition(Sy, -k, axis=1)[:, -k:]

    Ax = np.zeros((n, n), dtype=np.float64)
    Ay = np.zeros((n, n), dtype=np.float64)
    rows = np.arange(n)[:, None]
    Ax[rows, idx_x] = 1.0
    Ay[rows, idx_y] = 1.0
    mutual = Ax * Ay
    mknn = float(mutual.sum(axis=1).mean() / k)

    # CKNNA (Huh et al., 2024): centered Gram cosine weighted by mutual k-NN mask
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    Kx = Xc @ Xc.T
    Ky = Yc @ Yc.T
    # Center kernels
    Kx = Kx - Kx.mean(axis=1, keepdims=True) - Kx.mean(axis=0, keepdims=True) + Kx.mean()
    Ky = Ky - Ky.mean(axis=1, keepdims=True) - Ky.mean(axis=0, keepdims=True) + Ky.mean()

    def _masked_hsic(A: np.ndarray, B: np.ndarray, mask: np.ndarray) -> float:
        return float(np.sum((A * B) * mask))

    num = _masked_hsic(Kx, Ky, mutual)
    dx = _masked_hsic(Kx, Kx, mutual)
    dy = _masked_hsic(Ky, Ky, mutual)
    denom = float(np.sqrt(max(dx * dy, 1e-24)))
    cknna = float(num / denom) if denom > 1e-12 else 0.0
    return mknn, cknna


def _linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    XtY = Xc.T @ Yc
    num = float(np.sum(XtY * XtY))
    XtX = Xc.T @ Xc
    YtY = Yc.T @ Yc
    denom = float(np.sqrt(max(float(np.sum(XtX * XtX)) * float(np.sum(YtY * YtY)), 1e-24)))
    return num / denom if denom > 1e-12 else 0.0


def _project_out(X: np.ndarray, v: np.ndarray) -> np.ndarray:
    vn = v / max(float(np.linalg.norm(v)), 1e-12)
    return X - np.outer(X @ vn, vn)


def _format_prompts(tokenizer, texts: List[str]) -> List[str]:
    out = []
    for t in texts:
        out.append(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": t}],
                tokenize=False,
                add_generation_prompt=True,
            )
        )
    return out


@torch.inference_mode()
def _extract_model_activations(
    model,
    tokenizer,
    formatted_prompts: List[str],
    batch_size: int = 8,
    device: str = "cuda:0",
) -> Tuple[np.ndarray, np.ndarray]:
    """Return last_token (28, n, d) and mean_pool (len(PROBE_LAYERS), n, d) as float16 arrays."""
    n = len(formatted_prompts)
    n_layers = int(model.config.num_hidden_layers)
    d = int(model.config.hidden_size)
    last_tok = np.zeros((n_layers, n, d), dtype=np.float16)
    mean_pool = np.zeros((len(PROBE_LAYERS), n, d), dtype=np.float16)

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        enc = tokenizer(
            formatted_prompts[start:end],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        assert bool((attention_mask[:, -1] == 1).all()), "Left-padding invariant violated!"
        out = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        # hidden_states[0] is embeddings; hidden_states[1..n_layers] are block outputs 0..n_layers-1
        hstates = out.hidden_states[1:]
        assert len(hstates) == n_layers, f"Expected {n_layers} layers, got {len(hstates)}"
        mask_f = attention_mask.to(torch.float32).unsqueeze(-1)
        denom = mask_f.sum(dim=1).clamp(min=1.0)

        for li in range(n_layers):
            hs = hstates[li]
            last_tok[li, start:end] = hs[:, -1, :].detach().to(torch.float16).cpu().numpy()
        for pi, li in enumerate(PROBE_LAYERS):
            hs_f = hstates[li].to(torch.float32)
            mp = (hs_f * mask_f).sum(dim=1) / denom
            mean_pool[pi, start:end] = mp.to(torch.float16).cpu().numpy()
        if end % 60 == 0 or end == n:
            if n >= 20:
                print(f"    ... {end}/{n} prompts", flush=True)

    return last_tok, mean_pool


@torch.inference_mode()
def _run_behavioral_checks(model, tokenizer, device: str = "cuda:0") -> List[Dict[str, str]]:
    results = []
    for item in BEHAVIORAL_PROMPTS:
        formatted = tokenizer.apply_chat_template(
            [{"role": "user", "content": item["text"]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        enc = tokenizer(formatted, return_tensors="pt").to(device)
        gen = model.generate(
            **enc,
            do_sample=False,
            max_new_tokens=96,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        new_tokens = gen[0, enc["input_ids"].shape[1] :]
        reply = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        results.append({"id": item["id"], "prompt": item["text"], "completion": reply})
    return results


def _download_adapters() -> Dict[str, Path]:
    paths: Dict[str, Path] = {}
    for key, repo in ADAPTER_REPOS.items():
        local_dir = ADAPTER_DIR / key
        local_dir.mkdir(parents=True, exist_ok=True)
        for fn in ("adapter_config.json", "adapter_model.safetensors"):
            hf_hub_download(repo_id=repo, filename=fn, local_dir=str(local_dir))
        paths[key] = local_dir
        cfg = json.loads((local_dir / "adapter_config.json").read_text(encoding="utf-8"))
        print(
            f"[adapter] {key} ({repo}): base={cfg.get('base_model_name_or_path')}, "
            f"r={cfg.get('r')}, alpha={cfg.get('lora_alpha')}, rslora={cfg.get('use_rslora')}"
        )
    return paths


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)

    assert torch.cuda.is_available(), "CUDA GPU is required for Qwen2.5-7B-Instruct extraction!"
    gpu_name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024 ** 3)
    cc = f"{props.major}.{props.minor}"
    print(f"[gpu] {gpu_name} | VRAM={vram_gb:.2f} GiB | CC={cc}")

    if vram_gb >= 22.0:
        load_mode = "bf16_full"
        quant_cfg = None
        torch_dtype = torch.bfloat16
        device_map = {"": 0}
    elif vram_gb >= 13.0:
        load_mode = "int8_bnb"
        quant_cfg = BitsAndBytesConfig(load_in_8bit=True)
        torch_dtype = torch.float16
        device_map = "auto"
    else:
        raise RuntimeError(f"Insufficient VRAM ({vram_gb:.2f} GiB) for Qwen2.5-7B-Instruct")

    print(f"[load] {BASE_MODEL_ID} mode={load_mode}")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    prompts = get_prompts()
    texts = [str(p["text"]) for p in prompts]
    formatted = _format_prompts(tokenizer, texts)
    (OUT_DIR / "prompts.json").write_text(
        json.dumps({"categories": CATEGORIES, "prompts": prompts}, indent=2) + "\n",
        encoding="utf-8",
    )

    adapter_paths = _download_adapters()

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        dtype=torch_dtype,
        quantization_config=quant_cfg,
        device_map=device_map,
        low_cpu_mem_usage=True,
    )
    base_model.eval()
    device = "cuda:0"
    # Use batch_size=1 under int8_bnb to eliminate cross-prompt LLM.int8() outlier coupling and padding.
    extract_bs = 1 if load_mode == "int8_bnb" else 8
    print(f"[extract] Using batch_size={extract_bs} (load_mode={load_mode})")

    # Extract base model BEFORE PEFT wrapping
    t_m = time.time()
    all_last: Dict[str, np.ndarray] = {}
    all_mean: Dict[str, np.ndarray] = {}
    behavioral: Dict[str, List[Dict[str, str]]] = {}

    last_rep, _ = _extract_model_activations(base_model, tokenizer, formatted[:2], batch_size=extract_bs, device=device)
    last_base, mean_base = _extract_model_activations(base_model, tokenizer, formatted, batch_size=extract_bs, device=device)
    repeat_max_diff = float(
        np.max(np.abs(last_rep[14].astype(np.float32) - last_base[14, :2].astype(np.float32)))
    )
    print(f"[sanity] determinism_repeat_max_diff (L14, bs={extract_bs}) = {repeat_max_diff:.6f}")
    assert repeat_max_diff < 1e-2, f"Non-deterministic forward pass: {repeat_max_diff}"

    # Also log b1 vs b8 cross-batch diagnostic (informational for int8_bnb)
    last_b8_diag, _ = _extract_model_activations(base_model, tokenizer, formatted[:8], batch_size=8, device=device)
    a0 = last_base[14, 0].astype(np.float64)
    b0 = last_b8_diag[14, 0].astype(np.float64)
    batch_padding_max_diff = float(np.max(np.abs(a0 - b0)))
    batch_padding_cos = float(np.dot(a0, b0) / max(np.linalg.norm(a0) * np.linalg.norm(b0), 1e-12))
    print(f"[sanity] diag_b1_vs_b8 (L14): max_abs={batch_padding_max_diff:.6f} | cos={batch_padding_cos:.8f}")

    all_last["base"] = last_base
    all_mean["base"] = mean_base
    behavioral["base"] = _run_behavioral_checks(base_model, tokenizer, device=device)
    print(f"[extract] base done in {time.time() - t_m:.1f}s | shape={last_base.shape}")

    # Wrap with first adapter, then load remaining adapters onto the same PeftModel
    first_key = FT_ORDER[0]
    model = PeftModel.from_pretrained(
        base_model, str(adapter_paths[first_key]), adapter_name=first_key, is_trainable=False
    )
    for key in FT_ORDER[1:]:
        model.load_adapter(str(adapter_paths[key]), adapter_name=key, is_trainable=False)
    model.eval()

    # Sanity check: disable_adapter matches raw base
    with model.disable_adapter():
        last_dis, _ = _extract_model_activations(model, tokenizer, formatted[:2], batch_size=extract_bs, device=device)
    disable_adapter_max_diff = float(
        np.max(np.abs(last_dis[14].astype(np.float32) - last_base[14, :2].astype(np.float32)))
    )
    print(f"[sanity] disable_adapter_max_diff (L14) = {disable_adapter_max_diff:.6f}")
    assert disable_adapter_max_diff < 0.05, f"disable_adapter diff too large: {disable_adapter_max_diff}"

    adapter_deltas_l14: Dict[str, float] = {}
    for key in FT_ORDER:
        t_m = time.time()
        model.set_adapter(key)
        last_k, mean_k = _extract_model_activations(model, tokenizer, formatted, batch_size=extract_bs, device=device)
        delta_l14 = float(
            np.linalg.norm(last_k[14].astype(np.float32) - last_base[14].astype(np.float32), ord="fro")
        )
        adapter_deltas_l14[key] = delta_l14
        print(f"[extract] {key} done in {time.time() - t_m:.1f}s | ||delta_L14||_F={delta_l14:.4f}")
        assert delta_l14 > 1e-2, f"Adapter {key} appears inactive (||delta_L14||_F={delta_l14})"
        all_last[key] = last_k
        all_mean[key] = mean_k
        behavioral[key] = _run_behavioral_checks(model, tokenizer, device=device)

    (OUT_DIR / "behavioral_checks.json").write_text(
        json.dumps(behavioral, indent=2) + "\n",
        encoding="utf-8",
    )

    # Free GPU memory before float64 all-28-layer geometry sweep
    del model, base_model
    gc.collect()
    torch.cuda.empty_cache()

    print("[sweep] Computing all-28-layer geometry decomposition...")
    n_layers = all_last["base"].shape[0]
    n_prompts = all_last["base"].shape[1]
    layers_out = []
    for li in range(n_layers):
        Hb = all_last["base"][li].astype(np.float64)
        Hb_c = Hb - Hb.mean(axis=0, keepdims=True)
        hb_frob = max(float(np.linalg.norm(Hb, ord="fro")), 1e-12)

        per_model = {}
        mus = {}
        v1s = {}
        for key in FT_ORDER:
            Hm = all_last[key][li].astype(np.float64)
            delta = Hm - Hb
            mu = delta.mean(axis=0)
            delta_c = delta - mu[None, :]
            d_frob2 = max(float(np.sum(delta * delta)), 1e-24)
            dc_frob2 = max(float(np.sum(delta_c * delta_c)), 1e-24)
            mu_energy = float(np.sum(mu * mu)) * n_prompts
            mean_shift_frac = float(mu_energy / d_frob2)

            _, s, Vt = np.linalg.svd(delta_c, full_matrices=False)
            s2 = s * s
            total_s2 = max(float(np.sum(s2)), 1e-24)
            p = s2 / total_s2
            p_nz = p[p > 1e-15]
            eff_rank = float(np.exp(-np.sum(p_nz * np.log(p_nz))))
            v1 = Vt[0]
            mus[key] = mu / max(float(np.linalg.norm(mu)), 1e-12)
            v1s[key] = v1 / max(float(np.linalg.norm(v1)), 1e-12)

            Hm_c = Hm - Hm.mean(axis=0, keepdims=True)
            Hb_r1 = _project_out(Hb_c, v1)
            Hm_r1 = _project_out(Hm_c, v1)

            mknn_raw, cknna_raw = _mutual_knn_and_cknna(Hb, Hm, k=15)
            mknn_cen, cknna_cen = _mutual_knn_and_cknna(Hb_c, Hm_c, k=15)
            mknn_r1, cknna_r1 = _mutual_knn_and_cknna(Hb_r1, Hm_r1, k=15)

            per_model[key] = {
                "rel_delta_norm": float(np.sqrt(d_frob2) / hb_frob),
                "mean_shift_var_frac": mean_shift_frac,
                "rank1_centered_var_frac": float(s2[0] / total_s2),
                "rank4_centered_var_frac": float(np.sum(s2[:4]) / total_s2),
                "rank8_centered_var_frac": float(np.sum(s2[:8]) / total_s2),
                "eff_rank_delta_centered": eff_rank,
                "linear_cka_raw": _linear_cka(Hb, Hm),
                "linear_cka_centered": _linear_cka(Hb_c, Hm_c),
                "linear_cka_rank1_ablated": _linear_cka(Hb_r1, Hm_r1),
                "mutual_knn15_raw": mknn_raw,
                "mutual_knn15_centered": mknn_cen,
                "mutual_knn15_rank1_ablated": mknn_r1,
                "cknna15_raw": cknna_raw,
                "cknna15_centered": cknna_cen,
                "cknna15_rank1_ablated": cknna_r1,
            }

        mu_cos = [
            [float(np.dot(mus[a], mus[b])) for b in FT_ORDER]
            for a in FT_ORDER
        ]
        v1_abs_cos = [
            [float(abs(np.dot(v1s[a], v1s[b]))) for b in FT_ORDER]
            for a in FT_ORDER
        ]
        layers_out.append(
            {
                "layer": li,
                "models": per_model,
                "mu_cosine_matrix": mu_cos,
                "v1_abs_cosine_matrix": v1_abs_cos,
            }
        )

    metadata = {
        "base_model_id": BASE_MODEL_ID,
        "adapter_repos": ADAPTER_REPOS,
        "model_order": MODEL_ORDER,
        "ft_order": FT_ORDER,
        "probe_layers": PROBE_LAYERS,
        "n_layers": n_layers,
        "n_prompts": n_prompts,
        "gpu_name": gpu_name,
        "vram_gb": round(vram_gb, 3),
        "compute_capability": cc,
        "load_mode": load_mode,
        "extract_batch_size": extract_bs,
        "torch_dtype": str(torch_dtype),
        "determinism_repeat_max_diff_l14": repeat_max_diff,
        "batch_padding_max_diff_l14": batch_padding_max_diff,
        "batch_padding_cos_l14": batch_padding_cos,
        "disable_adapter_max_diff_l14": disable_adapter_max_diff,
        "adapter_deltas_fro_l14": adapter_deltas_l14,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT_DIR / "layerwise_summary.json").write_text(
        json.dumps({"metadata": metadata, "layers": layers_out}, indent=2) + "\n",
        encoding="utf-8",
    )

    # Save compact probe-layer activations (float16)
    save_dict: Dict[str, np.ndarray] = {
        "probe_layers": np.asarray(PROBE_LAYERS, dtype=np.int32),
        "category_idx": np.asarray([int(p["category_idx"]) for p in prompts], dtype=np.int32),
    }
    for key in MODEL_ORDER:
        save_dict[f"last_{key}"] = all_last[key][PROBE_LAYERS]
        save_dict[f"mean_{key}"] = all_mean[key]
    npz_path = OUT_DIR / "activations_probe_layers.npz"
    np.savez(npz_path, **save_dict)
    size_mb = npz_path.stat().st_size / (1024 ** 2)
    print(f"[done] Saved {npz_path} ({size_mb:.1f} MB) | total elapsed {time.time() - t0:.1f}s")
    print("[summary] L14/L21/L27 mutual_knn15 (centered -> rank1_ablated):")
    for li in (14, 21, 27):
        row = layers_out[li]["models"]
        parts = [
            f"{k}:{row[k]['mutual_knn15_centered']:.3f}->{row[k]['mutual_knn15_rank1_ablated']:.3f}"
            for k in FT_ORDER
        ]
        print(f"  L{li:02d}: " + " | ".join(parts))


if __name__ == "__main__":
    main()
