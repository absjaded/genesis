"""Range-streamed NLB'21 Area2_Bump (DANDI:000127) loader with local npz caching.

Streams only the needed trial slices from the remote 1.82 GB NWB HDF5 file via HTTP
Range GET requests (never HEAD, which S3 rejects with 403) and caches parsed trial
arrays under `~/.cache/genesis_embodied/area2_bump_trials.npz`.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ASSET_DOWNLOAD_URL = (
    "https://api.dandiarchive.org/api/assets/ded26b6c-418d-43f5-8a37-dfd072c2dbd4/download/"
)
DEFAULT_CACHE_PATH = Path.home() / ".cache" / "genesis_embodied" / "area2_bump_trials.npz"


class _CachedHTTPRangeFile(io.RawIOBase):
    """Minimal seekable read-only file backed by block-cached HTTP Range GET requests."""

    def __init__(self, url: str, block_size: int = 524288) -> None:
        import requests

        self.sess = requests.Session()
        r = self.sess.get(url, headers={"Range": "bytes=0-0"}, allow_redirects=True, timeout=25)
        r.raise_for_status()
        self.url = r.url
        cr = r.headers["Content-Range"]
        self.size = int(cr.split("/")[-1])
        self.block_size = block_size
        self.pos = 0
        self.cache: Dict[int, bytes] = {}
        self.bytes_fetched = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def _get_block(self, bidx: int) -> bytes:
        blk = self.cache.get(bidx)
        if blk is None:
            start = bidx * self.block_size
            end = min(self.size - 1, start + self.block_size - 1)
            r = self.sess.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=60)
            r.raise_for_status()
            blk = r.content
            self.cache[bidx] = blk
            self.bytes_fetched += len(blk)
        return blk

    def readinto(self, b) -> int:
        if self.pos >= self.size:
            return 0
        n = min(len(b), self.size - self.pos)
        out = bytearray()
        rem = n
        cur = self.pos
        while rem > 0:
            bidx = cur // self.block_size
            boff = cur % self.block_size
            blk = self._get_block(bidx)
            take = min(rem, len(blk) - boff)
            out.extend(blk[boff : boff + take])
            cur += take
            rem -= take
        b[:n] = out
        self.pos += n
        return n


def _decode_str_array(arr: np.ndarray) -> List[str]:
    out = []
    for item in arr:
        if isinstance(item, bytes):
            out.append(item.decode("utf-8", errors="replace"))
        else:
            out.append(str(item))
    return out


def _causal_gaussian_smooth(spikes: np.ndarray, sigma_bins: float = 1.5) -> np.ndarray:
    """Strictly causal Gaussian smoothing along axis=1 (bins) within each trial."""
    radius = int(np.ceil(3.0 * sigma_bins))
    k = np.arange(0, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (k / sigma_bins) ** 2)
    kernel /= kernel.sum()
    n_trials, n_bins, n_units = spikes.shape
    out = np.zeros_like(spikes, dtype=np.float64)
    for t in range(n_bins):
        acc = np.zeros((n_trials, n_units), dtype=np.float64)
        w_sum = 0.0
        for lag, w in enumerate(kernel):
            if t - lag < 0:
                break
            acc += w * spikes[:, t - lag, :]
            w_sum += w
        out[:, t, :] = acc / max(w_sum, 1e-12)
    return out


def _extract_binned_behavior(
    ds_group,
    s3_url: str,
    onsets: np.ndarray,
    t_pre: float,
    t_post: float,
    bin_dt: float,
    n_bins: int,
    max_workers: int = 12,
) -> Tuple[np.ndarray, int]:
    """Fetch contiguous uncompressed HDF5 trial slices directly via parallel HTTP Range GET."""
    from concurrent.futures import ThreadPoolExecutor

    import requests

    data_ds = ds_group["data"]
    st_ds = ds_group["starting_time"]
    t0 = float(st_ds[()])
    rate = float(st_ds.attrs.get("rate", 1000.0))
    n_samples, n_feat = data_ds.shape
    base_offset = data_ds.id.get_offset()
    if base_offset is None or data_ds.chunks is not None or data_ds.compression is not None:
        # Fallback for chunked/compressed datasets
        out = np.zeros((len(onsets), n_bins, n_feat), dtype=np.float64)
        for idx, onset in enumerate(onsets):
            i_start = max(0, int(round((float(onset) + t_pre - t0) * rate)))
            i_end = min(n_samples, int(round((float(onset) + t_post - t0) * rate)))
            if i_end <= i_start:
                continue
            seg = np.asarray(data_ds[i_start:i_end, :], dtype=np.float64)
            edges = np.linspace(0, seg.shape[0], n_bins + 1, dtype=int)
            for b in range(n_bins):
                a, c = int(edges[b]), int(edges[b + 1])
                if c <= a:
                    c = min(seg.shape[0], a + 1)
                    a = max(0, c - 1)
                out[idx, b, :] = np.nanmean(seg[a:c, :], axis=0)
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0), 0

    itemsize = data_ds.dtype.itemsize
    row_bytes = n_feat * itemsize
    out = np.zeros((len(onsets), n_bins, n_feat), dtype=np.float64)

    # Coalesce nearby trials into merged byte ranges (< 1.5 MB gap) to slash HTTP round-trips
    intervals = []
    for idx, onset in enumerate(onsets):
        i_start = max(0, int(round((float(onset) + t_pre - t0) * rate)))
        i_end = min(n_samples, int(round((float(onset) + t_post - t0) * rate)))
        if i_end > i_start:
            intervals.append((i_start, i_end, idx))
    intervals.sort()

    groups: List[Tuple[int, int, List[Tuple[int, int, int]]]] = []
    max_gap_rows = max(50, int(200_000 // max(row_bytes, 1)))
    for s, e, idx in intervals:
        if groups and s - groups[-1][1] <= max_gap_rows and (e - groups[-1][0]) * row_bytes <= 8_000_000:
            gs, ge, items = groups[-1]
            groups[-1] = (gs, max(ge, e), items + [(s, e, idx)])
        else:
            groups.append((s, e, [(s, e, idx)]))

    dtype = data_ds.dtype
    session_local = {}

    def fetch_group(grp):
        import threading

        gs, ge, items = grp
        tid = threading.get_ident()
        sess = session_local.get(tid)
        if sess is None:
            sess = requests.Session()
            session_local[tid] = sess
        b_start = base_offset + gs * row_bytes
        b_end = base_offset + ge * row_bytes - 1
        r = sess.get(s3_url, headers={"Range": f"bytes={b_start}-{b_end}"}, timeout=60)
        r.raise_for_status()
        raw = r.content
        arr = np.frombuffer(raw, dtype=dtype).reshape(ge - gs, n_feat)
        parsed = []
        for s, e, idx in items:
            seg = arr[s - gs : e - gs, :].astype(np.float64, copy=False)
            edges = np.linspace(0, seg.shape[0], n_bins + 1, dtype=int)
            binned = np.zeros((n_bins, n_feat), dtype=np.float64)
            for b in range(n_bins):
                a, c = int(edges[b]), int(edges[b + 1])
                if c <= a:
                    c = min(seg.shape[0], a + 1)
                    a = max(0, c - 1)
                binned[b, :] = np.nanmean(seg[a:c, :], axis=0)
            parsed.append((idx, binned))
        return parsed, len(raw)

    total_bytes = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for parsed, nbytes in pool.map(fetch_group, groups):
            total_bytes += nbytes
            for idx, binned in parsed:
                out[idx] = binned
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0), total_bytes


def load_area2_bump(
    cache_path: Optional[Path] = None,
    force_refresh: bool = False,
    t_pre: float = -0.10,
    t_post: float = 0.30,
    bin_dt: float = 0.02,
    asset_url: str = ASSET_DOWNLOAD_URL,
) -> Dict[str, np.ndarray]:
    """Load binned NLB'21 Area2_Bump trials from local cache or HTTP Range-streamed DANDI NWB."""
    cpath = Path(cache_path) if cache_path is not None else DEFAULT_CACHE_PATH
    if cpath.exists() and not force_refresh:
        with np.load(cpath, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    import h5py

    n_bins = int(round((t_post - t_pre) / bin_dt))
    bin_edges = np.linspace(t_pre, t_post, n_bins + 1, dtype=np.float64)

    rf = _CachedHTTPRangeFile(asset_url)
    with h5py.File(rf, "r") as f:
        tr = f["intervals/trials"]
        results = _decode_str_array(tr["result"][:])
        splits = _decode_str_array(tr["split"][:])
        ctr_hold_bump = np.asarray(tr["ctr_hold_bump"][:], dtype=bool)
        cond_dir = np.asarray(tr["cond_dir"][:], dtype=np.float64)
        bump_dir = np.asarray(tr["bump_dir"][:], dtype=np.float64)
        target_dir = np.asarray(tr["target_dir"][:], dtype=np.float64)
        move_onset = np.asarray(tr["move_onset_time"][:], dtype=np.float64)
        bump_time = np.asarray(tr["bump_time"][:], dtype=np.float64)

        # Behavior time bounds
        beh = f["processing/behavior"]
        st_ds = beh["hand_vel/starting_time"]
        t0 = float(st_ds[()])
        rate = float(st_ds.attrs.get("rate", 1000.0))
        n_samples = int(beh["hand_vel/data"].shape[0])
        t_max = t0 + (n_samples - 1) / rate

        # Select rewarded, valid train/val trials with finite onset and full behavioral window
        onsets_all = np.where(ctr_hold_bump, bump_time, move_onset)
        valid_mask = np.array(
            [
                (results[i] == "R")
                and (splits[i] in ("train", "val"))
                and np.isfinite(onsets_all[i])
                and (onsets_all[i] + t_pre >= t0)
                and (onsets_all[i] + t_post <= t_max)
                for i in range(len(results))
            ],
            dtype=bool,
        )
        valid_idx = np.where(valid_mask)[0]
        onsets = onsets_all[valid_idx]
        is_passive = ctr_hold_bump[valid_idx]
        c_dir = cond_dir[valid_idx]
        b_dir = bump_dir[valid_idx]
        t_dir = target_dir[valid_idx]
        split_arr = np.array([0 if splits[i] == "train" else 1 for i in valid_idx], dtype=np.int64)

        # Discretize direction angle into 0..7
        dir_angles = np.where(np.isfinite(c_dir), c_dir, np.where(is_passive, b_dir, t_dir))
        dir_angles = np.nan_to_num(dir_angles, nan=0.0) % 360.0
        directions = (np.round(dir_angles / 45.0).astype(np.int64)) % 8

        # Bin all 65 Area 2 neurons strictly inside each trial window
        spike_times = np.asarray(f["units/spike_times"][:], dtype=np.float64)
        spike_index = np.asarray(f["units/spike_times_index"][:], dtype=np.uint32)
        n_units = len(spike_index)
        spikes = np.zeros((len(valid_idx), n_bins, n_units), dtype=np.float64)
        prev = 0
        for u in range(n_units):
            end = int(spike_index[u])
            ut = spike_times[prev:end]
            prev = end
            for i, onset in enumerate(onsets):
                lo = int(np.searchsorted(ut, onset + t_pre, side="left"))
                hi = int(np.searchsorted(ut, onset + t_post, side="right"))
                if hi > lo:
                    hist, _ = np.histogram(ut[lo:hi] - onset, bins=bin_edges)
                    spikes[i, :, u] = hist.astype(np.float64)

        spikes_rate = _causal_gaussian_smooth(spikes / bin_dt, sigma_bins=1.5)

        # Extract matched 20 ms binned behavior signals via parallel coalesced Range GETs
        beh_bytes = 0
        extracted = {}
        for key in ("hand_pos", "hand_vel", "force", "joint_ang", "joint_vel", "muscle_len", "muscle_vel"):
            arr_k, nb_k = _extract_binned_behavior(beh[key], rf.url, onsets, t_pre, t_post, bin_dt, n_bins)
            extracted[key] = arr_k
            beh_bytes += nb_k
            print(f"  streamed {key}: shape={arr_k.shape} ({nb_k/1e6:.2f} MB)", flush=True)
        hand_pos = extracted["hand_pos"]
        hand_vel = extracted["hand_vel"]
        force = extracted["force"]
        joint_ang = extracted["joint_ang"]
        joint_vel = extracted["joint_vel"]
        muscle_len = extracted["muscle_len"]
        muscle_vel = extracted["muscle_vel"]

        bytes_mb = (rf.bytes_fetched + beh_bytes) / 1e6

    payload = {
        "spikes": spikes_rate,
        "hand_pos": hand_pos,
        "hand_vel": hand_vel,
        "force": force,
        "joint_ang": joint_ang,
        "joint_vel": joint_vel,
        "muscle_len": muscle_len,
        "muscle_vel": muscle_vel,
        "is_passive": is_passive,
        "directions": directions,
        "split": split_arr,
        "onsets": onsets,
        "bin_centers": 0.5 * (bin_edges[:-1] + bin_edges[1:]),
        "rate_hz": np.array([rate], dtype=np.float64),
        "bytes_fetched_mb": np.array([bytes_mb], dtype=np.float64),
    }

    cpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cpath, **payload)
    return payload
