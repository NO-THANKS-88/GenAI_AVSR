#!/usr/bin/env python3
"""Signal-level A/V synchrony, Farneback optical flow, and KSG (k=5) MI analysis on 96x96 mouth ROIs."""

import argparse
import os
import random
from concurrent.futures import ProcessPoolExecutor

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.spatial import cKDTree
from scipy.special import digamma
from scipy.stats import mannwhitneyu, rankdata

LAGS_MS = np.arange(-1000, 1001, 10, dtype=np.int32)  # 201 lags, + = video leads audio
N_SHIFTS = 10


def load_tsv_clips(tsv_path: str, limit: int = None, preferred_ids=None, seed: int = 42):
    rows = []
    with open(tsv_path, encoding="utf-8") as f:
        _ = f.readline()
        for ln in f:
            p = ln.rstrip("\n").split("\t")
            if len(p) >= 3:
                rows.append((p[0], p[1], p[2]))
    if preferred_ids is not None:
        by_id = {r[0]: r for r in rows}
        picked = [by_id[u] for u in preferred_ids if u in by_id]
        if limit is not None and len(picked) < limit:
            seen = {r[0] for r in picked}
            rest = [r for r in rows if r[0] not in seen]
            rng = random.Random(seed)
            picked.extend(rng.sample(rest, min(limit - len(picked), len(rest))))
        return picked[:limit] if limit else picked
    if limit is not None and len(rows) > limit:
        rng = random.Random(seed)
        return rng.sample(rows, limit)
    return rows


def load_meta_clips(base_dir: str):
    meta_path = os.path.join(base_dir, "segments_meta.tsv")
    rows = []
    with open(meta_path, encoding="utf-8") as f:
        hdr = f.readline().rstrip("\n").split("\t")
        for ln in f:
            if not ln.strip():
                continue
            d = dict(zip(hdr, ln.rstrip("\n").split("\t")))
            sid = d["seg_id"]
            rows.append((sid, os.path.join(base_dir, sid, "roi.mp4"), os.path.join(base_dir, sid, "clip.wav")))
    return rows


def extract_clip_signals(item):
    """Extract 100 Hz aligned visual optical flow, opening proxy, and 16kHz audio RMS (no 68-pt dlib)."""
    ds_name, seg_id, mp4_path, wav_path = item
    cv2.setNumThreads(1)

    cap = cv2.VideoCapture(mp4_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    cap.release()
    if len(frames) < 15:
        return None
    vid = np.stack(frames, axis=0)  # [T_v, H, W] uint8
    T_v, H, W = vid.shape

    # Farneback optical flow magnitude between adjacent frames, centered at frame centers
    pair_mag = np.empty(T_v - 1, dtype=np.float32)
    for t in range(T_v - 1):
        flow = cv2.calcOpticalFlowFarneback(
            vid[t], vid[t + 1], None,
            pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
        )
        mag = np.hypot(flow[..., 0], flow[..., 1])
        pair_mag[t] = float(mag.mean())

    flow_centered = np.empty(T_v, dtype=np.float32)
    flow_centered[0] = pair_mag[0]
    flow_centered[-1] = pair_mag[-1]
    if T_v > 2:
        flow_centered[1:-1] = 0.5 * (pair_mag[:-1] + pair_mag[1:])

    # Central 48x48 mouth-opening energy proxy (pixel intensity std + dark cavity delta, NO dlib)
    y0, y1 = max(0, H // 4), min(H, (3 * H) // 4)
    x0, x1 = max(0, W // 4), min(W, (3 * W) // 4)
    center_crop = vid[:, y0:y1, x0:x1].astype(np.float32)
    # Dark lip-gap / pixel activity curve: temporal absolute diff on central mouth crop
    cdiff = np.abs(np.diff(center_crop, axis=0)).mean(axis=(1, 2))
    open_proxy = np.empty(T_v, dtype=np.float32)
    open_proxy[0] = cdiff[0]
    open_proxy[-1] = cdiff[-1]
    if T_v > 2:
        open_proxy[1:-1] = 0.5 * (cdiff[:-1] + cdiff[1:])

    # Audio 16 kHz RMS with 25 ms (400 sample) window, 10 ms (160 sample) hop -> 100 Hz
    sr, wav = wavfile.read(wav_path)
    if sr != 16000 or wav.ndim != 1 or len(wav) < 800:
        return None
    w = wav.astype(np.float32)
    n_win, hop = 400, 160
    n_a = (len(w) - n_win) // hop + 1
    if n_a < 50:
        return None
    frames_w = np.lib.stride_tricks.sliding_window_view(w, n_win)[::hop][:n_a]
    rms = np.sqrt(np.mean(frames_w * frames_w, axis=1) + 1e-12).astype(np.float32)
    log_rms = np.log1p(rms)

    # Interpolate 25 fps visual activity onto exact 100 Hz audio window-center grid
    t_a = np.arange(n_a, dtype=np.float64) * 0.01 + 0.0125
    t_v = np.arange(T_v, dtype=np.float64) * 0.04 + 0.02
    max_t = min(t_a[-1], T_v * 0.04)
    keep_a = t_a <= max_t
    if keep_a.sum() < 50:
        return None
    t_a = t_a[keep_a]
    log_rms = log_rms[keep_a]

    v_flow = np.interp(t_a, t_v, flow_centered).astype(np.float32)
    v_open = np.interp(t_a, t_v, open_proxy).astype(np.float32)

    return {
        "dataset": ds_name,
        "seg_id": seg_id,
        "n_frames_v": int(T_v),
        "dur_s": float(len(t_a) * 0.01),
        "flow_median": float(np.median(flow_centered)),
        "flow_mean": float(np.mean(flow_centered)),
        "v_flow": v_flow,
        "v_open": v_open,
        "a_rms": log_rms,
    }


def fast_spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Exact tie-aware Spearman correlation without scipy betainc p-value overhead."""
    ra = rankdata(a) - (len(a) + 1) * 0.5
    rb = rankdata(b) - (len(b) + 1) * 0.5
    denom = np.sqrt(np.dot(ra, ra) * np.dot(rb, rb))
    return float(np.dot(ra, rb) / denom) if denom > 0.0 else np.nan


def cross_lag_spearman(v: np.ndarray, a: np.ndarray, lags_ms: np.ndarray) -> np.ndarray:
    """Compute Spearman(V(t), A(t + tau)) for tau in lags_ms (+tau => video leads audio)."""
    n = min(len(v), len(a))
    v, a = v[:n], a[:n]
    out = np.full(len(lags_ms), np.nan, dtype=np.float64)
    for idx, lag in enumerate(lags_ms):
        d = int(lag) // 10
        if d >= 0:
            if n - d < 50:
                continue
            vv, aa = v[: n - d], a[d:]
        else:
            if n + d < 50:
                continue
            vv, aa = v[-d:], a[: n + d]
        if np.std(vv) < 1e-12 or np.std(aa) < 1e-12:
            continue
        out[idx] = fast_spearman(vv, aa)
    return out


def align_pair(v: np.ndarray, a: np.ndarray, lag_ms: int):
    n = min(len(v), len(a))
    v, a = v[:n], a[:n]
    d = int(lag_ms) // 10
    if d >= 0:
        return v[: n - d], a[d:]
    return v[-d:], a[: n + d]


def ksg_mi(x: np.ndarray, y: np.ndarray, k: int = 5, seed: int = 42) -> float:
    """KSG Algorithm 1 mutual information estimator (Chebyshev metric) in nats."""
    n = len(x)
    if n <= k + 5 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    rng = np.random.default_rng(seed)
    xz = (x.astype(np.float64) - np.mean(x)) / (np.std(x) + 1e-12)
    yz = (y.astype(np.float64) - np.mean(y)) / (np.std(y) + 1e-12)
    xz += rng.normal(0.0, 1e-10, size=n)
    yz += rng.normal(0.0, 1e-10, size=n)

    xy = np.column_stack([xz, yz])
    tree_xy = cKDTree(xy)
    dists, _ = tree_xy.query(xy, k=k + 1, p=np.inf)
    eps = dists[:, k]

    xs = np.sort(xz)
    ys = np.sort(yz)
    # Count points strictly within eps in 1D (excluding self => -1)
    nx = np.searchsorted(xs, xz + eps, side="left") - np.searchsorted(xs, xz - eps, side="right") - 1
    ny = np.searchsorted(ys, yz + eps, side="left") - np.searchsorted(ys, yz - eps, side="right") - 1
    nx = np.maximum(nx, 0)
    ny = np.maximum(ny, 0)

    mi = digamma(k) - np.mean(digamma(nx + 1) + digamma(ny + 1)) + digamma(n)
    return float(max(0.0, mi))


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    diff = x[:, None] - y[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (len(x) * len(y)))


def analyze_dataset(ds_name: str, items, out_per_clip, seed: int = 42):
    print(f"[{ds_name}] Extracting signals for {len(items)} clips...", flush=True)
    with ProcessPoolExecutor(max_workers=8) as ex:
        recs = [r for r in ex.map(extract_clip_signals, items, chunksize=4) if r is not None]
    print(f"[{ds_name}] Valid clips: {len(recs)}", flush=True)

    rng = random.Random(seed)
    zero_idx = int(np.where(LAGS_MS == 0)[0][0])

    curves_flow = []
    curves_null = []
    tau_stars = []
    rho_peaks = []
    rho_zeros = []
    rho_open_peaks = []
    rho_open_zeros = []
    flow_medians = []
    excess_peaks = []
    excess_zeros = []
    null_peaks_all = []
    null_at_star_all = []
    mi_zero_real = []
    mi_peak_real = []
    mi_null_all = []

    n = len(recs)
    for i, r in enumerate(recs):
        c_flow = cross_lag_spearman(r["v_flow"], r["a_rms"], LAGS_MS)
        c_open = cross_lag_spearman(r["v_open"], r["a_rms"], LAGS_MS)
        valid_mask = ~np.isnan(c_flow)
        if not valid_mask.any():
            continue

        # Restrict tau_star search within [-600, +600] ms to avoid edge variance spikes
        search_mask = valid_mask & (np.abs(LAGS_MS) <= 600)
        masked_c = np.where(search_mask, c_flow, -np.inf)
        star_idx = int(np.argmax(masked_c))
        tau_star = int(LAGS_MS[star_idx])
        rho_peak = float(c_flow[star_idx])
        rho_zero = float(c_flow[zero_idx])

        masked_o = np.where(valid_mask & (np.abs(LAGS_MS) <= 600), c_open, -np.inf)
        open_star_idx = int(np.argmax(masked_o))
        rho_open_peak = float(c_open[open_star_idx])
        rho_open_zero = float(c_open[zero_idx])

        # Shift-predictor mismatched pairs (10 random clips != i)
        cand = [j for j in range(n) if j != i]
        picks = rng.sample(cand, min(N_SHIFTS, len(cand)))
        null_cs = [cross_lag_spearman(r["v_flow"], recs[j]["a_rms"], LAGS_MS) for j in picks]
        null_mat = np.vstack(null_cs)
        null_med_curve = np.nanmedian(null_mat, axis=0)
        null_at_star = float(null_med_curve[star_idx]) if not np.isnan(null_med_curve[star_idx]) else 0.0
        null_at_zero = float(null_med_curve[zero_idx]) if not np.isnan(null_med_curve[zero_idx]) else 0.0

        s_peak = rho_peak - null_at_star
        s_zero = rho_zero - null_at_zero

        for row_n in null_mat:
            if not np.isnan(row_n[star_idx]):
                null_at_star_all.append(float(row_n[star_idx]))
            valid_n = row_n[search_mask & ~np.isnan(row_n)]
            if len(valid_n):
                null_peaks_all.append(float(np.max(valid_n)))

        # KSG MI (k=5) at tau=0, tau=tau_star, and 10 shift-predictors
        vx0, ax0 = align_pair(r["v_flow"], r["a_rms"], 0)
        mi0 = ksg_mi(vx0, ax0, k=5, seed=seed + i)
        vxs, axs = align_pair(r["v_flow"], r["a_rms"], tau_star)
        mis = ksg_mi(vxs, axs, k=5, seed=seed + 1000 + i)
        mi_nulls = []
        for k_idx, j in enumerate(picks):
            vxn, axn = align_pair(r["v_flow"], recs[j]["a_rms"], 0)
            mn = ksg_mi(vxn, axn, k=5, seed=seed + 2000 + i * 20 + k_idx)
            mi_nulls.append(mn)
            mi_null_all.append(mn)

        curves_flow.append(c_flow)
        curves_null.append(null_med_curve)
        tau_stars.append(tau_star)
        rho_peaks.append(rho_peak)
        rho_zeros.append(rho_zero)
        rho_open_peaks.append(rho_open_peak)
        rho_open_zeros.append(rho_open_zero)
        flow_medians.append(r["flow_median"])
        excess_peaks.append(s_peak)
        excess_zeros.append(s_zero)
        mi_zero_real.append(mi0)
        mi_peak_real.append(mis)

        out_per_clip.append({
            "dataset": ds_name,
            "seg_id": r["seg_id"],
            "n_frames_v": r["n_frames_v"],
            "dur_s": f"{r['dur_s']:.2f}",
            "flow_median": f"{r['flow_median']:.4f}",
            "tau_star_ms": tau_star,
            "rho_zero": f"{rho_zero:.4f}",
            "rho_peak": f"{rho_peak:.4f}",
            "null_at_tau_star": f"{null_at_star:.4f}",
            "sync_excess_S": f"{s_peak:.4f}",
            "sync_excess_zero": f"{s_zero:.4f}",
            "open_rho_zero": f"{rho_open_zero:.4f}",
            "open_rho_peak": f"{rho_open_peak:.4f}",
            "mi_zero_nats": f"{mi0:.4f}",
            "mi_peak_nats": f"{mis:.4f}",
            "mi_null_median": f"{float(np.median(mi_nulls)):.4f}",
        })

    curves_arr = np.vstack(curves_flow)
    null_arr = np.vstack(curves_null)

    med_curve = np.nanmedian(curves_arr, axis=0)
    q25_curve = np.nanpercentile(curves_arr, 25, axis=0)
    q75_curve = np.nanpercentile(curves_arr, 75, axis=0)
    med_null = np.nanmedian(null_arr, axis=0)

    pop_idx = int(np.nanargmax(np.where(np.abs(LAGS_MS) <= 600, med_curve, -np.inf)))
    pop_tau_ms = int(LAGS_MS[pop_idx])

    delta_peak = cliffs_delta(rho_peaks, null_at_star_all)
    _, p_peak = mannwhitneyu(rho_peaks, null_at_star_all, alternative="greater")
    delta_mi = cliffs_delta(mi_peak_real, mi_null_all)

    summary = {
        "dataset": ds_name,
        "n_clips": len(rho_peaks),
        "pop_tau_star_ms": pop_tau_ms,
        "pop_tau_star_frames": round(pop_tau_ms / 40.0, 2),
        "clip_tau_star_median_ms": float(np.median(tau_stars)),
        "clip_tau_star_iqr_ms": f"[{np.percentile(tau_stars, 25):.0f}, {np.percentile(tau_stars, 75):.0f}]",
        "rho_zero_median": float(np.median(rho_zeros)),
        "rho_peak_median": float(np.median(rho_peaks)),
        "rho_peak_iqr": f"[{np.percentile(rho_peaks, 25):.3f}, {np.percentile(rho_peaks, 75):.3f}]",
        "sync_excess_S_median": float(np.median(excess_peaks)),
        "sync_excess_zero_median": float(np.median(excess_zeros)),
        "cliffs_delta_sync": delta_peak,
        "mwu_p_sync": float(p_peak),
        "flow_median_of_medians": float(np.median(flow_medians)),
        "flow_iqr": f"[{np.percentile(flow_medians, 25):.3f}, {np.percentile(flow_medians, 75):.3f}]",
        "open_rho_peak_median": float(np.median(rho_open_peaks)),
        "ksg_mi_zero_median": float(np.median(mi_zero_real)),
        "ksg_mi_peak_median": float(np.median(mi_peak_real)),
        "ksg_mi_null_median": float(np.median(mi_null_all)),
        "ksg_mi_excess": float(np.median(mi_peak_real) - np.median(mi_null_all)),
        "cliffs_delta_mi": delta_mi,
        "med_curve": med_curve,
        "q25_curve": q25_curve,
        "q75_curve": q75_curve,
        "med_null": med_null,
        "flow_medians": np.array(flow_medians),
        "rho_peaks": np.array(rho_peaks),
        "excess_peaks": np.array(excess_peaks),
        "mi_peak_real": np.array(mi_peak_real),
        "mi_null_all": np.array(mi_null_all),
        "tau_stars": np.array(tau_stars),
    }
    print(
        f"[{ds_name}] pop_tau*={pop_tau_ms:+d}ms ({pop_tau_ms/40:+.2f}fr) | "
        f"rho_peak={summary['rho_peak_median']:.3f} | S={summary['sync_excess_S_median']:+.3f} | "
        f"delta={delta_peak:+.3f} (p={p_peak:.2e}) | flow={summary['flow_median_of_medians']:.3f} | "
        f"MI(k=5)={summary['ksg_mi_peak_median']:.4f} (null {summary['ksg_mi_null_median']:.4f})",
        flush=True,
    )
    return summary


def make_figure(summaries, out_png: str):
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#fcfcfb",
    })

    colors = {
        "Wav2Lip (n=100)": "#d95f02",
        "Sonic (n=100)": "#7570b3",
        "Klokah Real-AV (n=50)": "#1b9e77",
        "YouTube News (n=15)": "#e7298a",
    }

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.8), dpi=300)
    names = [s["dataset"] for s in summaries]

    # Panel A: Cross-lag Spearman rho(tau) curve (median + IQR)
    ax = axes[0, 0]
    ax.axvline(0, color="#444444", ls="--", lw=1.0, alpha=0.7, label="0 ms (Synced)")
    ax.axhline(0, color="#999999", ls=":", lw=0.9)
    for s in summaries:
        c = colors[s["dataset"]]
        ax.plot(LAGS_MS, s["med_curve"], color=c, lw=2.0, label=f"{s['dataset']} (τ*={s['pop_tau_star_ms']:+d} ms)")
        ax.fill_between(LAGS_MS, s["q25_curve"], s["q75_curve"], color=c, alpha=0.14)
        ax.plot(LAGS_MS, s["med_null"], color=c, lw=0.9, ls="--", alpha=0.45)
    ax.set_xlim(-600, 600)
    ax.set_title("A. Cross-Lag Spearman ρ(τ) (+τ = Video Leads Audio)")
    ax.set_xlabel("Lag τ (ms)   [1 frame @ 25 fps = 40 ms]")
    ax.set_ylabel("Spearman ρ(V_flow(t), A_RMS(t + τ))")
    ax.grid(True, color="#e6e5e0", lw=0.7)
    ax.legend(fontsize=8.2, loc="upper right", frameon=True)

    # Panel B: Shift-predictor Sync Excess S & Cliff's delta
    ax = axes[0, 1]
    box_s = [s["excess_peaks"] for s in summaries]
    bp = ax.boxplot(box_s, labels=[n.replace(" (", "\n(") for n in names], patch_artist=True, showfliers=False)
    for patch, n in zip(bp["boxes"], names):
        patch.set_facecolor(colors[n])
        patch.set_alpha(0.65)
    for median in bp["medians"]:
        median.set_color("#111111")
        median.set_linewidth(1.8)
    ax.axhline(0, color="#666666", ls="--", lw=1.0)
    for i, s in enumerate(summaries, start=1):
        ymax = np.percentile(s["excess_peaks"], 90)
        ax.text(i, ymax + 0.025, f"S={s['sync_excess_S_median']:+.3f}\nδ={s['cliffs_delta_sync']:+.2f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_ylim(-0.15, max(0.55, max(np.percentile(s["excess_peaks"], 95) for s in summaries) + 0.14))
    ax.set_title("B. Shift-Predictor Synchrony Excess S & Cliff's δ")
    ax.set_ylabel("Sync Excess S = ρ(τ*) − median(ρ_shift-predictor)")
    ax.grid(True, axis="y", color="#e6e5e0", lw=0.7)

    # Panel C: Farneback Optical Flow Median Strength
    ax = axes[1, 0]
    box_f = [s["flow_medians"] for s in summaries]
    bp2 = ax.boxplot(box_f, labels=[n.replace(" (", "\n(") for n in names], patch_artist=True, showfliers=False)
    for patch, n in zip(bp2["boxes"], names):
        patch.set_facecolor(colors[n])
        patch.set_alpha(0.65)
    for median in bp2["medians"]:
        median.set_color("#111111")
        median.set_linewidth(1.8)
    for i, s in enumerate(summaries, start=1):
        ymax = np.percentile(s["flow_medians"], 90)
        ax.text(i, ymax + 0.03, f"med={s['flow_median_of_medians']:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_ylim(0, max(np.percentile(s["flow_medians"], 95) for s in summaries) * 1.25)
    ax.set_title("C. 96×96 Mouth ROI Farnebäck Optical Flow (Clip Medians)")
    ax.set_ylabel("Median Optical Flow Magnitude (px / frame)")
    ax.grid(True, axis="y", color="#e6e5e0", lw=0.7)

    # Panel D: KSG Mutual Information I_hat (k=5) vs Shift-Predictor Null
    ax = axes[1, 1]
    x = np.arange(len(summaries))
    w = 0.34
    mi_reals = [s["ksg_mi_peak_median"] for s in summaries]
    mi_nulls = [s["ksg_mi_null_median"] for s in summaries]
    bars1 = ax.bar(x - w / 2, mi_reals, width=w, color=[colors[n] for n in names], alpha=0.85, label="Aligned Real Pair Î(V; A) at τ*")
    bars2 = ax.bar(x + w / 2, mi_nulls, width=w, color="#b5b5b0", alpha=0.85, label="Shift-Predictor Null (10× mismatched)")
    for b in bars1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.002, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=8.2)
    for b in bars2:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.002, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=8.2)
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace(" (", "\n(") for n in names])
    ax.set_ylim(0, max(mi_reals) * 1.28)
    ax.set_title("D. KSG Mutual Information Î(V; A) (k=5, nats)")
    ax.set_ylabel("Median Mutual Information (nats)")
    ax.grid(True, axis="y", color="#e6e5e0", lw=0.7)
    ax.legend(fontsize=8.5, loc="upper right", frameon=True)

    fig.suptitle("Signal-Level Audio-Visual Coupling Across Synthetic & Real Tsou 96×96 Mouth ROIs (Sec. 3.4)", fontsize=13.5, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"Saved 300 dpi figure to {out_png}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sonic-tsv", default="/tmp/sonic_test/manifest/test.tsv")
    parser.add_argument("--out-summary", default="/workspace/exp_v4/results/signal_analysis_summary.tsv")
    parser.add_argument("--out-per-clip", default="/workspace/exp_v4/results/signal_analysis_per_clip.tsv")
    parser.add_argument("--out-fig", default="/workspace/exp_v4/results/fig_signal_analysis_sec34_300dpi.png")
    args = parser.parse_args()

    w2l_clips = load_tsv_clips("/workspace/exp_v4/data/test.tsv", limit=100, seed=42)
    w2l_ids = [r[0] for r in w2l_clips]
    sonic_clips = load_tsv_clips(args.sonic_tsv, limit=100, preferred_ids=w2l_ids, seed=42)
    klokah_clips = load_meta_clips("/workspace/klokah_eval/segments_raw")
    yt_clips = load_meta_clips("/workspace/youtube_eval/segments")

    per_clip_rows = []
    summaries = []
    for ds_name, clips in [
        ("Wav2Lip (n=100)", w2l_clips),
        ("Sonic (n=100)", sonic_clips),
        ("Klokah Real-AV (n=50)", klokah_clips),
        ("YouTube News (n=15)", yt_clips),
    ]:
        items = [(ds_name, sid, mp4, wav) for sid, mp4, wav in clips]
        summaries.append(analyze_dataset(ds_name, items, per_clip_rows, seed=42))

    # Write summary TSV
    hdr = [
        "dataset", "n_clips", "pop_tau_star_ms", "pop_tau_star_frames",
        "clip_tau_star_median_ms", "clip_tau_star_iqr_ms",
        "rho_zero_median", "rho_peak_median", "rho_peak_iqr",
        "sync_excess_S_median", "sync_excess_zero_median", "cliffs_delta_sync", "mwu_p_sync",
        "flow_median_of_medians", "flow_iqr", "open_rho_peak_median",
        "ksg_mi_zero_median", "ksg_mi_peak_median", "ksg_mi_null_median", "ksg_mi_excess", "cliffs_delta_mi",
    ]
    with open(args.out_summary, "w", encoding="utf-8") as f:
        f.write("\t".join(hdr) + "\n")
        for s in summaries:
            f.write("\t".join([
                s["dataset"], str(s["n_clips"]), str(s["pop_tau_star_ms"]), str(s["pop_tau_star_frames"]),
                f"{s['clip_tau_star_median_ms']:.1f}", s["clip_tau_star_iqr_ms"],
                f"{s['rho_zero_median']:.4f}", f"{s['rho_peak_median']:.4f}", s["rho_peak_iqr"],
                f"{s['sync_excess_S_median']:.4f}", f"{s['sync_excess_zero_median']:.4f}",
                f"{s['cliffs_delta_sync']:.4f}", f"{s['mwu_p_sync']:.3e}",
                f"{s['flow_median_of_medians']:.4f}", s["flow_iqr"], f"{s['open_rho_peak_median']:.4f}",
                f"{s['ksg_mi_zero_median']:.4f}", f"{s['ksg_mi_peak_median']:.4f}",
                f"{s['ksg_mi_null_median']:.4f}", f"{s['ksg_mi_excess']:.4f}", f"{s['cliffs_delta_mi']:.4f}",
            ]) + "\n")
    print(f"Saved {args.out_summary}", flush=True)

    # Write per-clip TSV
    chdr = list(per_clip_rows[0].keys())
    with open(args.out_per_clip, "w", encoding="utf-8") as f:
        f.write("\t".join(chdr) + "\n")
        for r in per_clip_rows:
            f.write("\t".join(str(r[k]) for k in chdr) + "\n")
    print(f"Saved {args.out_per_clip}", flush=True)

    make_figure(summaries, args.out_fig)


if __name__ == "__main__":
    main()
