"""
extract_features.py - Trich 3 bo dac trung tieng chim + phan tich (Phan 1, 2 BTL HCSDLDPT)

Dat file nay trong thu muc BTL_HCSDLDPT, CUNG CAP voi dataset_wav (bo 528 file, WAV mono 22050 Hz).

Cai them:  python -m pip install matplotlib tqdm
Chay thu:  python extract_features.py --thu        (3 file/loai, kiem tra script chay duoc)
Chay that: python extract_features.py              (toan bo 528 file trong dataset_wav)

Dau ra (thu muc ket_qua, cung cap voi dataset_wav):
  features.csv              : moi dong 1 file, 115 dac trung (A_*, B_*, C_*)
  fisher_ranking.csv        : Fisher ratio + ANOVA F cua tung dac trung, xep hang
  fisher_theo_bo.csv        : tong hop Fisher theo bo A/B/C
  fisher_cap_loai.csv       : 5 dac trung phan biet tot nhat cho tung cap loai
  species_stats.csv         : thong ke theo loai (do dai, tan so chu dao, bang thong, nhip, f0)
  species_means_all.csv     : trung binh moi dac trung theo loai
  khoang_cach_giua_loai.csv : khoang cach Euclid trung binh giua cac loai (theo tung bo)
  file_dai_dien.csv         : file dai dien (medoid) cua tung loai
  tom_tat_ket_qua.txt       : tom tat so lieu de dan vao chat / bao cao
  hinh/*.png                : spectrogram, PCA/t-SNE, ma tran khoang cach, top Fisher, boxplot
"""
import argparse
import itertools
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import librosa
from scipy.signal import butter, sosfiltfilt
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------ tham so
SR = 22050                # tan so lay mau cua dataset_wav (nhom da dua tat ca 8 loai ve 22050 Hz)
N_FFT = 768               # cua so ~35 ms (768 mau) -> do phan giai tan so ~28,7 Hz
HOP = 176                 # buoc ~8 ms (176 mau)
FMIN, FMAX = 300, 10000   # dai tan phan tich cho MOI dac trung: bo nhieu < 300 Hz, bo vung sat gioi han 11025 Hz
N_MFCC = 20
N_MELS = 64
MIN_SYL_S = 0.015         # am tiet ngan hon 15 ms bi bo (nhieu)
MIN_GAP_S = 0.015         # khoang lang ngan hon 15 ms thi gop 2 am tiet
THR_FRAC = 0.30           # nguong = p20 + 0.30*(p98 - p20) (dB)
EXPECTED_N = 528          # so file cua bo du lieu chinh thuc (8 loai)
PEAK = 0.95               # chuan hoa bien do dinh ve 0,95 truoc khi tinh dac trung

CONTRAST_BANDS = ["300-625", "625-1250", "1250-2500", "2500-5000", "5000-10000"]
FRAME_S = HOP / SR
BP_SOS = butter(6, [FMIN, FMAX], btype="bandpass", fs=SR, output="sos")
MIN_SYL_F = max(1, int(round(MIN_SYL_S / FRAME_S)))
MIN_GAP_F = max(1, int(round(MIN_GAP_S / FRAME_S)))


# ------------------------------------------------------------------ ten dac trung
def feature_names():
    A = [f"A_mfcc{i:02d}_mean" for i in range(1, N_MFCC + 1)]
    A += [f"A_mfcc{i:02d}_std" for i in range(1, N_MFCC + 1)]
    A += [f"A_dmfcc{i:02d}_std" for i in range(1, N_MFCC + 1)]
    A += [f"A_ddmfcc{i:02d}_std" for i in range(1, N_MFCC + 1)]
    A += ["A_centroid_mean", "A_centroid_std", "A_bandwidth_mean", "A_bandwidth_std",
          "A_rolloff_mean", "A_rolloff_std", "A_flatness_mean", "A_flatness_std"]
    A += [f"A_contrast{i}_mean" for i in range(1, 6)]
    A += ["A_band90_low", "A_band90_high", "A_band90_width"]
    B = ["B_syl_rate", "B_syl_dur_mean", "B_syl_dur_std", "B_gap_mean", "B_gap_std",
         "B_rhythm_cv", "B_active_ratio",
         "B_zcr_mean", "B_zcr_std", "B_rms_mean", "B_rms_std"]
    C = ["C_dom_freq", "C_f0_mean", "C_f0_std", "C_f0_min", "C_f0_max", "C_f0_range",
         "C_f0_jump_mean", "C_f0_slope_mean"]
    return A, B, C


FEAT_A, FEAT_B, FEAT_C = feature_names()
FEATS = FEAT_A + FEAT_B + FEAT_C


def describe(f):
    """Mo ta ngan (tieng Viet) cua tung dac trung, dung cho fisher_ranking.csv."""
    m = re.match(r"A_(d{0,2})mfcc(\d+)_(mean|std)", f)
    if m:
        kind = {"": "MFCC", "d": "Delta MFCC", "dd": "Delta-delta MFCC"}[m.group(1)]
        stat = "trung binh" if m.group(3) == "mean" else "do lech chuan"
        return f"{kind} he so {int(m.group(2))} - {stat}"
    m = re.match(r"A_contrast(\d)_mean", f)
    if m:
        return f"Spectral contrast dai {CONTRAST_BANDS[int(m.group(1)) - 1]} Hz - trung binh (dB)"
    d = {
        "A_centroid_mean": "Trong tam pho - trung binh (Hz)",
        "A_centroid_std": "Trong tam pho - do lech chuan (Hz)",
        "A_bandwidth_mean": "Bang thong pho - trung binh (Hz)",
        "A_bandwidth_std": "Bang thong pho - do lech chuan (Hz)",
        "A_rolloff_mean": "Tan so rolloff 85% - trung binh (Hz)",
        "A_rolloff_std": "Tan so rolloff 85% - do lech chuan (Hz)",
        "A_flatness_mean": "Do phang pho - trung binh (0..1)",
        "A_flatness_std": "Do phang pho - do lech chuan",
        "A_band90_low": "Dai 90% nang luong - tan so duoi (Hz)",
        "A_band90_high": "Dai 90% nang luong - tan so tren (Hz)",
        "A_band90_width": "Dai 90% nang luong - do rong (Hz)",
        "B_syl_rate": "So am tiet / giay",
        "B_syl_dur_mean": "Do dai am tiet - trung binh (s)",
        "B_syl_dur_std": "Do dai am tiet - do lech chuan (s)",
        "B_gap_mean": "Khoang lang giua am tiet - trung binh (s)",
        "B_gap_std": "Khoang lang giua am tiet - do lech chuan (s)",
        "B_rhythm_cv": "Do deu nhip: CV khoang cach onset (nho = deu)",
        "B_active_ratio": "Ti le thoi gian co tieng (0..1)",
        "B_zcr_mean": "Ti le qua 0 - trung binh",
        "B_zcr_std": "Ti le qua 0 - do lech chuan",
        "B_rms_mean": "Nang luong RMS - trung binh",
        "B_rms_std": "Nang luong RMS - do lech chuan",
        "C_dom_freq": "Tan so chu dao: dinh cua pho trung binh (Hz)",
        "C_f0_mean": "Tan so dinh theo thoi gian - trung binh (Hz)",
        "C_f0_std": "Tan so dinh theo thoi gian - do lech chuan (Hz)",
        "C_f0_min": "Tan so dinh - phan vi 5% (Hz)",
        "C_f0_max": "Tan so dinh - phan vi 95% (Hz)",
        "C_f0_range": "Khoang bien thien cao do = max - min (Hz)",
        "C_f0_jump_mean": "Buoc nhay cao do TB giua 2 khung trong am tiet (Hz)",
        "C_f0_slope_mean": "Do doc cao do TB cua am tiet (Hz/s, + len, - xuong)",
    }
    return d.get(f, f)


# ------------------------------------------------------------------ xu ly 1 file
def segments_from_mask(mask):
    """Tach cac doan lien tiep True -> list (start, end) theo khung, end khong tinh."""
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(np.int8), 0]))
    segs = list(zip(edges[::2], edges[1::2]))
    merged = []
    for s, e in segs:                       # gop khoang lang qua ngan
        if merged and s - merged[-1][1] < MIN_GAP_F:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return [(s, e) for s, e in merged if e - s >= MIN_SYL_F]   # bo doan qua ngan


def masked_stats(x, mask):
    v = x[mask]
    return float(np.mean(v)), float(np.std(v))


def extract(path, return_internals=False):
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    duration = len(y) / SR
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > 0:
        y = PEAK * y / peak                  # chuan hoa bien do: khong de "ghi to / ghi nho" anh huong

    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))       # bien do
    P = S ** 2                                                         # cong suat
    freqs = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)
    band = (freqs >= FMIN) & (freqs <= FMAX)
    n_frames = S.shape[1]
    times = np.arange(n_frames) * FRAME_S

    # ---- tach khung co tieng chim (nguong nang luong thich nghi trong dai FMIN-FMAX)
    e_db = 10 * np.log10(P[band].sum(axis=0) + 1e-12)
    p20, p98 = np.percentile(e_db, [20, 98])
    thr = p20 + THR_FRAC * (p98 - p20)
    segs = segments_from_mask(e_db > thr)
    active = np.zeros(n_frames, dtype=bool)
    for s, e in segs:
        active[s:e] = True
    no_seg = len(segs) == 0
    if no_seg:                               # khong tach duoc -> dung toan bo file
        active[:] = True
        segs = [(0, n_frames)]

    feats = {}

    # ================= BO A: pho / am sac =================
    mel = librosa.feature.melspectrogram(S=P, sr=SR, n_mels=N_MELS, fmin=FMIN, fmax=FMAX)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=N_MFCC)
    dmfcc = librosa.feature.delta(mfcc, width=9, order=1)
    ddmfcc = librosa.feature.delta(mfcc, width=9, order=2)
    for i in range(N_MFCC):
        m, s = masked_stats(mfcc[i], active)
        feats[f"A_mfcc{i+1:02d}_mean"] = m
        feats[f"A_mfcc{i+1:02d}_std"] = s
    for i in range(N_MFCC):
        feats[f"A_dmfcc{i+1:02d}_std"] = masked_stats(dmfcc[i], active)[1]
    for i in range(N_MFCC):
        feats[f"A_ddmfcc{i+1:02d}_std"] = masked_stats(ddmfcc[i], active)[1]

    Sb, fb = S[band], freqs[band]            # chi giu dai 300-10000 Hz
    cen = librosa.feature.spectral_centroid(S=Sb, freq=fb)[0]
    bw = librosa.feature.spectral_bandwidth(S=Sb, freq=fb)[0]
    ro = librosa.feature.spectral_rolloff(S=Sb, freq=fb, roll_percent=0.85)[0]
    Pb = P[band] + 1e-12
    flat = np.exp(np.mean(np.log(Pb), axis=0)) / np.mean(Pb, axis=0)
    for name, x in [("centroid", cen), ("bandwidth", bw), ("rolloff", ro), ("flatness", flat)]:
        m, s = masked_stats(x, active)
        feats[f"A_{name}_mean"] = m
        feats[f"A_{name}_std"] = s
    con = librosa.feature.spectral_contrast(S=Sb, freq=fb, sr=SR, fmin=625.0, n_bands=4)
    for i in range(5):
        feats[f"A_contrast{i+1}_mean"] = masked_stats(con[i], active)[0]

    mean_spec = P[band][:, active].mean(axis=1)
    cum = np.cumsum(mean_spec) / mean_spec.sum()
    f_lo = float(fb[np.searchsorted(cum, 0.05)])
    f_hi = float(fb[min(np.searchsorted(cum, 0.95), len(fb) - 1)])
    feats["A_band90_low"], feats["A_band90_high"] = f_lo, f_hi
    feats["A_band90_width"] = f_hi - f_lo

    # ================= BO B: thoi gian / nhip =================
    onsets = np.array([s for s, _ in segs]) * FRAME_S
    syl_dur = np.array([e - s for s, e in segs]) * FRAME_S
    gaps = np.array([segs[i + 1][0] - segs[i][1] for i in range(len(segs) - 1)]) * FRAME_S
    ioi = np.diff(onsets)
    feats["B_syl_rate"] = len(segs) / duration   # chia cho do dai: khong phu thuoc do dai clip
    feats["B_syl_dur_mean"] = float(syl_dur.mean())
    feats["B_syl_dur_std"] = float(syl_dur.std())
    feats["B_gap_mean"] = float(gaps.mean()) if len(gaps) else 0.0
    feats["B_gap_std"] = float(gaps.std()) if len(gaps) else 0.0
    feats["B_rhythm_cv"] = float(ioi.std() / ioi.mean()) if len(ioi) >= 2 else 0.0
    feats["B_active_ratio"] = float(active.mean())
    y_bp = sosfiltfilt(BP_SOS, y)            # loc thong dai 300-10000 Hz truoc khi tinh ZCR
    zcr = librosa.feature.zero_crossing_rate(y_bp, frame_length=N_FFT, hop_length=HOP)[0][:n_frames]
    rms = librosa.feature.rms(y=y_bp, frame_length=N_FFT, hop_length=HOP)[0][:n_frames]
    act_z = active[:len(zcr)]
    feats["B_zcr_mean"], feats["B_zcr_std"] = masked_stats(zcr, act_z)
    feats["B_rms_mean"], feats["B_rms_std"] = masked_stats(rms, active)

    # ================= BO C: cao do (tan so dinh theo thoi gian) =================
    feats["C_dom_freq"] = float(fb[np.argmax(mean_spec)])
    logP = np.log(Pb)
    k = np.argmax(logP, axis=0)
    k = np.clip(k, 1, len(fb) - 2)
    a, b, c = logP[k - 1, np.arange(n_frames)], logP[k, np.arange(n_frames)], logP[k + 1, np.arange(n_frames)]
    den = a - 2 * b + c
    delta = np.where(np.abs(den) > 1e-12, 0.5 * (a - c) / den, 0.0)    # noi suy parabol
    f0 = fb[k] + np.clip(delta, -0.5, 0.5) * (fb[1] - fb[0])
    fa = f0[active]
    p5, p95 = np.percentile(fa, [5, 95])
    feats["C_f0_mean"] = float(fa.mean())
    feats["C_f0_std"] = float(fa.std())
    feats["C_f0_min"] = float(p5)
    feats["C_f0_max"] = float(p95)
    feats["C_f0_range"] = float(p95 - p5)
    jumps, slopes = [], []
    for s, e in segs:
        seg = f0[s:e]
        if len(seg) >= 2:
            jumps.append(np.abs(np.diff(seg)))
        if len(seg) >= 3:
            slopes.append(np.polyfit(times[s:e], seg, 1)[0])
    feats["C_f0_jump_mean"] = float(np.concatenate(jumps).mean()) if jumps else 0.0
    feats["C_f0_slope_mean"] = float(np.mean(slopes)) if slopes else 0.0

    info = {"duration_s": round(duration, 3), "orig_sr": int(sr), "no_segment": no_seg}
    if return_internals:
        return feats, info, dict(S=S, freqs=freqs, times=times, f0=f0, active=active,
                                 segs=segs, y=y)
    return feats, info


# ------------------------------------------------------------------ gia tri thong tin
def fisher_ratio(X, y):
    """J = sum_k n_k (mu_k - mu)^2 / sum_k sum_{i in k} (x_i - mu_k)^2 (tung cot)."""
    mu = X.mean(axis=0)
    sb = np.zeros(X.shape[1])
    sw = np.zeros(X.shape[1])
    for c in np.unique(y):
        Xc = X[y == c]
        sb += len(Xc) * (Xc.mean(axis=0) - mu) ** 2
        sw += ((Xc - Xc.mean(axis=0)) ** 2).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sw > 0, sb / sw, np.nan)


def zscore(X):
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    return (X - X.mean(axis=0)) / sd


def slug(s):
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


# ------------------------------------------------------------------ chuong trinh chinh
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset_wav")
    ap.add_argument("--out", default="ket_qua")
    ap.add_argument("--thu", action="store_true", help="chay thu 3 file/loai")
    args = ap.parse_args()

    data = Path(args.data)
    out = Path(args.out + ("_thu" if args.thu else ""))
    fig_dir = out / "hinh"
    fig_dir.mkdir(parents=True, exist_ok=True)
    if not data.is_dir():
        sys.exit(f"Khong thay thu muc {data.resolve()} - hay chay lenh trong thu muc BTL_HCSDLDPT")

    files = sorted(data.rglob("*.wav"))
    if args.thu:
        by_sp = {}
        for p in files:
            by_sp.setdefault(p.parent.name, []).append(p)
        files = [p for v in by_sp.values() for p in v[:3]]
    print(f"So file se xu ly: {len(files)}")
    if not args.thu and len(files) != EXPECTED_N:
        print(f"[CANH BAO] Mong doi {EXPECTED_N} file nhung thay {len(files)} - kiem tra lai dataset_wav")

    if not args.thu:                          # in so file tung loai de kiem tra bang mat
        dem = pd.Series([p.parent.name for p in files]).value_counts().sort_index()
        print("So file theo thu muc loai:")
        for ten, n in dem.items():
            print(f"   {n:4d}  {ten}")

    rows, errors = [], []
    for stt, p in enumerate(tqdm(files, desc="Trich dac trung", unit="file", ncols=90), 1):
        try:
            feats, info = extract(p)
        except Exception as e:                       # khong dung ca chuong trinh vi 1 file loi
            errors.append(f"{p}: {e}")
            continue
        folder = p.parent.name
        en, _, vi = folder.partition(" - ")
        rows.append({"file_id": stt, "filename": p.name,
                     "species": en.replace("_s ", "'s "), "species_vi": vi,
                     "rel_path": str(p.relative_to(data.parent)), **info, **feats})

    if errors:
        print(f"[LOI] {len(errors)} file khong xu ly duoc:")
        for e in errors:
            print("   ", e)
    df = pd.DataFrame(rows)
    khac_sr = int((df["orig_sr"] != SR).sum())
    if khac_sr:
        print(f"[CANH BAO] {khac_sr} file khong phai {SR} Hz (script se tu doi ve {SR} Hz) - kiem tra lai dataset_wav")
    df.to_csv(out / "features.csv", index=False, encoding="utf-8-sig", float_format="%.6g")

    X = df[FEATS].to_numpy(dtype=float)
    yl = df["species"].to_numpy()
    species = sorted(df["species"].unique())
    bo_of = {f: f[0] for f in FEATS}

    # ---------- Fisher ratio + ANOVA F
    from sklearn.feature_selection import f_classif
    J = fisher_ratio(X, yl)
    F, pval = f_classif(X, yl)
    sp_means = df.groupby("species")[FEATS].mean()
    fr = pd.DataFrame({"feature": FEATS, "bo": [bo_of[f] for f in FEATS],
                       "mo_ta": [describe(f) for f in FEATS],
                       "fisher_ratio": J, "anova_F": F, "p_value": pval,
                       "loai_cao_nhat": [sp_means[f].idxmax() for f in FEATS],
                       "loai_thap_nhat": [sp_means[f].idxmin() for f in FEATS]})
    fr = fr.sort_values("fisher_ratio", ascending=False).reset_index(drop=True)
    fr.insert(0, "hang", np.arange(1, len(fr) + 1))
    fr.to_csv(out / "fisher_ranking.csv", index=False, encoding="utf-8-sig", float_format="%.6g")

    fb = fr.groupby("bo").agg(so_dac_trung=("feature", "size"),
                              fisher_TB=("fisher_ratio", "mean"),
                              fisher_trung_vi=("fisher_ratio", "median"),
                              fisher_max=("fisher_ratio", "max"),
                              so_dt_trong_top20=("hang", lambda h: int((h <= 20).sum())),
                              so_dt_p_nho_hon_0_001=("p_value", lambda p: int((p < 1e-3).sum())))
    fb.to_csv(out / "fisher_theo_bo.csv", encoding="utf-8-sig", float_format="%.6g")

    # ---------- Fisher tung cap loai: (mu1-mu2)^2 / (var1+var2)
    pair_rows, pair_sum = [], []
    for s1, s2 in itertools.combinations(species, 2):
        X1, X2 = X[yl == s1], X[yl == s2]
        with np.errstate(divide="ignore", invalid="ignore"):
            jp = (X1.mean(0) - X2.mean(0)) ** 2 / (X1.var(0) + X2.var(0))
        jp = np.nan_to_num(jp)
        order = np.argsort(-jp)
        pair_sum.append({"loai_1": s1, "loai_2": s2,
                         "so_dt_fisher_cap_lon_hon_1": int((jp > 1).sum()),
                         "fisher_cap_max": float(jp.max())})
        for r, i in enumerate(order[:5], 1):
            pair_rows.append({"loai_1": s1, "loai_2": s2, "hang": r, "feature": FEATS[i],
                              "mo_ta": describe(FEATS[i]), "fisher_cap": jp[i],
                              "TB_loai_1": X1[:, i].mean(), "TB_loai_2": X2[:, i].mean()})
    pd.DataFrame(pair_rows).to_csv(out / "fisher_cap_loai.csv", index=False,
                                   encoding="utf-8-sig", float_format="%.6g")
    pair_sum = pd.DataFrame(pair_sum).sort_values("so_dt_fisher_cap_lon_hon_1")

    # ---------- thong ke theo loai
    g = df.groupby("species")
    st = pd.DataFrame({
        "ten_viet": g["species_vi"].first(),
        "so_file": g.size(),
        "do_dai_TB_s": g["duration_s"].mean(), "do_dai_DLC_s": g["duration_s"].std(),
        "do_dai_min_s": g["duration_s"].min(), "do_dai_max_s": g["duration_s"].max(),
        "tan_so_chu_dao_TB_Hz": g["C_dom_freq"].mean(), "tan_so_chu_dao_DLC_Hz": g["C_dom_freq"].std(),
        "dai90_duoi_TB_Hz": g["A_band90_low"].mean(), "dai90_tren_TB_Hz": g["A_band90_high"].mean(),
        "bang_thong_dai90_TB_Hz": g["A_band90_width"].mean(),
        "bang_thong_dai90_DLC_Hz": g["A_band90_width"].std(),
        "spectral_bandwidth_TB_Hz": g["A_bandwidth_mean"].mean(),
        "trong_tam_pho_TB_Hz": g["A_centroid_mean"].mean(),
        "am_tiet_moi_giay_TB": g["B_syl_rate"].mean(), "am_tiet_moi_giay_DLC": g["B_syl_rate"].std(),
        "do_dai_am_tiet_TB_ms": g["B_syl_dur_mean"].mean() * 1000,
        "khoang_lang_TB_ms": g["B_gap_mean"].mean() * 1000,
        "do_deu_nhip_CV_TB": g["B_rhythm_cv"].mean(),
        "ti_le_co_tieng_TB": g["B_active_ratio"].mean(),
        "f0_TB_Hz": g["C_f0_mean"].mean(),
        "f0_DLC_TB_Hz": g["C_f0_std"].mean(), "f0_DLC_DLC_Hz": g["C_f0_std"].std(),
        "f0_khoang_bien_thien_TB_Hz": g["C_f0_range"].mean(),
        "f0_do_doc_TB_Hz_s": g["C_f0_slope_mean"].mean(),
    })
    st.to_csv(out / "species_stats.csv", encoding="utf-8-sig", float_format="%.4g")
    sp_means.T.to_csv(out / "species_means_all.csv", encoding="utf-8-sig", float_format="%.5g")

    # ---------- khoang cach giua cac loai + file dai dien
    Z = zscore(X)
    sets = {f"Tat ca ({len(FEATS)})": FEATS, f"Bo A ({len(FEAT_A)})": FEAT_A,
            f"Bo B ({len(FEAT_B)})": FEAT_B, f"Bo C ({len(FEAT_C)})": FEAT_C}
    idx = {f: i for i, f in enumerate(FEATS)}
    dist_mats, dist_rows = {}, []
    from scipy.spatial.distance import cdist
    for name, fl in sets.items():
        cols = [idx[f] for f in fl]
        Zs = Z[:, cols]
        M = pd.DataFrame(index=species, columns=species, dtype=float)
        for a in species:
            for b in species:
                D = cdist(Zs[yl == a], Zs[yl == b])
                if a == b:
                    n = len(D)
                    M.loc[a, b] = D.sum() / (n * (n - 1)) if n > 1 else 0.0
                else:
                    M.loc[a, b] = D.mean()
        dist_mats[name] = M
        t = M.copy()
        t.insert(0, "bo", name)
        dist_rows.append(t)
    pd.concat(dist_rows).to_csv(out / "khoang_cach_giua_loai.csv", encoding="utf-8-sig",
                                float_format="%.4g")

    rep = {}
    for s in species:
        ii = np.flatnonzero(yl == s)
        d = np.linalg.norm(Z[ii] - Z[ii].mean(0), axis=1)
        rep[s] = int(ii[np.argmin(d)])
    pd.DataFrame([{"species": s, "file_dai_dien": df.loc[i, "filename"],
                   "rel_path": df.loc[i, "rel_path"]} for s, i in rep.items()]
                 ).to_csv(out / "file_dai_dien.csv", index=False, encoding="utf-8-sig")

    # ================= HINH =================
    colors = dict(zip(species, plt.cm.tab10(np.arange(len(species)))))
    print("Dang ve hinh ...")
    figs = tqdm(total=6, desc="Ve hinh", unit="hinh", ncols=90)

    # 1) spectrogram dai dien tung loai (1 hinh/loai + 1 hinh 8 loai)
    fig_all, axes_all = plt.subplots(4, 2, figsize=(14, 14), sharey=True)
    for ax_all, s in zip(axes_all.ravel(), species):
        i = rep[s]
        path = data.parent / df.loc[i, "rel_path"]
        _, _, it = extract(path, return_internals=True)
        Sdb = librosa.amplitude_to_db(it["S"], ref=np.max)
        tt = it["times"]
        for ax, single in [(None, True), (ax_all, False)]:
            if single:
                f1, ax = plt.subplots(figsize=(11, 4.2))
            ax.pcolormesh(tt, it["freqs"] / 1000, Sdb, shading="auto", cmap="magma", vmin=-80, vmax=0)
            fa = np.where(it["active"], it["f0"], np.nan)
            ax.plot(tt, fa / 1000, ".", ms=1.6, color="cyan", label="tan so dinh (bo C)")
            for s0, e0 in it["segs"]:
                ax.axvspan(s0 * FRAME_S, e0 * FRAME_S, ymin=0, ymax=0.02, color="lime")
            ax.set_ylim(0, 12)
            ax.axhline(FMAX / 1000, color="white", lw=0.6, ls="--")
            ax.set_title(f"{s} - {df.loc[i, 'species_vi']}\n{df.loc[i, 'filename']}  |  "
                         f"f chu dao {df.loc[i, 'C_dom_freq']:.0f} Hz, "
                         f"{df.loc[i, 'B_syl_rate']:.1f} am tiet/s", fontsize=9)
            ax.set_xlabel("Thoi gian (s)")
            ax.set_ylabel("Tan so (kHz)")
            if single:
                ax.legend(loc="upper right", fontsize=8)
                f1.tight_layout()
                f1.savefig(fig_dir / f"spectrogram_{slug(s)}.png", dpi=150)
                plt.close(f1)
    fig_all.suptitle("Spectrogram file dai dien (medoid) cua 8 loai; cham xanh = tan so dinh, "
                     "vach xanh la day = am tiet", fontsize=11)
    fig_all.tight_layout()
    fig_all.savefig(fig_dir / "spectrogram_8_loai.png", dpi=130)
    plt.close(fig_all)
    figs.update()

    # 2) top dac trung theo Fisher
    top = fr.head(25).iloc[::-1]
    cset = {"A": "#1f77b4", "B": "#ff7f0e", "C": "#2ca02c"}
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.barh(top["feature"], top["fisher_ratio"], color=[cset[b] for b in top["bo"]])
    from matplotlib.patches import Patch
    ten_bo = {"A": "Bo A - pho/am sac", "B": "Bo B - thoi gian/nhip", "C": "Bo C - cao do"}
    ax.set_xlabel("Fisher ratio (giua cac loai / trong tung loai)")
    ax.set_title("25 dac trung co Fisher ratio cao nhat")
    ax.legend(handles=[Patch(color=c, label=ten_bo[b]) for b, c in cset.items()], loc="lower right")
    fig.tight_layout()
    fig.savefig(fig_dir / "top_fisher.png", dpi=150)
    plt.close(fig)
    figs.update()

    # 3) PCA + t-SNE
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    pca = PCA(n_components=min(10, Z.shape[1], Z.shape[0]))
    P2 = pca.fit_transform(Z)
    perp = min(30, max(2, (len(Z) - 1) // 3))
    T2 = TSNE(n_components=2, perplexity=perp, random_state=0, init="pca").fit_transform(Z)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    ev = pca.explained_variance_ratio_
    for ax, E, ttl in [(axes[0], P2[:, :2], f"PCA (PC1 {ev[0]*100:.1f}%, PC2 {ev[1]*100:.1f}% phuong sai)"),
                       (axes[1], T2, f"t-SNE (perplexity {perp})")]:
        for s in species:
            m = yl == s
            ax.scatter(E[m, 0], E[m, 1], s=14, alpha=0.75, color=colors[s], label=s)
        ax.set_title(ttl)
    axes[0].set_xlabel("PC1"); axes[0].set_ylabel("PC2")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=9)
    fig.suptitle(f"Phan bo {len(df)} file trong khong gian {len(FEATS)} dac trung (da chuan hoa z-score), to mau theo loai")
    fig.tight_layout()
    fig.savefig(fig_dir / "pca_tsne.png", dpi=150)
    plt.close(fig)
    figs.update()

    # 4) ma tran khoang cach giua cac loai
    fig, axes = plt.subplots(2, 2, figsize=(15, 13))
    for ax, (name, M) in zip(axes.ravel(), dist_mats.items()):
        im = ax.imshow(M.to_numpy(float), cmap="viridis")
        ax.set_xticks(range(len(species)), species, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(species)), species, fontsize=8)
        for a in range(len(species)):
            for b in range(len(species)):
                v = M.iloc[a, b]
                ax.text(b, a, f"{v:.1f}", ha="center", va="center", fontsize=7,
                        color="white" if v < M.to_numpy(float).mean() else "black")
        ax.set_title(f"{name}: khoang cach Euclid TB (duong cheo = trong cung loai)", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(fig_dir / "ma_tran_khoang_cach.png", dpi=140)
    plt.close(fig)
    figs.update()

    # 5) boxplot cac dac trung chinh theo loai
    key = [("C_dom_freq", "Tan so chu dao (Hz)"), ("A_band90_width", "Bang thong dai 90% (Hz)"),
           ("B_syl_rate", "So am tiet / giay"), ("B_syl_dur_mean", "Do dai am tiet TB (s)"),
           ("C_f0_range", "Khoang bien thien cao do (Hz)"), ("B_rhythm_cv", "CV nhip (nho = deu)")]
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    for ax, (f, lab) in zip(axes.ravel(), key):
        bp = ax.boxplot([df.loc[yl == s, f] for s in species], patch_artist=True, showfliers=False)
        for patch, s in zip(bp["boxes"], species):
            patch.set_facecolor(colors[s]); patch.set_alpha(0.7)
        ax.set_xticks(range(1, len(species) + 1), species, rotation=40, ha="right", fontsize=8)
        ax.set_title(lab, fontsize=10)
    fig.suptitle("Phan bo mot so dac trung chinh theo loai")
    fig.tight_layout()
    fig.savefig(fig_dir / "boxplot_dac_trung_chinh.png", dpi=140)
    plt.close(fig)
    figs.update()

    # 6) tong Fisher theo bo
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(fb.index, fb["fisher_TB"], color=[cset[b] for b in fb.index])
    ax.set_ylabel("Fisher ratio trung binh")
    ax.set_title("Fisher ratio trung binh theo bo dac trung")
    fig.tight_layout()
    fig.savefig(fig_dir / "fisher_theo_bo.png", dpi=150)
    plt.close(fig)
    figs.update()
    figs.close()

    # ================= TOM TAT =================
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_colwidth", 60)
    L = ["TOM TAT KET QUA extract_features.py",
         f"So file xu ly thanh cong: {len(df)} | loi: {len(errors)} | "
         f"file khong tach duoc am tiet: {int(df['no_segment'].sum())}",
         f"So dac trung: {len(FEATS)} (A={len(FEAT_A)}, B={len(FEAT_B)}, C={len(FEAT_C)})",
         f"Tham so: SR={SR}, n_fft={N_FFT}, hop={HOP} ({FRAME_S*1000:.0f} ms), dai {FMIN}-{FMAX} Hz, dinh bien do={PEAK}, "
         f"nguong = p20 + {THR_FRAC}*(p98-p20) dB",
         "", "== 1. THONG KE THEO LOAI (species_stats.csv) ==", st.round(3).T.to_string(),
         "", "== 2. FISHER THEO BO (fisher_theo_bo.csv) ==", fb.round(4).to_string(),
         "", "== 3. 30 DAC TRUNG FISHER CAO NHAT (fisher_ranking.csv) ==",
         fr.head(30)[["hang", "feature", "bo", "fisher_ratio", "anova_F", "p_value",
                      "loai_cao_nhat", "loai_thap_nhat"]].to_string(index=False),
         "", "== 4. 10 DAC TRUNG FISHER THAP NHAT ==",
         fr.tail(10)[["hang", "feature", "bo", "fisher_ratio", "p_value"]].to_string(index=False),
         "", "== 5. MUC DO KHAC NHAU TUNG CAP LOAI (so dac trung co Fisher cap > 1; it = giong nhau) ==",
         pair_sum.round(3).to_string(index=False),
         "", "== 6. TOP 5 DAC TRUNG PHAN BIET TUNG CAP (fisher_cap_loai.csv) ==",
         pd.DataFrame(pair_rows)[["loai_1", "loai_2", "hang", "feature", "fisher_cap",
                                  "TB_loai_1", "TB_loai_2"]].round(3).to_string(index=False),
         "", "== 7. KHOANG CACH EUCLID TB GIUA CAC LOAI (z-score) =="]
    for name, M in dist_mats.items():
        L += [f"-- {name}", M.round(2).to_string()]
    L += ["", f"== 8. PCA: phuong sai giai thich 10 thanh phan dau (%) ==",
          "  ".join(f"PC{i+1}={v*100:.1f}" for i, v in enumerate(ev)),
          f"Tong 2 PC dau: {ev[:2].sum()*100:.1f}%  | tong 10 PC dau: {ev.sum()*100:.1f}%",
          "", "== 9. FILE DAI DIEN (medoid) ==",
          "\n".join(f"{s}: {df.loc[i, 'filename']}" for s, i in rep.items())]
    (out / "tom_tat_ket_qua.txt").write_text("\n".join(L), encoding="utf-8")
    print(f"\nXONG. Ket qua nam trong: {out.resolve()}")
    print("Mo file tom_tat_ket_qua.txt de xem so lieu tong hop.")


if __name__ == "__main__":
    main()
