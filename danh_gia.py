"""
danh_gia.py - PHẦN 4c: Đánh giá hệ thống tìm kiếm tiếng chim (K-means, so sánh với vét cạn).

Vị trí: thư mục BTL_HCSDLDPT, CÙNG CẤP với dataset_wav, query_wav, tieng_chim.db và tim_kiem.py.
Chạy:   python danh_gia.py        (khoảng 1 phút)

Các phần đánh giá:
 (a) Loài ĐÃ CÓ - cách "để riêng từng file" (leave-one-out):
     lần lượt lấy từng file trong CSDL làm truy vấn, tạm bỏ qua chính nó, tìm 5 file giống nhất
     bằng K-MEANS (cách chính) và bằng VÉT CẠN (mốc so sánh).
       - Precision@5 = (số file cùng loài trong 5 kết quả) / 5.  Ví dụ 4/5 cùng loài -> 0,8
       - Top-1       = kết quả số 1 có cùng loài không (1 = đúng, 0 = sai)
       - Trùng top 5 = trong 5 kết quả của K-means có bao nhiêu file cũng nằm trong 5 kết quả vét cạn
       - Số phép tính khoảng cách: vét cạn = 527 file; K-means = 16 tâm cụm + số file trong 4 cụm
       - Thời gian truy vấn trung bình (lấy trung vị của 20 lần đo)
 (b) Loài CHƯA CÓ - 10 file trong query_wav (Bewick's Wren, Blue-gray Gnatcatcher):
     không có đáp án đúng, nên xem 5 kết quả rơi vào loài nào và khoảng cách lớn hay nhỏ.
 (c) Lý do chọn K = 16, nprobe = 4: thử K = 2..25, với mỗi K thử nprobe = 2..K,
     và thử 5 giá trị random_state.

Kết quả lưu trong ket_qua_danh_gia/ (cùng cấp với dataset_wav).
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

from extract_features import extract, FEATS
from tim_kiem import (doc_csdl, doc_cum, nhom_theo_cum, tim_kiem_vet_can, tim_kiem_kmeans,
                      DB_PATH, SO_KET_QUA)

sys.stdout.reconfigure(encoding="utf-8")
OUT = Path("ket_qua_danh_gia")
SO_LAN_DO = 20            # số lần đo thời gian, lấy trung vị
DS_K = range(2, 26)       # các K thử ở phần (c): 2..25
# với mỗi K, nprobe thử từ 2 đến K (nprobe = K nghĩa là xét mọi cụm = vét cạn)


def leave_one_out(Z, chi_so_cum, tam_cum, nprobe, k=SO_KET_QUA):
    """Chạy leave-one-out cho cả 2 cách. Trả về danh sách kết quả từng file."""
    kq = []
    for i in range(len(Z)):
        km_idx, km_d, km_n, _, _ = tim_kiem_kmeans(Z[i], Z, chi_so_cum, tam_cum, nprobe, bo_qua=i, k=k)
        vc_idx, vc_d, vc_n = tim_kiem_vet_can(Z[i], Z, bo_qua=i, k=k)
        kq.append((km_idx, km_d, km_n, vc_idx, vc_d, vc_n))
    return kq


def do_thoi_gian(Z, chi_so_cum, tam_cum, nprobe):
    """Đo thời gian trung bình 1 truy vấn (micro giây) của 2 cách, lặp SO_LAN_DO lần, lấy trung vị.
    Chỉ đo phần tìm kiếm (khối 4-6), không tính trích đặc trưng và đọc CSDL (2 cách giống nhau)."""
    t_vc, t_km = [], []
    for _ in range(SO_LAN_DO):
        bat_dau = time.perf_counter()
        for i in range(len(Z)):
            tim_kiem_vet_can(Z[i], Z, bo_qua=i)
        t_vc.append((time.perf_counter() - bat_dau) / len(Z) * 1e6)
        bat_dau = time.perf_counter()
        for i in range(len(Z)):
            tim_kiem_kmeans(Z[i], Z, chi_so_cum, tam_cum, nprobe, bo_qua=i)
        t_km.append((time.perf_counter() - bat_dau) / len(Z) * 1e6)
    return float(np.median(t_vc)), float(np.median(t_km))


def chi_so_chat_luong(Z, chi_so_cum, tam_cum, nprobe, loai, top_vc):
    """Leave-one-out bằng K-means rồi so với top 5 vét cạn đã tính sẵn (top_vc).
    Trả về P@5, Top-1, trùng top 5, trùng top 1, số phép tính TB, số truy vấn phải mở thêm cụm."""
    K = len(tam_cum)
    p5 = t1 = trung5 = trung1 = phep_tinh = 0.0
    mo_them = 0
    for i in range(len(Z)):
        idx, _, so_ss, d_tam, cum_chon = tim_kiem_kmeans(Z[i], Z, chi_so_cum, tam_cum, nprobe, bo_qua=i)
        p5 += (loai[idx] == loai[i]).mean()
        t1 += loai[idx[0]] == loai[i]
        trung5 += len(set(idx) & set(top_vc[i])) / SO_KET_QUA
        trung1 += idx[0] == top_vc[i][0]
        phep_tinh += K + so_ss
        mo_them += len(cum_chon) > nprobe          # nprobe cụm chưa đủ 5 file, phải mở thêm cụm
    n = len(Z)
    return p5 / n, t1 / n, trung5 / n, trung1 / n, phep_tinh / n, mo_them


def main():
    if not Path(DB_PATH).is_file():
        sys.exit(f"Không thấy {DB_PATH} - hãy chạy python tao_csdl.py trước")
    OUT.mkdir(exist_ok=True)
    thong_tin, X, tb, dlc = doc_csdl()
    tam_cum, so_file_cum, K, nprobe = doc_cum()
    ma_cum = thong_tin["ma_cum"].to_numpy()
    chi_so_cum = nhom_theo_cum(ma_cum, K)
    Z = (X - tb) / dlc                                  # z-score 528 file
    loai = thong_tin["loai"].to_numpy()
    ten = thong_tin["ten_file"].to_numpy()
    ds_loai = sorted(set(loai))
    n = len(thong_tin)
    k = SO_KET_QUA
    print(f"CSDL: {n} file, K = {K} cụm, nprobe = {nprobe}")

    # =============== (a) LOÀI ĐÃ CÓ: leave-one-out, K-means và vét cạn ===============
    kq = leave_one_out(Z, chi_so_cum, tam_cum, nprobe)
    dong = []
    for i, (km_idx, km_d, km_n, vc_idx, vc_d, vc_n) in enumerate(kq):
        dong.append({"file_id": thong_tin.loc[i, "file_id"], "ten_file": ten[i], "loai": loai[i],
                     "ma_cum": ma_cum[i],
                     # K-means
                     "km_so_cung_loai_top5": int((loai[km_idx] == loai[i]).sum()),
                     "km_top1_dung": int(loai[km_idx[0]] == loai[i]),
                     "km_khoang_cach_top1": km_d[0], "km_so_file_so_sanh": km_n,
                     "km_so_phep_tinh": K + km_n,
                     "km_loai_5_ket_qua": " | ".join(loai[km_idx]),
                     # vét cạn
                     "vc_so_cung_loai_top5": int((loai[vc_idx] == loai[i]).sum()),
                     "vc_top1_dung": int(loai[vc_idx[0]] == loai[i]),
                     "vc_khoang_cach_top1": vc_d[0], "vc_so_phep_tinh": vc_n,
                     # so sánh
                     "trung_top5_voi_vet_can": len(set(km_idx) & set(vc_idx)),
                     "trung_top1_voi_vet_can": int(km_idx[0] == vc_idx[0])})
    loo = pd.DataFrame(dong)
    loo["km_precision_at_5"] = loo["km_so_cung_loai_top5"] / k
    loo["vc_precision_at_5"] = loo["vc_so_cung_loai_top5"] / k
    loo.to_csv(OUT / "loo_tung_file.csv", index=False, encoding="utf-8-sig", float_format="%.4f")

    # Bảng theo loài, cho từng cách (tien_to = "km" hoặc "vc")
    def bang_theo_loai(tien_to):
        g = loo.groupby("loai")
        b = pd.DataFrame({"so_file": g.size(),
                          "precision_at_5_TB": g[f"{tien_to}_precision_at_5"].mean(),
                          "top1_ti_le_dung": g[f"{tien_to}_top1_dung"].mean(),
                          "so_file_5_5_cung_loai": g[f"{tien_to}_so_cung_loai_top5"].apply(lambda s: int((s == 5).sum())),
                          "so_file_0_5_cung_loai": g[f"{tien_to}_so_cung_loai_top5"].apply(lambda s: int((s == 0).sum()))})
        # Mức ngẫu nhiên: chọn bừa 5 file thì tỉ lệ cùng loài kỳ vọng = (số file cùng loài - 1) / (n - 1)
        b["muc_ngau_nhien"] = (b["so_file"] - 1) / (n - 1)
        tong = pd.DataFrame({"so_file": [n],
                             "precision_at_5_TB": [loo[f"{tien_to}_precision_at_5"].mean()],
                             "top1_ti_le_dung": [loo[f"{tien_to}_top1_dung"].mean()],
                             "so_file_5_5_cung_loai": [int((loo[f"{tien_to}_so_cung_loai_top5"] == 5).sum())],
                             "so_file_0_5_cung_loai": [int((loo[f"{tien_to}_so_cung_loai_top5"] == 0).sum())],
                             "muc_ngau_nhien": [((b["so_file"] * (b["so_file"] - 1)).sum()) / (n * (n - 1))]},
                            index=["TẤT CẢ (TB trên từng file)"])
        tb8 = pd.DataFrame(b.mean(numeric_only=True)).T
        tb8.index = ["TB 8 loài (mỗi loài như nhau)"]
        return pd.concat([b, tong, tb8])

    loai_km = bang_theo_loai("km")
    loai_vc = bang_theo_loai("vc")
    loai_km.to_csv(OUT / "loo_theo_loai.csv", encoding="utf-8-sig", float_format="%.4f")
    loai_vc.to_csv(OUT / "loo_theo_loai_vet_can.csv", encoding="utf-8-sig", float_format="%.4f")

    # Thời gian: truy vấn (trung vị 20 lần đo) và phân cụm (trung vị 5 lần)
    t_vc, t_km = do_thoi_gian(Z, chi_so_cum, tam_cum, nprobe)
    t_cum = []
    for _ in range(5):
        bat_dau = time.perf_counter()
        nhan_lai = KMeans(n_clusters=K, random_state=0, n_init=10).fit_predict(Z)
        t_cum.append((time.perf_counter() - bat_dau) * 1000)
    t_cum = float(np.median(t_cum))
    khop_csdl = bool((nhan_lai == ma_cum).all())       # phân cụm lại có ra đúng cụm trong CSDL không

    # Bảng so sánh K-means với vét cạn
    so_sanh = pd.DataFrame({
        "chi_so": ["Precision@5 (TB 528 file)", "Top-1 (TB 528 file)", "Số file 5/5 đúng loài",
                   "Số file 0/5 đúng loài", "Trùng top 5 với vét cạn (%)", "Trùng top 1 với vét cạn (%)",
                   "Số file được so sánh TB", "Số phép tính khoảng cách TB",
                   "Thời gian 1 truy vấn (micro giây, trung vị 20 lần)", "Thời gian phân cụm (ms, làm 1 lần)"],
        "vet_can": [loo["vc_precision_at_5"].mean(), loo["vc_top1_dung"].mean(),
                    int((loo["vc_so_cung_loai_top5"] == 5).sum()), int((loo["vc_so_cung_loai_top5"] == 0).sum()),
                    100.0, 100.0, loo["vc_so_phep_tinh"].mean(), loo["vc_so_phep_tinh"].mean(), t_vc, 0.0],
        "kmeans_K16_nprobe4": [loo["km_precision_at_5"].mean(), loo["km_top1_dung"].mean(),
                               int((loo["km_so_cung_loai_top5"] == 5).sum()),
                               int((loo["km_so_cung_loai_top5"] == 0).sum()),
                               loo["trung_top5_voi_vet_can"].mean() / k * 100,
                               loo["trung_top1_voi_vet_can"].mean() * 100,
                               loo["km_so_file_so_sanh"].mean(), loo["km_so_phep_tinh"].mean(), t_km, t_cum]})
    so_sanh.to_csv(OUT / "so_sanh_kmeans_vet_can.csv", index=False, encoding="utf-8-sig", float_format="%.4f")

    # Thành phần loài trong từng cụm
    thanh_phan = pd.crosstab(thong_tin["ma_cum"], thong_tin["loai"])
    thanh_phan.insert(0, "so_file", thanh_phan.sum(axis=1))
    thanh_phan.to_csv(OUT / "thanh_phan_cum.csv", encoding="utf-8-sig")

    # Ma trận nhầm lẫn (K-means): hàng = loài của file truy vấn, cột = loài của 5 kết quả (tính theo %)
    nham = pd.DataFrame(0, index=ds_loai, columns=ds_loai, dtype=float)
    for _, r in loo.iterrows():
        for l in r["km_loai_5_ket_qua"].split(" | "):
            nham.loc[r["loai"], l] += 1
    nham_pt = nham.div(nham.sum(axis=1), axis=0) * 100
    nham_pt.to_csv(OUT / "ma_tran_nham_top5_phan_tram.csv", encoding="utf-8-sig", float_format="%.1f")

    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(nham_pt.to_numpy(), cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(ds_loai)), ds_loai, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(ds_loai)), ds_loai, fontsize=8)
    for a in range(len(ds_loai)):
        for b in range(len(ds_loai)):
            v = nham_pt.iloc[a, b]
            ax.text(b, a, f"{v:.1f}", ha="center", va="center", fontsize=8,
                    color="white" if v > 50 else "black")
    ax.set_xlabel("Loài của 5 kết quả trả về")
    ax.set_ylabel("Loài của file truy vấn")
    ax.set_title(f"Ma trận nhầm lẫn (% trong 5 kết quả), K-means K = {K}, nprobe = {nprobe}")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(OUT / "ma_tran_nham_top5.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    xx = np.arange(len(ds_loai))
    ax.bar(xx - 0.2, loai_km.loc[ds_loai, "precision_at_5_TB"], 0.4, label="Precision@5 (K-means)")
    ax.bar(xx + 0.2, loai_km.loc[ds_loai, "top1_ti_le_dung"], 0.4, label="Top-1 (K-means)")
    ax.plot(xx - 0.2, loai_vc.loc[ds_loai, "precision_at_5_TB"], "rx", ms=8, mew=2, label="Precision@5 (vét cạn)")
    ax.plot(xx, loai_km.loc[ds_loai, "muc_ngau_nhien"], "k_", ms=20, mew=2, label="Mức ngẫu nhiên")
    ax.set_xticks(xx, ds_loai, rotation=30, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title("Kết quả tìm kiếm theo từng loài (leave-one-out)")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "ket_qua_theo_loai.png", dpi=140)
    plt.close(fig)

    # =============== (b) LOÀI CHƯA CÓ: 10 file trong query_wav ===============
    ds_q = sorted(Path("query_wav").rglob("*.wav"))
    dong_q = []
    for p in ds_q:
        feats, _ = extract(p)
        z_q = (np.array([feats[f] for f in FEATS]) - tb) / dlc
        km_idx, km_d, km_n, _, cum_chon = tim_kiem_kmeans(z_q, Z, chi_so_cum, tam_cum, nprobe)
        vc_idx, vc_d, _ = tim_kiem_vet_can(z_q, Z)
        dem = pd.Series(loai[km_idx]).value_counts()
        dong_q.append({"file_truy_van": p.name, "loai_that": p.parent.name.split("-")[0].strip(),
                       "cum_duoc_chon": " ".join(str(c) for c in cum_chon), "so_file_so_sanh": km_n,
                       "loai_xuat_hien_nhieu_nhat": dem.index[0], "so_lan": int(dem.iloc[0]),
                       "khoang_cach_top1": km_d[0], "khoang_cach_top5": km_d[k - 1],
                       "trung_top5_voi_vet_can": len(set(km_idx) & set(vc_idx)),
                       **{f"top{j+1}": f"{ten[km_idx[j]]} (d={km_d[j]:.2f})" for j in range(k)}})
    chua_co = pd.DataFrame(dong_q)
    chua_co.to_csv(OUT / "loai_chua_co.csv", index=False, encoding="utf-8-sig", float_format="%.4f")

    # So sánh khoảng cách tới kết quả số 1: loài đã có (leave-one-out) với loài chưa có (K-means)
    so_sanh_d = pd.DataFrame({
        "nhom_truy_van": ["Loài đã có (528 file, leave-one-out)", "Loài chưa có (query_wav)"],
        "so_file": [n, len(chua_co)],
        "d_top1_trung_vi": [loo["km_khoang_cach_top1"].median(), chua_co["khoang_cach_top1"].median()],
        "d_top1_TB": [loo["km_khoang_cach_top1"].mean(), chua_co["khoang_cach_top1"].mean()],
        "d_top1_min": [loo["km_khoang_cach_top1"].min(), chua_co["khoang_cach_top1"].min()],
        "d_top1_max": [loo["km_khoang_cach_top1"].max(), chua_co["khoang_cach_top1"].max()]})
    so_sanh_d.to_csv(OUT / "so_sanh_khoang_cach.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    ti_le_vuot = float((loo["km_khoang_cach_top1"] < chua_co["khoang_cach_top1"].min()).mean())

    # =============== (c) LÝ DO CHỌN K = 16, nprobe = 4 ===============
    print("Đang thử các giá trị K và nprobe (phần c)...")
    top_vc = [r[3] for r in kq]                         # top 5 vét cạn của từng file (đã tính ở phần a)
    dong_k = []
    for K_thu in DS_K:
        km = KMeans(n_clusters=K_thu, random_state=0, n_init=10).fit(Z)
        nhan, tam = km.labels_, km.cluster_centers_
        cs = nhom_theo_cum(nhan, K_thu)
        kich_thuoc = np.bincount(nhan, minlength=K_thu)
        for np_thu in range(2, K_thu + 1):              # nprobe = 2..K
            p5, t1, trung5, trung1, phep_tinh, mo_them = chi_so_chat_luong(Z, cs, tam, np_thu, loai, top_vc)
            dong_k.append({"K": K_thu, "nprobe": np_thu, "cum_nho_nhat": int(kich_thuoc.min()),
                           "cum_lon_nhat": int(kich_thuoc.max()), "precision_at_5": p5, "top1": t1,
                           "trung_top5_pt": trung5 * 100, "trung_top1_pt": trung1 * 100,
                           "so_phep_tinh_TB": phep_tinh, "so_truy_van_phai_mo_them_cum": mo_them})
        print(f"   xong K = {K_thu}")
    chon_k = pd.DataFrame(dong_k)
    chon_k.to_csv(OUT / "chon_K_nprobe.csv", index=False, encoding="utf-8-sig", float_format="%.4f")

    # Với mỗi K: nprobe nhỏ nhất để trùng top 5 với vét cạn đạt từ 98% trở lên
    dat = chon_k[chon_k["trung_top5_pt"] >= 98].sort_values(["K", "nprobe"])
    nho_nhat_moi_K = dat.groupby("K").head(1).reset_index(drop=True)
    nho_nhat_moi_K.to_csv(OUT / "nprobe_nho_nhat_dat_98.csv", index=False, encoding="utf-8-sig", float_format="%.4f")

    # Độ ổn định theo random_state (K = 16, nprobe = 4)
    dong_s = []
    for seed in range(5):
        km = KMeans(n_clusters=K, random_state=seed, n_init=10).fit(Z)
        cs = nhom_theo_cum(km.labels_, K)
        p5, t1, trung5, trung1, phep_tinh, _ = chi_so_chat_luong(Z, cs, km.cluster_centers_, nprobe, loai, top_vc)
        dong_s.append({"random_state": seed, "precision_at_5": p5, "top1": t1, "trung_top5_pt": trung5 * 100,
                       "trung_top1_pt": trung1 * 100, "so_phep_tinh_TB": phep_tinh})
    on_dinh = pd.DataFrame(dong_s)
    on_dinh.to_csv(OUT / "on_dinh_random_state.csv", index=False, encoding="utf-8-sig", float_format="%.4f")

    # Biểu đồ chọn K: trùng top 5 với vét cạn và số phép tính theo K
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for np_thu in [2, 3, 4, 5]:
        c = chon_k[chon_k["nprobe"] == np_thu]
        axs[0].plot(c["K"], c["trung_top5_pt"], "o-", ms=3, label=f"nprobe = {np_thu}")
        axs[1].plot(c["K"], c["so_phep_tinh_TB"], "o-", ms=3, label=f"nprobe = {np_thu}")
    for ax in axs:
        ax.axvline(K, color="gray", ls="--", lw=1)
        ax.set_xlabel("K (số cụm)")
        ax.legend(fontsize=8)
    axs[0].set_ylabel("Trùng top 5 với vét cạn (%)")
    axs[1].set_ylabel("Số phép tính khoảng cách TB")
    axs[1].axhline(n - 1, color="red", ls=":", lw=1)
    axs[1].text(2, n - 1 - 30, "vét cạn = 527", color="red", fontsize=8)
    fig.suptitle("Chọn K và nprobe (leave-one-out, random_state = 0)")
    fig.tight_layout()
    fig.savefig(OUT / "chon_K_nprobe.png", dpi=140)
    plt.close(fig)

    # =============== TÓM TẮT ===============
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)
    k16 = chon_k[(chon_k["K"] == K) & (chon_k["nprobe"] == nprobe)]
    L = ["TÓM TẮT ĐÁNH GIÁ (danh_gia.py)",
         f"Số file trong CSDL: {n} | số kết quả trả về: {k} | K-means K = {K}, nprobe = {nprobe}",
         f"Số file mỗi cụm: {so_file_cum.tolist()} (nhỏ nhất {so_file_cum.min()}, lớn nhất {so_file_cum.max()})",
         f"Phân cụm lại ra đúng cụm đã lưu trong CSDL: {'Có' if khop_csdl else 'KHÔNG'}", "",
         "== So sánh K-means với vét cạn (so_sanh_kmeans_vet_can.csv) ==",
         so_sanh.round(4).to_string(index=False), "",
         "== (a) LOÀI ĐÃ CÓ - K-means - leave-one-out (loo_theo_loai.csv) ==",
         loai_km.round(4).to_string(), "",
         "== (a) LOÀI ĐÃ CÓ - vét cạn (loo_theo_loai_vet_can.csv) ==",
         loai_vc.round(4).to_string(), "",
         "== Ma trận nhầm lẫn K-means: % loài trong 5 kết quả (hàng = loài truy vấn) ==",
         nham_pt.round(1).to_string(), "",
         "== Thành phần loài trong từng cụm (thanh_phan_cum.csv) ==",
         thanh_phan.to_string(), "",
         "== (b) LOÀI CHƯA CÓ (loai_chua_co.csv) ==",
         chua_co[["file_truy_van", "cum_duoc_chon", "so_file_so_sanh", "loai_xuat_hien_nhieu_nhat", "so_lan",
                  "khoang_cach_top1", "khoang_cach_top5", "trung_top5_voi_vet_can"]].round(3).to_string(index=False), "",
         "== So sánh khoảng cách tới kết quả số 1 ==",
         so_sanh_d.round(3).to_string(index=False),
         f"Tỉ lệ file loài đã có có d_top1 nhỏ hơn d_top1 nhỏ nhất của loài chưa có: {ti_le_vuot*100:.1f}%", "",
         "== (c) Chọn K và nprobe (chon_K_nprobe.csv) - dòng K đã chọn ==",
         k16.round(4).to_string(index=False), "",
         "== (c) Với mỗi K: nprobe nhỏ nhất để trùng top 5 >= 98% (nprobe_nho_nhat_dat_98.csv) ==",
         nho_nhat_moi_K.round(4).to_string(index=False), "",
         "== (c) 15 cấu hình có trùng top 5 >= 98% ít phép tính nhất ==",
         dat.sort_values("so_phep_tinh_TB").head(15).round(4).to_string(index=False), "",
         "== (c) Độ ổn định theo random_state, K = 16, nprobe = 4 (on_dinh_random_state.csv) ==",
         on_dinh.round(4).to_string(index=False)]
    (OUT / "tom_tat_danh_gia.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"\nKết quả đã lưu trong: {OUT.resolve()}")


if __name__ == "__main__":
    main()
