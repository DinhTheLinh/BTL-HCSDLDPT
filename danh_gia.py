"""
danh_gia.py - PHẦN 4c: Đánh giá hệ thống tìm kiếm tiếng chim.

Vị trí: thư mục BTL_HCSDLDPT, CÙNG CẤP với dataset_wav, query_wav, tieng_chim.db và tim_kiem.py.
Chạy:   python danh_gia.py        (khoảng 10 giây)

Hai phần đánh giá:
 (a) Loài ĐÃ CÓ - cách "để riêng từng file" (leave-one-out):
     lần lượt lấy từng file trong CSDL làm truy vấn, tạm bỏ qua chính nó, tìm 5 file giống nhất.
       - Precision@5 = (số file cùng loài trong 5 kết quả) / 5.  Ví dụ 4/5 cùng loài -> 0,8
       - Top-1       = kết quả số 1 có cùng loài không (1 = đúng, 0 = sai)
     Báo cáo theo từng loài, vì số file mỗi loài khác nhau (48 đến 93).
 (b) Loài CHƯA CÓ - 10 file trong query_wav (Bewick's Wren, Blue-gray Gnatcatcher):
     không có đáp án đúng, nên xem 5 kết quả rơi vào loài nào và khoảng cách lớn hay nhỏ
     so với khoảng cách thường gặp khi truy vấn loài đã có.

Kết quả lưu trong ket_qua_danh_gia/ (cùng cấp với dataset_wav).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from extract_features import extract, FEATS
from tim_kiem import doc_csdl, tim_kiem, DB_PATH, SO_KET_QUA

sys.stdout.reconfigure(encoding="utf-8")
OUT = Path("ket_qua_danh_gia")


def main():
    if not Path(DB_PATH).is_file():
        sys.exit(f"Không thấy {DB_PATH} - hãy chạy python tao_csdl.py trước")
    OUT.mkdir(exist_ok=True)
    thong_tin, X, tb, dlc = doc_csdl()
    loai = thong_tin["loai"].to_numpy()
    ds_loai = sorted(set(loai))
    n = len(thong_tin)
    k = SO_KET_QUA

    # =============== (a) LOÀI ĐÃ CÓ: leave-one-out trên toàn bộ CSDL ===============
    dong = []
    for i in range(n):
        x_q = X[i]                                   # vector đặc trưng gốc của file thứ i
        _, _, bang = tim_kiem(x_q, thong_tin, X, tb, dlc, bo_qua_ten=thong_tin.loc[i, "ten_file"])
        top = bang.head(k)
        cung_loai = int((top["loai"] == loai[i]).sum())
        dong.append({"file_id": thong_tin.loc[i, "file_id"], "ten_file": thong_tin.loc[i, "ten_file"],
                     "loai": loai[i], "so_cung_loai_top5": cung_loai, "precision_at_5": cung_loai / k,
                     "top1_dung": int(top.loc[0, "loai"] == loai[i]),
                     "loai_top1": top.loc[0, "loai"], "khoang_cach_top1": top.loc[0, "khoang_cach"],
                     "loai_5_ket_qua": " | ".join(top["loai"])})
    loo = pd.DataFrame(dong)
    loo.to_csv(OUT / "loo_tung_file.csv", index=False, encoding="utf-8-sig", float_format="%.4f")

    # Bảng theo loài
    g = loo.groupby("loai")
    theo_loai = pd.DataFrame({"so_file": g.size(),
                              "precision_at_5_TB": g["precision_at_5"].mean(),
                              "top1_ti_le_dung": g["top1_dung"].mean(),
                              "so_file_5_5_cung_loai": g["so_cung_loai_top5"].apply(lambda s: int((s == 5).sum())),
                              "so_file_0_5_cung_loai": g["so_cung_loai_top5"].apply(lambda s: int((s == 0).sum()))})
    # Mức ngẫu nhiên: nếu chọn bừa 5 file, tỉ lệ cùng loài kỳ vọng = (số file cùng loài - 1) / (n - 1)
    theo_loai["muc_ngau_nhien"] = (theo_loai["so_file"] - 1) / (n - 1)
    tong = pd.DataFrame({"so_file": [n],
                         "precision_at_5_TB": [loo["precision_at_5"].mean()],
                         "top1_ti_le_dung": [loo["top1_dung"].mean()],
                         "so_file_5_5_cung_loai": [int((loo["so_cung_loai_top5"] == 5).sum())],
                         "so_file_0_5_cung_loai": [int((loo["so_cung_loai_top5"] == 0).sum())],
                         "muc_ngau_nhien": [((theo_loai["so_file"] * (theo_loai["so_file"] - 1)).sum())
                                            / (n * (n - 1))]},
                        index=["TẤT CẢ (TB trên từng file)"])
    trung_binh_loai = pd.DataFrame(theo_loai.mean(numeric_only=True)).T
    trung_binh_loai.index = ["TB 8 loài (mỗi loài như nhau)"]
    bang_loai = pd.concat([theo_loai, tong, trung_binh_loai])
    bang_loai.to_csv(OUT / "loo_theo_loai.csv", encoding="utf-8-sig", float_format="%.4f")

    # Ma trận nhầm lẫn: hàng = loài của file truy vấn, cột = loài của 5 kết quả (tính theo %)
    nham = pd.DataFrame(0, index=ds_loai, columns=ds_loai, dtype=float)
    for _, r in loo.iterrows():
        for l in r["loai_5_ket_qua"].split(" | "):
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
    ax.set_title("Ma trận nhầm lẫn (% trong 5 kết quả), leave-one-out trên CSDL")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(OUT / "ma_tran_nham_top5.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    xx = np.arange(len(ds_loai))
    ax.bar(xx - 0.2, theo_loai["precision_at_5_TB"], 0.4, label="Precision@5")
    ax.bar(xx + 0.2, theo_loai["top1_ti_le_dung"], 0.4, label="Top-1")
    ax.plot(xx, theo_loai["muc_ngau_nhien"], "k_", ms=20, mew=2, label="Mức ngẫu nhiên")
    ax.set_xticks(xx, ds_loai, rotation=30, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title("Kết quả tìm kiếm theo từng loài (leave-one-out)")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "ket_qua_theo_loai.png", dpi=140)
    plt.close(fig)

    # =============== (b) LOÀI CHƯA CÓ: 10 file trong query_wav ===============
    ds_q = sorted(Path("query_wav").rglob("*.wav"))
    dong_q = []
    for p in ds_q:
        feats, _ = extract(p)
        x_q = np.array([feats[f] for f in FEATS])
        _, _, bang = tim_kiem(x_q, thong_tin, X, tb, dlc)
        top = bang.head(k)
        dem = top["loai"].value_counts()
        dong_q.append({"file_truy_van": p.name, "loai_that": p.parent.name.split("-")[0].strip(),
                       "loai_xuat_hien_nhieu_nhat": dem.index[0], "so_lan": int(dem.iloc[0]),
                       "khoang_cach_top1": top.loc[0, "khoang_cach"],
                       "khoang_cach_top5": top.loc[k - 1, "khoang_cach"],
                       **{f"top{j+1}": f"{top.loc[j, 'ten_file']} (d={top.loc[j, 'khoang_cach']:.2f})"
                          for j in range(k)}})
    chua_co = pd.DataFrame(dong_q)
    chua_co.to_csv(OUT / "loai_chua_co.csv", index=False, encoding="utf-8-sig", float_format="%.4f")

    # So sánh khoảng cách: loài đã có (leave-one-out) với loài chưa có
    so_sanh = pd.DataFrame({
        "nhom_truy_van": ["Loài đã có (528 file, leave-one-out)", "Loài chưa có (query_wav)"],
        "so_file": [n, len(chua_co)],
        "d_top1_trung_vi": [loo["khoang_cach_top1"].median(), chua_co["khoang_cach_top1"].median()],
        "d_top1_TB": [loo["khoang_cach_top1"].mean(), chua_co["khoang_cach_top1"].mean()],
        "d_top1_min": [loo["khoang_cach_top1"].min(), chua_co["khoang_cach_top1"].min()],
        "d_top1_max": [loo["khoang_cach_top1"].max(), chua_co["khoang_cach_top1"].max()]})
    so_sanh.to_csv(OUT / "so_sanh_khoang_cach.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    ti_le_vuot = float((loo["khoang_cach_top1"] < chua_co["khoang_cach_top1"].min()).mean())

    # =============== TÓM TẮT ===============
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)
    L = ["TÓM TẮT ĐÁNH GIÁ (danh_gia.py)",
         f"Số file trong CSDL: {n} | số kết quả trả về: {k}", "",
         "== (a) LOÀI ĐÃ CÓ - leave-one-out (loo_theo_loai.csv) ==",
         bang_loai.round(4).to_string(), "",
         "== Ma trận nhầm lẫn: % loài trong 5 kết quả (hàng = loài truy vấn) ==",
         nham_pt.round(1).to_string(), "",
         "== (b) LOÀI CHƯA CÓ (loai_chua_co.csv) ==",
         chua_co[["file_truy_van", "loai_xuat_hien_nhieu_nhat", "so_lan",
                  "khoang_cach_top1", "khoang_cach_top5"]].round(3).to_string(index=False), "",
         "== So sánh khoảng cách tới kết quả số 1 ==",
         so_sanh.round(3).to_string(index=False),
         f"Tỉ lệ file loài đã có có d_top1 nhỏ hơn d_top1 nhỏ nhất của loài chưa có: {ti_le_vuot*100:.1f}%"]
    (OUT / "tom_tat_danh_gia.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"\nKết quả đã lưu trong: {OUT.resolve()}")


if __name__ == "__main__":
    main()
