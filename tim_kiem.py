"""
tim_kiem.py - PHẦN 4: Tìm 5 file tiếng chim giống nhất với 1 file âm thanh đầu vào.

Vị trí: thư mục BTL_HCSDLDPT, CÙNG CẤP với dataset_wav, extract_features.py và tieng_chim.db.
Chạy:   python tim_kiem.py "đường_dẫn_file.wav"
Ví dụ:  python tim_kiem.py "query_wav/Bewick's Wren - Chim tiêu liêu Bewick/Bewick's Wren - Chim tiêu liêu Bewick 001.wav"
Tùy chọn: --khong-ve  (không vẽ spectrogram, chạy nhanh hơn)

Thuật toán tìm kiếm chính: K-MEANS (K = 16 cụm, nprobe = 4). Gồm 6 khối:
  1. Đọc file truy vấn, trích 115 đặc trưng (dùng đúng hàm extract của phần 2)
  2. Chuẩn hóa z-score bằng tham số lấy từ bảng tham_so_chuan_hoa
  3. Lấy dữ liệu từ CSDL: vector đặc trưng các file (bảng dac_trung, chuẩn hóa giống bước 2),
     cụm của từng file (cột ma_cum) và 16 tâm cụm (bảng cum)
  4. Tính khoảng cách từ file truy vấn tới 16 tâm cụm, chọn 4 cụm có tâm gần nhất
  5. Chỉ với các file thuộc 4 cụm đó: tính khoảng cách Euclid d, đổi sang độ tương đồng s = 1 / (1 + d)
  6. Sắp xếp giảm dần theo độ tương đồng, lấy 5 file đầu

Cách cũ (VÉT CẠN: so với tất cả file) vẫn được giữ trong hàm tim_kiem_vet_can để làm mốc so sánh.

Nếu file truy vấn đã có trong CSDL (cùng tên file) thì file đó được TẠM BỎ QUA khi tìm,
để nó đóng vai "file mới" (không tự tìm ra chính nó).

Kết quả trung gian (cho mục 4b) lưu trong ket_qua_truy_van/<tên file truy vấn>/:
  dac_trung_truy_van.csv    : 115 đặc trưng: giá trị gốc, trung bình, độ lệch chuẩn, z-score
  khoang_cach_16_tam_cum.csv: khoảng cách tới 16 tâm cụm, cụm nào được chọn
  khoang_cach_ung_vien.csv  : khoảng cách và độ tương đồng tới các file trong 4 cụm được chọn (đã sắp xếp)
  top5.csv                  : 5 kết quả giống nhất (K-means)
  dong_gop_top1.csv         : mỗi đặc trưng góp bao nhiêu vào khoảng cách tới kết quả số 1
  khoang_cach_tat_ca.csv    : VÉT CẠN - khoảng cách tới TẤT CẢ file (để đối chiếu)
  so_sanh_vet_can.csv       : 5 kết quả K-means đặt cạnh 5 kết quả vét cạn
  spectrogram_top5.png      : spectrogram của file truy vấn và 5 kết quả
"""
import argparse
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from extract_features import extract, FEATS

sys.stdout.reconfigure(encoding="utf-8")

DB_PATH = "tieng_chim.db"
SO_KET_QUA = 5


# ======================= ĐỌC CSDL =======================
def doc_csdl(db_path=DB_PATH):
    """Đọc từ CSDL: thông tin file (có cụm) + vector đặc trưng gốc + tham số chuẩn hóa."""
    con = sqlite3.connect(db_path)
    thong_tin = pd.read_sql_query("""
        SELECT f.file_id, f.ten_file, f.duong_dan, l.ten_tieng_anh AS loai, f.ma_cum
        FROM file_am_thanh f JOIN loai_chim l ON l.loai_id = f.loai_id
        ORDER BY f.file_id""", con)
    dt = pd.read_sql_query("SELECT * FROM dac_trung ORDER BY file_id", con)
    ts = pd.read_sql_query("SELECT * FROM tham_so_chuan_hoa ORDER BY thu_tu", con)
    con.close()
    X = dt[FEATS].to_numpy(dtype=float)                 # ma trận: số file x 115
    tb = ts.set_index("ten_dac_trung").loc[FEATS, "trung_binh"].to_numpy(float)
    dlc = ts.set_index("ten_dac_trung").loc[FEATS, "do_lech_chuan"].to_numpy(float)
    return thong_tin, X, tb, dlc


def doc_cum(db_path=DB_PATH):
    """Đọc từ CSDL: 16 tâm cụm (bảng cum) và tham số K, nprobe (bảng tham_so_kmeans)."""
    con = sqlite3.connect(db_path)
    cum = pd.read_sql_query("SELECT * FROM cum ORDER BY ma_cum", con)
    ts = pd.read_sql_query("SELECT ten_tham_so, gia_tri FROM tham_so_kmeans", con)
    con.close()
    tham_so = dict(zip(ts["ten_tham_so"], ts["gia_tri"]))
    tam_cum = cum[FEATS].to_numpy(dtype=float)          # ma trận: 16 x 115 (z-score)
    return tam_cum, cum["so_file"].to_numpy(int), int(tham_so["K"]), int(tham_so["nprobe"])


def nhom_theo_cum(ma_cum, K):
    """Danh sách chỉ số file của từng cụm: chi_so_cum[c] = các vị trí file thuộc cụm c."""
    return [np.where(ma_cum == c)[0] for c in range(K)]


# ======================= HAI CÁCH TÌM =======================
def khoang_cach(z_q, Z):
    """Khoảng cách Euclid từ vector z_q tới từng dòng của ma trận Z."""
    return np.sqrt(((Z - z_q) ** 2).sum(axis=1))


def tim_kiem_vet_can(z_q, Z, bo_qua=None, k=SO_KET_QUA):
    """CÁCH CŨ - vét cạn: so với TẤT CẢ file. Trả về (chỉ số k file gần nhất, khoảng cách, số phép tính)."""
    ung_vien = np.arange(len(Z))
    if bo_qua is not None:                              # bỏ qua chính file truy vấn
        ung_vien = ung_vien[ung_vien != bo_qua]
    d = khoang_cach(z_q, Z[ung_vien])
    thu_tu = np.argsort(d, kind="stable")[:k]           # d nhỏ nhất = s lớn nhất
    return ung_vien[thu_tu], d[thu_tu], len(ung_vien)


def tim_kiem_kmeans(z_q, Z, chi_so_cum, tam_cum, nprobe, bo_qua=None, k=SO_KET_QUA):
    """CÁCH MỚI - K-means: chỉ so với file trong nprobe cụm có tâm gần nhất.
    Trả về (chỉ số k file gần nhất, khoảng cách, số file được so sánh, khoảng cách tới các tâm, các cụm chọn)."""
    d_tam = khoang_cach(z_q, tam_cum)                   # khoảng cách tới 16 tâm cụm
    thu_tu_cum = np.argsort(d_tam, kind="stable")       # cụm gần nhất đứng đầu
    so_cum = nprobe
    while True:
        cum_chon = thu_tu_cum[:so_cum]                  # nprobe cụm gần nhất
        ung_vien = np.concatenate([chi_so_cum[c] for c in cum_chon])   # gộp file của các cụm đó
        if bo_qua is not None:
            ung_vien = ung_vien[ung_vien != bo_qua]
        if len(ung_vien) >= k or so_cum == len(tam_cum):
            break
        so_cum += 1                                     # (phòng xa) chưa đủ 5 file thì mở thêm 1 cụm
    d = khoang_cach(z_q, Z[ung_vien])                   # chỉ tính với file trong các cụm đã chọn
    thu_tu = np.argsort(d, kind="stable")[:k]
    return ung_vien[thu_tu], d[thu_tu], len(ung_vien), d_tam, cum_chon


def bang_ket_qua(thong_tin, chi_so, d):
    """Ghép tên file, loài, cụm với khoảng cách d và độ tương đồng s = 1 / (1 + d)."""
    bang = thong_tin.iloc[chi_so][["file_id", "ten_file", "duong_dan", "loai", "ma_cum"]].reset_index(drop=True)
    bang.insert(0, "hang", np.arange(1, len(bang) + 1))
    bang["khoang_cach"] = d
    bang["do_tuong_dong"] = 1.0 / (1.0 + d)             # khoảng cách nhỏ -> tương đồng gần 1
    return bang


# ======================= VẼ =======================
def ve_spectrogram(file_truy_van, top, thu_muc_goc, out_png):
    """Vẽ spectrogram file truy vấn + 5 kết quả để so sánh bằng mắt."""
    ds = [("TRUY VẤN: " + Path(file_truy_van).name, file_truy_van)]
    for _, r in top.iterrows():
        ds.append((f"#{r['hang']} {r['ten_file']} (cụm {r['ma_cum']})\nd = {r['khoang_cach']:.2f}, "
                   f"tương đồng = {r['do_tuong_dong']:.4f}", thu_muc_goc / r["duong_dan"]))
    fig, axes = plt.subplots(len(ds), 1, figsize=(10, 2.3 * len(ds)), sharex=True)
    for ax, (tieu_de, p) in zip(axes, ds):
        _, _, it = extract(p, return_internals=True)
        Sdb = librosa.amplitude_to_db(it["S"], ref=np.max)
        ax.pcolormesh(it["times"], it["freqs"] / 1000, Sdb, shading="auto",
                      cmap="magma", vmin=-80, vmax=0)
        ax.set_ylim(0, 11)
        ax.set_ylabel("kHz")
        ax.set_title(tieu_de, fontsize=8)
    axes[-1].set_xlabel("Thời gian (s)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


# ======================= CHƯƠNG TRÌNH CHÍNH =======================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", help="đường dẫn file .wav cần tìm")
    ap.add_argument("--db", default=DB_PATH)
    ap.add_argument("--khong-ve", action="store_true", help="không vẽ spectrogram (chạy nhanh hơn)")
    args = ap.parse_args()

    p = Path(args.file)
    if not p.is_file():
        sys.exit(f"Không thấy file: {p}")
    if not Path(args.db).is_file():
        sys.exit(f"Không thấy {args.db} - hãy chạy python tao_csdl.py trước")

    # ---- Khối 1: trích đặc trưng file truy vấn
    feats, info = extract(p)
    x_q = np.array([feats[f] for f in FEATS])

    # ---- Khối 3: đọc CSDL (đặc trưng, tham số chuẩn hóa, cụm, tâm cụm)
    thong_tin, X, tb, dlc = doc_csdl(args.db)
    tam_cum, so_file_cum, K, nprobe = doc_cum(args.db)
    chi_so_cum = nhom_theo_cum(thong_tin["ma_cum"].to_numpy(), K)
    Z = (X - tb) / dlc                                  # z-score của các file trong CSDL
    co_trong_csdl = p.name in set(thong_tin["ten_file"])
    bo_qua = int(np.where(thong_tin["ten_file"] == p.name)[0][0]) if co_trong_csdl else None

    # ---- Khối 2: chuẩn hóa z-score file truy vấn
    z_q = (x_q - tb) / dlc

    # ---- Khối 4-6: K-means (chọn 4 cụm gần nhất, tính d, s, xếp hạng)
    chi_so, d, so_so_sanh, d_tam, cum_chon = tim_kiem_kmeans(z_q, Z, chi_so_cum, tam_cum, nprobe, bo_qua)
    top = bang_ket_qua(thong_tin, chi_so, d)

    # Bảng khoảng cách tới 16 tâm cụm (cho mục 4b)
    bang_tam = pd.DataFrame({"ma_cum": np.arange(K), "so_file": so_file_cum, "khoang_cach_toi_tam": d_tam})
    bang_tam["hang"] = bang_tam["khoang_cach_toi_tam"].rank(method="first").astype(int)
    bang_tam["duoc_chon"] = np.where(bang_tam["ma_cum"].isin(cum_chon), "Có", "Không")
    bang_tam = bang_tam.sort_values("hang").reset_index(drop=True)

    # Tất cả file trong 4 cụm được chọn, đã sắp xếp (cho mục 4b)
    uv = np.concatenate([chi_so_cum[c] for c in cum_chon])
    if bo_qua is not None:
        uv = uv[uv != bo_qua]
    d_uv = khoang_cach(z_q, Z[uv])
    thu_tu = np.argsort(d_uv, kind="stable")
    bang_uv = bang_ket_qua(thong_tin, uv[thu_tu], d_uv[thu_tu])

    # ---- Đối chiếu với VÉT CẠN (cách cũ)
    chi_so_vc, d_vc, so_vc = tim_kiem_vet_can(z_q, Z, bo_qua, k=len(Z))
    bang_vc = bang_ket_qua(thong_tin, chi_so_vc, d_vc)
    top_vc = bang_vc.head(SO_KET_QUA)
    trung = len(set(top["file_id"]) & set(top_vc["file_id"]))

    # ---- In kết quả
    print(f"File truy vấn : {p.name}")
    print(f"Độ dài        : {info['duration_s']} s, tần số lấy mẫu gốc {info['orig_sr']} Hz")
    if co_trong_csdl:
        print("(File này đã có trong CSDL -> tạm bỏ qua chính nó khi tìm)")
    print(f"\nKhoảng cách tới {K} tâm cụm (xếp tăng dần), chọn {nprobe} cụm gần nhất:")
    print(bang_tam.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nCác cụm được chọn: {', '.join(str(c) for c in cum_chon)}")
    print(f"Số file được so sánh: {so_so_sanh} (vét cạn phải so {so_vc} file)")
    print(f"Số phép tính khoảng cách: {K} (tới tâm cụm) + {so_so_sanh} (tới file) = {K + so_so_sanh}")
    print("\n5 FILE GIỐNG NHẤT - K-means (xếp giảm dần theo độ tương đồng):")
    print(top[["hang", "ten_file", "loai", "ma_cum", "khoang_cach", "do_tuong_dong"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nĐối chiếu vét cạn: {trung}/5 file trùng với 5 kết quả của vét cạn")

    # ---- Lưu kết quả trung gian (mục 4b)
    ten_thu_muc = re.sub(r"[^\w\-]+", "_", p.stem).strip("_")
    out = Path("ket_qua_truy_van") / ten_thu_muc
    out.mkdir(parents=True, exist_ok=True)
    luu = dict(index=False, encoding="utf-8-sig", float_format="%.6g")

    pd.DataFrame({"dac_trung": FEATS, "gia_tri_goc": x_q, "trung_binh_CSDL": tb,
                  "do_lech_chuan_CSDL": dlc, "z_score": z_q}).to_csv(out / "dac_trung_truy_van.csv", **luu)
    bang_tam.to_csv(out / "khoang_cach_16_tam_cum.csv", **luu)
    bang_uv.to_csv(out / "khoang_cach_ung_vien.csv", **luu)
    top.to_csv(out / "top5.csv", **luu)
    bang_vc.to_csv(out / "khoang_cach_tat_ca.csv", **luu)
    pd.concat([top[["hang", "ten_file", "ma_cum", "khoang_cach", "do_tuong_dong"]].add_suffix("_kmeans"),
               top_vc[["ten_file", "ma_cum", "khoang_cach", "do_tuong_dong"]].add_suffix("_vet_can")],
              axis=1).to_csv(out / "so_sanh_vet_can.csv", **luu)

    # Đóng góp của từng đặc trưng vào khoảng cách tới kết quả số 1:
    #   d^2 = tổng (z_q - z_1)^2  -> đặc trưng có (z_q - z_1)^2 lớn là chỗ hai file khác nhau nhiều nhất
    z1 = Z[chi_so[0]]
    gop = (z_q - z1) ** 2
    pd.DataFrame({"dac_trung": FEATS, "z_truy_van": z_q, "z_top1": z1,
                  "chenh_lech": z_q - z1, "binh_phuong": gop, "ti_le_trong_d2": gop / gop.sum()}
                 ).sort_values("binh_phuong", ascending=False).to_csv(out / "dong_gop_top1.csv", **luu)
    print(f"Kiểm tra: d tới #1 = căn(tổng bình phương chênh lệch) = căn({gop.sum():.4f}) "
          f"= {np.sqrt(gop.sum()):.4f}")

    if not args.khong_ve:
        ve_spectrogram(p, top, Path("."), out / "spectrogram_top5.png")
    print(f"Kết quả trung gian đã lưu trong: {out.resolve()}")


if __name__ == "__main__":
    main()
