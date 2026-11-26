"""
tim_kiem.py - PHẦN 4: Tìm 5 file tiếng chim giống nhất với 1 file âm thanh đầu vào.

Vị trí: thư mục BTL_HCSDLDPT, CÙNG CẤP với dataset_wav, extract_features.py và tieng_chim.db.
Chạy:   python tim_kiem.py "đường_dẫn_file.wav"
Ví dụ:  python tim_kiem.py "query_wav/Bewick's Wren - Chim tiêu liêu Bewick/Bewick's Wren - Chim tiêu liêu Bewick 001.wav"

Quy trình (5 khối):
  1. Đọc file truy vấn, trích 115 đặc trưng (dùng đúng hàm extract của phần 2)
  2. Chuẩn hóa z-score bằng tham số lấy từ bảng tham_so_chuan_hoa
  3. Lấy vector đặc trưng của các file trong CSDL (bảng dac_trung), chuẩn hóa giống bước 2
  4. Tính khoảng cách Euclid d tới từng file, đổi sang độ tương đồng s = 1 / (1 + d)
  5. Sắp xếp giảm dần theo độ tương đồng, lấy 5 file đầu

Nếu file truy vấn đã có trong CSDL (cùng tên file) thì file đó được TẠM BỎ QUA khi tìm,
để nó đóng vai "file mới" (không tự tìm ra chính nó).

Kết quả trung gian (cho mục 4b) lưu trong ket_qua_truy_van/<tên file truy vấn>/:
  dac_trung_truy_van.csv  : 115 đặc trưng: giá trị gốc, trung bình, độ lệch chuẩn, z-score
  khoang_cach_tat_ca.csv  : khoảng cách và độ tương đồng tới TẤT CẢ file trong CSDL (đã sắp xếp)
  top5.csv                : 5 kết quả giống nhất
  dong_gop_top1.csv       : mỗi đặc trưng góp bao nhiêu vào khoảng cách tới kết quả số 1
  spectrogram_top5.png    : spectrogram của file truy vấn và 5 kết quả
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


def doc_csdl(db_path=DB_PATH):
    """Đọc từ CSDL: thông tin file + vector đặc trưng gốc + tham số chuẩn hóa."""
    con = sqlite3.connect(db_path)
    thong_tin = pd.read_sql_query("""
        SELECT f.file_id, f.ten_file, f.duong_dan, l.ten_tieng_anh AS loai
        FROM file_am_thanh f JOIN loai_chim l ON l.loai_id = f.loai_id
        ORDER BY f.file_id""", con)
    dt = pd.read_sql_query("SELECT * FROM dac_trung ORDER BY file_id", con)
    ts = pd.read_sql_query("SELECT * FROM tham_so_chuan_hoa ORDER BY thu_tu", con)
    con.close()
    X = dt[FEATS].to_numpy(dtype=float)                 # ma trận: số file x 115
    tb = ts.set_index("ten_dac_trung").loc[FEATS, "trung_binh"].to_numpy(float)
    dlc = ts.set_index("ten_dac_trung").loc[FEATS, "do_lech_chuan"].to_numpy(float)
    return thong_tin, X, tb, dlc


def tim_kiem(x_truy_van, thong_tin, X, tb, dlc, bo_qua_ten=None, k=SO_KET_QUA):
    """Khối 2-5: chuẩn hóa, tính khoảng cách, xếp hạng. Trả về z truy vấn, Z CSDL, bảng xếp hạng."""
    z_q = (x_truy_van - tb) / dlc                       # z-score của file truy vấn
    Z = (X - tb) / dlc                                  # z-score của các file trong CSDL
    d = np.sqrt(((Z - z_q) ** 2).sum(axis=1))           # khoảng cách Euclid tới từng file
    bang = thong_tin.copy()
    bang["khoang_cach"] = d
    bang["do_tuong_dong"] = 1.0 / (1.0 + d)             # khoảng cách nhỏ -> tương đồng gần 1
    if bo_qua_ten is not None:                          # bỏ qua chính file truy vấn nếu nó có trong CSDL
        bang = bang[bang["ten_file"] != bo_qua_ten]
    bang = bang.sort_values("do_tuong_dong", ascending=False).reset_index(drop=True)
    bang.insert(0, "hang", np.arange(1, len(bang) + 1))
    return z_q, Z, bang


def ve_spectrogram(file_truy_van, top, thu_muc_goc, out_png):
    """Vẽ spectrogram file truy vấn + 5 kết quả để so sánh bằng mắt."""
    ds = [("TRUY VẤN: " + Path(file_truy_van).name, file_truy_van)]
    for _, r in top.iterrows():
        ds.append((f"#{r['hang']} {r['ten_file']}\nd = {r['khoang_cach']:.2f}, "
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

    # ---- Đọc CSDL
    thong_tin, X, tb, dlc = doc_csdl(args.db)
    co_trong_csdl = p.name in set(thong_tin["ten_file"])

    # ---- Khối 2-5: chuẩn hóa, tính khoảng cách, xếp hạng
    z_q, Z, bang = tim_kiem(x_q, thong_tin, X, tb, dlc, bo_qua_ten=p.name if co_trong_csdl else None)
    top = bang.head(SO_KET_QUA)

    # ---- In kết quả
    print(f"File truy vấn : {p.name}")
    print(f"Độ dài        : {info['duration_s']} s, tần số lấy mẫu gốc {info['orig_sr']} Hz")
    if co_trong_csdl:
        print("(File này đã có trong CSDL -> tạm bỏ qua chính nó khi tìm)")
    print(f"Số file được so sánh: {len(bang)}")
    print("\n5 FILE GIỐNG NHẤT (xếp giảm dần theo độ tương đồng):")
    print(top[["hang", "ten_file", "loai", "khoang_cach", "do_tuong_dong"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # ---- Lưu kết quả trung gian (mục 4b)
    ten_thu_muc = re.sub(r"[^\w\-]+", "_", p.stem).strip("_")
    out = Path("ket_qua_truy_van") / ten_thu_muc
    out.mkdir(parents=True, exist_ok=True)

    pd.DataFrame({"dac_trung": FEATS, "gia_tri_goc": x_q, "trung_binh_CSDL": tb,
                  "do_lech_chuan_CSDL": dlc, "z_score": z_q}
                 ).to_csv(out / "dac_trung_truy_van.csv", index=False, encoding="utf-8-sig",
                          float_format="%.6g")
    bang.to_csv(out / "khoang_cach_tat_ca.csv", index=False, encoding="utf-8-sig", float_format="%.6g")
    top.to_csv(out / "top5.csv", index=False, encoding="utf-8-sig", float_format="%.6g")

    # Đóng góp của từng đặc trưng vào khoảng cách tới kết quả số 1:
    #   d^2 = tổng (z_q - z_1)^2  -> đặc trưng có (z_q - z_1)^2 lớn là chỗ hai file khác nhau nhiều nhất
    i1 = int(thong_tin.index[thong_tin["file_id"] == top.loc[0, "file_id"]][0])
    z1 = Z[i1]
    gop = (z_q - z1) ** 2
    pd.DataFrame({"dac_trung": FEATS, "z_truy_van": z_q, "z_top1": z1,
                  "chenh_lech": z_q - z1, "binh_phuong": gop, "ti_le_trong_d2": gop / gop.sum()}
                 ).sort_values("binh_phuong", ascending=False
                 ).to_csv(out / "dong_gop_top1.csv", index=False, encoding="utf-8-sig", float_format="%.6g")
    print(f"\nKiểm tra: d tới #1 = căn(tổng bình phương chênh lệch) = căn({gop.sum():.4f}) "
          f"= {np.sqrt(gop.sum()):.4f}")

    if not args.khong_ve:
        ve_spectrogram(p, top, Path("."), out / "spectrogram_top5.png")
    print(f"Kết quả trung gian đã lưu trong: {out.resolve()}")


if __name__ == "__main__":
    main()
