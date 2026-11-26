"""
tao_csdl.py - PHẦN 3: Trích rút đặc trưng và xây dựng CSDL (SQLite) cho tất cả file tiếng chim.

Vị trí: thư mục BTL_HCSDLDPT, CÙNG CẤP với dataset_wav và extract_features.py.
Chạy:   python tao_csdl.py          (toàn bộ 528 file, khoảng 30 giây)
        python tao_csdl.py --thu    (chạy thử 3 file/loài, tạo file tieng_chim_thu.db)

Kết quả: file tieng_chim.db (cùng cấp với dataset_wav), gồm 4 bảng:
  1. loai_chim          : 8 loài (tên tiếng Anh, tiếng Việt, tên khoa học, họ)
  2. file_am_thanh      : 528 file (tên file, loài, đường dẫn, thời lượng, nguồn...)
  3. dac_trung          : 528 dòng, mỗi dòng = 1 file, 115 cột đặc trưng (giá trị gốc)
  4. tham_so_chuan_hoa  : 115 dòng, trung bình và độ lệch chuẩn của từng đặc trưng
                          (dùng để đổi sang z-score khi tìm kiếm ở phần 4)
"""
import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

# Dùng LẠI đúng hàm trích đặc trưng của phần 2 -> đặc trưng trong CSDL giống hệt báo cáo phần 2
from extract_features import extract, FEATS, describe

sys.stdout.reconfigure(encoding="utf-8")   # để in được tiếng Việt trong terminal

# Thông tin 8 loài (lấy từ Bảng 1.1 của báo cáo phần 1, 2)
THONG_TIN_LOAI = {
    # tên tiếng Anh: (tên khoa học, họ)
    "American Goldfinch": ("Spinus tristis", "Fringillidae"),
    "Asian Koel": ("Eudynamys scolopaceus", "Cuculidae"),
    "Blyth's Reed Warbler": ("Acrocephalus dumetorum", "Acrocephalidae"),
    "Common Nightingale": ("Luscinia megarhynchos", "Muscicapidae"),
    "Gray Catbird": ("Dumetella carolinensis", "Mimidae"),
    "House Finch": ("Haemorhous mexicanus", "Fringillidae"),
    "Ruby-crowned Kinglet": ("Corthylio calendula", "Regulidae"),
    "White-breasted Wood Wren": ("Henicorhina leucosticta", "Troglodytidae"),
}


def tao_bang(con):
    """Bước 1: tạo 4 bảng rỗng."""
    cur = con.cursor()
    cur.execute("""
        CREATE TABLE loai_chim (
            loai_id        INTEGER PRIMARY KEY,
            ten_tieng_anh  TEXT NOT NULL UNIQUE,
            ten_tieng_viet TEXT,
            ten_khoa_hoc   TEXT,
            ho             TEXT
        )""")
    cur.execute("""
        CREATE TABLE file_am_thanh (
            file_id       INTEGER PRIMARY KEY,
            ten_file      TEXT NOT NULL UNIQUE,
            loai_id       INTEGER NOT NULL REFERENCES loai_chim(loai_id),
            duong_dan     TEXT NOT NULL,      -- đường dẫn tương đối, tính từ thư mục BTL_HCSDLDPT
            thoi_luong_s  REAL,               -- độ dài file (giây)
            sr_goc        INTEGER,            -- tần số lấy mẫu của file (Hz)
            nguon         TEXT,               -- mã Xeno-canto / Macaulay (điền sau)
            nguoi_ghi_am  TEXT,               -- (điền sau)
            giay_phep     TEXT                -- (điền sau)
        )""")
    # Bảng đặc trưng: file_id + 115 cột số thực, tên cột = tên đặc trưng (giống features.csv)
    cot = ",\n            ".join(f"{f} REAL" for f in FEATS)
    cur.execute(f"""
        CREATE TABLE dac_trung (
            file_id INTEGER PRIMARY KEY REFERENCES file_am_thanh(file_id),
            {cot}
        )""")
    cur.execute("""
        CREATE TABLE tham_so_chuan_hoa (
            ten_dac_trung  TEXT PRIMARY KEY,
            thu_tu         INTEGER,           -- thứ tự cột 1..115
            bo             TEXT,              -- A (phổ/âm sắc), B (thời gian/nhịp), C (cao độ)
            mo_ta          TEXT,
            trung_binh     REAL,
            do_lech_chuan  REAL
        )""")
    con.commit()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset_wav")
    ap.add_argument("--thu", action="store_true", help="chạy thử 3 file/loài")
    args = ap.parse_args()

    data = Path(args.data)
    if not data.is_dir():
        sys.exit(f"Không thấy thư mục {data.resolve()} - hãy chạy lệnh trong thư mục BTL_HCSDLDPT")
    db_path = Path("tieng_chim_thu.db" if args.thu else "tieng_chim.db")

    # Danh sách file: sắp xếp giống extract_features.py -> file_id giống features.csv
    files = sorted(data.rglob("*.wav"))
    if args.thu:
        theo_loai = {}
        for p in files:
            theo_loai.setdefault(p.parent.name, []).append(p)
        files = [p for v in theo_loai.values() for p in v[:3]]
    print(f"Số file sẽ đưa vào CSDL: {len(files)}")

    # Tạo CSDL mới (xóa file .db cũ nếu có, để chạy lại không bị trùng dữ liệu)
    if db_path.exists():
        db_path.unlink()
    con = sqlite3.connect(db_path)
    tao_bang(con)
    cur = con.cursor()

    # Bước 2: thêm 8 loài vào bảng loai_chim (lấy tên từ tên thư mục "Tên Anh - Tên Việt")
    loai_id_cua = {}
    for ten_thu_muc in sorted({p.parent.name for p in files}):
        ten_anh, _, ten_viet = ten_thu_muc.partition(" - ")
        khoa_hoc, ho = THONG_TIN_LOAI.get(ten_anh, (None, None))
        cur.execute("INSERT INTO loai_chim (ten_tieng_anh, ten_tieng_viet, ten_khoa_hoc, ho) "
                    "VALUES (?, ?, ?, ?)", (ten_anh, ten_viet, khoa_hoc, ho))
        loai_id_cua[ten_thu_muc] = cur.lastrowid

    # Bước 3: với từng file -> trích 115 đặc trưng -> ghi vào file_am_thanh và dac_trung
    sql_file = ("INSERT INTO file_am_thanh (file_id, ten_file, loai_id, duong_dan, thoi_luong_s, sr_goc) "
                "VALUES (?, ?, ?, ?, ?, ?)")
    sql_dt = (f"INSERT INTO dac_trung (file_id, {', '.join(FEATS)}) "
              f"VALUES (?, {', '.join('?' * len(FEATS))})")
    loi = []
    for file_id, p in enumerate(tqdm(files, desc="Trích đặc trưng", unit="file", ncols=90), 1):
        try:
            feats, info = extract(p)          # hàm của phần 2
        except Exception as e:
            loi.append(f"{p}: {e}")
            continue
        duong_dan = p.relative_to(data.parent).as_posix()
        cur.execute(sql_file, (file_id, p.name, loai_id_cua[p.parent.name], duong_dan,
                               info["duration_s"], info["orig_sr"]))
        cur.execute(sql_dt, [file_id] + [feats[f] for f in FEATS])
    con.commit()
    if loi:
        print(f"[LỖI] {len(loi)} file không xử lý được:")
        for e in loi:
            print("   ", e)

    # Bước 4: tính trung bình và độ lệch chuẩn của từng đặc trưng trên toàn bộ file trong CSDL
    #   z = (x - trung_binh) / do_lech_chuan
    bang = pd.read_sql_query("SELECT * FROM dac_trung", con)
    X = bang[FEATS].to_numpy(dtype=float)
    tb = X.mean(axis=0)
    dlc = X.std(axis=0)            # độ lệch chuẩn (giống hàm zscore của phần 2)
    dlc[dlc == 0] = 1.0            # tránh chia cho 0
    for i, f in enumerate(FEATS):
        cur.execute("INSERT INTO tham_so_chuan_hoa VALUES (?, ?, ?, ?, ?, ?)",
                    (f, i + 1, f[0], describe(f), float(tb[i]), float(dlc[i])))
    con.commit()

    # Bước 5: kiểm tra lại bằng vài câu truy vấn SQL
    print(f"\nĐã tạo CSDL: {db_path.resolve()}")
    for bang_ten in ["loai_chim", "file_am_thanh", "dac_trung", "tham_so_chuan_hoa"]:
        n = cur.execute(f"SELECT COUNT(*) FROM {bang_ten}").fetchone()[0]
        print(f"   Bảng {bang_ten:18s}: {n} dòng")
    print("\nSố file theo loài (truy vấn SQL có JOIN 2 bảng):")
    rows = cur.execute("""
        SELECT l.ten_tieng_anh, COUNT(f.file_id)
        FROM loai_chim l JOIN file_am_thanh f ON f.loai_id = l.loai_id
        GROUP BY l.loai_id ORDER BY l.ten_tieng_anh""").fetchall()
    for ten, n in rows:
        print(f"   {n:4d}  {ten}")

    # So sánh với features.csv của phần 2 (nếu có) để chắc chắn đặc trưng giống hệt
    csv = Path("ket_qua") / "features.csv"
    if csv.exists() and not args.thu:
        cu = pd.read_csv(csv).set_index("filename")
        moi = pd.read_sql_query("SELECT f.ten_file, d.* FROM dac_trung d "
                                "JOIN file_am_thanh f ON f.file_id = d.file_id", con).set_index("ten_file")
        chung = moi.index.intersection(cu.index)
        a = moi.loc[chung, FEATS].to_numpy(float)
        b = cu.loc[chung, FEATS].to_numpy(float)
        sai_lech = np.max(np.abs(a - b) / (np.abs(b) + 1e-9))
        print(f"\nSo với ket_qua/features.csv: {len(chung)} file trùng tên, "
              f"sai lệch tương đối lớn nhất = {sai_lech:.2e} (càng gần 0 càng giống; CSV chỉ lưu 6 chữ số)")
    con.close()


if __name__ == "__main__":
    main()
