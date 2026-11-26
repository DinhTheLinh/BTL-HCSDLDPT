"""
tao_csdl.py - PHẦN 3: Trích rút đặc trưng và xây dựng CSDL (SQLite) cho tất cả file tiếng chim.

Vị trí: thư mục BTL_HCSDLDPT, CÙNG CẤP với dataset_wav và extract_features.py.
Chạy:   python tao_csdl.py                (toàn bộ 528 file, khoảng 1 phút)
        python tao_csdl.py --thu          (chạy thử 3 file/loài, tạo file tieng_chim_thu.db)
        python tao_csdl.py --chi-phan-cum (KHÔNG trích lại đặc trưng, chỉ làm lại bước 6
                                           phân cụm trên tieng_chim.db đã có)

Kết quả: file tieng_chim.db (cùng cấp với dataset_wav), gồm 6 bảng:
  1. loai_chim          : 8 loài (tên tiếng Anh, tiếng Việt, tên khoa học, họ)
  2. file_am_thanh      : 528 file (tên file, loài, đường dẫn, thời lượng, nguồn...)
                          + cột ma_cum: file thuộc cụm nào (0..15)
  3. dac_trung          : 528 dòng, mỗi dòng = 1 file, 115 cột đặc trưng (giá trị gốc)
  4. tham_so_chuan_hoa  : 115 dòng, trung bình và độ lệch chuẩn của từng đặc trưng
                          (dùng để đổi sang z-score khi tìm kiếm ở phần 4)
  5. cum                : 16 dòng, mỗi dòng = 1 cụm K-means: số file + tâm cụm (115 cột z-score)
  6. tham_so_kmeans     : các tham số phân cụm: K = 16, nprobe = 4, random_state = 0, n_init = 10

Bước 6 (MỚI) - phân cụm K-means:
  - Đổi 528 vector đặc trưng sang z-score bằng đúng trung bình, độ lệch chuẩn ở bảng tham_so_chuan_hoa.
  - Chia 528 file thành K = 16 cụm. Mỗi cụm có một "tâm" = trung bình z-score các file trong cụm.
  - Khi tìm kiếm (tim_kiem.py), chỉ so file truy vấn với các file trong 4 cụm có tâm gần nhất
    (nprobe = 4), thay vì so với cả 528 file.
"""
import argparse
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.cluster import KMeans

# Dùng LẠI đúng hàm trích đặc trưng của phần 2 -> đặc trưng trong CSDL giống hệt báo cáo phần 2
from extract_features import extract, FEATS, describe

sys.stdout.reconfigure(encoding="utf-8")   # để in được tiếng Việt trong terminal

# Tham số K-means (nhóm đã chốt, lý do ở mục 4c của báo cáo)
SO_CUM = 16          # K: số cụm
SO_CUM_DO = 4        # nprobe: khi tìm kiếm, xét bao nhiêu cụm gần nhất
RANDOM_STATE = 0     # cố định để chạy lại ra đúng kết quả cũ
N_INIT = 10          # K-means chạy 10 lần với 10 cách chọn tâm ban đầu, giữ lần tốt nhất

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
            giay_phep     TEXT,               -- (điền sau)
            ma_cum        INTEGER             -- cụm K-means của file (bước 6), trỏ tới bảng cum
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


def phan_cum(con):
    """Bước 6: phân cụm K-means 528 file, ghi bảng cum, tham_so_kmeans và cột ma_cum."""
    cur = con.cursor()

    # 6.1. Lấy đặc trưng gốc và tham số chuẩn hóa từ CSDL, đổi sang z-score
    bang = pd.read_sql_query("SELECT * FROM dac_trung ORDER BY file_id", con)
    ts = pd.read_sql_query("SELECT * FROM tham_so_chuan_hoa", con).set_index("ten_dac_trung")
    X = bang[FEATS].to_numpy(dtype=float)
    tb = ts.loc[FEATS, "trung_binh"].to_numpy(float)
    dlc = ts.loc[FEATS, "do_lech_chuan"].to_numpy(float)
    Z = (X - tb) / dlc                                     # z = (x - trung bình) / độ lệch chuẩn

    # 6.2. Chạy K-means: chia 528 file thành SO_CUM cụm
    bat_dau = time.perf_counter()
    km = KMeans(n_clusters=SO_CUM, random_state=RANDOM_STATE, n_init=N_INIT)
    nhan = km.fit_predict(Z)                               # nhan[i] = số thứ tự cụm của file thứ i
    thoi_gian = time.perf_counter() - bat_dau
    tam = km.cluster_centers_                              # SO_CUM tâm cụm, mỗi tâm 115 số (z-score)

    # 6.3. Tạo lại 2 bảng mới (xóa nếu đã có để chạy lại không bị trùng)
    cur.execute("DROP TABLE IF EXISTS cum")
    cur.execute("DROP TABLE IF EXISTS tham_so_kmeans")
    cot = ",\n            ".join(f"{f} REAL" for f in FEATS)
    cur.execute(f"""
        CREATE TABLE cum (
            ma_cum   INTEGER PRIMARY KEY,   -- 0 .. SO_CUM-1
            so_file  INTEGER,               -- số file trong cụm
            {cot}                           -- tâm cụm: 115 giá trị z-score
        )""")
    cur.execute("""
        CREATE TABLE tham_so_kmeans (
            ten_tham_so  TEXT PRIMARY KEY,
            gia_tri      INTEGER,
            y_nghia      TEXT
        )""")

    # 6.4. Ghi tâm cụm
    sql_cum = (f"INSERT INTO cum (ma_cum, so_file, {', '.join(FEATS)}) "
               f"VALUES (?, ?, {', '.join('?' * len(FEATS))})")
    for c in range(SO_CUM):
        cur.execute(sql_cum, [c, int((nhan == c).sum())] + [float(v) for v in tam[c]])
    cur.executemany("INSERT INTO tham_so_kmeans VALUES (?, ?, ?)", [
        ("K", SO_CUM, "số cụm"),
        ("nprobe", SO_CUM_DO, "số cụm gần nhất được xét khi tìm kiếm"),
        ("random_state", RANDOM_STATE, "hạt giống ngẫu nhiên, để chạy lại ra đúng kết quả"),
        ("n_init", N_INIT, "số lần chạy K-means với tâm ban đầu khác nhau, giữ lần tốt nhất")])

    # 6.5. Ghi cột ma_cum cho từng file (thêm cột nếu CSDL cũ chưa có)
    cac_cot = [r[1] for r in cur.execute("PRAGMA table_info(file_am_thanh)")]
    if "ma_cum" not in cac_cot:
        cur.execute("ALTER TABLE file_am_thanh ADD COLUMN ma_cum INTEGER")
    for file_id, c in zip(bang["file_id"], nhan):
        cur.execute("UPDATE file_am_thanh SET ma_cum = ? WHERE file_id = ?", (int(c), int(file_id)))
    con.commit()

    # 6.6. In kết quả để kiểm tra
    so_file = np.bincount(nhan, minlength=SO_CUM)
    print(f"\nBước 6 - Phân cụm K-means: K = {SO_CUM}, random_state = {RANDOM_STATE}, n_init = {N_INIT}")
    print(f"   Thời gian phân cụm: {thoi_gian * 1000:.1f} ms")
    print(f"   Số file mỗi cụm   : {so_file.tolist()}")
    print(f"   Cụm nhỏ nhất {so_file.min()} file, lớn nhất {so_file.max()} file, tổng {so_file.sum()} file")
    print("\nSố file theo cụm và loài (truy vấn SQL):")
    rows = cur.execute("""
        SELECT f.ma_cum, l.ten_tieng_anh, COUNT(*)
        FROM file_am_thanh f JOIN loai_chim l ON l.loai_id = f.loai_id
        GROUP BY f.ma_cum, l.loai_id ORDER BY f.ma_cum, COUNT(*) DESC""").fetchall()
    for c in range(SO_CUM):
        ds = [f"{ten} {n}" for mc, ten, n in rows if mc == c]
        print(f"   Cụm {c:2d} ({so_file[c]:2d} file): " + ", ".join(ds))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset_wav")
    ap.add_argument("--thu", action="store_true", help="chạy thử 3 file/loài")
    ap.add_argument("--chi-phan-cum", action="store_true",
                    help="không trích lại đặc trưng, chỉ làm lại bước 6 (phân cụm) trên CSDL đã có")
    args = ap.parse_args()

    if args.chi_phan_cum:
        if not Path("tieng_chim.db").is_file():
            sys.exit("Không thấy tieng_chim.db - hãy chạy python tao_csdl.py trước")
        con = sqlite3.connect("tieng_chim.db")
        phan_cum(con)
        con.close()
        return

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

    # Bước 6 (MỚI): phân cụm K-means (không làm khi chạy thử vì chỉ có 24 file)
    if not args.thu:
        phan_cum(con)
        print("\nCác bảng trong CSDL:")
        for bang_ten in ["loai_chim", "file_am_thanh", "dac_trung", "tham_so_chuan_hoa",
                         "cum", "tham_so_kmeans"]:
            n = cur.execute(f"SELECT COUNT(*) FROM {bang_ten}").fetchone()[0]
            print(f"   Bảng {bang_ten:18s}: {n} dòng")
    con.close()


if __name__ == "__main__":
    main()
