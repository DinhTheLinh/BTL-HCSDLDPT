"""
web_demo.py - PHẦN 5: Web demo cho hệ thống tìm kiếm tiếng chim.

Vị trí: thư mục BTL_HCSDLDPT, CÙNG CẤP với tim_kiem.py, tieng_chim.db, dataset_wav, query_wav.
        Thư mục web/ (chứa index.html, style.css, app.js) cũng nằm cùng cấp.
Cài:    python -m pip install flask
Chạy:   python web_demo.py
Mở:     http://127.0.0.1:5000  trên trình duyệt

Web KHÔNG có thuật toán riêng. Nó chỉ gọi lại đúng các hàm của tim_kiem.py:
  extract (trích 115 đặc trưng) -> z-score -> tim_kiem_kmeans (4 cụm gần nhất) -> 5 kết quả,
  và tim_kiem_vet_can để đối chiếu. Mọi số liệu hiện trên web đều lấy từ CSDL hoặc từ
  các file trong ket_qua_danh_gia/ do danh_gia.py tạo ra.
"""
import base64
import io
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from flask import Flask, jsonify, request, send_file, send_from_directory, abort

from extract_features import extract, FEATS
from tim_kiem import (doc_csdl, doc_cum, nhom_theo_cum,
                      tim_kiem_kmeans, tim_kiem_vet_can, bang_ket_qua)

GOC = Path(__file__).resolve().parent            # thư mục BTL_HCSDLDPT
DB = GOC / "tieng_chim.db"
THU_MUC_TAI_LEN = GOC / "ket_qua_truy_van" / "_web_tai_len"   # nơi lưu file người dùng tải lên
THU_MUC_TAI_LEN.mkdir(parents=True, exist_ok=True)

app = Flask(__name__, static_folder=str(GOC / "web"), static_url_path="/web")

# ======================= ĐỌC CSDL 1 LẦN KHI KHỞI ĐỘNG =======================
thong_tin, X, tb, dlc = doc_csdl(str(DB))            # thông tin file, đặc trưng gốc, μ, σ
tam_cum, so_file_cum, K, NPROBE = doc_cum(str(DB))   # 16 tâm cụm, số file mỗi cụm, K, nprobe
chi_so_cum = nhom_theo_cum(thong_tin["ma_cum"].to_numpy(), K)
Z = (X - tb) / dlc                                   # z-score của 528 file trong CSDL

con = sqlite3.connect(DB)
loai_chim = pd.read_sql_query("""
    SELECT l.loai_id, l.ten_tieng_anh, l.ten_tieng_viet, l.ten_khoa_hoc, l.ho, COUNT(f.file_id) AS so_file
    FROM loai_chim l LEFT JOIN file_am_thanh f ON f.loai_id = l.loai_id
    GROUP BY l.loai_id ORDER BY l.loai_id""", con)
con.close()
TEN_VIET = dict(zip(loai_chim["ten_tieng_anh"], loai_chim["ten_tieng_viet"]))


# ======================= HÀM PHỤ =======================
def anh_spectrogram(duong_dan):
    """Vẽ spectrogram 1 file (dùng chính hàm extract của phần 2), trả về ảnh PNG dạng base64."""
    _, _, it = extract(duong_dan, return_internals=True)
    Sdb = librosa.amplitude_to_db(it["S"], ref=np.max)
    fig, ax = plt.subplots(figsize=(5, 1.6))
    ax.pcolormesh(it["times"], it["freqs"] / 1000, Sdb, shading="auto", cmap="magma", vmin=-80, vmax=0)
    ax.set_ylim(0, 11)
    ax.set_axis_off()
    fig.subplots_adjust(0, 0, 1, 1)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def ten_loai(ten_tieng_anh):
    return {"anh": ten_tieng_anh, "viet": TEN_VIET.get(ten_tieng_anh, "")}


def danh_sach_file_mau():
    """File mẫu để chọn nhanh: 10 file trong query_wav (loài chưa có) + file đầu của mỗi loài trong CSDL."""
    mau = []
    for p in sorted((GOC / "query_wav").rglob("*.wav")):
        mau.append({"duong_dan": p.relative_to(GOC).as_posix(), "ten": p.name, "nhom": "Loài CHƯA có trong CSDL (query_wav)"})
    for _, r in thong_tin.groupby("loai").head(1).iterrows():
        if (GOC / r["duong_dan"]).is_file():
            mau.append({"duong_dan": r["duong_dan"], "ten": r["ten_file"], "nhom": "File ĐÃ có trong CSDL (sẽ tạm bỏ qua chính nó)"})
    return mau


def doc_danh_gia():
    """Đọc bảng so sánh K-means / vét cạn do danh_gia.py tạo ra (nếu đã chạy)."""
    p = GOC / "ket_qua_danh_gia" / "so_sanh_kmeans_vet_can.csv"
    if not p.is_file():
        return None
    bang = pd.read_csv(p, encoding="utf-8-sig")
    return [{"chi_so": r.iloc[0], "vet_can": float(r.iloc[1]), "kmeans": float(r.iloc[2])} for _, r in bang.iterrows()]


# ======================= CÁC ĐƯỜNG DẪN WEB =======================
@app.route("/")
def trang_chu():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/tong_quan")
def tong_quan():
    """Số liệu chung cho trang: các loài, số file, K, nprobe, kích thước cụm, kết quả đánh giá."""
    return jsonify({
        "so_file": int(len(thong_tin)),
        "so_dac_trung": len(FEATS),
        "ten_dac_trung": FEATS,
        "so_bo": {b: sum(f.startswith(b + "_") for f in FEATS) for b in "ABC"},
        "K": K, "nprobe": NPROBE,
        "so_file_cum": [int(v) for v in so_file_cum],
        "loai": loai_chim.to_dict(orient="records"),
        "file_mau": danh_sach_file_mau(),
        "danh_gia": doc_danh_gia(),
    })


@app.route("/api/tim_kiem", methods=["POST"])
def tim_kiem():
    """Nhận 1 file .wav (tải lên, hoặc chọn file mẫu), chạy đúng các bước của tim_kiem.py."""
    # ---- Lấy file truy vấn
    if "file" in request.files and request.files["file"].filename:
        f = request.files["file"]
        ten = Path(f.filename).name
        if not ten.lower().endswith(".wav"):
            return jsonify({"loi": "Chỉ nhận file .wav"}), 400
        p = THU_MUC_TAI_LEN / ten
        f.save(p)
    else:
        p = (GOC / request.form.get("mau", "")).resolve()
        if GOC not in p.parents or not p.is_file():
            return jsonify({"loi": "Không thấy file mẫu"}), 400
        ten = p.name

    # ---- Khối 1: trích 115 đặc trưng
    t0 = time.perf_counter()
    feats, info = extract(p)
    x_q = np.array([feats[f] for f in FEATS])
    t_trich = time.perf_counter() - t0

    # ---- Khối 2: chuẩn hóa z-score bằng μ, σ lấy từ bảng tham_so_chuan_hoa
    z_q = (x_q - tb) / dlc

    # Nếu file đã có trong CSDL (cùng tên) thì tạm bỏ qua chính nó, giống tim_kiem.py
    co_trong_csdl = ten in set(thong_tin["ten_file"])
    bo_qua = int(np.where(thong_tin["ten_file"] == ten)[0][0]) if co_trong_csdl else None

    # ---- Khối 4-6: K-means (chọn 4 cụm gần nhất rồi xếp hạng)
    t0 = time.perf_counter()
    chi_so, d, so_so_sanh, d_tam, cum_chon = tim_kiem_kmeans(z_q, Z, chi_so_cum, tam_cum, NPROBE, bo_qua)
    t_tim = time.perf_counter() - t0
    top = bang_ket_qua(thong_tin, chi_so, d)

    # ---- Đối chiếu vét cạn (cách cũ)
    chi_so_vc, d_vc, so_vc = tim_kiem_vet_can(z_q, Z, bo_qua)
    top_vc = bang_ket_qua(thong_tin, chi_so_vc, d_vc)
    trung = len(set(top["file_id"]) & set(top_vc["file_id"]))

    # ---- Đóng gói kết quả để web hiển thị
    thu_tu_cum = np.argsort(d_tam, kind="stable")
    ket_qua = []
    for _, r in top.iterrows():
        duong_dan = GOC / r["duong_dan"]
        ket_qua.append({
            "hang": int(r["hang"]), "file_id": int(r["file_id"]), "ten_file": r["ten_file"],
            "loai": ten_loai(r["loai"]), "ma_cum": int(r["ma_cum"]),
            "khoang_cach": float(r["khoang_cach"]), "do_tuong_dong": float(r["do_tuong_dong"]),
            "co_file_am_thanh": duong_dan.is_file(),
            "spectrogram": anh_spectrogram(duong_dan) if duong_dan.is_file() else None,
        })

    return jsonify({
        "truy_van": {
            "ten": ten, "thoi_luong": float(info["duration_s"]), "sr_goc": int(info["orig_sr"]),
            "co_trong_csdl": co_trong_csdl,
            "am_thanh": "/am_thanh/truy_van/" + ten if "file" in request.files else "/am_thanh/mau?p=" + p.relative_to(GOC).as_posix(),
            "spectrogram": anh_spectrogram(p),
        },
        "dac_trung": [{"ten": f, "x": float(a), "tb": float(m), "dlc": float(s), "z": float(z)}
                      for f, a, m, s, z in zip(FEATS, x_q, tb, dlc, z_q)],
        "tam_cum": [{"ma_cum": int(c), "khoang_cach": float(d_tam[c]), "so_file": int(so_file_cum[c]),
                     "duoc_chon": bool(c in cum_chon)} for c in thu_tu_cum],
        "cum_chon": [int(c) for c in cum_chon],
        "so_so_sanh": int(so_so_sanh), "so_vet_can": int(so_vc), "K": K, "nprobe": NPROBE,
        "ket_qua": ket_qua,
        "vet_can": [{"hang": int(r["hang"]), "ten_file": r["ten_file"], "loai": ten_loai(r["loai"]),
                     "khoang_cach": float(r["khoang_cach"]), "do_tuong_dong": float(r["do_tuong_dong"])}
                    for _, r in top_vc.iterrows()],
        "so_trung_vet_can": trung,
        "thoi_gian_ms": {"trich_dac_trung": t_trich * 1000, "tim_kiem": t_tim * 1000},
    })


@app.route("/am_thanh/file/<int:file_id>")
def am_thanh_file(file_id):
    """Phát file âm thanh trong CSDL theo file_id."""
    dong = thong_tin[thong_tin["file_id"] == file_id]
    if dong.empty or not (GOC / dong.iloc[0]["duong_dan"]).is_file():
        abort(404)
    return send_file(GOC / dong.iloc[0]["duong_dan"], mimetype="audio/wav")


@app.route("/am_thanh/truy_van/<path:ten>")
def am_thanh_truy_van(ten):
    """Phát lại file người dùng vừa tải lên."""
    return send_from_directory(THU_MUC_TAI_LEN, ten, mimetype="audio/wav")


@app.route("/am_thanh/mau")
def am_thanh_mau():
    """Phát file mẫu (nằm trong thư mục dự án)."""
    p = (GOC / request.args.get("p", "")).resolve()
    if GOC not in p.parents or not p.is_file():
        abort(404)
    return send_file(p, mimetype="audio/wav")


if __name__ == "__main__":
    print("Mở trình duyệt tại: http://127.0.0.1:5000")
    app.run(debug=False, port=5000)
