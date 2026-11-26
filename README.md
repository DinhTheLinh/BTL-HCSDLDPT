# Hệ CSDL lưu trữ và tìm kiếm tiếng chim

Bài tập lớn môn **Hệ cơ sở dữ liệu đa phương tiện** – Học viện Công nghệ Bưu chính Viễn thông (PTIT), Lớp 04, Nhóm 03.

Hệ thống lưu 528 file tiếng chim của 8 loài cùng 115 đặc trưng âm thanh của từng file. Khi đưa vào một file tiếng chim mới, hệ thống trả về **5 file giống nhất**, xếp theo độ tương đồng giảm dần. Để không phải so với cả 528 file, hệ thống dùng **phân cụm K-means (K = 16, nprobe = 4)**; cách so với tất cả file (vét cạn) được giữ lại làm mốc so sánh.

## Đề bài

1. Xây dựng bộ dữ liệu ít nhất 500 file tiếng chim, mỗi file chỉ có 1 con chim; mô tả điểm giống và khác nhau.
2. Xây dựng bộ đặc trưng để nhận diện tiếng chim, tìm sự tương đồng và khác biệt; nêu giá trị thông tin của đặc trưng.
3. Triển khai công cụ trích rút đặc trưng và xây dựng CSDL quản trị đặc trưng cho tất cả file.
4. Triển khai hệ thống tìm kiếm: đầu vào là 1 file mới (loài đã có hoặc chưa có), đầu ra là 5 file giống nhất.
5. Demo hệ thống.

## Bộ dữ liệu

- **528 file**, 8 loài, WAV PCM 16 bit, mono, 22 050 Hz, mỗi file dài 5,0–6,5 giây.
- Nguồn: [Xeno-canto](https://xeno-canto.org) và [Macaulay Library](https://www.macaulaylibrary.org).

| Loài | Tên tiếng Việt | Số file |
|---|---|---|
| American Goldfinch | Chim sẻ thông vàng châu Mỹ | 66 |
| Asian Koel | Chim tu hú châu Á | 49 |
| Blyth's Reed Warbler | Chim chích sậy Blyth | 66 |
| Common Nightingale | Chim dạ oanh | 48 |
| Gray Catbird | Chim mèo xám | 80 |
| House Finch | Chim sẻ mặt đỏ | 57 |
| Ruby-crowned Kinglet | Chim hồng tước đầu đỏ | 93 |
| White-breasted Wood Wren | Chim hồng tước rừng ngực trắng | 69 |

Truy vấn loài **chưa có** trong CSDL: Bewick's Wren và Blue-gray Gnatcatcher (mỗi loài 5 file).

> **File âm thanh không được đưa lên repo** vì mỗi bản ghi có giấy phép riêng của người ghi âm. Muốn chạy lại từ đầu, đặt dữ liệu theo cấu trúc ở mục "Cấu trúc thư mục".

## 115 đặc trưng (3 bộ)

| Bộ | Ý nghĩa | Số đặc trưng | Gồm |
|---|---|---|---|
| A – Phổ / âm sắc | Tiếng nghe như thế nào | 96 | MFCC 1–20 (trung bình, độ lệch chuẩn), delta và delta-delta MFCC, trọng tâm phổ, độ trải phổ, rolloff, độ phẳng phổ, độ tương phản phổ 5 dải, dải 90% năng lượng |
| B – Thời gian / nhịp | Hót nhanh hay chậm, đều hay không | 11 | số âm tiết/giây, độ dài âm tiết, khoảng lặng, độ đều nhịp, tỉ lệ có tiếng, ZCR, RMS |
| C – Cao độ | Giọng cao hay thấp | 8 | tần số chủ đạo, cao độ trung bình, độ lệch chuẩn, phân vị 5% và 95%, khoảng biến thiên, bước nhảy, độ dốc |

Mô tả chi tiết từng đặc trưng (định nghĩa, công thức, ý nghĩa): [`bang_dac_trung.md`](bang_dac_trung.md).

## Cách hệ thống tìm kiếm

**Làm 1 lần khi tạo CSDL:** chia 528 file thành **16 cụm** bằng K-means (`random_state = 0`, `n_init = 10`) trên vector z-score. Mỗi cụm gồm các file có đặc trưng gần nhau; tâm cụm là trung bình z-score của các file trong cụm.

**Mỗi lần truy vấn (6 khối):**

1. Đọc file truy vấn, trích 115 đặc trưng (cùng hàm với lúc tạo CSDL).
2. Chuẩn hóa z-score: `z = (x − μ) / σ`, với μ, σ là trung bình và độ lệch chuẩn của đặc trưng trên 528 file (lưu trong CSDL).
3. Đọc từ CSDL: vector đặc trưng các file, cụm của từng file, 16 tâm cụm.
4. Tính khoảng cách tới 16 tâm cụm, chọn **4 cụm gần nhất** (`nprobe = 4`).
5. Chỉ với các file trong 4 cụm đó: tính khoảng cách Euclid `d`, đổi sang độ tương đồng `s = 1 / (1 + d)` (`d` càng nhỏ thì `s` càng lớn).
6. Sắp xếp giảm dần theo `s`, lấy 5 file đầu.

Nếu file truy vấn đã có trong CSDL (cùng tên) thì tạm bỏ qua chính nó.

## Cơ sở dữ liệu (`tieng_chim.db`, SQLite)

| Bảng | Số dòng | Nội dung |
|---|---|---|
| `loai_chim` | 8 | tên tiếng Anh, tiếng Việt, tên khoa học, họ |
| `file_am_thanh` | 528 | tên file, loài, đường dẫn, thời lượng, tần số lấy mẫu, nguồn, `ma_cum` (cụm K-means của file) |
| `dac_trung` | 528 | 115 cột đặc trưng (giá trị gốc) cho mỗi file |
| `tham_so_chuan_hoa` | 115 | trung bình và độ lệch chuẩn của từng đặc trưng |
| `cum` | 16 | số file và tâm cụm (115 cột z-score) của từng cụm |
| `tham_so_kmeans` | 4 | K = 16, nprobe = 4, random_state = 0, n_init = 10 |

## Kết quả chính

**Giá trị thông tin (tỉ số Fisher, càng lớn càng phân biệt loài tốt):** bộ C 1,91; bộ A 1,05; bộ B 0,97. Đặc trưng mạnh nhất là cao độ trung bình (4,37) và ZCR trung bình (3,72).

**Đánh giá tìm kiếm** (lần lượt lấy từng file trong 528 file làm truy vấn, tạm bỏ qua chính nó):

| Chỉ số | Vét cạn | K-means (K = 16, nprobe = 4) |
|---|---|---|
| Precision@5 (tỉ lệ kết quả cùng loài trong 5 kết quả) | 0,8769 | 0,8773 |
| Top-1 (kết quả số 1 đúng loài) | 0,9280 | 0,9261 |
| Trùng top 5 với vét cạn | 100% | 98,67% |
| Trùng top 1 với vét cạn | 100% | 99,62% |
| Số phép tính khoảng cách trung bình | 527 | 168,5 |

- Mức ngẫu nhiên (chọn bừa 5 file): 0,129.
- Loài tìm tốt nhất: Gray Catbird (P@5 = 0,990); kém nhất: White-breasted Wood Wren (P@5 = 0,673).
- Với loài chưa có, khoảng cách tới kết quả số 1 có trung vị 9,11, lớn hơn rõ so với loài đã có (trung vị 5,37).
- **Chọn K = 16, nprobe = 4:** thử K = 2–25 và nprobe = 2–K (300 cấu hình). Trong các cấu hình có trùng top 5 ≥ 98%, cụm nhỏ nhất ≥ 10 file và số phép tính ≤ 1/3 vét cạn, K = 16, nprobe = 4 có trùng top 1 cao nhất. K = 17, 18 cho kết quả gần tương đương. Chi tiết: `ket_qua_danh_gia/chon_K_nprobe.csv`.

Chi tiết: `ket_qua_danh_gia/tom_tat_danh_gia.txt`.

## Cài đặt

Cần Python 3 và các thư viện:

```
pip install soundfile librosa numpy pandas scipy scikit-learn matplotlib tqdm
```

## Cách chạy

Chạy các lệnh trong thư mục gốc của repo, theo thứ tự:

| Bước | Lệnh | Việc làm | Kết quả |
|---|---|---|---|
| Phần 2 | `python extract_features.py` | Trích 115 đặc trưng, tính Fisher, vẽ hình | thư mục `ket_qua/` |
| Phần 3 | `python tao_csdl.py` | Trích đặc trưng, tạo CSDL, phân cụm K-means | file `tieng_chim.db` |
| Phần 4 | `python tim_kiem.py "đường_dẫn_file.wav"` | Tìm 5 file giống nhất (K-means, có đối chiếu vét cạn) | in ra màn hình và lưu vào `ket_qua_truy_van/` |
| Phần 4c | `python danh_gia.py` | Đánh giá K-means, so sánh với vét cạn, thử các giá trị K và nprobe | thư mục `ket_qua_danh_gia/` |

Chạy thử nhanh (3 file mỗi loài): thêm `--thu` sau `extract_features.py` hoặc `tao_csdl.py`.
Chỉ làm lại phần phân cụm trên CSDL đã có (không trích lại đặc trưng): `python tao_csdl.py --chi-phan-cum`.

Ví dụ tìm kiếm:

```
python tim_kiem.py "query_wav/Bewick's Wren - Chim tiêu liêu Bewick/Bewick's Wren - Chim tiêu liêu Bewick 001.wav"
```

Không có file âm thanh vẫn xem được kết quả: `tieng_chim.db` và các thư mục `ket_qua*` đã có sẵn trong repo.

## Cấu trúc thư mục

```
BTL-HCSDLDPT/
├── extract_features.py     # Phần 2: trích 115 đặc trưng, tính giá trị thông tin
├── tao_csdl.py             # Phần 3: tạo CSDL SQLite + phân cụm K-means
├── tim_kiem.py             # Phần 4: tìm 5 file giống nhất (K-means, giữ vét cạn để đối chiếu)
├── danh_gia.py             # Phần 4c: đánh giá, so sánh K-means với vét cạn
├── tieng_chim.db           # CSDL 6 bảng (528 file, 115 đặc trưng, 16 cụm)
├── bang_dac_trung.md       # mô tả chi tiết 115 đặc trưng
├── ket_qua/                # kết quả phần 2 (CSV, hình)
├── ket_qua_truy_van/       # kết quả trung gian của từng lần truy vấn
├── ket_qua_danh_gia/       # kết quả đánh giá
├── dataset_wav/            # (không có trên repo) 8 thư mục loài, 528 file .wav
│   └── <Tên tiếng Anh> - <Tên tiếng Việt>/*.wav
└── query_wav/              # (không có trên repo) file truy vấn loài chưa có
```

## Tài liệu tham khảo

1. Xeno-canto Foundation. *Xeno-canto: Sharing wildlife sounds from around the world.* https://xeno-canto.org
2. Cornell Lab of Ornithology. *Macaulay Library.* https://www.macaulaylibrary.org
3. McFee, B. và cộng sự. *librosa: Audio and music signal analysis in Python.* https://librosa.org
