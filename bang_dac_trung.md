# BẢNG ĐẶC TRƯNG – PHẦN 2 (bản khung, chờ điền số liệu thật)

Áp dụng cho `extract_features.py`. Tổng **115 chiều**: Bộ A 96, Bộ B 11, Bộ C 8.
Tên cột trong `features.csv` ghi trong ngoặc `...`. Cột **Fisher / Hạng** để trống: điền từ `ket_qua/fisher_ranking.csv` sau khi chạy.

## 0. Tiền xử lý chung (áp dụng cho cả 3 bộ)

| Bước | Nội dung | Lý do |
|---|---|---|
| Đọc tín hiệu | WAV mono, $f_s$ = 32 000 Hz (từ `dataset_wav`) | Đã chuẩn hóa ở phần 1 |
| Phân khung | STFT, cửa sổ Hann $N$ = 1024 mẫu (32 ms), bước $H$ = 256 mẫu (8 ms) | 32 ms đủ phân giải tần số (31,25 Hz/bin); 8 ms đủ bắt các nốt rất ngắn của chim |
| Dải phân tích | Mọi đặc trưng chỉ dùng dải **300–10 000 Hz** | Dưới 300 Hz chủ yếu là nhiễu gió/xe. Trên 10 kHz: 7/8 loài có file gốc 22 050 Hz (không có tín hiệu trên ~11 kHz), riêng Common Nightingale gốc 44,1/48 kHz; nếu dùng dải cao, Dạ oanh sẽ "khác" vì nguồn ghi chứ không vì tiếng hót |
| Tách khung có tiếng chim | Năng lượng dải: $E_t = 10\log_{10}\sum_{f=300}^{10000}|X_t(f)|^2$. Ngưỡng thích nghi theo từng file: $\theta = P_{20}(E) + 0{,}3\,(P_{98}(E) - P_{20}(E))$. Khung có $E_t > \theta$ là khung có tiếng. Gộp khoảng lặng < 15 ms, bỏ đoạn < 15 ms | Ngưỡng tự điều chỉnh theo mức nhiễu nền của từng bản ghi |
| Âm tiết | Mỗi đoạn khung có tiếng liên tiếp sau khi gộp = 1 âm tiết (nốt) | Dùng cho bộ B và độ dốc cao độ ở bộ C |
| Thống kê theo thời gian | Trung bình và độ lệch chuẩn chỉ tính trên các khung có tiếng | Khoảng lặng và nhiễu nền không làm lệch giá trị |

Ký hiệu: $X_t(f)$ là phổ biên độ khung $t$; $P_t(f)=|X_t(f)|^2$; $T_a$ là tập khung có tiếng; $\mu$, $\sigma$ là trung bình và độ lệch chuẩn trên $T_a$.

## 1. Bộ A – Phổ / âm sắc (96 chiều)

| Đặc trưng (cột) | Số chiều | Định nghĩa | Công thức | Ý nghĩa âm học | Vai trò dự kiến | Fisher / Hạng |
|---|---|---|---|---|---|---|
| MFCC trung bình (`A_mfcc01_mean` … `A_mfcc20_mean`) | 20 | Hệ số cepstral trên thang mel, lấy trung bình theo thời gian. `mfcc01` là $c_0$ (năng lượng log tổng) | Phổ công suất → 64 bộ lọc mel (300–10 000 Hz) → $\log$ → DCT: $c_n(t)=\sum_{m=1}^{M}\log S_m(t)\cos\!\big[\tfrac{\pi n}{M}(m-\tfrac12)\big]$; $\mu(c_n)$ | Mô tả hình bao phổ (âm sắc): năng lượng nằm ở vùng tần số nào, phổ dốc hay phẳng | Tương đồng (so khớp âm sắc giữa file), khác biệt giữa loài | |
| MFCC độ lệch chuẩn (`A_mfccNN_std`) | 20 | Độ dao động của từng hệ số MFCC theo thời gian | $\sigma(c_n)$ | Âm sắc ổn định (σ nhỏ, ví dụ tiếng huýt đơn điệu) hay thay đổi liên tục (σ lớn, ví dụ bài hót nhiều kiểu nốt) | Khác biệt | |
| Delta MFCC – độ lệch chuẩn (`A_dmfccNN_std`) | 20 | Tốc độ biến đổi của MFCC giữa các khung | $\Delta c_n(t)=\dfrac{\sum_{k=1}^{4}k\,(c_n(t+k)-c_n(t-k))}{2\sum_{k=1}^{4}k^2}$; $\sigma(\Delta c_n)$ | Âm sắc thay đổi nhanh hay chậm (nốt luyến nhanh, chuyển nốt đột ngột) | Khác biệt | |
| Delta-delta MFCC – độ lệch chuẩn (`A_ddmfccNN_std`) | 20 | Gia tốc biến đổi của MFCC | Áp dụng công thức delta lên $\Delta c_n$; $\sigma(\Delta^2 c_n)$ | Mức "gấp khúc" của chuyển động âm sắc | Khác biệt | |
| Trọng tâm phổ (`A_centroid_mean`, `_std`) | 2 | Tần số "trọng tâm" của phổ mỗi khung | $C_t=\dfrac{\sum_f f\,X_t(f)}{\sum_f X_t(f)}$; $\mu(C)$, $\sigma(C)$ | Độ "sáng/cao" của tiếng; σ lớn = tiếng nhảy giữa vùng cao và thấp | Khác biệt | |
| Băng thông phổ (`A_bandwidth_mean`, `_std`) | 2 | Độ trải của phổ quanh trọng tâm | $B_t=\Big(\dfrac{\sum_f (f-C_t)^2X_t(f)}{\sum_f X_t(f)}\Big)^{1/2}$ | Tiếng thuần (huýt, băng hẹp) hay rè/tạp (băng rộng) | Khác biệt | |
| Rolloff 85% (`A_rolloff_mean`, `_std`) | 2 | Tần số mà dưới nó chứa 85% năng lượng khung | $R_t$: $\sum_{f\le R_t}X_t(f)=0{,}85\sum_f X_t(f)$ | Giới hạn trên của vùng năng lượng chính | Khác biệt | |
| Độ phẳng phổ (`A_flatness_mean`, `_std`) | 2 | Tỉ số trung bình nhân / trung bình cộng của phổ công suất | $F_t=\dfrac{\exp\big(\frac1K\sum_f\ln P_t(f)\big)}{\frac1K\sum_f P_t(f)}\in[0,1]$ | Gần 0: tiếng có cao độ rõ (tonal); gần 1: giống nhiễu (tiếng rít, tiếng "chéc") | Khác biệt | |
| Spectral contrast (`A_contrast1_mean` … `A_contrast5_mean`) | 5 | Chênh lệch dB giữa đỉnh và đáy phổ trong 5 dải: 300–625, 625–1250, 1250–2500, 2500–5000, 5000–10 000 Hz | $SC_b(t)=\log\overline{P}_{\text{đỉnh 2\%}}-\log\overline{P}_{\text{đáy 2\%}}$ trong dải $b$; $\mu(SC_b)$ | Dải nào có cấu trúc đỉnh rõ (nốt nhạc) và dải nào chỉ có nhiễu nền | Khác biệt (cho biết loài hót ở dải nào) | |
| Dải 90% năng lượng (`A_band90_low`, `A_band90_high`, `A_band90_width`) | 3 | Lấy phổ trung bình trên các khung có tiếng; tìm tần số ở mốc 5% và 95% năng lượng tích lũy | $\bar P(f)=\frac1{|T_a|}\sum_{t\in T_a}P_t(f)$; $f_{lo}$: tích lũy = 5%; $f_{hi}$: tích lũy = 95%; width $=f_{hi}-f_{lo}$ | Dải tần chim sử dụng: thấp hay cao, hẹp hay rộng | Khác biệt, và mô tả giống/khác ở phần 1 | |

## 2. Bộ B – Thời gian / nhịp (11 chiều)

| Đặc trưng (cột) | Số chiều | Định nghĩa | Công thức | Ý nghĩa âm học | Vai trò dự kiến | Fisher / Hạng |
|---|---|---|---|---|---|---|
| Số âm tiết/giây (`B_syl_rate`) | 1 | Mật độ nốt | $N_{syl}/D$ ($D$: độ dài file, s) | Hót dồn dập (rung, láy) hay thưa | Khác biệt | |
| Độ dài âm tiết TB, ĐLC (`B_syl_dur_mean`, `_std`) | 2 | Thời lượng mỗi nốt | $d_i=(e_i-s_i)\cdot H/f_s$; $\mu(d)$, $\sigma(d)$ | Nốt ngắn (tiếng "chíp") hay kéo dài (tiếng huýt dài); σ lớn = bài hót đa dạng | Khác biệt | |
| Khoảng lặng TB, ĐLC (`B_gap_mean`, `_std`) | 2 | Khoảng nghỉ giữa 2 nốt liên tiếp | $g_i=(s_{i+1}-e_i)\cdot H/f_s$; $\mu(g)$, $\sigma(g)$ | Kiểu ngắt nghỉ trong bài hót | Khác biệt | |
| Độ đều nhịp (`B_rhythm_cv`) | 1 | Hệ số biến thiên khoảng cách giữa các onset | $IOI_i=s_{i+1}-s_i$; $CV=\sigma(IOI)/\mu(IOI)$ | Nhỏ: nhịp đều, lặp lại (ví dụ tiếng gọi lặp); lớn: nhịp tự do | Khác biệt, tương đồng về kiểu nhịp | |
| Tỉ lệ thời gian có tiếng (`B_active_ratio`) | 1 | Phần thời gian có tiếng chim trong file | $|T_a|/T$ | Hót liên tục hay ngắt quãng | Khác biệt | |
| ZCR TB, ĐLC (`B_zcr_mean`, `_std`) | 2 | Tỉ lệ đổi dấu của tín hiệu (đã lọc thông dải 300–10 000 Hz) trong mỗi khung | $Z_t=\frac{1}{2N}\sum_{n}\big|\operatorname{sgn}x(n)-\operatorname{sgn}x(n-1)\big|$ | Với tiếng gần đơn âm, $Z\approx 2f/f_s$: ước lượng nhanh độ cao trong miền thời gian; tiếng tạp cho ZCR cao | Khác biệt | |
| RMS TB, ĐLC (`B_rms_mean`, `_std`) | 2 | Năng lượng hiệu dụng của khung (tín hiệu đã lọc dải) | $RMS_t=\sqrt{\frac1N\sum_n x_t(n)^2}$ | Độ mạnh và sự lên xuống cường độ trong các nốt (file đã chuẩn hóa biên độ đỉnh) | Bổ trợ | |

(Không dùng "số âm tiết trong file" vì độ dài clip gần như cố định theo từng loài, đặc trưng đó sẽ phản ánh cách cắt file chứ không phải tiếng chim; đã thay bằng số âm tiết/giây.)

## 3. Bộ C – Cao độ (8 chiều)

Đường cao độ: tại mỗi khung có tiếng, lấy tần số đỉnh $\hat f_t=\arg\max_{300\le f\le 10000}P_t(f)$, nội suy parabol quanh đỉnh để mịn hơn 31,25 Hz:
$\hat f_t = f_k + \dfrac12\dfrac{a-c}{a-2b+c}\Delta f$, với $a,b,c$ là $\ln P$ tại bin $k-1,k,k+1$.
Với tiếng hót dạng huýt (gần đơn âm), tần số đỉnh xấp xỉ cao độ cơ bản. Không dùng pYIN vì quá chậm trên 531 file ở 32 kHz.

| Đặc trưng (cột) | Số chiều | Định nghĩa | Công thức | Ý nghĩa âm học | Vai trò dự kiến | Fisher / Hạng |
|---|---|---|---|---|---|---|
| Tần số chủ đạo (`C_dom_freq`) | 1 | Tần số có năng lượng lớn nhất của phổ trung bình | $\arg\max_f \bar P(f)$ | "Giọng" đặc trưng của loài (tu hú thấp, sẻ thông cao…) | Khác biệt, và mô tả giống/khác | |
| Cao độ TB, ĐLC (`C_f0_mean`, `C_f0_std`) | 2 | Trung bình và độ lệch chuẩn của $\hat f_t$ | $\mu(\hat f)$, $\sigma(\hat f)$ | Độ cao trung bình và mức biến đổi cao độ | Khác biệt | |
| Cao độ min, max (`C_f0_min`, `C_f0_max`) | 2 | Phân vị 5% và 95% của $\hat f_t$ (bền với điểm ngoại lai hơn min/max thật) | $P_5(\hat f)$, $P_{95}(\hat f)$ | Âm vực của tiếng hót | Khác biệt | |
| Khoảng biến thiên (`C_f0_range`) | 1 | Độ rộng âm vực | $P_{95}-P_5$ | Hót đơn điệu (hẹp) hay trải rộng nhiều cao độ | Khác biệt | |
| Bước nhảy cao độ TB (`C_f0_jump_mean`) | 1 | Thay đổi cao độ trung bình giữa 2 khung liên tiếp trong cùng một âm tiết | $\mathrm{mean}\,|\hat f_{t+1}-\hat f_t|$ (trong âm tiết) | Nốt phẳng (nhỏ) hay quét/luyến nhanh (lớn) | Khác biệt | |
| Độ dốc cao độ TB (`C_f0_slope_mean`) | 1 | Hệ số góc hồi quy tuyến tính của $\hat f$ theo thời gian trong mỗi âm tiết (≥ 3 khung), lấy trung bình | $\hat f\approx \alpha t+\beta$ trong âm tiết; $\mathrm{mean}(\alpha)$, Hz/s | Dương: nốt lên giọng; âm: nốt xuống giọng (ví dụ nốt quét xuống) | Khác biệt | |

## 4. Giá trị thông tin (cách tính, điền số sau khi chạy)

| Đại lượng | Công thức | Đọc kết quả | File |
|---|---|---|---|
| Fisher ratio từng đặc trưng (8 loài) | $J=\dfrac{\sum_k n_k(\mu_k-\mu)^2}{\sum_k\sum_{i\in k}(x_i-\mu_k)^2}$ | Càng lớn: khác nhau giữa loài lớn so với dao động trong cùng loài, đặc trưng càng mang nhiều thông tin để phân biệt | `fisher_ranking.csv` |
| ANOVA F, p-value | $F=J\cdot\dfrac{N-K}{K-1}$ ($N$ = 531, $K$ = 8) | p < 0,001: khác biệt giữa các loài có ý nghĩa thống kê | `fisher_ranking.csv` |
| Fisher theo bộ | TB, trung vị, max của $J$ trong bộ; số đặc trưng trong top 20 | So sánh đóng góp của bộ A, B, C | `fisher_theo_bo.csv` |
| Fisher theo cặp loài | $J_{ab}=\dfrac{(\mu_a-\mu_b)^2}{\sigma_a^2+\sigma_b^2}$ | Đặc trưng nào phân biệt tốt nhất 2 loài cụ thể; cặp nào có ít đặc trưng $J_{ab}>1$ là cặp giống nhau | `fisher_cap_loai.csv`, mục 5–6 trong `tom_tat_ket_qua.txt` |
| Khoảng cách giữa loài | Chuẩn hóa z-score từng đặc trưng; khoảng cách Euclid trung bình giữa mọi cặp file của 2 loài (đường chéo: trong cùng loài) | Đường chéo nhỏ hơn hàng/cột: loài đó tách biệt; 2 loài có khoảng cách nhỏ: giống nhau | `khoang_cach_giua_loai.csv`, `hinh/ma_tran_khoang_cach.png` |
| PCA / t-SNE | Chiếu 115 chiều xuống 2 chiều | Các cụm theo màu loài tách nhau: bộ đặc trưng có giá trị nhận diện | `hinh/pca_tsne.png` |
