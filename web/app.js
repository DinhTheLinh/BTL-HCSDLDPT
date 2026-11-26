// app.js - Phần giao diện của web demo.
// Không tính toán gì: chỉ gọi 2 API của web_demo.py rồi hiển thị.
//   GET  /api/tong_quan : số liệu chung (loài, số file, cụm, kết quả đánh giá)
//   POST /api/tim_kiem  : gửi 1 file .wav, nhận kết quả từng bước

const $ = (id) => document.getElementById(id);

// Định dạng số kiểu Việt Nam (dấu phẩy thập phân)
const so = (v, n = 4) => Number(v).toLocaleString("vi-VN", { minimumFractionDigits: n, maximumFractionDigits: n });
// số nguyên thì ghi gọn (386), số lẻ thì ghi 4 chữ số sau dấu phẩy
const soGon = (v) => (Number.isInteger(Number(v)) ? soNguyen(v) : so(v));
const soNguyen = (v) => Number(v).toLocaleString("vi-VN");

let tongQuan = null;   // dữ liệu từ /api/tong_quan
let ketQua = null;     // dữ liệu từ /api/tim_kiem
let fileChon = null;   // file người dùng tải lên

// ===================== 1. ĐỌC SỐ LIỆU CHUNG =====================
async function taiTongQuan() {
  const r = await fetch("/api/tong_quan");
  tongQuan = await r.json();

  // Điền các con số vào mọi chỗ có thuộc tính data-so
  const giaTri = {
    so_file: soNguyen(tongQuan.so_file), so_loai: tongQuan.loai.length,
    so_dac_trung: tongQuan.so_dac_trung, K: tongQuan.K, nprobe: tongQuan.nprobe,
    bo_A: tongQuan.so_bo.A, bo_B: tongQuan.so_bo.B, bo_C: tongQuan.so_bo.C,
  };
  document.querySelectorAll("[data-so]").forEach((el) => { el.textContent = giaTri[el.dataset.so]; });

  veChip();
  veLuoiCum();
  veTrong();
  veDanhSachMau();
}

// Vài tên đặc trưng thật của mỗi bộ (lấy từ danh sách 115 đặc trưng)
function veChip() {
  const ds = [];
  for (const bo of ["A", "B", "C"]) {
    tongQuan.ten_dac_trung.filter((t) => t.startsWith(bo + "_")).slice(0, 3)
      .forEach((t) => ds.push(`<span class="chip ${bo}">${t}</span>`));
  }
  $("chip-ds").innerHTML = ds.join("") + '<span class="chip">…</span>';
}

// Lưới các cụm: số thứ tự cụm và số file trong cụm (bảng cum)
function veLuoiCum() {
  $("luoi-cum").innerHTML = tongQuan.so_file_cum
    .map((n, c) => `<div class="o-cum" title="Cụm ${c}: ${n} file"><i>${c}</i>${n}</div>`).join("");
}

// ===================== 2. BĂNG CHỮ CUỘN CÁC LOÀI =====================
let loaiDang = 0;
function veTrong() {
  $("trong-ds").innerHTML = tongQuan.loai
    .map((l, i) => `<div class="trong-dong" data-i="${i}">${l.ten_tieng_anh}</div>`).join("");
  document.querySelectorAll(".trong-dong").forEach((el) =>
    el.addEventListener("click", () => { loaiDang = Number(el.dataset.i); capNhatTrong(); }));
  capNhatTrong();
}

function capNhatTrong() {
  const n = tongQuan.loai.length;
  const cao = $("trong-ds").clientHeight;
  document.querySelectorAll(".trong-dong").forEach((el, i) => {
    // lệch bao nhiêu dòng so với loài đang chọn (quay vòng)
    let lech = i - loaiDang;
    if (lech > n / 2) lech -= n;
    if (lech < -n / 2) lech += n;
    const k = Math.abs(lech);
    const coChu = (m) => Math.max(84 - m * 16, 26);     // càng xa giữa chữ càng nhỏ
    // vị trí: cộng dồn chiều cao các dòng từ giữa ra ngoài để không dòng nào chồng lên nhau
    let lechY = 0;
    for (let m = 0; m < k; m++) lechY += (coChu(m) + coChu(m + 1)) / 2 * 1.02;
    const y = cao / 2 + Math.sign(lech) * lechY - coChu(k) / 2;
    el.style.fontSize = coChu(k) + "px";
    el.style.transform = `translateY(${y}px)`;
    el.style.opacity = k > 3 ? 0 : 1 - k * 0.18;
    el.classList.toggle("giua", lech === 0);
  });
  const l = tongQuan.loai[loaiDang];
  $("loai-so").textContent = loaiDang + 1;
  $("loai-mota").innerHTML = `<b>${l.ten_tieng_viet}</b> · ${l.so_file} file<small>${l.ten_khoa_hoc} · họ ${l.ho}</small>`;
}

function doiLoai(buoc) {
  const n = tongQuan.loai.length;
  loaiDang = (loaiDang + buoc + n) % n;
  capNhatTrong();
}
$("loai-truoc").addEventListener("click", () => doiLoai(-1));
$("loai-sau").addEventListener("click", () => doiLoai(1));
document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "SELECT") return;
  if (e.key === "ArrowLeft") doiLoai(-1);
  if (e.key === "ArrowRight") doiLoai(1);
});
window.addEventListener("resize", () => tongQuan && capNhatTrong());

// ===================== 3. CHỌN FILE ĐẦU VÀO =====================
function veDanhSachMau() {
  const nhom = {};
  tongQuan.file_mau.forEach((m) => { (nhom[m.nhom] ||= []).push(m); });
  $("chon-mau").innerHTML = '<option value="">— Chọn file mẫu —</option>' +
    Object.entries(nhom).map(([ten, ds]) =>
      `<optgroup label="${ten}">${ds.map((m) => `<option value="${m.duong_dan}">${m.ten}</option>`).join("")}</optgroup>`
    ).join("");
}

function capNhatNut() {
  $("nut-tim").disabled = !(fileChon || $("chon-mau").value);
}

$("o-file").addEventListener("change", (e) => {
  fileChon = e.target.files[0] || null;
  $("tha-ten").textContent = fileChon ? fileChon.name : "hoặc bấm để chọn file";
  if (fileChon) $("chon-mau").value = "";
  capNhatNut();
});
$("chon-mau").addEventListener("change", () => {
  if ($("chon-mau").value) { fileChon = null; $("o-file").value = ""; $("tha-ten").textContent = "hoặc bấm để chọn file"; }
  capNhatNut();
});

// Kéo thả file
const vungTha = $("tha-file");
["dragenter", "dragover"].forEach((ev) => vungTha.addEventListener(ev, (e) => { e.preventDefault(); vungTha.classList.add("keo"); }));
["dragleave", "drop"].forEach((ev) => vungTha.addEventListener(ev, (e) => { e.preventDefault(); vungTha.classList.remove("keo"); }));
vungTha.addEventListener("drop", (e) => {
  const f = e.dataTransfer.files[0];
  if (!f) return;
  fileChon = f;
  $("tha-ten").textContent = f.name;
  $("chon-mau").value = "";
  capNhatNut();
});

// ===================== 4. GỬI TRUY VẤN =====================
$("nut-tim").addEventListener("click", async () => {
  const du = new FormData();
  if (fileChon) du.append("file", fileChon);
  else du.append("mau", $("chon-mau").value);

  $("nut-tim").disabled = true;
  $("trang-thai").className = "trang-thai";
  $("trang-thai").textContent = "Đang trích đặc trưng và tìm kiếm…";
  $("khung-noi-dung").innerHTML = '<div class="cho"><span class="dang-chay"></span><p>Đang xử lý…</p></div>';

  try {
    const r = await fetch("/api/tim_kiem", { method: "POST", body: du });
    const d = await r.json();
    if (!r.ok) throw new Error(d.loi || "Lỗi máy chủ");
    ketQua = d;
    $("trang-thai").textContent = `Xong. Trích đặc trưng ${so(d.thoi_gian_ms.trich_dac_trung, 0)} ms, tìm kiếm ${so(d.thoi_gian_ms.tim_kiem, 2)} ms.`;
    $("buoc-ds").classList.remove("khoa");
    hienBuoc(0);
    veKetQua();
  } catch (loi) {
    $("trang-thai").className = "trang-thai loi";
    $("trang-thai").textContent = "Lỗi: " + loi.message;
    $("khung-noi-dung").innerHTML = '<div class="cho"><p class="cho-to">Không tìm được</p><p>' + loi.message + "</p></div>";
  }
  capNhatNut();
});

// Bấm vào từng bước bên trái để xem kết quả trung gian
document.querySelectorAll("#buoc-ds li").forEach((li) =>
  li.addEventListener("click", () => { if (ketQua) hienBuoc(Number(li.dataset.buoc)); }));

function hienBuoc(b) {
  document.querySelectorAll("#buoc-ds li").forEach((li) => li.classList.toggle("dang", Number(li.dataset.buoc) === b));
  $("buoc-the").textContent = `Bước ${b} / 3`;
  const ve = [veBuocDauVao, veBuocDacTrung, veBuocCum, veBuocKetQua][b];
  $("khung-noi-dung").innerHTML = ve();
  $("khung-noi-dung").style.animation = "none";
  void $("khung-noi-dung").offsetWidth;            // chạy lại hiệu ứng hiện dần
  $("khung-noi-dung").style.animation = "";
  if (b === 1) ganTabBo();
}

// ---- Bước 0: đầu vào
function veBuocDauVao() {
  const q = ketQua.truy_van;
  return `
    <p class="k-tieu">${q.ten}</p>
    <p class="k-phu">${q.co_trong_csdl
      ? "File này đã có trong CSDL nên được <b>tạm bỏ qua chính nó</b> khi tìm (đóng vai file mới)."
      : "File này không có trong CSDL."}</p>
    <img class="spec" src="${q.spectrogram}" alt="Spectrogram file truy vấn">
    <audio controls src="${q.am_thanh}"></audio>
    <div class="thong-so">
      <div><small>Độ dài</small><b>${so(q.thoi_luong, 2)} s</b></div>
      <div><small>Tần số lấy mẫu gốc</small><b>${soNguyen(q.sr_goc)} Hz</b></div>
      <div><small>Thời gian trích đặc trưng</small><b>${so(ketQua.thoi_gian_ms.trich_dac_trung, 0)} ms</b></div>
    </div>`;
}

// ---- Bước 1: 115 đặc trưng, giá trị gốc và z-score
let boDang = "A";
function veBuocDacTrung() {
  return `
    <p class="k-tieu">${ketQua.dac_trung.length} đặc trưng của file truy vấn</p>
    <p class="k-phu">x là giá trị gốc, μ và σ lấy từ bảng <code>tham_so_chuan_hoa</code>, z = (x − μ) / σ.</p>
    <div class="tab-bo">${["A", "B", "C", "Tất cả"].map((b) =>
      `<button data-bo="${b}" class="${b === boDang ? "dang" : ""}">${b === "Tất cả" ? b : "Bộ " + b}</button>`).join("")}</div>
    <div class="cuon" id="bang-dac-trung">${bangDacTrung()}</div>`;
}
function bangDacTrung() {
  const ds = ketQua.dac_trung.filter((f) => boDang === "Tất cả" || f.ten.startsWith(boDang + "_"));
  return `<table><thead><tr><th>Đặc trưng</th><th>x</th><th>μ</th><th>σ</th><th>z</th></tr></thead><tbody>
    ${ds.map((f) => `<tr><td class="ma">${f.ten}</td><td>${so(f.x)}</td><td>${so(f.tb)}</td><td>${so(f.dlc)}</td><td><b>${so(f.z)}</b></td></tr>`).join("")}
    </tbody></table>`;
}
function ganTabBo() {
  document.querySelectorAll(".tab-bo button").forEach((nut) => nut.addEventListener("click", () => {
    boDang = nut.dataset.bo;
    document.querySelectorAll(".tab-bo button").forEach((n) => n.classList.toggle("dang", n === nut));
    $("bang-dac-trung").innerHTML = bangDacTrung();
  }));
}

// ---- Bước 2: khoảng cách tới các tâm cụm, cụm được chọn
function veBuocCum() {
  const d = ketQua;
  const lonNhat = Math.max(...d.tam_cum.map((c) => c.khoang_cach));
  return `
    <p class="k-tieu">Chọn ${d.nprobe} cụm gần nhất trong ${d.K} cụm</p>
    <p class="k-phu">Cụm được chọn: <b>${d.cum_chon.join(", ")}</b>. Chỉ so sánh với file trong các cụm này.</p>
    <div class="thong-so">
      <div><small>Số file được so sánh</small><b>${d.so_so_sanh}</b></div>
      <div><small>Số phép tính khoảng cách</small><b>${d.K} + ${d.so_so_sanh} = ${d.K + d.so_so_sanh}</b></div>
      <div><small>Vét cạn phải so</small><b>${d.so_vet_can} file</b></div>
    </div>
    <div class="cuon"><table><thead><tr><th>Hạng</th><th>Cụm</th><th>Số file</th><th>Khoảng cách tới tâm</th><th></th></tr></thead><tbody>
      ${d.tam_cum.map((c, i) => `<tr class="${c.duoc_chon ? "chon" : ""}"><td>${i + 1}${c.duoc_chon ? " ✓" : ""}</td>
        <td>${c.ma_cum}</td><td>${c.so_file}</td><td>${so(c.khoang_cach)}</td>
        <td><span class="thanh" style="width:${Math.round((c.khoang_cach / lonNhat) * 120)}px"></span></td></tr>`).join("")}
    </tbody></table></div>`;
}

// ---- Bước 3: 5 kết quả, đặt cạnh vét cạn
function veBuocKetQua() {
  const d = ketQua;
  const hang = (r) => `<td>${r.hang}</td><td class="ma" title="${r.ten_file}">${r.loai.anh}</td><td>${so(r.khoang_cach)}</td><td><b>${so(r.do_tuong_dong)}</b></td>`;
  return `
    <p class="k-tieu">5 file giống nhất</p>
    <p class="k-phu">Xếp giảm dần theo độ tương đồng s = 1 / (1 + d). Trùng với vét cạn: <b>${d.so_trung_vet_can}/5 file</b>.</p>
    <p class="k-phu" style="margin-bottom:8px"><span class="nhan-bo">K-means</span></p>
    <div class="cuon"><table><thead><tr><th>#</th><th>Loài</th><th>d</th><th>s</th></tr></thead>
      <tbody>${d.ket_qua.map((r) => `<tr>${hang(r)}</tr>`).join("")}</tbody></table></div>
    <p class="k-phu" style="margin:18px 0 8px"><span class="nhan-bo">Vét cạn (mốc so sánh)</span></p>
    <div class="cuon"><table><thead><tr><th>#</th><th>Loài</th><th>d</th><th>s</th></tr></thead>
      <tbody>${d.vet_can.map((r) => `<tr>${hang(r)}</tr>`).join("")}</tbody></table></div>
    <p class="k-phu" style="margin-top:16px">Danh sách đầy đủ, kèm spectrogram và nghe thử, nằm ở mục Kết quả bên dưới.</p>`;
}

// ===================== 5. THẺ 5 KẾT QUẢ =====================
function veKetQua() {
  const d = ketQua;
  $("ket-qua").classList.remove("an");
  $("kq-phu").innerHTML = `Truy vấn: <b>${d.truy_van.ten}</b>. So sánh ${d.so_so_sanh} file trong ${d.cum_chon.length} cụm, trùng ${d.so_trung_vet_can}/5 với vét cạn.`;
  $("kq-ds").innerHTML = d.ket_qua.map((r) => `
    <div class="kq">
      <div class="kq-hang">${r.hang}</div>
      <div>
        <div class="kq-ten">${r.loai.anh}</div>
        <div class="kq-viet">${r.loai.viet} · cụm ${r.ma_cum}</div>
        <div class="kq-file">${r.ten_file}</div>
      </div>
      <div>${r.co_file_am_thanh
        ? `<img class="spec" src="${r.spectrogram}" alt="Spectrogram"><audio controls preload="none" src="/am_thanh/file/${r.file_id}"></audio>`
        : '<small>Không thấy file âm thanh trong dataset_wav</small>'}</div>
      <div class="kq-so"><small>Độ tương đồng s</small><b>${so(r.do_tuong_dong)}</b><small>d = ${so(r.khoang_cach)}</small></div>
    </div>`).join("");
}

taiTongQuan();
