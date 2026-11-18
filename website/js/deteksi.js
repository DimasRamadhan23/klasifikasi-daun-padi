// Halaman Deteksi: memuat model TensorFlow.js dan menjalankan prediksi di browser.
// Model dibuat oleh tools/konversi_model.py dan diletakkan di folder model/.
// Model menerima piksel 0-255 ukuran 224x224 (preprocess_input sudah di dalam model)
// dan mengeluarkan "probabilities" serta "gradcam".
(() => {
  const MODEL_URL = "model/model.json";
  const META_URL = "model/metadata.json";
  const IMG_SIZE = 224;
  const LOW_CONFIDENCE = 0.7;
  const MAX_BYTES = 10 * 1024 * 1024;
  const ALLOWED = ["image/jpeg", "image/png"];

  const $ = (id) => document.getElementById(id);
  const input = $("file-input");
  const dropzone = $("dropzone");
  const preview = $("preview");
  const dzEmpty = $("dz-empty");
  const btnAnalyze = $("btn-analyze");
  const btnReset = $("btn-reset");
  const errorEl = $("error");
  const resultSec = $("hasil");
  const banner = $("model-banner");

  let model = null;
  let modelPromise = null; // selesai saat model siap (atau gagal → null)
  let modelFailed = false;
  let classes = [];
  let file = null;
  let previewUrl = null;

  const pct = (p) =>
    (p * 100).toLocaleString("id-ID", { minimumFractionDigits: 1, maximumFractionDigits: 1 }) + "%";
  const esc = (s) =>
    String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

  function showError(msg) {
    errorEl.textContent = msg;
    errorEl.hidden = !msg;
  }
  function showBanner(html) {
    banner.innerHTML = html;
    banner.hidden = false;
  }
  function updateButtons() {
    btnAnalyze.disabled = !file || modelFailed;
    btnReset.disabled = !file;
  }

  // ---------------------------------------------------------------- model
  // File model (byte-identik, tanpa diubah) disimpan di Cache Storage browser,
  // sehingga hanya kunjungan pertama yang mengunduh ~92 MB. Nama cache memakai
  // "versi" dari metadata.json: jika model diganti, cache lama dibuang otomatis.
  const CACHE_PREFIX = "model-padi-";

  async function makeCachedFetch(versi) {
    let cache = null;
    try {
      if (versi && "caches" in window) {
        const name = CACHE_PREFIX + versi;
        for (const key of await caches.keys()) {
          if (key.startsWith(CACHE_PREFIX) && key !== name) await caches.delete(key);
        }
        cache = await caches.open(name);
      }
    } catch {
      cache = null; // mis. mode privat atau penyimpanan diblokir: unduh biasa
    }
    return async (url, init) => {
      if (cache) {
        try {
          const hit = await cache.match(url);
          if (hit) return hit;
        } catch {}
      }
      const res = await fetch(url, init);
      if (cache && res.ok) cache.put(url, res.clone()).catch(() => {});
      return res;
    };
  }

  // Model dimuat diam-diam di latar belakang; tidak ada indikator di layar
  // kecuali jika gagal.
  async function loadModel() {
    if (location.protocol === "file:") {
      modelFailed = true;
      showBanner(
        "<p><b>Halaman dibuka langsung sebagai file.</b> Browser memblokir pemuatan model dari <code>file://</code>.</p>" +
          "<p>Jalankan lewat server lokal, misalnya klik kanan <code>index.html</code> → <b>Open with Live Server</b>, " +
          "atau jalankan <code>python3 -m http.server</code> di folder <code>website/</code> lalu buka " +
          "<code>http://localhost:8000</code>.</p>"
      );
      updateButtons();
      return null;
    }
    if (!window.tf) {
      modelFailed = true;
      showBanner("<p>Pustaka TensorFlow.js tidak dapat diunduh. Periksa koneksi internet lalu muat ulang halaman.</p>");
      updateButtons();
      return null;
    }
    try {
      // metadata.json kecil dan selalu dicek ulang agar versi model terbaru terdeteksi.
      const meta = await fetch(META_URL, { cache: "no-cache" }).then((r) => {
        if (!r.ok) throw new Error("metadata");
        return r.json();
      });
      classes = meta.classes;
      const fetchFunc = await makeCachedFetch(meta.versi);
      model = await tf.loadGraphModel(MODEL_URL, { fetchFunc });
      // Pemanasan agar prediksi pertama tidak lambat.
      tf.tidy(() => model.execute({ citra: tf.zeros([1, IMG_SIZE, IMG_SIZE, 3]) }, ["probabilities"]));
    } catch (err) {
      console.error(err);
      model = null;
      modelFailed = true;
      showBanner(
        "<p><b>File model tidak ditemukan di folder <code>model/</code>.</b></p>" +
          "<p>Konversi model hasil notebook dengan <code>tools/konversi_model.py</code> " +
          "(lihat README.md bagian “Cara menyiapkan model”).</p>"
      );
    }
    updateButtons();
    return model;
  }

  // ---------------------------------------------------------------- input
  function setFile(f) {
    showError("");
    if (!f) return;
    if (!ALLOWED.includes(f.type)) return showError("Format tidak didukung. Gunakan JPG, JPEG, atau PNG.");
    if (f.size > MAX_BYTES) return showError("Ukuran file melebihi 10 MB.");
    file = f;
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = URL.createObjectURL(f);
    preview.src = previewUrl;
    preview.hidden = false;
    dzEmpty.hidden = true;
    updateButtons();
  }

  function reset() {
    file = null;
    input.value = "";
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = null;
    preview.hidden = true;
    preview.removeAttribute("src");
    dzEmpty.hidden = false;
    resultSec.hidden = true;
    showError("");
    updateButtons();
  }

  input.addEventListener("change", () => setFile(input.files[0]));
  btnReset.addEventListener("click", reset);
  ["dragenter", "dragover"].forEach((ev) =>
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.add("drag");
    })
  );
  ["dragleave", "drop"].forEach((ev) =>
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.remove("drag");
    })
  );
  dropzone.addEventListener("drop", (e) => setFile(e.dataTransfer.files[0]));
  window.addEventListener("paste", (e) => {
    const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
    if (item) setFile(item.getAsFile());
  });

  // ---------------------------------------------------------------- prediksi
  // Colormap "jet" seperti matplotlib, x di [0, 1].
  function jet(x) {
    const ch = (o) => tf.clipByValue(tf.sub(1.5, tf.abs(tf.sub(tf.mul(x, 4), o))), 0, 1);
    return tf.stack([ch(3), ch(2), ch(1)], -1);
  }

  async function analyze() {
    if (!file) return;
    showError("");
    btnAnalyze.classList.add("loading");
    btnAnalyze.disabled = true;
    const label = btnAnalyze.querySelector(".btn-label");
    if (!model) {
      // Pengguna menekan Analisis sebelum model selesai diunduh: tunggu dulu.
      label.textContent = "Menyiapkan…";
      await modelPromise;
      if (!model) {
        showError("Model gagal dimuat. Muat ulang halaman lalu coba lagi.");
        finish();
        return;
      }
    }
    label.textContent = "Menganalisis…";
    const t0 = performance.now();

    let bitmap;
    try {
      // Baca piksel apa adanya (tanpa konversi profil warna), sama seperti
      // tf.io.decode_image di notebook.
      bitmap = await createImageBitmap(file, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
    } catch {
      showError("File tidak dapat dibaca sebagai gambar.");
      finish();
      return;
    }

    try {
      // Sama dengan notebook: decode 3 kanal → resize bilinear 224x224 (tanpa menjaga rasio).
      const resized = tf.tidy(() =>
        tf.image.resizeBilinear(tf.browser.fromPixels(bitmap).toFloat(), [IMG_SIZE, IMG_SIZE], false, true)
      );
      bitmap.close();

      const [probT, camT] = model.execute({ citra: resized.expandDims(0) }, ["probabilities", "gradcam"]);
      const probs = Array.from(await probT.data());

      const imgU8 = tf.tidy(() => resized.clipByValue(0, 255).round().div(255));
      const overlay = tf.tidy(() => {
        const cam = camT.squeeze([0, 3]);
        return tf.add(tf.mul(imgU8, 0.55), tf.mul(jet(cam), 0.45)).clipByValue(0, 1);
      });
      await tf.browser.toPixels(imgU8, $("cv-input"));
      await tf.browser.toPixels(overlay, $("cv-cam"));
      tf.dispose([resized, probT, camT, imgU8, overlay]);

      render(probs, Math.round(performance.now() - t0));
    } catch (err) {
      console.error(err);
      showError("Terjadi kesalahan saat memproses gambar: " + err.message);
    }
    finish();
  }

  function finish() {
    btnAnalyze.classList.remove("loading");
    btnAnalyze.querySelector(".btn-label").textContent = "Analisis";
    updateButtons();
  }

  btnAnalyze.addEventListener("click", analyze);

  // ---------------------------------------------------------------- tampilan hasil
  function render(probs, ms) {
    const ranked = classes
      .map((c, i) => ({ key: c, p: probs[i], info: window.DATA_PENYAKIT[c] || { nama: c } }))
      .sort((a, b) => b.p - a.p);
    const top = ranked[0];
    const info = top.info;

    $("res-label").textContent = info.nama;
    $("res-latin").textContent = info.latin || "";
    $("res-conf").textContent = pct(top.p);
    $("low-conf").hidden = top.p >= LOW_CONFIDENCE;
    $("res-time").textContent = `Diproses di perangkat Anda dalam ${ms} ms`;

    $("res-probs").innerHTML = ranked
      .map(
        (r, i) => `
      <div class="prob${i === 0 ? " top" : ""}">
        <div class="prob-row"><span>${esc(r.info.nama)} <code>${esc(r.key)}</code></span><span>${pct(r.p)}</span></div>
        <div class="bar"><i data-w="${(r.p * 100).toFixed(2)}"></i></div>
      </div>`
      )
      .join("");

    const list = (items = []) => items.map((s) => `<li>${esc(s)}</li>`).join("");
    $("res-info").innerHTML = `
      <h3>Tentang ${esc(info.nama)} ${info.jenis ? `<span class="tag">${esc(info.jenis)}</span>` : ""}</h3>
      <p class="muted">${esc(info.ringkasan || "")}</p>
      <div class="info-cols">
        <div><h4>Gejala yang perlu dicocokkan</h4><ul>${list(info.gejala)}</ul></div>
        <div><h4>Penanganan umum</h4><ul>${list(info.penanganan)}</ul></div>
      </div>
      <p class="muted small" style="margin:14px 0 0">Cocokkan gejala dengan kondisi tanaman di lapangan.
        <a href="penyakit.html#${encodeURIComponent(top.key)}">Baca selengkapnya →</a></p>`;

    resultSec.hidden = false;
    requestAnimationFrame(() => {
      document.querySelectorAll("#res-probs .bar > i").forEach((el) => (el.style.width = el.dataset.w + "%"));
    });
    resultSec.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  modelPromise = loadModel();
})();
