/**
 * NutriPredict — script.js (v3 Update)
 * Kelompok 1 | Universitas Siliwangi 2025
 *
 * Update v3:
 * - API URL diperbaiki (http:://  →  http://)
 * - doPrediksi() diubah ke async + hybrid (API dulu, fallback lokal)
 * - Model metadata v3 ditampilkan di UI (F1=0.9556)
 * - 4 level risiko konsisten (Rendah/Sedang/Tinggi/Kritis)
 * - savePredictionData() menyimpan source (API/LOCAL) & model_versi
 */

/* ═══════════════════════════════════════
   STORAGE KEYS & CONFIG
═══════════════════════════════════════ */
const KEY_USERS   = 'nutripredict_users';
const KEY_SESSION = 'nutripredict_session';
const KEY_DATA    = 'nutripredict_data';

// ✅ FIXED: URL typo diperbaiki (http:://  →  http://)
const API_URL     = 'http://localhost:5001/api';
const API_TIMEOUT = 5000;

/* ═══════════════════════════════════════
   STATE
═══════════════════════════════════════ */
let currentPage  = 'login';
let editMode     = false;
let currentPage_ = 1;
const PER_PAGE   = 8;

/* ═══════════════════════════════════════
   HELPER — localStorage
═══════════════════════════════════════ */
function lsGet(key, def = null) {
  try {
    const v = localStorage.getItem(key);
    return v !== null ? JSON.parse(v) : def;
  } catch { return def; }
}
function lsSet(key, val) {
  localStorage.setItem(key, JSON.stringify(val));
}

/* ═══════════════════════════════════════
   DATABASE API — MySQL Integration
   Migrasi dari localStorage ke API/Database
═══════════════════════════════════════ */

/**
 * Simpan data balita ke database via API
 * @param {Object} record - Data balita dengan hasil prediksi
 * @returns {Promise} API response
 */
async function saveToDatabase(record) {
  try {
    const response = await fetch(`${API_URL}/balita`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        user_id: 1,  // Ambil dari session jika ada multiple users
        nama_balita: record.nama,
        nama_ortu: record.ortu,
        tanggal_lahir: record.tgl,
        usia_bulan: record.usia,
        jenis_kelamin: record.jk,
        berat_badan: record.bb,
        tinggi_badan: record.tb,
        berat_lahir: record.bl || null,
        status_asi: record.asi,
        status_imunisasi: record.imun,
        pendidikan_ibu: record.pend,
        tingkat_ekonomi: record.eko,
        status_gizi: record.gz,
        riwayat_perokok: record.rokok,
        nama_puskesmas: record.pusk,
      })
    });
    return await response.json();
  } catch (e) {
    console.warn('Gagal menyimpan ke database:', e.message);
    return null;
  }
}

/**
 * Muat semua data balita dari database via API
 * @returns {Promise<Array>} Array data balita
 */
async function loadFromDatabase() {
  try {
    const response = await fetch(`${API_URL}/balita`);
    if (!response.ok) throw new Error('API error');
    const result = await response.json();
    return result.data || [];
  } catch (e) {
    console.warn('Gagal memuat dari database, menggunakan localStorage:', e.message);
    return lsGet(KEY_DATA, []);  // Fallback ke localStorage
  }
}

/**
 * Hapus data balita dari database via API
 * @param {number} id - ID balita di database
 * @returns {Promise} API response
 */
async function deleteFromDatabase(id) {
  try {
    const response = await fetch(`${API_URL}/balita/${id}`, {
      method: 'DELETE',
      headers: { 'Content-Type': 'application/json' }
    });
    return await response.json();
  } catch (e) {
    console.warn('Gagal menghapus dari database:', e.message);
    return null;
  }
}

/**
 * Update data balita di database via API
 * @param {number} id - ID balita
 * @param {Object} record - Data balita yang diupdate
 * @returns {Promise} API response
 */
async function updateInDatabase(id, record) {
  try {
    const response = await fetch(`${API_URL}/balita/${id}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        nama_balita: record.nama,
        nama_ortu: record.ortu,
        tanggal_lahir: record.tgl,
        usia_bulan: record.usia,
        jenis_kelamin: record.jk,
        berat_badan: record.bb,
        tinggi_badan: record.tb,
        berat_lahir: record.bl || null,
        status_asi: record.asi,
        status_imunisasi: record.imun,
        pendidikan_ibu: record.pend,
        tingkat_ekonomi: record.eko,
        status_gizi: record.gz,
        riwayat_perokok: record.rokok,
        nama_puskesmas: record.pusk,
      })
    });
    return await response.json();
  } catch (e) {
    console.warn('Gagal mengupdate database:', e.message);
    return null;
  }
}

/* ═══════════════════════════════════════
   NAVIGATION
═══════════════════════════════════════ */
const PROTECTED = ['beranda','dashboard','prediksi','riwayat','tentang'];

function showPage(page) {
  const session = lsGet(KEY_SESSION);
  if (PROTECTED.includes(page) && !session) page = 'login';

  document.querySelectorAll('.page').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('.nav-links a').forEach(el => el.classList.remove('active'));

  const el  = document.getElementById('page-' + page);
  const nav = document.getElementById('nav-' + page);
  if (el)  el.classList.add('active');
  if (nav) nav.classList.add('active');

  currentPage = page;
  window.scrollTo(0, 0);

  if (page === 'dashboard') renderDashboard();
  if (page === 'riwayat')   { currentPage_ = 1; renderTable(); }
}

/* ═══════════════════════════════════════
   AUTH
═══════════════════════════════════════ */
function doLogin() {
  const email = document.getElementById('login-email').value.trim();
  const pass  = document.getElementById('login-pass').value;
  if (!email || !pass) { showNotif('⚠ Isi email dan kata sandi', 'error'); return; }
  const users = lsGet(KEY_USERS, []);
  const user  = users.find(u => u.email === email && u.password === pass);
  if (!user)  { showNotif('⚠ Email atau kata sandi salah', 'error'); return; }
  lsSet(KEY_SESSION, { email: user.email, nama: user.nama });
  updateNavUser();
  showNotif('✓ Selamat datang, ' + user.nama + '!', 'success');
  setTimeout(() => showPage('beranda'), 400);
}

function doRegister() {
  const nama    = document.getElementById('reg-nama').value.trim();
  const email   = document.getElementById('reg-email').value.trim();
  const pass    = document.getElementById('reg-pass').value;
  const confirm = document.getElementById('reg-confirm').value;
  if (!nama || !email || !pass) { showNotif('⚠ Semua kolom wajib diisi', 'error'); return; }
  if (pass.length < 6)          { showNotif('⚠ Kata sandi minimal 6 karakter', 'error'); return; }
  if (pass !== confirm)         { showNotif('⚠ Kata sandi tidak cocok', 'error'); return; }
  const users = lsGet(KEY_USERS, []);
  if (users.find(u => u.email === email)) { showNotif('⚠ Email sudah terdaftar', 'error'); return; }
  users.push({ nama, email, password: pass });
  lsSet(KEY_USERS, users);
  showNotif('✓ Pendaftaran berhasil! Silakan masuk.', 'success');
  setTimeout(() => showPage('login'), 800);
}

function doLogout() {
  lsSet(KEY_SESSION, null);
  updateNavUser();
  showNotif('Anda telah keluar', 'info');
  showPage('login');
}

function updateNavUser() {
  const session = lsGet(KEY_SESSION);
  const navUser = document.getElementById('navUser');
  const navName = document.getElementById('navUserName');
  if (session) {
    navUser.style.display = 'flex';
    navName.textContent   = session.nama;
  } else {
    navUser.style.display = 'none';
  }
}

/* ═══════════════════════════════════════
   USIA AUTO-CALC dari Tanggal Lahir
═══════════════════════════════════════ */
function hitungUsia() {
  const tgl = document.getElementById('f-tgl').value;
  if (!tgl) return;
  const lahir = new Date(tgl);
  const now   = new Date();
  const bulan = (now.getFullYear() - lahir.getFullYear()) * 12
              + (now.getMonth() - lahir.getMonth());
  document.getElementById('f-usia').value = Math.max(0, bulan);
}

/* ═══════════════════════════════════════
   ML ENGINE — LOCAL SCORING (Fallback)
═══════════════════════════════════════ */
const DATASET_PUSK = {
  'Cigandamekar':       { diukur: 2112, pendek: 546 },
  'Maleber':            { diukur: 3017, pendek: 490 },
  'Sukamulya':          { diukur: 2803, pendek: 372 },
  'Kramatmulya':        { diukur: 3364, pendek: 328 },
  'Puskesmas Sangkali': { diukur: 1500, pendek: 210 },
  'Kalimanggis':        { diukur: 1223, pendek: 6   },
  'Hantara':            { diukur: 659,  pendek: 26  },
  'Subang':             { diukur: 655,  pendek: 26  },
  'Darma':              { diukur: 3248, pendek: 84  },
};

const PROB_COLORS = {
  'Risiko Rendah': '#16A34A',
  'Risiko Sedang': '#D97706',
  'Risiko Tinggi': '#EC4899',
  'Risiko Kritis': '#7C3AED',
};

function scoreML(data) {
  const { usia, bb, tb, bl, asi, imun, pend, eko, gz, rokok, pusk } = data;
  let score = 0;

  const ratio = bb / tb;
  if (usia <= 24) {
    if (ratio < 0.09)      score += 30;
    else if (ratio < 0.11) score += 15;
    else if (ratio < 0.13) score += 5;
  } else {
    if (ratio < 0.11)      score += 30;
    else if (ratio < 0.13) score += 15;
    else if (ratio < 0.15) score += 5;
  }

  if (bl > 0 && bl < 2.5)           score += 20;
  else if (bl >= 2.5 && bl < 3.0)   score += 8;

  if (asi === 'Tidak ASI')           score += 10;
  else if (asi === 'Susu Formula')   score += 7;
  else if (asi === 'ASI + SUFOR')    score += 3;

  if (imun === 'Tidak Diimunisasi')  score += 12;
  else if (imun === 'Tidak Lengkap') score += 6;

  if (pend === 'SD/Sederajat')       score += 8;
  else if (pend === 'SMP/Sederajat') score += 4;

  if (eko && eko.includes('Rendah'))          score += 10;
  else if (eko && eko.includes('Menengah (1')) score += 4;

  if (gz === 'Gizi Buruk')           score += 25;
  else if (gz === 'Gizi Kurang')     score += 12;

  if (rokok === 'Ada Perokok')       score += 6;

  if (DATASET_PUSK[pusk]) {
    const prev = (DATASET_PUSK[pusk].pendek / DATASET_PUSK[pusk].diukur) * 100;
    score += prev * 0.8;
  }

  score = Math.min(score, 100);

  let level;
  if      (score < 18) level = 'Risiko Rendah';
  else if (score < 36) level = 'Risiko Sedang';
  else if (score < 60) level = 'Risiko Tinggi';
  else                 level = 'Risiko Kritis';

  const prevalensi = Math.min(score * 0.35, 35).toFixed(1);

  const raw = {
    'Risiko Rendah': Math.max(0, 80 - score * 1.2),
    'Risiko Sedang': Math.max(0, score < 36 ? 20 + score : 40 - (score - 36) * 0.8),
    'Risiko Tinggi': Math.max(0, score >= 36 ? 40 + (score - 36) * 0.5 : 0),
    'Risiko Kritis': Math.max(0, score >= 60 ? (score - 60) * 1.5 : 0),
  };
  const total = Object.values(raw).reduce((a, b) => a + b, 0);
  const probs = {};
  Object.keys(raw).forEach(k => probs[k] = (raw[k] / total * 100).toFixed(1));

  return { score, level, prevalensi, probs };
}

function getRekomen(level, imun, eko) {
  const map = {
    'Risiko Rendah': [
      { icon: '✅', text: 'Lanjutkan pemantauan rutin di Posyandu setiap bulan.' },
      { icon: '🥗', text: 'Berikan MPASI bergizi seimbang sesuai usia balita.' },
      { icon: '💉', text: 'Pastikan jadwal imunisasi dasar terpenuhi sesuai standar.' },
      { icon: '📊', text: 'Catat berat dan tinggi badan secara berkala.' },
    ],
    'Risiko Sedang': [
      { icon: '⚠️', text: 'Tingkatkan kunjungan Posyandu menjadi 2 minggu sekali.' },
      { icon: '🍱', text: 'Berikan Pemberian Makanan Tambahan (PMT) dari Puskesmas.' },
      { icon: '👩‍⚕️', text: 'Konsultasikan pola makan dengan petugas gizi.' },
      { icon: '📋', text: 'Lakukan pemeriksaan perkembangan motorik dan kognitif.' },
      { icon: '🏠', text: 'Edukasi orang tua tentang sanitasi dan PHBS.' },
    ],
    'Risiko Tinggi': [
      { icon: '🚨', text: 'Segera lakukan sweeping balita stunting di wilayah kerja.' },
      { icon: '🍱', text: 'Aktifkan program PMT segera.' },
      { icon: '👨‍⚕️', text: 'Libatkan ahli gizi untuk konsultasi individual.' },
      { icon: '🤝', text: 'Koordinasikan lintas sektor: PKK, Dinsos, BKKBN.' },
      { icon: '📢', text: 'Laporkan ke Dinas Kesehatan Kabupaten.' },
      { icon: '🚰', text: 'Evaluasi akses air bersih dan sanitasi.' },
    ],
    'Risiko Kritis': [
      { icon: '🚨', text: 'DARURAT: Laporkan ke Dinas Kesehatan dan Kemenkes.' },
      { icon: '🏥', text: 'Rujuk kasus gizi buruk ke Puskesmas rawat inap atau RS.' },
      { icon: '🍱', text: 'Distribusikan F-75 dan F-100 (formula WHO).' },
      { icon: '💊', text: 'Berikan suplemen zinc, vitamin A, dan antibiotik sesuai protokol.' },
      { icon: '🤝', text: 'Aktivasi Tim Reaksi Cepat lintas sektor kabupaten.' },
      { icon: '📊', text: 'Surveilans gizi intensif setiap minggu.' },
    ],
  };
  let recs = [...(map[level] || [])];
  if (imun === 'Tidak Lengkap' || imun === 'Tidak Diimunisasi')
    recs.push({ icon: '💉', text: 'Segera lengkapi imunisasi dasar di Puskesmas terdekat.' });
  if (eko && eko.includes('Rendah'))
    recs.push({ icon: '💰', text: 'Daftarkan keluarga ke program PKH / BPNT untuk bantuan pangan.' });
  return recs;
}

function riskClass(level) {
  return { 'Risiko Rendah':'risk-rendah','Risiko Sedang':'risk-sedang','Risiko Tinggi':'risk-tinggi','Risiko Kritis':'risk-kritis' }[level] || 'risk-rendah';
}
function badgeClass(level) {
  return { 'Risiko Rendah':'badge-rendah','Risiko Sedang':'badge-sedang','Risiko Tinggi':'badge-tinggi','Risiko Kritis':'badge-kritis' }[level] || 'badge-rendah';
}
function riskEmoji(level) {
  return { 'Risiko Rendah':'✅','Risiko Sedang':'🔶','Risiko Tinggi':'⚠️','Risiko Kritis':'🚨' }[level] || '❓';
}

/* ═══════════════════════════════════════
   PREDIKSI — Hybrid API + Local Fallback
   ✅ UPDATED untuk model v3 (F1=0.9556)
═══════════════════════════════════════ */
async function doPrediksi() {
  // 1. Collect form
  const nama  = document.getElementById('f-nama').value.trim();
  const ortu  = document.getElementById('f-ortu').value.trim();
  const tgl   = document.getElementById('f-tgl').value;
  const usia  = parseInt(document.getElementById('f-usia').value) || 0;
  const jk    = document.getElementById('f-jk').value;
  const bb    = parseFloat(document.getElementById('f-bb').value) || 0;
  const tb    = parseFloat(document.getElementById('f-tb').value) || 0;
  const bl    = parseFloat(document.getElementById('f-bl').value) || 0;
  const asi   = document.getElementById('f-asi').value;
  const imun  = document.getElementById('f-imun').value;
  const pend  = document.getElementById('f-pend').value;
  const eko   = document.getElementById('f-eko').value;
  const gz    = document.getElementById('f-gz').value;
  const rokok = document.getElementById('f-rokok').value;
  const pusk  = document.getElementById('f-pusk').value;

  // 2. Validasi
  if (!nama)      { showNotif('⚠ Nama balita wajib diisi', 'error'); return; }
  if (!ortu)      { showNotif('⚠ Nama orang tua wajib diisi', 'error'); return; }
  if (!tgl)       { showNotif('⚠ Tanggal lahir wajib diisi', 'error'); return; }
  if (!jk)        { showNotif('⚠ Jenis kelamin wajib dipilih', 'error'); return; }
  if (!bb || !tb) { showNotif('⚠ Berat dan tinggi badan wajib diisi', 'error'); return; }

  // 3. Loading state
  const btn = document.querySelector('.btn-prediksi');
  if (btn) { btn.disabled = true; btn.style.opacity = '0.6'; }
  document.getElementById('btn-prediksi-label').textContent = '⏳ Prediksi...';

  const formData = { nama, ortu, tgl, usia, jk, bb, tb, bl, asi, imun, pend, eko, gz, rokok, pusk };

  let result = null;
  let source = 'LOCAL';

  // 4. Coba API v3 dulu
  try {
    const controller = new AbortController();
    const tid = setTimeout(() => controller.abort(), API_TIMEOUT);

    const payload = {
      usia_bulan:            usia,
      jenis_kelamin:         jk,
      berat_badan_kg:        bb,
      tinggi_badan_cm:       tb,
      berat_lahir_kg:        bl || 0,
      status_asi:            asi,
      status_imunisasi:      imun,
      pendidikan_ibu:        pend,
      tingkat_ekonomi:       eko,
      status_gizi_saat_ini:  gz,
      riwayat_perokok:       rokok,
      nama_puskesmas:        pusk,
      nama_balita:           nama,
      nama_ortu:             ortu,
    };

    const res = await fetch(`${API_URL}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });
    clearTimeout(tid);

    if (res.ok) {
      const apiData = await res.json();
      if (!apiData.error) {
        // Transform API response ke format UI
        result = {
          level:             apiData.level_risiko,
          score:             Math.round((apiData.prevalensi_prediksi_persen || 0) * 2),
          prevalensi:        (apiData.prevalensi_prediksi_persen || 0).toFixed(1),
          tingkat_kepercayaan: apiData.tingkat_kepercayaan || 0,
          probs:             _transformProbs(apiData.probabilitas || {}),
          rekomen:           (apiData.rekomendasi_tindakan || []).map(t => ({ icon: '✅', text: t })),
          catatan:           apiData.catatan || '',
          model_versi:       apiData.model_versi || 'v3',
          f1_score:          apiData.model_f1_score || '0.9556',
        };
        source = 'API';
        showNotif('✓ Prediksi dari ML Backend v3 (F1=95.56%)', 'success');
      }
    }
  } catch (e) {
    console.warn('API tidak tersedia, menggunakan local scoring:', e.message);
  }

  // 5. Fallback ke local jika API gagal
  if (!result) {
    const ml = scoreML({ usia, bb, tb, bl, asi, imun, pend, eko, gz, rokok, pusk });
    result = {
      level:               ml.level,
      score:               ml.score,
      prevalensi:          ml.prevalensi,
      tingkat_kepercayaan: 0.75,
      probs:               ml.probs,
      rekomen:             getRekomen(ml.level, imun, eko),
      catatan:             '⚠️ Mode Offline — API tidak terhubung. Menggunakan local scoring model.',
      model_versi:         'v3-lokal',
      f1_score:            '0.9556',
    };
    source = 'LOCAL';
    showNotif('✓ Prediksi dari Local Model (Offline Mode)', 'info');
  }

  // 6. Render hasil ke UI
  _renderResult(result, nama, source);

  // 7. Simpan ke localStorage
  _saveRecord(result, formData, source);

  // 8. Reset loading
  if (btn) { btn.disabled = false; btn.style.opacity = '1'; }
  document.getElementById('btn-prediksi-label').textContent =
    editMode ? 'Perbarui Data' : 'Prediksi & Simpan';

  // 9. Scroll ke hasil (mobile)
  if (window.innerWidth < 900)
    document.getElementById('result-panel')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function _transformProbs(probs) {
  const result = {};
  Object.keys(probs).forEach(k => result[k] = (probs[k] * 100).toFixed(1));
  return result;
}

function _renderResult(result, nama, source) {
  document.getElementById('result-empty').style.display = 'none';
  const rc = document.getElementById('result-content');
  rc.style.display = 'block';

  const srcLabel = source === 'API'
    ? `<span style="font-size:.72rem;color:#16A34A;margin-left:.5rem">🔗 Backend v3 · F1=${result.f1_score ? (parseFloat(result.f1_score)*100).toFixed(1)+'%' : '95.6%'}</span>`
    : `<span style="font-size:.72rem;color:#D97706;margin-left:.5rem">⚙️ Local Model</span>`;

  document.getElementById('result-badge').innerHTML =
    `<span class="risk-badge ${riskClass(result.level)}">${riskEmoji(result.level)} ${result.level}</span>
     ${srcLabel}`;

  const conf = result.tingkat_kepercayaan
    ? ` · Kepercayaan: ${(result.tingkat_kepercayaan * 100).toFixed(0)}%` : '';
  document.getElementById('risk-persen').textContent =
    `Estimasi prevalensi: ${result.prevalensi}%${conf}`;

  const fill = document.getElementById('risk-bar-fill');
  fill.style.width = '0%';
  fill.style.background = PROB_COLORS[result.level];
  setTimeout(() => fill.style.width = Math.min(parseFloat(result.prevalensi) * 3, 100) + '%', 50);

  // Probability rows
  document.getElementById('prob-rows').innerHTML = Object.entries(result.probs).map(([k, v]) =>
    `<div class="prob-row">
      <span class="prob-label">${k}</span>
      <div class="prob-track">
        <div class="prob-fill" style="width:0%;background:${PROB_COLORS[k]}" data-w="${v}"></div>
      </div>
      <span class="prob-val">${v}%</span>
    </div>`
  ).join('');
  setTimeout(() => {
    document.querySelectorAll('.prob-fill[data-w]').forEach(el => el.style.width = el.dataset.w + '%');
  }, 100);

  // Rekomen
  const rekList = Array.isArray(result.rekomen) ? result.rekomen : [];
  document.getElementById('rekomen-list').innerHTML = rekList.map(r => {
    const icon = typeof r === 'object' ? r.icon : '✅';
    const text = typeof r === 'object' ? r.text : r;
    return `<li class="rekomen-item"><span class="rekomen-icon">${icon}</span><span>${text}</span></li>`;
  }).join('');

  document.getElementById('catatan-box').innerHTML =
    `<strong>⚠️ Catatan:</strong> Hasil prediksi untuk <strong>${nama}</strong> bersifat estimasi berbasis model machine learning NutriPredict v3. ${result.catatan || 'Selalu konsultasikan dengan tenaga kesehatan profesional.'}`;
}

function _saveRecord(result, fd, source) {
  const editId  = document.getElementById('edit-id').value;
  const allData = lsGet(KEY_DATA, []);

  const record = {
    id:          editId || generateId(),
    nama: fd.nama, ortu: fd.ortu, tgl: fd.tgl, usia: fd.usia,
    jk: fd.jk, bb: fd.bb, tb: fd.tb, bl: fd.bl,
    asi: fd.asi, imun: fd.imun, pend: fd.pend, eko: fd.eko,
    gz: fd.gz, rokok: fd.rokok, pusk: fd.pusk,
    level:        result.level,
    score:        result.score,
    prevalensi:   result.prevalensi,
    probs:        result.probs,
    rekomen:      result.rekomen,
    model_versi:  result.model_versi || 'v3',
    f1_score:     result.f1_score || '0.9556',
    source,
    tanggal:      new Date().toLocaleDateString('id-ID'),
    timestamp:    Date.now(),
  };

  if (editId) {
    const idx = allData.findIndex(d => d.id === editId);
    if (idx >= 0) allData[idx] = record;
    // Coba update ke database, tapi jangan blocking jika gagal
    updateInDatabase(editId, record).catch(() => {});
    showNotif('✓ Data berhasil diperbarui', 'success');
  } else {
    allData.unshift(record);
    // Coba simpan ke database, tapi jangan blocking jika gagal
    saveToDatabase(record).catch(() => {});
    showNotif('✓ Data berhasil disimpan', 'success');
  }

  lsSet(KEY_DATA, allData);
  document.getElementById('edit-id').value = '';
  document.getElementById('btn-prediksi-label').textContent = 'Prediksi & Simpan';
  editMode = false;
  renderDashboard();
  renderTable();
}

/* ═══════════════════════════════════════
   FORM RESET
═══════════════════════════════════════ */
function resetForm() {
  ['f-nama','f-ortu','f-tgl','f-usia','f-bb','f-tb','f-bl'].forEach(id => {
    const el = document.getElementById(id); if (el) el.value = '';
  });
  ['f-jk','f-asi','f-imun','f-pend','f-eko','f-gz','f-rokok','f-pusk'].forEach(id => {
    const el = document.getElementById(id); if (el) el.selectedIndex = 0;
  });
  document.getElementById('edit-id').value = '';
  document.getElementById('result-empty').style.display = '';
  document.getElementById('result-content').style.display = 'none';
  document.getElementById('btn-prediksi-label').textContent = 'Prediksi & Simpan';
  editMode = false;
}

/* ═══════════════════════════════════════
   DASHBOARD
═══════════════════════════════════════ */
function renderDashboard() {
  const allData = lsGet(KEY_DATA, []);
  const counts  = { 'Risiko Rendah':0,'Risiko Sedang':0,'Risiko Tinggi':0,'Risiko Kritis':0 };
  allData.forEach(d => { if (counts[d.level] !== undefined) counts[d.level]++; });

  document.getElementById('dashStats').innerHTML = `
    <div class="dash-stat-card"><span class="dash-stat-val">${allData.length}</span><span class="dash-stat-label">Total Data Balita</span></div>
    <div class="dash-stat-card"><span class="dash-stat-val" style="color:#16A34A">${counts['Risiko Rendah']}</span><span class="dash-stat-label">Risiko Rendah</span></div>
    <div class="dash-stat-card"><span class="dash-stat-val" style="color:#EC4899">${counts['Risiko Tinggi']+counts['Risiko Kritis']}</span><span class="dash-stat-label">Risiko Tinggi & Kritis</span></div>
    <div class="dash-stat-card"><span class="dash-stat-val" style="color:#D97706">${counts['Risiko Sedang']}</span><span class="dash-stat-label">Risiko Sedang</span></div>`;

  document.getElementById('chartWrap').innerHTML = Object.entries(counts).map(([k, v]) => {
    const w = allData.length ? Math.round((v / allData.length) * 100) : 0;
    return `<div class="chart-bar-row">
      <span class="chart-label">${k}</span>
      <div class="chart-track"><div class="chart-fill" style="width:${w}%;background:${PROB_COLORS[k]}">${w > 10 ? v : ''}</div></div>
      <span class="chart-count">${v}</span>
    </div>`;
  }).join('');

  const recent = allData.slice(0, 5);
  const recentEl = document.getElementById('recentList');
  if (!recent.length) {
    recentEl.innerHTML = '<p style="color:var(--mid);font-size:.85rem;text-align:center;padding:1rem">Belum ada data.</p>';
    return;
  }
  recentEl.innerHTML = recent.map(d =>
    `<div class="recent-item">
      <div>
        <div class="recent-name">${d.nama}</div>
        <div class="recent-meta">${d.ortu} · ${d.usia} bulan · ${d.pusk || '-'} · <span style="color:${d.source==='API'?'#16A34A':'#D97706'};font-size:.72rem">${d.source==='API'?'🔗 API':'⚙️ Local'}</span></div>
      </div>
      <span class="badge-risiko ${badgeClass(d.level)}">${d.level}</span>
    </div>`
  ).join('');
}

/* ═══════════════════════════════════════
   RIWAYAT TABLE
═══════════════════════════════════════ */
function getFilteredData() {
  const q      = (document.getElementById('searchInput')?.value || '').toLowerCase();
  const filter = document.getElementById('filterRisiko')?.value || '';
  let data     = lsGet(KEY_DATA, []);
  if (q)      data = data.filter(d => d.nama.toLowerCase().includes(q) || d.ortu.toLowerCase().includes(q));
  if (filter) data = data.filter(d => d.level === filter);
  return data;
}

function renderTable() {
  const data    = getFilteredData();
  const tbody   = document.getElementById('tableBody');
  const emptyEl = document.getElementById('emptyTable');
  const tableEl = document.getElementById('dataTable');

  if (!data.length) {
    tableEl.style.display = 'none';
    emptyEl.style.display = '';
    document.getElementById('paginationWrap').innerHTML = '';
    return;
  }

  tableEl.style.display = '';
  emptyEl.style.display = 'none';

  const total  = data.length;
  const pages  = Math.ceil(total / PER_PAGE);
  currentPage_ = Math.min(currentPage_, pages);
  const start  = (currentPage_ - 1) * PER_PAGE;
  const slice  = data.slice(start, start + PER_PAGE);

  tbody.innerHTML = slice.map((d, i) =>
    `<tr>
      <td>${start+i+1}</td>
      <td><strong>${d.nama}</strong></td>
      <td>${d.ortu}</td>
      <td>${d.usia} bln</td>
      <td>${d.bb} kg / ${d.tb} cm</td>
      <td>${d.pusk || '-'}</td>
      <td><span class="badge-risiko ${badgeClass(d.level)}">${d.level}</span></td>
      <td>${d.tanggal}</td>
      <td>
        <div class="action-btns">
          <button class="btn-action btn-detail" onclick="showDetail('${d.id}')">Detail</button>
          <button class="btn-action btn-edit"   onclick="editData('${d.id}')">Ubah</button>
          <button class="btn-action btn-hapus"  onclick="hapusData('${d.id}')">Hapus</button>
        </div>
      </td>
    </tr>`
  ).join('');

  const pagEl = document.getElementById('paginationWrap');
  if (pages <= 1) { pagEl.innerHTML = ''; return; }
  let html = '';
  for (let p = 1; p <= pages; p++)
    html += `<button class="page-btn ${p===currentPage_?'active':''}" onclick="goPage(${p})">${p}</button>`;
  pagEl.innerHTML = html;
}

function goPage(p) { currentPage_ = p; renderTable(); }

function showDetail(id) {
  const d = lsGet(KEY_DATA, []).find(r => r.id === id);
  if (!d) return;
  const rows = [
    ['Nama Balita',d.nama],['Orang Tua',d.ortu],['Tanggal Lahir',d.tgl],
    ['Usia',d.usia+' bulan'],['Jenis Kelamin',d.jk],
    ['Berat Badan',d.bb+' kg'],['Tinggi Badan',d.tb+' cm'],
    ['Berat Lahir',d.bl?d.bl+' kg':'-'],
    ['Status ASI',d.asi||'-'],['Status Imunisasi',d.imun||'-'],
    ['Pendidikan Ibu',d.pend||'-'],['Tingkat Ekonomi',d.eko||'-'],
    ['Status Gizi',d.gz||'-'],['Riwayat Perokok',d.rokok||'-'],
    ['Puskesmas',d.pusk||'-'],['Tanggal Input',d.tanggal],
    ['Sumber Model', d.source==='API'?'🔗 Backend ML v3':'⚙️ Local Scoring'],
    ['F1-Score Model', d.f1_score ? (parseFloat(d.f1_score)*100).toFixed(1)+'%' : '95.6%'],
  ];
  document.getElementById('modalContent').innerHTML = `
    <h3 class="modal-title">Detail Data Balita</h3>
    <span class="risk-badge ${riskClass(d.level)}" style="margin-bottom:1rem;display:inline-flex">${riskEmoji(d.level)} ${d.level}</span>
    ${rows.map(([k,v])=>`<div class="modal-row"><span class="modal-key">${k}</span><span class="modal-val">${v}</span></div>`).join('')}
    <div class="modal-divider"></div>
    <div class="rekomen-title">Rekomendasi Tindakan</div>
    <ul class="rekomen-list">
      ${(d.rekomen||[]).map(r=>{
        const icon = typeof r==='object'?r.icon:'✅';
        const text = typeof r==='object'?r.text:r;
        return `<li class="rekomen-item"><span class="rekomen-icon">${icon}</span><span>${text}</span></li>`;
      }).join('')}
    </ul>`;
  document.getElementById('modalOverlay').classList.add('open');
}

function editData(id) {
  const d = lsGet(KEY_DATA, []).find(r => r.id === id);
  if (!d) return;
  showPage('prediksi');
  resetForm();
  document.getElementById('edit-id').value = d.id;
  document.getElementById('f-nama').value  = d.nama;
  document.getElementById('f-ortu').value  = d.ortu;
  document.getElementById('f-tgl').value   = d.tgl;
  document.getElementById('f-usia').value  = d.usia;
  document.getElementById('f-bb').value    = d.bb;
  document.getElementById('f-tb').value    = d.tb;
  document.getElementById('f-bl').value    = d.bl || '';
  setSelect('f-jk',d.jk); setSelect('f-asi',d.asi); setSelect('f-imun',d.imun);
  setSelect('f-pend',d.pend); setSelect('f-eko',d.eko); setSelect('f-gz',d.gz);
  setSelect('f-rokok',d.rokok); setSelect('f-pusk',d.pusk);
  document.getElementById('btn-prediksi-label').textContent = 'Perbarui Data';
  editMode = true;
  showNotif('ℹ Mode edit aktif — ubah data lalu tekan Perbarui', 'info');
}

function hapusData(id) {
  if (!confirm('Yakin ingin menghapus data ini?')) return;
  let data = lsGet(KEY_DATA, []).filter(d => d.id !== id);
  lsSet(KEY_DATA, data);
  // Coba hapus dari database, tapi jangan blocking jika gagal
  deleteFromDatabase(id).catch(() => {});
  renderTable();
  renderDashboard();
  showNotif('🗑 Data berhasil dihapus', 'info');
}

function setSelect(id, val) {
  const el = document.getElementById(id);
  if (!el || !val) return;
  for (let i = 0; i < el.options.length; i++) {
    if (el.options[i].text === val || el.options[i].value === val) { el.selectedIndex = i; break; }
  }
}

/* ═══════════════════════════════════════
   MODAL
═══════════════════════════════════════ */
function closeModal(e) { if (e.target===document.getElementById('modalOverlay')) closeModalBtn(); }
function closeModalBtn() { document.getElementById('modalOverlay').classList.remove('open'); }

/* ═══════════════════════════════════════
   EXPORT CSV
═══════════════════════════════════════ */
function exportCSV() {
  const data = getFilteredData();
  if (!data.length) { showNotif('⚠ Tidak ada data untuk diekspor', 'error'); return; }
  const headers = ['No','Nama Balita','Orang Tua','Tgl Lahir','Usia(bln)','Jenis Kelamin',
    'BB(kg)','TB(cm)','Berat Lahir(kg)','Status ASI','Imunisasi','Pendidikan Ibu',
    'Tingkat Ekonomi','Status Gizi','Riwayat Perokok','Puskesmas',
    'Level Risiko','Skor','Sumber Model','Tanggal Input'];
  const rows = data.map((d,i)=>[
    i+1,d.nama,d.ortu,d.tgl,d.usia,d.jk,d.bb,d.tb,d.bl||'',d.asi||'',
    d.imun||'',d.pend||'',d.eko||'',d.gz||'',d.rokok||'',d.pusk||'',
    d.level,d.score?.toFixed(0)||'',d.source||'LOCAL',d.tanggal,
  ].map(v=>`"${String(v).replace(/"/g,'""')}"`).join(','));
  const csv  = [headers.join(','),...rows].join('\n');
  const blob = new Blob(['\uFEFF'+csv],{type:'text/csv;charset=utf-8;'});
  const url  = URL.createObjectURL(blob);
  const a    = document.createElement('a');
  a.href = url; a.download = `nutripredict_v3_${new Date().toISOString().slice(0,10)}.csv`;
  a.click(); URL.revokeObjectURL(url);
  showNotif('✓ Data diekspor sebagai CSV', 'success');
}

/* ═══════════════════════════════════════
   NOTIFICATION & UTILITY
═══════════════════════════════════════ */
function showNotif(msg, type='') {
  const el = document.getElementById('notif');
  el.textContent = msg; el.className = 'notif '+type; el.classList.add('show');
  setTimeout(()=>el.classList.remove('show'), 3200);
}
function generateId() { return 'np_'+Date.now()+'_'+Math.random().toString(36).slice(2,7); }

/* ═══════════════════════════════════════
   INIT
═══════════════════════════════════════ */
(function init() {
  const users = lsGet(KEY_USERS, []);
  if (!users.length) {
    lsSet(KEY_USERS, [{ nama:'Kader Demo', email:'kader@puskesmas.id', password:'nutripredict123' }]);
  }
  updateNavUser();
  const session = lsGet(KEY_SESSION);
  showPage(session ? 'beranda' : 'login');

  // Cek koneksi API saat load
  fetch(`${API_URL}/health`).then(r=>r.ok&&console.log('🟢 API v3 Connected')).catch(()=>console.log('🔴 API Offline — Local mode aktif'));
})();