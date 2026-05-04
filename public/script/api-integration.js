/**
 * NutriPredict — API Integration Module
 * 
 * File ini menghubungkan frontend dengan backend Flask ML API
 * Ganti fungsi doPrediksi() dengan versi ini di script.js
 */

// ═══════════════════════════════════════
// CONFIG
// ═══════════════════════════════════════

// 🔧 Ubah sesuai environment
const API_CONFIG = {
  DEV: 'http://localhost:5001/api',      // Development
  PROD: 'https://api.nutripredict.com/api', // Production (jika deploy)
  CURRENT: 'http://localhost:5001/api'   // Gunakan ini sesuai kebutuhan
};

const API_URL = API_CONFIG.CURRENT;
const API_TIMEOUT = 5000; // 5 detik


// ═══════════════════════════════════════
// MAIN FUNCTION — doPrediksi (API Version)
// ═══════════════════════════════════════

/**
 * Hybrid prediction: Coba API dulu, fallback ke local scoring
 */
async function doPrediksi() {
  // 1️⃣ Collect form data
  const formData = collectFormData();
  
  if (!formData) return; // Validation failed

  // 2️⃣ Show loading state
  setLoadingState(true);

  try {
    // 3️⃣ Try API prediction first
    const result = await predictFromAPI(formData);
    
    if (result) {
      // ✅ Success from API
      renderPredictionUI(result, formData.nama);
      savePredictionData(result, formData);
      showNotif('✓ Prediksi dari ML Backend berhasil!', 'success');
      return;
    }
  } catch (apiError) {
    console.warn('⚠️ API Error, fallback ke local scoring:', apiError);
  }

  // 4️⃣ Fallback: Local scoring
  const localResult = predictFromLocal(formData);
  renderPredictionUI(localResult, formData.nama);
  savePredictionData(localResult, formData);
  showNotif('✓ Prediksi dari Local Model (Offline Mode)', 'info');

  setLoadingState(false);
}


// ═══════════════════════════════════════
// 1. COLLECT FORM DATA
// ═══════════════════════════════════════

function collectFormData() {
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

  // Validation
  if (!nama)     { showNotif('⚠ Nama balita wajib diisi', 'error'); return null; }
  if (!ortu)     { showNotif('⚠ Nama orang tua wajib diisi', 'error'); return null; }
  if (!tgl)      { showNotif('⚠ Tanggal lahir wajib diisi', 'error'); return null; }
  if (!jk)       { showNotif('⚠ Jenis kelamin wajib dipilih', 'error'); return null; }
  if (!bb || !tb){ showNotif('⚠ Berat dan tinggi badan wajib diisi', 'error'); return null; }

  return {
    nama, ortu, tgl, usia, jk, bb, tb, bl,
    asi, imun, pend, eko, gz, rokok, pusk
  };
}


// ═══════════════════════════════════════
// 2. PREDICT FROM API (Backend ML)
// ═══════════════════════════════════════

/**
 * Call Flask backend API untuk prediksi
 * @returns {Promise<Object|null>} Result object atau null jika error
 */
async function predictFromAPI(formData) {
  try {
    // Build request payload
    const payload = {
      nama_balita: formData.nama,
      nama_ortu: formData.ortu,
      usia_bulan: formData.usia,
      jenis_kelamin: formData.jk,
      berat_badan: formData.bb,
      tinggi_badan: formData.tb,
      berat_lahir: formData.bl || 0,
      status_asi: formData.asi,
      status_imunisasi: formData.imun,
      pendidikan_ibu: formData.pend,
      tingkat_ekonomi: formData.eko,
      status_gizi_saat_ini: formData.gz,
      riwayat_perokok: formData.rokok,
      nama_puskesmas: formData.pusk
    };

    console.log('🔗 Calling API:', API_URL + '/predict');
    console.log('📦 Payload:', payload);

    // Fetch with timeout
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), API_TIMEOUT);

    const response = await fetch(`${API_URL}/predict`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(payload),
      signal: controller.signal
    });

    clearTimeout(timeoutId);

    // Check response status
    if (!response.ok) {
      console.error(`❌ API Error: ${response.status} ${response.statusText}`);
      return null;
    }

    // Parse response
    const apiResult = await response.json();

    if (apiResult.error) {
      console.error('❌ API returned error:', apiResult.error);
      return null;
    }

    console.log('✅ API Success:', apiResult);
    
    // Transform API response to UI format
    return transformAPIResponse(apiResult, formData);

  } catch (error) {
    if (error.name === 'AbortError') {
      console.error('⏱️ API Timeout after ' + API_TIMEOUT + 'ms');
    } else {
      console.error('❌ API Error:', error);
    }
    return null;
  }
}

/**
 * Transform backend API response ke format yang dimengerti UI
 */
function transformAPIResponse(apiResult, formData) {
  return {
    source: 'API',
    nama_balita: formData.nama,
    level: apiResult.level_risiko || 'Tidak Diketahui',
    level_risiko: apiResult.level_risiko,
    score: Math.round(apiResult.prevalensi_prediksi_persen * 2), // Estimate score
    prevalensi: apiResult.prevalensi_prediksi_persen.toFixed(1),
    prevalensi_prediksi_persen: apiResult.prevalensi_prediksi_persen,
    tingkat_kepercayaan: apiResult.tingkat_kepercayaan,
    probs: transformProbs(apiResult.probabilitas),
    rekomendasi: apiResult.rekomendasi_tindakan || [],
    rekomendasi_tindakan: apiResult.rekomendasi_tindakan || [],
    catatan: apiResult.catatan || 'Hasil prediksi dari ML Backend'
  };
}

function transformProbs(probs) {
  const result = {};
  Object.keys(probs).forEach(key => {
    result[key] = (probs[key] * 100).toFixed(1);
  });
  return result;
}


// ═══════════════════════════════════════
// 3. PREDICT FROM LOCAL (Fallback)
// ═══════════════════════════════════════

/**
 * Local scoring jika API tidak tersedia
 * (Gunakan kode scoreML() yang sudah ada)
 */
function predictFromLocal(formData) {
  const { usia, bb, tb, bl, asi, imun, pend, eko, gz, rokok, pusk } = formData;
  
  // Panggil fungsi scoreML yang sudah ada
  const result = scoreML({ usia, bb, tb, bl, asi, imun, pend, eko, gz, rokok, pusk });
  
  return {
    source: 'LOCAL',
    nama_balita: formData.nama,
    level: result.level,
    level_risiko: result.level,
    score: result.score,
    prevalensi: result.prevalensi,
    prevalensi_prediksi_persen: result.prevalensi,
    tingkat_kepercayaan: 0.75, // Default confidence
    probs: result.probs,
    rekomendasi: getRekomen(result.level, imun, eko).map(r => r.text),
    rekomendasi_tindakan: getRekomen(result.level, imun, eko).map(r => r.text),
    catatan: '⚠️ Mode Offline: Menggunakan local scoring model'
  };
}


// ═══════════════════════════════════════
// 4. RENDER PREDICTION UI
// ═══════════════════════════════════════

function renderPredictionUI(result, nama) {
  // Hide empty state
  document.getElementById('result-empty').style.display = 'none';
  const rc = document.getElementById('result-content');
  rc.style.display = 'block';

  const level = result.level_risiko || result.level;
  const emoji = {
    'Risiko Rendah': '✅',
    'Risiko Sedang': '🔶',
    'Risiko Tinggi': '⚠️',
    'Risiko Kritis': '🚨'
  }[level] || '❓';

  const source = result.source === 'API' ? '🔗 Backend' : '⚙️ Local';

  // Badge
  document.getElementById('result-badge').innerHTML =
    `<span class="risk-badge ${riskClass(level)}">${emoji} ${level}</span>
     <span style="font-size:.75rem;color:var(--mid);margin-left:.5rem">${source}</span>`;

  // Risk bar
  const fill = document.getElementById('risk-bar-fill');
  fill.style.width = '0%';
  fill.style.background = PROB_COLORS[level];
  setTimeout(() => fill.style.width = Math.min(parseFloat(result.prevalensi) * 3, 100) + '%', 50);

  document.getElementById('risk-persen').textContent = 
    `Estimasi prevalensi: ${result.prevalensi}% (Kepercayaan: ${(result.tingkat_kepercayaan * 100).toFixed(0)}%)`;

  // Probabilities
  document.getElementById('prob-rows').innerHTML = Object.entries(result.probs || {}).map(([k, v]) =>
    `<div class="prob-row">
      <span class="prob-label">${k}</span>
      <div class="prob-track"><div class="prob-fill" style="width:0%;background:${PROB_COLORS[k]}" data-w="${v}"></div></div>
      <span class="prob-val">${v}%</span>
    </div>`
  ).join('');
  
  setTimeout(() => {
    document.querySelectorAll('.prob-fill[data-w]').forEach(el => {
      el.style.width = el.dataset.w + '%';
    });
  }, 100);

  // Recommendations
  document.getElementById('rekomen-list').innerHTML = 
    (result.rekomendasi_tindakan || result.rekomendasi || [])
      .map((r, i) => {
        const text = typeof r === 'string' ? r : r.text;
        const icon = ['✅', '🔶', '⚠️', '🚨'][i % 4];
        return `<li class="rekomen-item"><span class="rekomen-icon">${icon}</span><span>${text}</span></li>`;
      })
      .join('');

  // Notes
  document.getElementById('catatan-box').innerHTML =
    `<strong>⚠️ Catatan:</strong> Hasil prediksi untuk <strong>${nama}</strong> bersifat estimasi berbasis model machine learning. ${result.catatan || 'Selalu konsultasikan dengan tenaga kesehatan profesional.'}`;

  // Scroll to result
  if (window.innerWidth < 900) {
    document.getElementById('result-panel').scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
}


// ═══════════════════════════════════════
// 5. SAVE PREDICTION DATA
// ═══════════════════════════════════════

function savePredictionData(result, formData) {
  const editId = document.getElementById('edit-id').value;
  const allData = lsGet(KEY_DATA, []);

  const record = {
    id: editId || generateId(),
    nama: formData.nama,
    ortu: formData.ortu,
    tgl: formData.tgl,
    usia: formData.usia,
    jk: formData.jk,
    bb: formData.bb,
    tb: formData.tb,
    bl: formData.bl,
    asi: formData.asi,
    imun: formData.imun,
    pend: formData.pend,
    eko: formData.eko,
    gz: formData.gz,
    rokok: formData.rokok,
    pusk: formData.pusk,
    level: result.level_risiko || result.level,
    score: result.score,
    prevalensi: result.prevalensi,
    probs: result.probs,
    rekomen: result.rekomendasi_tindakan || result.rekomendasi,
    tanggal: new Date().toLocaleDateString('id-ID'),
    timestamp: Date.now(),
    source: result.source // Track mana: API atau LOCAL
  };

  if (editId) {
    const idx = allData.findIndex(d => d.id === editId);
    if (idx >= 0) allData[idx] = record;
  } else {
    allData.unshift(record);
  }

  lsSet(KEY_DATA, allData);

  // Reset UI
  document.getElementById('edit-id').value = '';
  document.getElementById('btn-prediksi-label').textContent = 'Prediksi & Simpan';
  editMode = false;

  // Update views
  renderDashboard();
  renderTable();
}


// ═══════════════════════════════════════
// 6. UI HELPERS
// ═══════════════════════════════════════

function setLoadingState(loading) {
  const btn = document.querySelector('.btn-prediksi');
  if (loading) {
    btn.disabled = true;
    btn.style.opacity = '0.6';
    document.getElementById('btn-prediksi-label').textContent = '⏳ Prediksi...';
  } else {
    btn.disabled = false;
    btn.style.opacity = '1';
    document.getElementById('btn-prediksi-label').textContent = 'Prediksi & Simpan';
  }
}


// ═══════════════════════════════════════
// 7. BONUS: CHECK API HEALTH
// ═══════════════════════════════════════

async function checkAPIHealth() {
  try {
    const response = await fetch(`${API_URL}/health`, {
      method: 'GET'
    });
    
    if (response.ok) {
      const data = await response.json();
      console.log('✅ API Status:', data);
      return true;
    }
  } catch (error) {
    console.warn('❌ API Unreachable:', error.message);
  }
  return false;
}

// Check API on page load
document.addEventListener('DOMContentLoaded', async () => {
  const isHealthy = await checkAPIHealth();
  if (isHealthy) {
    console.log('🟢 API Connected - Using backend predictions');
  } else {
    console.log('🔴 API Disconnected - Will use local fallback');
  }
});
