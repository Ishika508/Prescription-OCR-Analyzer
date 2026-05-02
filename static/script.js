/* ════════════════════════════════════════════════
   MediScan AI — script.js
   Full frontend logic: upload, scan, render
════════════════════════════════════════════════ */

'use strict';

// ── DOM refs ──────────────────────────────────────
const dropZone       = document.getElementById('dropZone');
const fileInput      = document.getElementById('fileInput');
const browseBtn      = document.getElementById('browseBtn');
const previewArea    = document.getElementById('previewArea');
const previewImg     = document.getElementById('previewImg');
const fileMeta       = document.getElementById('fileMeta');
const clearBtn       = document.getElementById('clearBtn');
const scanBtn        = document.getElementById('scanBtn');
const processingCard = document.getElementById('processingCard');
const errorCard      = document.getElementById('errorCard');
const errorMsg       = document.getElementById('errorMsg');
const dismissError   = document.getElementById('dismissError');
const resultsSection = document.getElementById('resultsSection');

// Result elements
const rawHeader      = document.getElementById('rawHeader');
const rawMedicine    = document.getElementById('rawMedicine');
const rawNotes       = document.getElementById('rawNotes');
const correctedText  = document.getElementById('correctedText');
const medicineList   = document.getElementById('medicineList');
const dosageList     = document.getElementById('dosageList');
const highlightBox   = document.getElementById('highlightBox');
const uncertainBox   = document.getElementById('uncertainBox');
const uncertainLabel = document.getElementById('uncertainLabel');
const uncertainTags  = document.getElementById('uncertainTags');
const comparisonBody = document.getElementById('comparisonBody');
const accuracyValue  = document.getElementById('accuracyValue');
const accuracyDesc   = document.getElementById('accuracyDesc');
const accConfidence  = document.getElementById('accConfidence');
const accMatchRate   = document.getElementById('accMatchRate');
const ringArc        = document.getElementById('ringArc');
const statHeader     = document.getElementById('statHeader');
const statMedicine   = document.getElementById('statMedicine');
const statNotes      = document.getElementById('statNotes');

let currentFile = null;

// ── Step animation state ──────────────────────────
let stepInterval = null;

function startStepAnimation() {
  const steps = document.querySelectorAll('.step');
  steps.forEach(s => {
    s.classList.remove('step-active', 'step-done');
    s.querySelector('.step-dot').style.background = '';
  });
  let current = 0;
  stepInterval = setInterval(() => {
    if (current > 0) {
      steps[current - 1].classList.remove('step-active');
      steps[current - 1].classList.add('step-done');
    }
    if (current < steps.length) {
      steps[current].classList.add('step-active');
      current++;
    } else {
      clearInterval(stepInterval);
    }
  }, 900);
}

function stopStepAnimation() {
  if (stepInterval) clearInterval(stepInterval);
  document.querySelectorAll('.step').forEach(s => s.classList.add('step-done'));
}

// ── Upload / Drag-and-drop ─────────────────────────
browseBtn.addEventListener('click', () => fileInput.click());
dropZone.addEventListener('click', (e) => {
  if (e.target === dropZone || e.target.closest('.drop-inner')) fileInput.click();
});

fileInput.addEventListener('change', () => {
  if (fileInput.files[0]) handleFile(fileInput.files[0]);
});

dropZone.addEventListener('dragenter', (e) => { e.preventDefault(); dropZone.classList.add('drag-over'); });
dropZone.addEventListener('dragover',  (e) => { e.preventDefault(); dropZone.classList.add('drag-over'); });
dropZone.addEventListener('dragleave', (e) => { if (!dropZone.contains(e.relatedTarget)) dropZone.classList.remove('drag-over'); });
dropZone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropZone.classList.remove('drag-over');
  const f = e.dataTransfer.files[0];
  if (f) handleFile(f);
});

function handleFile(file) {
  const allowed = ['image/png','image/jpeg','image/jpg','image/bmp','image/tiff','image/webp'];
  if (!allowed.includes(file.type)) {
    showError('Unsupported file type. Please upload PNG, JPG, JPEG, BMP, TIFF, or WebP.');
    return;
  }
  if (file.size > 16 * 1024 * 1024) {
    showError('File too large. Maximum size is 16 MB.');
    return;
  }
  currentFile = file;
  const url = URL.createObjectURL(file);
  previewImg.src = url;
  fileMeta.textContent = `${file.name}  ·  ${(file.size / 1024).toFixed(1)} KB  ·  ${file.type}`;
  previewArea.classList.remove('hidden');
  dropZone.style.display = 'none';
  hideError();
  hideResults();
}

clearBtn.addEventListener('click', () => {
  currentFile = null;
  previewImg.src = '';
  fileInput.value = '';
  previewArea.classList.add('hidden');
  dropZone.style.display = '';
  hideResults();
  hideError();
  processingCard.classList.add('hidden');
});

// ── Scan ───────────────────────────────────────────
scanBtn.addEventListener('click', async () => {
  if (!currentFile) return;

  // UI: start processing
  previewImg.parentElement.querySelector('.preview-overlay').classList.add('scanning');
  processingCard.classList.remove('hidden');
  scanBtn.disabled = true;
  hideError();
  hideResults();
  startStepAnimation();
  processingCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });

  const formData = new FormData();
  formData.append('file', currentFile);

  try {
    const resp = await fetch('/api/scan', {
      method: 'POST',
      body: formData
    });

    const contentType = resp.headers.get('content-type') || '';
    let data = null;
    if (contentType.includes('application/json')) {
      data = await resp.json();
    } else {
      const text = await resp.text();
      data = { success: false, error: text || 'Server returned an invalid response.' };
    }

    stopStepAnimation();
    processingCard.classList.add('hidden');
    previewImg.parentElement.querySelector('.preview-overlay').classList.remove('scanning');

    if (!resp.ok || !data.success) {
      showError(data.error || 'Server error during OCR processing.');
      return;
    }

    renderResults(data);

  } catch (err) {
    stopStepAnimation();
    processingCard.classList.add('hidden');
    previewImg.parentElement.querySelector('.preview-overlay').classList.remove('scanning');
    showError('Network error: ' + err.message);
  } finally {
    scanBtn.disabled = false;
  }
});

// ── Render Results ─────────────────────────────────
function renderResults(data) {
  // Raw text
  rawHeader.textContent  = data.raw_text.header  || '(empty)';
  rawMedicine.textContent = data.raw_text.medicine || '(empty)';
  rawNotes.textContent   = data.raw_text.notes   || '(empty)';
  correctedText.textContent = data.raw_text.corrected || '(empty)';

  // Medicines
  renderMedicines(data.corrected_medicines || []);

  // Dosage
  renderDosage(data.dosage_instructions || []);

  // Highlighted lines
  renderHighlightedLines(data.highlighted_lines || []);

  // Rejected noisy words / uncertain words
  const rejected = (data.rejected_noisy_words || []).map(item => item.word);
  const uncertain = data.accuracy?.uncertain_words || [];
  const noisyTerms = rejected.length ? rejected : uncertain;
  if (noisyTerms.length > 0) {
    uncertainLabel.innerHTML = '<i class="fa-solid fa-filter-circle-xmark"></i> Rejected Noisy Words:';
    uncertainBox.classList.remove('hidden');
    uncertainTags.innerHTML = noisyTerms
      .map(w => `<span class="uncertain-tag">${escHtml(w)}</span>`)
      .join('');
  } else {
    uncertainBox.classList.add('hidden');
  }

  // Comparison table
  renderComparisonTable(data.all_corrected_tokens || []);

  // Accuracy
  renderAccuracy(data.accuracy || {});

  // Stats
  const rs = data.region_stats || {};
  statHeader.textContent   = rs.header_words   ?? 0;
  statMedicine.textContent = rs.medicine_words ?? 0;
  statNotes.textContent    = rs.notes_words    ?? 0;

  // Show results
  resultsSection.classList.remove('hidden');
  resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function renderMedicines(medicines) {
  if (!medicines.length) {
    medicineList.innerHTML = '<p class="empty-msg">No medicines detected in this prescription.</p>';
    return;
  }
  medicineList.innerHTML = medicines.map((m, i) => `
    <div class="medicine-item" style="animation-delay:${i * 0.07}s">
      <div class="medicine-icon"><i class="fa-solid fa-capsules"></i></div>
      <div>
        <div class="medicine-name">${escHtml(m.corrected)}</div>
        ${m.original !== m.corrected
          ? `<div class="medicine-original">OCR: "${escHtml(m.original)}"</div>`
          : `<div class="medicine-original">Exact match</div>`}
        ${m.dosage
          ? `<div class="medicine-original">Dosage: ${escHtml(m.dosage)}</div>`
          : ''}
      </div>
      <div class="medicine-score">${m.score}%</div>
    </div>
  `).join('');
}

function renderDosage(dosages) {
  if (!dosages.length) {
    dosageList.innerHTML = '<p class="empty-msg">No dosage patterns detected.</p>';
    return;
  }
  dosageList.innerHTML = dosages.map((d, i) => `
    <div class="dosage-item" style="animation-delay:${i * 0.08}s">
      <div class="dosage-clock"><i class="fa-solid fa-clock"></i></div>
      <div>
        <div class="dosage-raw">${escHtml(d.raw)}</div>
        <div class="dosage-human">→ ${escHtml(d.human_readable)}</div>
      </div>
    </div>
  `).join('');
}

function renderHighlightedLines(lines) {
  if (!lines.length) {
    highlightBox.innerHTML = '<p class="empty-msg">No highlighted content available.</p>';
    return;
  }
  highlightBox.innerHTML = lines.map(line => {
    const wordSpans = line.words.map(w => {
      if (w.is_medicine) {
        return `<span class="hl-medicine" data-score="${w.score}%" title="Match: ${w.score}%">${escHtml(w.text)}</span>`;
      }
      return `<span class="hl-word">${escHtml(w.text)}</span>`;
    }).join(' ');

    const conf = line.confidence ? `<span class="hl-conf">${line.confidence.toFixed(0)}%</span>` : '';
    return `<div class="hl-line">${wordSpans}${conf}</div>`;
  }).join('');
}

function renderComparisonTable(tokens) {
  if (!tokens.length) {
    comparisonBody.innerHTML = '<tr><td colspan="5" class="empty-msg">No tokens to compare.</td></tr>';
    return;
  }
  comparisonBody.innerHTML = tokens.map((t, i) => {
    const changed = t.original !== t.corrected;
    const scoreColor = t.score >= 90 ? '#16a34a' : t.score >= 75 ? '#d97706' : '#94a3b8';
    const scoreW = t.score ? `${t.score}%` : '0%';
    return `
      <tr>
        <td style="color:var(--c-text-muted);font-size:12px;font-family:var(--font-mono)">${i+1}</td>
        <td><span class="token-original">${escHtml(t.original)}</span></td>
        <td><span class="${changed ? 'token-corrected' : 'token-same'}">${escHtml(t.corrected)}</span></td>
        <td>
          <div class="score-bar-wrap">
            <div class="score-bar">
              <div class="score-fill" style="width:${scoreW};background:${scoreColor}"></div>
            </div>
            <span class="score-text">${t.score || 0}%</span>
          </div>
        </td>
        <td>
          <span class="badge ${t.is_medicine ? 'badge-medicine' : 'badge-text'}">
            ${t.is_medicine
              ? '<i class="fa-solid fa-circle-check"></i> Medicine'
              : '<i class="fa-solid fa-minus"></i> Text'}
          </span>
        </td>
      </tr>`;
  }).join('');
}

function renderAccuracy(acc) {
  const overall = acc.overall ?? 0;
  accuracyValue.textContent = `${overall.toFixed(1)}%`;

  // Ring animation
  const circumference = 251.2;
  const offset = circumference - (overall / 100) * circumference;
  setTimeout(() => {
    ringArc.style.strokeDashoffset = offset;
    // Colour based on score
    if (overall >= 85) ringArc.style.stroke = '#14b8a6';
    else if (overall >= 70) ringArc.style.stroke = '#f59e0b';
    else ringArc.style.stroke = '#f87171';
  }, 200);

  accConfidence.textContent = acc.ocr_confidence ? `${acc.ocr_confidence}%` : '—';
  const medMatch = acc.medicine_match_confidence ?? acc.medicine_match_rate;
  accMatchRate.textContent  = medMatch ? `${medMatch}%` : '—';

  if (overall >= 90) {
    accuracyDesc.textContent = 'Excellent accuracy — high confidence results';
  } else if (overall >= 80) {
    accuracyDesc.textContent = 'Good accuracy — results are reliable';
  } else if (overall >= 65) {
    accuracyDesc.textContent = 'Moderate accuracy — review uncertain words';
  } else {
    accuracyDesc.textContent = 'Low accuracy — image may need better quality';
  }
}

// ── Helpers ────────────────────────────────────────
function showError(msg) {
  errorMsg.textContent = msg;
  errorCard.classList.remove('hidden');
  errorCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function hideError() {
  errorCard.classList.add('hidden');
}

function hideResults() {
  resultsSection.classList.add('hidden');
}

dismissError.addEventListener('click', hideError);

function escHtml(str) {
  const d = document.createElement('div');
  d.appendChild(document.createTextNode(String(str)));
  return d.innerHTML;
}
