// CineVault frontend logic. No fabricated numbers: every value rendered
// here comes from a live fetch against the FastAPI backend, which itself
// reads only from the real saved artifacts (metrics.json / metadata.json)
// or the loaded model.

// EDIT THIS when deploying: point at your live Hugging Face Space URL,
// e.g. 'https://your-username-cinevault-api.hf.space'. Leave as-is for
// local development against `uvicorn api.main:app --port 8000`.
const API_BASE = 'http://127.0.0.1:8000';

const state = { metadata: null, metrics: null, models: null };

// ---------------- navigation ----------------
document.getElementById('nav').addEventListener('click', (e) => {
  const btn = e.target.closest('.nav-item');
  if (!btn) return;
  document.querySelectorAll('.nav-item').forEach((b) => b.classList.remove('active'));
  document.querySelectorAll('.view').forEach((v) => v.classList.remove('active'));
  btn.classList.add('active');
  document.getElementById('view-' + btn.dataset.view).classList.add('active');
});

// ---------------- API status ----------------
async function checkHealth() {
  const dot = document.getElementById('apiStatusDot');
  const text = document.getElementById('apiStatusText');
  try {
    const res = await fetch(`${API_BASE}/health`);
    const body = await res.json();
    if (body.model_loaded) {
      dot.classList.add('ok');
      text.textContent = 'API connected';
    } else {
      dot.classList.add('down');
      text.textContent = 'Model not trained yet';
    }
  } catch (err) {
    dot.classList.add('down');
    text.textContent = 'API unreachable';
    showApiUnreachableBanner();
  }
}

function showApiUnreachableBanner() {
  const main = document.getElementById('main-content');
  const existing = document.getElementById('globalApiError');
  if (existing) return;
  const banner = document.createElement('div');
  banner.id = 'globalApiError';
  banner.className = 'error-banner';
  banner.style.margin = '0 0 24px';
  banner.textContent = `Can't reach the API at ${API_BASE}. Start it with: uvicorn api.main:app --reload --port 8000`;
  main.prepend(banner);
}

// ---------------- data loading ----------------
async function loadAll() {
  try {
    const [metaRes, metricsRes, modelsRes] = await Promise.all([
      fetch(`${API_BASE}/metadata`),
      fetch(`${API_BASE}/metrics`),
      fetch(`${API_BASE}/models`),
    ]);
    state.metadata = await metaRes.json();
    state.metrics = await metricsRes.json();
    state.models = await modelsRes.json();
    renderOverview();
    renderInsights();
    renderModelLab();
    renderEvaluation();
    populateFormOptions();
  } catch (err) {
    console.error(err);
  }
}

// ---------------- Overview ----------------
function renderOverview() {
  const m = state.metadata;
  if (!m) return;
  const cards = document.querySelectorAll('#overviewMetrics .metric-card .metric-value');
  cards[0].textContent = m.rows_after_cleaning.toLocaleString();
  cards[1].textContent = m.n_classes;
  cards[2].textContent = m.best_model_name;
  const bestF1 = state.models?.models?.[selectedModelKey()]?.f1_macro;
  cards[3].textContent = bestF1 !== undefined ? bestF1.toFixed(3) : '—';
}

function selectedModelKey() {
  const name = state.metadata?.best_model_name || '';
  return name.toLowerCase().includes('tuned')
    ? (name.includes('Random') ? 'random_forest_tuned' : 'decision_tree_tuned')
    : (name.includes('Random') ? 'random_forest_baseline' : 'decision_tree_baseline');
}

// ---------------- Insights ----------------
function renderInsights() {
  const m = state.metadata;
  if (!m) return;
  const dist = m.class_distribution;
  const labels = Object.keys(dist).sort((a, b) => dist[b] - dist[a]);
  const values = labels.map((l) => dist[l]);

  new Chart(document.getElementById('chartRatingDist'), {
    type: 'bar',
    data: {
      labels,
      datasets: [{ data: values, backgroundColor: '#e5484d', borderRadius: 4 }],
    },
    options: chartBaseOptions(false),
  });

  const summary = document.getElementById('datasetSummary');
  const total = Object.values(dist).reduce((a, b) => a + b, 0);
  const largest = labels[0];
  const smallest = labels[labels.length - 1];
  summary.innerHTML = `
    <div class="card metric-card"><div class="metric-label">Total titles (post-clean)</div><div class="metric-value">${total.toLocaleString()}</div><div class="metric-note">${m.raw_rows} raw → ${m.rows_after_cleaning} used</div></div>
    <div class="card metric-card"><div class="metric-label">Largest class</div><div class="metric-value">${largest}</div><div class="metric-note">${dist[largest].toLocaleString()} titles (${((dist[largest]/total)*100).toFixed(1)}%)</div></div>
    <div class="card metric-card"><div class="metric-label">Smallest class</div><div class="metric-value">${smallest}</div><div class="metric-note">${dist[smallest].toLocaleString()} titles (${((dist[smallest]/total)*100).toFixed(1)}%)</div></div>
  `;
}

// ---------------- Model Lab ----------------
function renderModelLab() {
  const models = state.models?.models;
  const selected = state.models?.selected_model;
  if (!models) return;

  const labelMap = {
    decision_tree_baseline: 'Decision Tree (baseline)',
    decision_tree_tuned: 'Decision Tree (tuned)',
    random_forest_baseline: 'Random Forest (baseline)',
    random_forest_tuned: 'Random Forest (tuned)',
  };

  const tbody = document.querySelector('#modelTable tbody');
  tbody.innerHTML = '';
  Object.entries(models).forEach(([key, v]) => {
    const isBest = labelMap[key] === selected;
    const tr = document.createElement('tr');
    if (isBest) tr.className = 'best';
    tr.innerHTML = `
      <td>${labelMap[key] || key} ${isBest ? '<span class="tag selected">selected</span>' : ''}</td>
      <td>${(v.accuracy * 100).toFixed(1)}%</td>
      <td>${v.precision_macro.toFixed(3)}</td>
      <td>${v.recall_macro.toFixed(3)}</td>
      <td>${v.f1_weighted.toFixed(3)}</td>
      <td>${v.f1_macro.toFixed(3)}</td>`;
    tbody.appendChild(tr);
  });

  new Chart(document.getElementById('chartModelCompare'), {
    type: 'bar',
    data: {
      labels: Object.keys(models).map((k) => labelMap[k] || k),
      datasets: [
        { label: 'Accuracy', data: Object.values(models).map((v) => v.accuracy), backgroundColor: '#5f5f66', borderRadius: 4 },
        { label: 'Macro F1', data: Object.values(models).map((v) => v.f1_macro), backgroundColor: '#e5484d', borderRadius: 4 },
      ],
    },
    options: chartBaseOptions(true),
  });

  const paramsWrap = document.getElementById('bestParams');
  paramsWrap.innerHTML = '';
  ['decision_tree_tuned', 'random_forest_tuned'].forEach((key) => {
    const full = state.metrics?.[key];
    if (!full?.best_params) return;
    const rows = Object.entries(full.best_params)
      .map(([p, v]) => `<div style="display:flex;justify-content:space-between;padding:6px 0;border-bottom:1px dashed var(--hairline);font-family:var(--font-mono);font-size:12px"><span style="color:var(--text-muted)">${p.replace('clf__', '')}</span><span>${v}</span></div>`)
      .join('');
    paramsWrap.innerHTML += `<div class="card"><div style="font-weight:600;margin-bottom:10px">${labelMap[key]}</div>${rows}
      <div style="margin-top:10px;font-size:11px;color:var(--text-faint)">CV macro F1: ${full.cv_best_score_f1_macro?.toFixed(3)}</div></div>`;
  });
}

// ---------------- Evaluation ----------------
function renderEvaluation() {
  const key = selectedModelKey();
  const full = state.metrics?.[key];
  if (!full) return;

  document.getElementById('evalSubhead').textContent =
    `Confusion matrix and per-class metrics for ${state.metadata.best_model_name}, computed on the held-out test set (${state.metrics.test_rows} titles).`;

  // confusion matrix as a styled table (avoids an extra heatmap library)
  const labels = full.confusion_matrix_labels;
  const cm = full.confusion_matrix;
  const max = Math.max(...cm.flat());
  let html = '<table class="data-table"><thead><tr><th></th>';
  labels.forEach((l) => (html += `<th>${l}</th>`));
  html += '</tr></thead><tbody>';
  cm.forEach((row, i) => {
    html += `<tr><th>${labels[i]}</th>`;
    row.forEach((val, j) => {
      const intensity = max ? val / max : 0;
      const bg = i === j
        ? `rgba(229,72,77,${0.12 + intensity * 0.55})`
        : `rgba(154,154,161,${intensity * 0.35})`;
      html += `<td style="background:${bg};text-align:center;font-family:var(--font-mono)">${val}</td>`;
    });
    html += '</tr>';
  });
  html += '</tbody></table>';
  document.getElementById('confusionMatrix').innerHTML = html;

  // per-class table
  const tbody = document.querySelector('#perClassTable tbody');
  tbody.innerHTML = '';
  labels.forEach((l) => {
    const stats = full.per_class_report[l];
    if (!stats) return;
    const tr = document.createElement('tr');
    tr.innerHTML = `<td>${l}</td><td>${stats.precision.toFixed(3)}</td><td>${stats.recall.toFixed(3)}</td><td>${stats['f1-score'].toFixed(3)}</td><td>${stats.support}</td>`;
    tbody.appendChild(tr);
  });
}

function chartBaseOptions(showLegend) {
  return {
    responsive: true,
    maintainAspectRatio: false,
    plugins: { legend: { display: showLegend, labels: { color: '#9a9aa1', font: { family: 'IBM Plex Mono', size: 11 } } } },
    scales: {
      x: { ticks: { color: '#9a9aa1', font: { family: 'IBM Plex Mono', size: 10 } }, grid: { color: '#2c2c31' } },
      y: { ticks: { color: '#9a9aa1', font: { family: 'IBM Plex Mono', size: 10 } }, grid: { color: '#2c2c31' } },
    },
  };
}

// ---------------- Prediction form ----------------
function populateFormOptions() {
  const genreHint = document.getElementById('genreHint');
  const genres = state.metadata?.top_genres_vocab || [];
  if (genres.length) genreHint.textContent = `Known genres include: ${genres.slice(0, 8).join(', ')}…`;

  const countryList = document.getElementById('countryList');
  (state.metadata?.top_countries_vocab || []).forEach((c) => {
    const opt = document.createElement('option');
    opt.value = c;
    countryList.appendChild(opt);
  });

  const today = new Date().toISOString().slice(0, 10);
  document.getElementById('f-added').value = today;
}

document.getElementById('f-type').addEventListener('change', (e) => {
  const label = document.getElementById('durationUnitLabel');
  label.textContent = e.target.value === 'Movie' ? '(minutes)' : '(seasons)';
});

document.getElementById('predictForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  const btn = document.getElementById('predictBtn');
  const errorBox = document.getElementById('predictError');
  errorBox.innerHTML = '';

  const type = document.getElementById('f-type').value;
  const durationVal = parseInt(document.getElementById('f-duration').value, 10);
  const duration = type === 'Movie'
    ? `${durationVal} min`
    : `${durationVal} ${durationVal === 1 ? 'Season' : 'Seasons'}`;

  const addedDate = new Date(document.getElementById('f-added').value);
  const dateAdded = `${addedDate.getMonth() + 1}/${addedDate.getDate()}/${addedDate.getFullYear()}`;

  const payload = {
    type,
    country: document.getElementById('f-country').value.trim() || 'Unknown',
    release_year: parseInt(document.getElementById('f-year').value, 10),
    duration,
    listed_in: document.getElementById('f-genres').value.trim(),
    date_added: dateAdded,
    director: document.getElementById('f-director').value.trim() || 'Unknown',
  };

  btn.disabled = true;
  btn.textContent = 'Predicting…';
  try {
    const res = await fetch(`${API_BASE}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const body = await res.json();
      throw new Error(Array.isArray(body.detail) ? body.detail.map((d) => d.msg).join('; ') : body.detail);
    }
    const result = await res.json();
    renderPrediction(result);
  } catch (err) {
    errorBox.innerHTML = `<div class="error-banner">${err.message || 'Prediction failed.'}</div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = 'Predict Rating';
  }
});

function renderPrediction(result) {
  document.getElementById('certEmpty').style.display = 'none';
  const box = document.getElementById('certResult');
  box.style.display = 'block';
  document.getElementById('certRating').textContent = result.predicted_rating;
  document.getElementById('certConfidence').textContent = `${(result.confidence * 100).toFixed(1)}%`;
  document.getElementById('certModelName').textContent = state.metadata?.best_model_name || '';

  const list = document.getElementById('probaList');
  list.innerHTML = '';
  Object.entries(result.probabilities)
    .slice(0, 6)
    .forEach(([label, p]) => {
      const row = document.createElement('div');
      row.className = 'proba-row';
      row.innerHTML = `<span>${label}</span><div class="proba-bar-track"><div class="proba-bar-fill" style="width:${(p * 100).toFixed(1)}%"></div></div><span>${(p * 100).toFixed(0)}%</span>`;
      list.appendChild(row);
    });
}

checkHealth();
loadAll();
