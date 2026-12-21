/* SafeSpeak prototype front-end — vanilla JS, no external dependencies. */
'use strict';

const state = {
  settings: {
    threshold: 0.5,
    monitor_hate: true,
    monitor_offensive: true,
    blur_flagged: true,
    alert_sound: true,
    sensitivity_preset: 'balanced',
  },
  activeAlertFilter: 'all',
  streamIndex: 0,
  streamTimer: null,
  streamRunning: false,
  streamInFlight: false,
  monitorStats: { processed: 0, flagged: 0, hate: 0, offensive: 0 },
};

const ACTION_LABELS = {
  no_action: 'No action',
  warn: 'Warn user',
  remove: 'Remove content',
  escalate: 'Escalate to moderator',
};

/* Inline SVG icons from the hidden sprite (Octicons, MIT licence). */
function icon(name, cls = '') {
  return `<svg class="octicon${cls ? ` ${cls}` : ''}" aria-hidden="true"><use href="#i-${name}"></use></svg>`;
}

/* Blankslate: icon above centred muted text. */
function emptyHtml(message, iconName = 'inbox') {
  return `<div class="empty">${icon(iconName)}<span>${esc(message)}</span></div>`;
}

/* Primer-style Label: text always present, colour never alone. */
const TAG_ICONS = {
  hate: 'alert', high: 'alert',
  offensive: 'info', medium: 'info',
  neither: 'check-circle',
  'status-new': 'bell',
  'status-acknowledged': 'eye',
  'status-reviewed': 'check',
  'status-dismissed': 'x',
};

function tagHtml(cls, text, iconName) {
  const ic = iconName || TAG_ICONS[cls];
  return `<span class="tag ${cls}">${ic ? icon(ic) : ''}${esc(text)}</span>`;
}

/* Resource-card icons (keys come from the API). */
const RESOURCE_ICONS = {
  book: 'book', cpu: 'cpu', alert: 'alert', shield: 'shield',
  phone: 'device-mobile', heart: 'heart',
};

/* Theme: OS preference by default, explicit choice persisted in localStorage. */
const THEME_KEY = 'safespeak-theme';

function systemTheme() {
  return window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

function currentTheme() {
  return document.documentElement.getAttribute('data-theme') || systemTheme();
}

function renderThemeToggle() {
  const btn = $('theme-toggle');
  if (!btn) return;
  btn.innerHTML = icon(currentTheme() === 'dark' ? 'sun' : 'moon');
}

function initTheme() {
  const btn = $('theme-toggle');
  if (btn) {
    btn.addEventListener('click', () => {
      const next = currentTheme() === 'dark' ? 'light' : 'dark';
      document.documentElement.setAttribute('data-theme', next);
      try { window.localStorage.setItem(THEME_KEY, next); } catch (_) { /* storage blocked */ }
      renderThemeToggle();
    });
    renderThemeToggle();
  }
  if (window.matchMedia) {
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    const onChange = () => {
      try {
        if (window.localStorage.getItem(THEME_KEY)) return; /* explicit choice wins */
      } catch (_) { /* storage blocked */ }
      renderThemeToggle();
    };
    if (mq.addEventListener) mq.addEventListener('change', onChange);
  }
}

/* Reveal / hide blurred text (button follows the text element). */
function wireRevealButtons(root) {
  root.querySelectorAll('[data-reveal]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const textEl = btn.previousElementSibling;
      if (!textEl) return;
      textEl.classList.toggle('blurred-text');
      const blurred = textEl.classList.contains('blurred-text');
      btn.innerHTML = `${icon(blurred ? 'eye' : 'eye-closed')}<span>${blurred ? 'Reveal text' : 'Hide text'}</span>`;
    });
  });
}

function revealButtonHtml() {
  return `<button class="btn tiny ghost reveal-btn" data-reveal>${icon('eye')}<span>Reveal text</span></button>`;
}

/* ------------------------------------------------------------------ */
/* Utilities                                                           */
/* ------------------------------------------------------------------ */
function esc(value) {
  return String(value ?? '').replace(/[&<>"']/g, (ch) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
  }[ch]));
}

function fmtPct(value) {
  return `${Math.round((Number(value) || 0) * 100)}%`;
}

function fmtTime(iso) {
  if (!iso) return '';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
}

function labelClass(label) {
  if (label === 'Hate speech') return 'hate';
  if (label === 'Offensive language') return 'offensive';
  return 'neither';
}

function $(id) { return document.getElementById(id); }

async function api(path, options = {}) {
  const res = await fetch(path, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  });
  let data = {};
  try { data = await res.json(); } catch (_) { /* ignore empty body */ }
  if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
  return data;
}

function toast(message, type = '') {
  const container = $('toast-container');
  const el = document.createElement('div');
  el.className = `toast ${type}`.trim();
  const iconName = type === 'danger' ? 'alert' : type === 'warn' ? 'info' : 'check';
  el.innerHTML = `${icon(iconName)}<span>${esc(message)}</span>`;
  container.appendChild(el);
  setTimeout(() => { el.remove(); }, 4500);
}

function beep() {
  if (!state.settings.alert_sound) return;
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;
    const ctx = new AudioCtx();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.type = 'sine';
    osc.frequency.value = 880;
    gain.gain.setValueAtTime(0.0001, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.12, ctx.currentTime + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + 0.35);
    osc.start();
    osc.stop(ctx.currentTime + 0.36);
    setTimeout(() => ctx.close(), 600);
  } catch (_) { /* audio not available */ }
}

/* ------------------------------------------------------------------ */
/* Navigation                                                          */
/* ------------------------------------------------------------------ */
function switchTab(tab) {
  document.querySelectorAll('.tab-panel').forEach((p) => p.classList.toggle('active', p.id === `tab-${tab}`));
  document.querySelectorAll('.nav-item').forEach((b) => b.classList.toggle('active', b.dataset.tab === tab));
  if (tab === 'reviews') refreshReviews();
  if (tab === 'alerts') refreshAlerts();
  if (tab === 'feedback') refreshFeedback();
  if (tab === 'reports') refreshReports();
  if (tab === 'settings') renderSettingsForm();
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

function initNav() {
  document.querySelectorAll('.nav-item').forEach((btn) => {
    btn.addEventListener('click', () => switchTab(btn.dataset.tab));
  });
  document.querySelectorAll('[data-goto]').forEach((btn) => {
    btn.addEventListener('click', () => switchTab(btn.dataset.goto));
  });
}

/* ------------------------------------------------------------------ */
/* Settings                                                            */
/* ------------------------------------------------------------------ */
function renderSettingsForm() {
  const s = state.settings;
  $('threshold-input').value = s.threshold;
  $('threshold-display').textContent = Number(s.threshold).toFixed(2);
  $('setting-hate').checked = !!s.monitor_hate;
  $('setting-offensive').checked = !!s.monitor_offensive;
  $('setting-blur').checked = !!s.blur_flagged;
  $('setting-sound').checked = !!s.alert_sound;
  document.querySelectorAll('.preset-btn').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.preset === s.sensitivity_preset);
  });
}

async function loadSettings() {
  try {
    state.settings = await api('/api/settings');
    renderSettingsForm();
  } catch (err) {
    toast(`Could not load settings: ${err.message}`, 'danger');
  }
}

function initSettings() {
  const thresholdInput = $('threshold-input');
  thresholdInput.addEventListener('input', () => {
    $('threshold-display').textContent = Number(thresholdInput.value).toFixed(2);
    const match = Array.from(document.querySelectorAll('.preset-btn')).find(
      (b) => Math.abs(Number(b.dataset.threshold) - Number(thresholdInput.value)) < 0.001
    );
    document.querySelectorAll('.preset-btn').forEach((b) => b.classList.toggle('active', b === match));
    state.settings.sensitivity_preset = match ? match.dataset.preset : 'custom';
  });

  document.querySelectorAll('.preset-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      thresholdInput.value = btn.dataset.threshold;
      thresholdInput.dispatchEvent(new Event('input'));
    });
  });

  $('save-settings-btn').addEventListener('click', async () => {
    const payload = {
      threshold: Number(thresholdInput.value),
      monitor_hate: $('setting-hate').checked,
      monitor_offensive: $('setting-offensive').checked,
      blur_flagged: $('setting-blur').checked,
      alert_sound: $('setting-sound').checked,
      sensitivity_preset: state.settings.sensitivity_preset || 'custom',
    };
    try {
      state.settings = await api('/api/settings', { method: 'POST', body: JSON.stringify(payload) });
      renderSettingsForm();
      const note = $('settings-saved');
      note.classList.remove('hidden');
      setTimeout(() => note.classList.add('hidden'), 2200);
      toast('Settings saved and applied to new analyses.', 'ok');
    } catch (err) {
      toast(`Could not save settings: ${err.message}`, 'danger');
    }
  });
}

/* ------------------------------------------------------------------ */
/* Dashboard: stats, analyse, recent                                   */
/* ------------------------------------------------------------------ */
async function refreshStats() {
  try {
    const data = await api('/api/stats');
    $('stat-total').textContent = data.total_analyses;
    $('stat-flagged').textContent = data.flagged;
    $('stat-flagged-note').textContent = `${fmtPct(data.flagged_rate)} of analysed`;
    $('stat-pending-alerts').textContent = data.pending_alerts;
    $('stat-pending-reviews').textContent = data.pending_reviews;
    $('stat-agreement').textContent = data.feedback_agreement === null ? '—' : fmtPct(data.feedback_agreement);
    $('stat-agreement-note').textContent = data.feedback_total
      ? `${data.feedback_correct} of ${data.feedback_total} marked correct`
      : 'no feedback yet';

    const reviewsBadge = $('reviews-badge');
    reviewsBadge.textContent = data.pending_reviews;
    reviewsBadge.classList.toggle('zero', !data.pending_reviews);

    renderRecent(data.recent || []);
  } catch (err) {
    console.error(err);
  }
}

function renderRecent(items) {
  const container = $('recent-list');
  if (!items.length) {
    container.innerHTML = emptyHtml('No analyses yet. Try the analyser or start the live monitor.', 'inbox');
    return;
  }
  container.innerHTML = items.map((r) => {
    const cls = labelClass(r.predicted_label);
    const blur = r.flagged && state.settings.blur_flagged;
    return `
      <div class="list-item ${r.flagged ? 'flagged-item' : ''}">
        <div class="list-item-top">
          ${tagHtml(cls, `${r.predicted_label} · ${fmtPct(r.probabilities[r.predicted_label])}`)}
          <span class="list-meta">${esc(r.source.replace('_', ' '))} · ${fmtTime(r.created_at)}</span>
        </div>
        <div class="list-text ${blur ? 'blurred-text' : ''}">${esc(r.text)}</div>
        ${blur ? revealButtonHtml() : ''}
      </div>`;
  }).join('');
  wireRevealButtons(container);
}

function renderProbabilityBars(probs) {
  const rows = [
    ['Hate speech', 'hate'],
    ['Offensive language', 'offensive'],
    ['Neither', 'neither'],
  ];
  return rows.map(([label, cls]) => {
    const p = Number(probs[label] || 0);
    return `
      <div class="prob-row">
        <span>${label}</span>
        <div class="prob-track"><div class="prob-fill ${cls}" style="width:${Math.round(p * 100)}%"></div></div>
        <span class="prob-num">${fmtPct(p)}</span>
      </div>`;
  }).join('');
}

function renderAnalyzeResult(res) {
  const container = $('analyze-result');
  container.classList.remove('hidden');
  const cls = labelClass(res.predicted_label);
  const bannerClass = res.flagged ? (res.severity === 'high' ? 'high' : 'medium') : 'none';
  const bannerIcon = res.flagged ? (res.severity === 'high' ? 'alert' : 'info') : 'check-circle';
  const bannerText = res.flagged
    ? `Flagged as ${esc(res.categories_triggered.join(' + '))} — an alert was created and the item is in the Review Queue.`
    : 'No alert raised with your current settings. This result is still logged.';
  const predIcon = cls === 'hate' ? 'alert' : cls === 'offensive' ? 'info' : 'check-circle';
  const signals = res.signals && res.signals.length
    ? `<div class="signal-row"><span class="muted small">Decision-path words:</span>${res.signals.map((s) => `<span class="signal-chip">${esc(s)}</span>`).join('')}</div>`
    : '<div class="signal-row muted small">No specific tokens on the decision path (empty or very short text).</div>';

  container.innerHTML = `
    <div class="result-top">
      <span class="pred-badge pred-${cls}">${icon(predIcon)}${esc(res.predicted_label)}</span>
      <span class="muted small">Confidence ${fmtPct(res.probabilities[res.predicted_label])} · threshold ${Number(state.settings.threshold).toFixed(2)}</span>
    </div>
    <div class="flag-banner ${bannerClass}">${icon(bannerIcon)}<span>${bannerText}</span></div>
    ${renderProbabilityBars(res.probabilities)}
    ${signals}
    <div class="feedback-box" id="analyze-feedback">
      <div class="small"><strong>Was this prediction helpful?</strong> Your feedback is stored for evaluation.</div>
      <div class="fb-actions">
        <button class="btn tiny" data-fb="correct">${icon('thumbsup')}<span>Correct</span></button>
        <button class="btn tiny" data-fb="incorrect">${icon('thumbsdown')}<span>Incorrect</span></button>
      </div>
      <input type="text" class="fb-comment" id="analyze-feedback-comment" maxlength="500" placeholder="Optional comment (e.g., 'this is sarcasm')…">
    </div>`;

  container.querySelectorAll('[data-fb]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const verdict = btn.dataset.fb;
      const comment = $('analyze-feedback-comment').value.trim();
      try {
        await api('/api/feedback', {
          method: 'POST',
          body: JSON.stringify({ analysis_id: res.analysis_id, verdict, comment }),
        });
        $('analyze-feedback').innerHTML = `<div class="small">${icon('check')}<span>Thanks! Feedback recorded as <strong>${esc(verdict)}</strong>.</span></div>`;
        toast('Feedback recorded — thank you!', 'ok');
        refreshStats();
      } catch (err) {
        toast(`Could not save feedback: ${err.message}`, 'danger');
      }
    });
  });
}

async function analyzeText() {
  const textarea = $('analyze-text');
  const errorBox = $('analyze-error');
  const text = textarea.value.trim();
  errorBox.classList.add('hidden');
  if (!text) {
    errorBox.innerHTML = `${icon('alert')}<span>Please enter some text to analyse.</span>`;
    errorBox.classList.remove('hidden');
    return;
  }
  const btn = $('analyze-btn');
  btn.disabled = true;
  btn.textContent = 'Analysing…';
  try {
    const res = await api('/api/analyze', { method: 'POST', body: JSON.stringify({ text }) });
    renderAnalyzeResult(res);
    await Promise.all([refreshStats(), refreshAlerts()]);
    if (res.flagged) {
      toast(`Alert: ${res.predicted_label} detected (${fmtPct(res.probabilities[res.predicted_label])})`, res.severity === 'high' ? 'danger' : 'warn');
      beep();
    }
  } catch (err) {
    errorBox.innerHTML = `${icon('alert')}<span>${esc(err.message)}</span>`;
    errorBox.classList.remove('hidden');
  } finally {
    btn.disabled = false;
    btn.textContent = 'Analyse text';
  }
}

function initAnalyzer() {
  $('analyze-btn').addEventListener('click', analyzeText);
  $('analyze-text').addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') analyzeText();
  });
  const samples = {
    neutral: 'Just finished my morning walk in the park — the weather is lovely today!',
    offensive: 'This traffic is so damn frustrating, I am going to be late again.',
    hate: 'Women should not be allowed to work outside the home, they belong in the kitchen.',
  };
  document.querySelectorAll('.sample-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      $('analyze-text').value = samples[btn.dataset.sample] || '';
      $('analyze-text').focus();
    });
  });
}

/* ------------------------------------------------------------------ */
/* Live monitor                                                        */
/* ------------------------------------------------------------------ */
function renderFeedItem(item, result, analysisId) {
  const feed = $('monitor-feed');
  const empty = feed.querySelector('.empty');
  if (empty) empty.remove();

  const cls = labelClass(result.predicted_label);
  const conf = result.probabilities[result.predicted_label];
  const blur = result.flagged && state.settings.blur_flagged;
  const signals = result.signals && result.signals.length
    ? `<div class="signal-row"><span class="muted small">Signals:</span>${result.signals.slice(0, 5).map((s) => `<span class="signal-chip">${esc(s)}</span>`).join('')}</div>`
    : '';

  const el = document.createElement('div');
  el.className = `feed-item ${result.flagged ? `flagged-${result.severity}` : ''}`;
  el.innerHTML = `
    <div class="feed-head">
      <div class="avatar">${esc(item.avatar || '??')}</div>
      <div>
        <div class="feed-author">${esc(item.author)} <span class="feed-handle">${esc(item.handle)}</span></div>
        <div class="feed-time">${esc(item.time)}</div>
      </div>
      <div class="feed-tags">
        ${tagHtml(cls, `${result.predicted_label} · ${fmtPct(conf)}`)}
        ${result.flagged ? tagHtml(result.severity, result.severity === 'high' ? 'HIGH ALERT' : 'FLAGGED') : ''}
      </div>
    </div>
    <div class="feed-text ${blur ? 'blurred-text' : ''}">${esc(item.text)}</div>
    ${blur ? revealButtonHtml() : ''}
    ${signals}`;

  wireRevealButtons(el);

  feed.prepend(el);
  while (feed.children.length > 30) feed.lastElementChild.remove();
}

function updateMonitorStats() {
  $('monitor-processed').textContent = state.monitorStats.processed;
  $('monitor-flagged').textContent = state.monitorStats.flagged;
  $('monitor-hate').textContent = state.monitorStats.hate;
  $('monitor-offensive').textContent = state.monitorStats.offensive;
}

async function monitorTick() {
  if (state.streamInFlight) return;
  state.streamInFlight = true;
  try {
    const data = await api(`/api/stream/next?index=${state.streamIndex}`);
    state.streamIndex += 1;
    const { item, result, analysis_id: analysisId } = data;
    renderFeedItem(item, result, analysisId);

    state.monitorStats.processed += 1;
    if (result.flagged) state.monitorStats.flagged += 1;
    if (result.predicted_label === 'Hate speech') state.monitorStats.hate += 1;
    if (result.predicted_label === 'Offensive language') state.monitorStats.offensive += 1;
    updateMonitorStats();

    if (result.flagged) {
      toast(`${result.categories_triggered[0]} detected in ${item.handle}'s post (${fmtPct(result.probabilities[result.categories_triggered[0]])})`, result.severity === 'high' ? 'danger' : 'warn');
      beep();
      refreshAlerts();
    }
    refreshStats();
  } catch (err) {
    toast(`Monitor error: ${err.message}`, 'danger');
    stopMonitor();
  } finally {
    state.streamInFlight = false;
  }
}

function startMonitor() {
  if (state.streamRunning) return;
  state.streamRunning = true;
  $('monitor-toggle-btn').innerHTML = `${icon('pause')}<span>Pause monitoring</span>`;
  const indicator = $('live-indicator');
  indicator.classList.add('running');
  indicator.innerHTML = '<span class="dot"></span><span>Monitoring live</span>';
  monitorTick();
  state.streamTimer = setInterval(monitorTick, 3200);
}

function stopMonitor() {
  state.streamRunning = false;
  if (state.streamTimer) clearInterval(state.streamTimer);
  state.streamTimer = null;
  $('monitor-toggle-btn').innerHTML = `${icon('play')}<span>Start monitoring</span>`;
  const indicator = $('live-indicator');
  indicator.classList.remove('running');
  indicator.innerHTML = `<span class="dot"></span><span>${state.monitorStats.processed ? 'Paused' : 'Idle'}</span>`;
}

function resetMonitor() {
  stopMonitor();
  state.streamIndex = 0;
  state.monitorStats = { processed: 0, flagged: 0, hate: 0, offensive: 0 };
  updateMonitorStats();
  $('monitor-feed').innerHTML = emptyHtml('Press “Start monitoring” to stream posts through the detector.', 'pulse');
  $('live-indicator').innerHTML = '<span class="dot"></span><span>Idle</span>';
}

function initMonitor() {
  $('monitor-toggle-btn').addEventListener('click', () => {
    if (state.streamRunning) stopMonitor(); else startMonitor();
  });
  $('monitor-reset-btn').addEventListener('click', resetMonitor);
}

/* ------------------------------------------------------------------ */
/* Alerts                                                              */
/* ------------------------------------------------------------------ */
async function refreshAlerts() {
  try {
    const data = await api(`/api/alerts?status=${encodeURIComponent(state.activeAlertFilter)}`);
    const badge = $('alerts-badge');
    badge.textContent = data.new_count;
    badge.classList.toggle('zero', !data.new_count);
    renderAlerts(data.alerts || []);
  } catch (err) {
    console.error(err);
  }
}

function renderAlerts(alerts) {
  const container = $('alerts-list');
  if (!alerts.length) {
    container.innerHTML = emptyHtml('No alerts in this view.', 'bell-slash');
    return;
  }
  container.innerHTML = alerts.map((a) => {
    const cls = labelClass(a.category);
    const blur = state.settings.blur_flagged;
    const actions = [];
    if (a.status === 'new') {
      actions.push(`<button class="btn tiny" data-alert-action="acknowledged" data-id="${a.id}">Acknowledge</button>`);
    }
    if (a.status !== 'dismissed' && a.status !== 'reviewed') {
      actions.push(`<button class="btn tiny ghost" data-alert-action="dismissed" data-id="${a.id}">Dismiss</button>`);
    }
    actions.push(`<button class="btn tiny ghost" data-goto-review>Open review queue</button>`);
    return `
      <div class="list-item alert-item ${a.severity === 'high' ? 'flagged-item' : 'medium-item'}">
        <div class="list-item-top">
          <div class="row gap wrap">
            ${tagHtml(a.severity, a.severity)}
            ${tagHtml(cls, a.category)}
            ${tagHtml(`status-${esc(a.status)}`, a.status)}
          </div>
          <span class="list-meta">${fmtTime(a.created_at)}</span>
        </div>
        <div class="alert-msg">${esc(a.message)}</div>
        <div class="list-text ${blur ? 'blurred-text' : ''}">${esc(a.text)}</div>
        ${blur ? revealButtonHtml() : ''}
        <div class="alert-actions">${actions.join('')}</div>
      </div>`;
  }).join('');

  container.querySelectorAll('[data-alert-action]').forEach((btn) => {
    btn.addEventListener('click', () => updateAlertStatus(Number(btn.dataset.id), btn.dataset.alertAction));
  });
  wireRevealButtons(container);
  container.querySelectorAll('[data-goto-review]').forEach((btn) => {
    btn.addEventListener('click', () => switchTab('reviews'));
  });
}

async function updateAlertStatus(alertId, status) {
  try {
    await api(`/api/alerts/${alertId}/status`, { method: 'POST', body: JSON.stringify({ status }) });
    toast(`Alert ${status}.`, 'ok');
    await Promise.all([refreshAlerts(), refreshStats()]);
  } catch (err) {
    toast(`Could not update alert: ${err.message}`, 'danger');
  }
}

function initAlerts() {
  document.querySelectorAll('#alert-filters .filter-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#alert-filters .filter-btn').forEach((b) => b.classList.toggle('active', b === btn));
      state.activeAlertFilter = btn.dataset.status;
      refreshAlerts();
    });
  });
  $('ack-all-btn').addEventListener('click', async () => {
    try {
      await api('/api/alerts/ack-all', { method: 'POST', body: '{}' });
      toast('All new alerts acknowledged.', 'ok');
      await Promise.all([refreshAlerts(), refreshStats()]);
    } catch (err) {
      toast(`Could not acknowledge alerts: ${err.message}`, 'danger');
    }
  });
}

/* ------------------------------------------------------------------ */
/* Review queue                                                        */
/* ------------------------------------------------------------------ */
async function refreshReviews() {
  try {
    const data = await api('/api/reviews');
    const badge = $('reviews-badge');
    badge.textContent = data.pending_count;
    badge.classList.toggle('zero', !data.pending_count);
    renderReviewQueue(data.queue || []);
    renderReviewHistory(data.history || []);
  } catch (err) {
    console.error(err);
  }
}

function renderReviewQueue(queue) {
  const container = $('review-queue');
  if (!queue.length) {
    container.innerHTML = emptyHtml('No flagged content yet. Flagged items will appear here for human review.', 'inbox');
    return;
  }
  container.innerHTML = queue.map((item) => {
    const cls = labelClass(item.predicted_label);
    const signals = item.signals && item.signals.length
      ? `<div class="signal-row"><span class="muted small">Signals:</span>${item.signals.map((s) => `<span class="signal-chip">${esc(s)}</span>`).join('')}</div>`
      : '';
    if (item.reviewed) {
      return `
        <div class="review-card reviewed">
          <div class="list-item-top">
            <div class="row gap wrap">
              ${tagHtml(cls, `${item.predicted_label} · ${fmtPct(item.probabilities[item.predicted_label])}`)}
              ${tagHtml(item.verdict === 'correct' ? 'status-reviewed' : 'status-new',
    item.verdict === 'correct' ? 'AI was correct' : 'AI was incorrect',
    item.verdict === 'correct' ? 'thumbsup' : 'thumbsdown')}
              ${tagHtml('status-acknowledged', ACTION_LABELS[item.action] || item.action, 'checklist')}
            </div>
            <span class="list-meta">${fmtTime(item.created_at)}</span>
          </div>
          <div class="list-text">${esc(item.text)}</div>
          ${item.note ? `<div class="muted small">Reviewer note: ${esc(item.note)}</div>` : ''}
        </div>`;
    }
    return `
      <div class="review-card" data-review-card="${item.analysis_id}">
        <div class="list-item-top">
          <div class="row gap wrap">
            ${tagHtml(cls, `${item.predicted_label} · ${fmtPct(item.probabilities[item.predicted_label])}`)}
            ${tagHtml(item.severity, `${item.severity} severity`)}
            <span class="list-meta">${esc(item.source.replace('_', ' '))}</span>
          </div>
          <span class="list-meta">${fmtTime(item.created_at)}</span>
        </div>
        <div class="list-text">${esc(item.text)}</div>
        ${signals}
        <form class="review-form" data-analysis-id="${item.analysis_id}">
          <div class="radio-row">
            <label><input type="radio" name="verdict-${item.analysis_id}" value="correct" checked> AI prediction is correct</label>
            <label><input type="radio" name="verdict-${item.analysis_id}" value="incorrect"> AI prediction is incorrect</label>
          </div>
          <div class="row">
            <select name="action" aria-label="Moderation action">
              <option value="no_action">Decision: No action</option>
              <option value="warn">Decision: Warn user</option>
              <option value="remove">Decision: Remove content</option>
              <option value="escalate">Decision: Escalate to moderator</option>
            </select>
            <input type="text" name="note" maxlength="500" placeholder="Optional reviewer note…">
            <button type="submit" class="btn primary tiny">Save decision</button>
          </div>
        </form>
      </div>`;
  }).join('');

  container.querySelectorAll('.review-form').forEach((form) => {
    form.addEventListener('submit', async (e) => {
      e.preventDefault();
      const analysisId = Number(form.dataset.analysisId);
      const verdict = form.querySelector('input[name^="verdict"]:checked').value;
      const action = form.querySelector('select[name="action"]').value;
      const note = form.querySelector('input[name="note"]').value.trim();
      try {
        await api('/api/reviews', {
          method: 'POST',
          body: JSON.stringify({ analysis_id: analysisId, verdict, action, note }),
        });
        toast('Decision saved.', 'ok');
        await Promise.all([refreshReviews(), refreshAlerts(), refreshStats()]);
      } catch (err) {
        toast(`Could not save decision: ${err.message}`, 'danger');
      }
    });
  });
}

function renderReviewHistory(history) {
  const container = $('review-history');
  if (!history.length) {
    container.innerHTML = emptyHtml('No decisions recorded yet.', 'checklist');
    return;
  }
  container.innerHTML = history.map((h) => `
    <div class="list-item">
      <div class="list-item-top">
        <div class="row gap wrap">
          ${tagHtml(h.verdict === 'correct' ? 'status-reviewed' : 'status-new',
    h.verdict === 'correct' ? 'Correct' : 'Incorrect',
    h.verdict === 'correct' ? 'thumbsup' : 'thumbsdown')}
          ${tagHtml('status-acknowledged', ACTION_LABELS[h.action] || h.action, 'checklist')}
        </div>
        <span class="list-meta">${fmtTime(h.created_at)}</span>
      </div>
      <div class="small muted">Item #${h.analysis_id}: ${esc((h.text || '').slice(0, 110))}${(h.text || '').length > 110 ? '…' : ''}</div>
      ${h.note ? `<div class="small" style="margin-top:4px">Note: ${esc(h.note)}</div>` : ''}
    </div>`).join('');
}

/* ------------------------------------------------------------------ */
/* Feedback tab                                                        */
/* ------------------------------------------------------------------ */
async function refreshFeedback() {
  try {
    const data = await api('/api/feedback');
    $('fb-total').textContent = data.total;
    $('fb-correct').textContent = data.correct;
    $('fb-incorrect').textContent = data.incorrect;
    const container = $('feedback-list');
    if (!data.feedback.length) {
      container.innerHTML = emptyHtml('No feedback yet. Use the thumbs up/down after analysing a message.', 'comment');
      return;
    }
    container.innerHTML = data.feedback.map((f) => `
      <div class="list-item">
        <div class="list-item-top">
          <div class="row gap wrap">
            ${tagHtml(f.verdict === 'correct' ? 'status-reviewed' : 'status-new',
    f.verdict === 'correct' ? 'Correct' : 'Incorrect',
    f.verdict === 'correct' ? 'thumbsup' : 'thumbsdown')}
            ${tagHtml(labelClass(f.predicted_label), f.predicted_label)}
          </div>
          <span class="list-meta">${fmtTime(f.created_at)}</span>
        </div>
        <div class="list-text">${esc(f.text)}</div>
        ${f.comment ? `<div class="small muted">Comment: ${esc(f.comment)}</div>` : ''}
      </div>`).join('');
  } catch (err) {
    console.error(err);
  }
}

/* ------------------------------------------------------------------ */
/* Reports                                                             */
/* ------------------------------------------------------------------ */
async function refreshReports() {
  try {
    const data = await api('/api/reports');
    const container = $('reports-list');
    if (!data.reports.length) {
      container.innerHTML = emptyHtml('No reports created yet.', 'report');
      return;
    }
    container.innerHTML = data.reports.map((r) => `
      <div class="list-item">
        <div class="list-item-top">
          <strong>${esc(r.title)}</strong>
          <span class="list-meta">${fmtTime(r.created_at)}</span>
        </div>
        <div class="list-meta" style="margin-bottom:5px">
          ${tagHtml('status-acknowledged', r.platform || 'N/A', 'report')}
          ${tagHtml('status-new', r.category || 'Hate speech', 'alert')}
        </div>
        ${r.description ? `<div class="small" style="margin-bottom:6px">${esc(r.description)}</div>` : ''}
        <div class="row gap wrap">
          <a class="btn tiny ghost" href="/api/reports/${r.id}/export?format=md" download>${icon('download')}<span>Markdown</span></a>
          <a class="btn tiny ghost" href="/api/reports/${r.id}/export?format=json" download>${icon('download')}<span>JSON</span></a>
        </div>
      </div>`).join('');
  } catch (err) {
    console.error(err);
  }
}

function initReports() {
  $('report-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    const title = $('report-title').value.trim();
    if (!title) { toast('Please enter a report title.', 'danger'); return; }
    const attach = $('report-attach-stats').checked;
    const payload = {
      title,
      platform: $('report-platform').value,
      category: $('report-category').value,
      description: $('report-description').value.trim(),
      evidence: attach ? {} : { summary_statistics: null },
    };
    try {
      await api('/api/reports', { method: 'POST', body: JSON.stringify(payload) });
      $('report-form').reset();
      $('report-attach-stats').checked = true;
      toast('Report created — download it from “Saved reports”.', 'ok');
      refreshReports();
    } catch (err) {
      toast(`Could not create report: ${err.message}`, 'danger');
    }
  });
}

/* ------------------------------------------------------------------ */
/* Learn                                                               */
/* ------------------------------------------------------------------ */
async function loadResources() {
  try {
    const data = await api('/api/resources');
    $('resources-grid').innerHTML = data.resources.map((r) => `
      <div class="resource-card">
        <div class="resource-icon">${icon(RESOURCE_ICONS[r.icon] || 'info')}</div>
        <h3>${esc(r.title)}</h3>
        <p>${esc(r.body)}</p>
        ${r.link ? `<a href="${esc(r.link)}" target="_blank" rel="noopener noreferrer">${icon('link-external')}<span>Learn more</span></a>` : ''}
      </div>`).join('');
  } catch (err) {
    console.error(err);
  }
}

/* ------------------------------------------------------------------ */
/* Boot                                                                */
/* ------------------------------------------------------------------ */
async function refreshAll() {
  await Promise.all([refreshStats(), refreshAlerts(), refreshFeedback(), refreshReports()]);
}

document.addEventListener('DOMContentLoaded', async () => {
  initTheme();
  initNav();
  initAnalyzer();
  initMonitor();
  initAlerts();
  initSettings();
  initReports();

  $('refresh-all-btn').addEventListener('click', async () => {
    await Promise.all([loadSettings(), refreshAll(), refreshReviews()]);
    toast('Refreshed.', 'ok');
  });

  await loadSettings();
  await Promise.all([loadResources(), refreshAll(), refreshReviews()]);
});
