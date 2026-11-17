/* Steatosis label review -- the pathologist correction app.
 *
 * Static: no build step, no framework. Data arrives as <script> files
 * (data.js, bundles/*.js), never through fetch(), so the same package works
 * opened from disk, served by `python -m mashpath.hitl.serve`, or hosted.
 *
 * What it writes is a `mashpath.hitl.schema.Correction` per field, one JSON
 * object per line. Object verdicts are written ONLY for outlines the reviewer
 * touched; an untouched outline keeps the detector's call, which is how
 * `mashpath.hitl.apply` reads a record.
 *
 * Where it writes: always to this browser (localStorage), and also to the
 * server when one answers at api/ping (served mode appends to
 * outputs/hitl/rounds/<round>/<reviewer>.jsonl). "Download my results"
 * gives the same records as a file in either mode.
 */
'use strict';
const D = window.HITL;
// Guided practice fields (serve.py build --practice): shown before the real
// round, scored by the same code, never saved anywhere.
D.practice = D.practice || [];
const APP_VERSION = 'hitl-app/2';
const CLASSES = ['fat_macro', 'fat_micro', 'vessel', 'clearing', 'artifact', 'nonliver', 'unsure'];
const CYCLE = ['fat_macro', 'vessel', 'clearing', 'artifact', 'unsure', 'fat_micro', 'nonliver'];
const LABELS = {fat_macro: 'Fat droplet (macro)', fat_micro: 'Microvesicular', vessel: 'Vessel / sinusoid',
  clearing: 'Clearing / ballooning', artifact: 'Artifact (tear, fold)', nonliver: 'Not liver',
  unsure: 'Unsure', t_rejected: 'Detector said no', t_vessel: 'Detector: vessel', t_micro: 'Detector: small/micro'};
const COLORS = {fat_macro: '#ffd400', fat_micro: '#22d3ee', vessel: '#ff5a5a', clearing: '#e879f9',
  artifact: '#a3a3a3', nonliver: '#c08457', unsure: '#ffffff', t_rejected: '#7fb2ff', t_vessel: '#ff8c8c', t_micro: '#22d3ee'};
const CALLS = D.tile_calls || {micro: ['none', 'focal', 'diffuse'],
  quality: ['ok', 'blurry', 'fold', 'edge', 'nonliver', 'unusable'],
  macro_large_present: ['yes', 'no'], macro_small_present: ['yes', 'no']};
const CALL_KEYS = {m: 'micro', l: 'macro_large_present', k: 'macro_small_present', q: 'quality'};
const KEYS = [
  ['Enter  or  →', 'save this field and go to the next'], ['←', 'previous field'],
  ['J', 'next field not yet done'], ['hover + 1–7', 'set that outline: 1 fat, 2 micro, 3 vessel, 4 clearing, 5 artifact, 6 not liver, 7 unsure'],
  ['click', 'cycle the outline (fat ↔ not fat first)'], ['hover + 0', 'reset outline to the detector’s call'],
  ['hover + S', 'fused group: right label, wrong outline'],
  ['A / E', 'paint: add fat / remove fat (click points or drag a lasso)'], ['Enter', 'close the polygon (while painting)'],
  ['Esc', 'stop painting / leave notes'], ['Backspace', 'undo last point, or delete hovered region'],
  ['hold Space', 'hide every overlay (peek at the raw tissue)'], ['O', 'overlay: all \u2192 fat only \u2192 off'],
  ['scroll, + / −', 'zoom'], ['drag', 'pan (Alt-drag while painting)'], ['0 (no hover) / Z', 'fit / native 1:1 pixels'],
  ['M  L  K  Q', 'field calls: micro, large-droplet, small-droplet, quality'],
  ['C', 'confidence 1–3'], ['W', 'label still wrong'], ['N', 'type a note'],
  ['⌘/Ctrl + Z', 'undo'], ['?', 'this help']];

const $ = (id) => document.getElementById(id);
let storageOK = true;
try { localStorage.setItem('_t', '1'); localStorage.removeItem('_t'); } catch (e) { storageOK = false; }

// ---------------------------------------------------------------- state
const S = {
  reviewer: null, slot: 1, order: [], pos: 0, server: false,
  records: {},      // tile_id -> latest Correction
  prefs: {},        // pair_id -> latest preference
  tile: null, bundle: null, img: null, ed: null, undo: [],
  view: {s: 1, ox: 0, oy: 0}, overlay: 'all', dirty: false, peek: false, hover: null, hoverRegion: -1,
  mode: null, draft: [], lasso: false, drag: null, lastInput: Date.now(),
  ppos: 0, pconf: 2,
  practice: false, prec: {}, pstep: 0, skipped: new Set(), peeked: false, tipShown: false,
};
const tileByKey = Object.fromEntries([...D.tiles, ...D.practice].map((t) => [t.key, t]));
const storeKey = () => `hitl:${D.round}:${S.reviewer}`;

function persist() {
  if (!storageOK || S.practice) return;
  try {
    localStorage.setItem(storeKey(), JSON.stringify({records: S.records, prefs: S.prefs, pos: S.pos, slot: S.slot}));
    localStorage.setItem(`hitl:${D.round}:last`, JSON.stringify({initials: $('initials').value, slot: S.slot}));
  } catch (e) { /* quota: the server or the download still has it */ }
}
function restoreLocal() {
  try { return JSON.parse(localStorage.getItem(storeKey()) || 'null'); } catch (e) { return null; }
}
function merge(into, recs, key) {
  for (const r of recs) {
    const k = r[key];
    if (!k) continue;
    if (!into[k] || (r.created || 0) >= (into[k].created || 0)) into[k] = r;
  }
}

// ---------------------------------------------------------------- server
async function api(path, body) {
  const opt = body === undefined ? {} : {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)};
  const r = await fetch(path, opt);
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
  return r.json();
}
async function detectServer() {
  if (!location.protocol.startsWith('http')) return false;
  try {
    const ctl = new AbortController();
    const t = setTimeout(() => ctl.abort(), 1500);
    const r = await fetch('api/ping', {signal: ctl.signal});
    clearTimeout(t);
    if (!r.ok) return false;
    const j = await r.json();
    return !!j.ok && (!j.rounds || j.rounds.includes(D.round));
  } catch (e) { return false; }
}

// ---------------------------------------------------------------- start
function initStart() {
  const slots = D.slots && D.slots.length ? D.slots : [1];
  const sel = $('slot');
  for (const s of slots) { const o = document.createElement('option'); o.value = s; o.textContent = s; sel.appendChild(o); }
  if (slots.length < 2) $('slotRow').style.display = 'none';
  const q = new URLSearchParams(location.search);
  let last = null;
  try { last = JSON.parse(localStorage.getItem(`hitl:${D.round}:last`) || 'null'); } catch (e) {}
  if (q.get('slot')) sel.value = q.get('slot'); else if (last && last.slot) sel.value = last.slot;
  if (q.get('initials')) $('initials').value = q.get('initials'); else if (last) $('initials').value = last.initials || '';
  const nPairs = (D.pairs || []).length;
  $('roundInfo').innerHTML = `Round <b>${D.round}</b> · ${D.tiles.length} fields in this package` +
    (nPairs ? ` · ${nPairs} A/B comparisons` : '');
  if (nPairs) { $('goPrefs').style.display = ''; $('toPrefs').style.display = ''; }
  $('keysStart').innerHTML = $('keysHelp').innerHTML = KEYS.map(([k, v]) => `<kbd>${k}</kbd><span>${v}</span>`).join('');
  if (!storageOK) {
    const w = $('storeWarn'); w.style.display = '';
    w.textContent = 'This browser will not remember your progress. Use "Download my results" before closing the tab.';
  }
  let practiced = false;
  try { practiced = !!localStorage.getItem(`hitl:${D.round}:practiced`); } catch (e) {}
  if (D.practice.length) {
    $('goPractice').style.display = ''; $('practiceNote').style.display = '';
    $('go').textContent = practiced ? 'Continue the real fields' : 'Skip the practice';
    if (!practiced) $('go').className = 'ghost';
    $('goPractice').onclick = () => begin('practice');
  }
  const dflt = D.practice.length && !practiced ? 'practice' : 'main';
  $('initials').addEventListener('keydown', (e) => { if (e.key === 'Enter') begin(dflt); });
  $('go').onclick = () => begin('main');
  $('goPrefs').onclick = () => begin('prefs');
  $('initials').focus();
}

async function begin(where) {
  const ini = $('initials').value.trim().toUpperCase().replace(/[^A-Z0-9]/g, '');
  if (!ini) { $('initials').focus(); return; }
  S.reviewer = `path:${ini}`;
  S.slot = parseInt($('slot').value || '1', 10);
  S.practice = where === 'practice';
  S.order = S.practice ? D.practice.map((p) => p.key) : (D.order[String(S.slot)] || D.tiles.map((t) => t.key));
  const loc = restoreLocal();
  if (loc) { merge(S.records, Object.values(loc.records || {}), 'tile_id'); merge(S.prefs, Object.values(loc.prefs || {}), 'pair_id'); }
  S.server = await detectServer();
  if (S.server) {
    try {
      const j = await api(`api/records?round=${encodeURIComponent(D.round)}&reviewer=${encodeURIComponent(S.reviewer)}`);
      merge(S.records, j.corrections || [], 'tile_id');
      merge(S.prefs, j.preferences || [], 'pair_id');
      // Anything this browser has that the server does not: send it now.
      const have = new Set((j.corrections || []).map((r) => `${r.tile_id}|${r.created}`));
      const missing = Object.values(S.records).filter((r) => !have.has(`${r.tile_id}|${r.created}`));
      if (missing.length) await api('api/corrections', missing);
    } catch (e) { console.warn(e); }
  }
  persist();
  $('whoami').textContent = S.practice ? 'PRACTICE — nothing you do here is saved' :
    `${S.reviewer} · reviewer ${S.slot} · ` +
    (S.server ? 'saving to the study server and this browser' : 'saving in this browser — download your results to send them');
  $('start').style.display = 'none';
  if (where === 'prefs') return showPrefs();
  $('main').style.display = '';
  const firstTodo = S.practice ? 0 : S.order.findIndex((k) => !S.records[tileByKey[k].tile_id]);
  await goto(firstTodo >= 0 ? firstTodo : 0);
}

// ---------------------------------------------------------------- practice / coach
// A practice field carries `steps`; each is satisfied by the reviewer's own
// edits (S.ed), checked by `stepDone`, so the coach box advances as they work.
//   {type:'verdict', object_id, verdict | verdicts:[..], text}
//   {type:'region', op:'add'|'remove', at:[x,y], radius, text}
//   {type:'call', key, value, text}   {type:'peek', text}   {type:'enter', text}
function curSteps() { return (S.practice && S.tile && S.tile.steps) || []; }
function centroid(poly) { return [poly.reduce((a, p) => a + p[0], 0) / poly.length, poly.reduce((a, p) => a + p[1], 0) / poly.length]; }
function stepDone(st) {
  if (!st || !S.ed) return false;
  if (st.type === 'verdict') { const v = S.ed.verdicts[st.object_id]; return !!v && (st.verdicts || [st.verdict]).includes(v.verdict); }
  if (st.type === 'region') return S.ed.regions.some((r) => r.op === (st.op || 'add') &&
    (!st.at || Math.hypot(...[0, 1].map((i) => centroid(r.polygon)[i] - st.at[i])) <= (st.radius || 60)));
  if (st.type === 'call') return S.ed.calls[st.key] === st.value;
  if (st.type === 'peek') return S.peeked;
  return st.type === 'enter';
}
function advance() {
  const st = curSteps();
  let i = 0;
  while (i < st.length && st[i].type !== 'enter' && (S.skipped.has(i) || stepDone(st[i]))) i++;
  if (i !== S.pstep) { S.pstep = i; draw(); }
  coach();
}
function stepsDone() { return curSteps().slice(S.pstep).every((s, j) => s.type === 'enter' || S.skipped.has(S.pstep + j)); }
function coach() {
  const box = $('coach');
  if (!S.practice) {
    // One reminder on the first real field of a session, then out of the way.
    const show = S.pos === 0 && !S.tipShown && !S.records[S.tile && S.tile.tile_id];
    box.style.display = show ? '' : 'none';
    if (!show) return;
    box.className = '';
    $('coachTitle').textContent = 'Reminder'; $('coachStep').textContent = '';
    $('coachText').innerHTML = 'Hover an outline and press <kbd>1</kbd>–<kbd>7</kbd>, or click it. <kbd>A</kbd> draws a missed droplet. ' +
      'Hold <kbd>Space</kbd> to see the bare tissue. <kbd>Enter</kbd> saves and moves on. <kbd>?</kbd> shows every key.';
    $('coachStatus').textContent = ''; $('coachStatus').className = 'muted';
    $('coachSkipStep').style.display = 'none'; $('coachSkipAll').style.display = 'none'; $('coachClose').style.display = '';
    return;
  }
  const st = curSteps();
  const done = stepsDone();
  box.style.display = ''; box.className = done ? 'done' : '';
  $('coachTitle').textContent = `Practice ${S.pos + 1} of ${S.order.length}`;
  $('coachStep').textContent = st.length ? `step ${Math.min(S.pstep + 1, st.length)} of ${st.length}` : '';
  const cur = st[Math.min(S.pstep, st.length - 1)];
  $('coachText').innerHTML = cur ? cur.text : 'Press <kbd>Enter</kbd>.';
  $('coachStatus').className = done ? 'ok' : 'muted';
  $('coachStatus').innerHTML = done ? 'Done. Press <kbd>Enter</kbd> to go on.' : (S.nudge ? 'Not yet — do the step above first, or skip it.' : '');
  $('coachSkipStep').style.display = done ? 'none' : ''; $('coachSkipAll').style.display = ''; $('coachClose').style.display = 'none';
}
function coachNudge() { S.nudge = true; coach(); setTimeout(() => { S.nudge = false; coach(); }, 2500); }
async function finishPractice() {
  try { localStorage.setItem(`hitl:${D.round}:practiced`, '1'); } catch (e) {}
  S.practice = false; S.prec = {}; S.tile = null; S.skipped = new Set();
  $('coach').style.display = 'none';
  $('go').textContent = 'Continue the real fields'; $('go').className = 'primary';
  await begin('main');
}
function drawCoachMarks() {
  if (!S.practice) return;
  const st = curSteps()[S.pstep];
  if (!st || stepsDone()) return;
  const lw = 1 / S.view.s;
  ctx.setLineDash([6 * lw, 4 * lw]); ctx.lineWidth = 3 * lw; ctx.strokeStyle = '#ffffff';
  if (st.type === 'verdict') {
    const c = S.bundle.candidates.find((x) => x.id === st.object_id);
    if (c) { const [x0, y0, x1, y1] = c.bbox, cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, r = Math.max(x1 - x0, y1 - y0) / 2 + 10;
      ctx.beginPath(); ctx.arc(cx, cy, r, 0, 2 * Math.PI); ctx.stroke();
      ctx.strokeStyle = '#ff2fd0'; ctx.setLineDash([]); ctx.lineWidth = 1.5 * lw; ctx.beginPath(); ctx.arc(cx, cy, r + 3 * lw, 0, 2 * Math.PI); ctx.stroke(); }
  } else if (st.type === 'region' && st.at) {
    const r = st.radius || 60;
    ctx.beginPath(); ctx.arc(st.at[0], st.at[1], r, 0, 2 * Math.PI); ctx.stroke();
    ctx.setLineDash([]); ctx.strokeStyle = '#ff2fd0'; ctx.lineWidth = 1.5 * lw;
    ctx.beginPath(); ctx.moveTo(st.at[0] - r - 8, st.at[1]); ctx.lineTo(st.at[0] - r + 8, st.at[1]); ctx.stroke();
  }
  ctx.setLineDash([]);
}

// ---------------------------------------------------------------- loading
const bundles = (D.bundles = D.bundles || {});
window.HITL_BUNDLE = (key, b) => { bundles[key] = b; };
function loadScript(src) {
  return new Promise((res, rej) => { const s = document.createElement('script'); s.src = src; s.onload = res; s.onerror = () => rej(new Error(src)); document.head.appendChild(s); });
}
async function getBundle(t) {
  if (!bundles[t.key]) await loadScript(t.bundle);
  return bundles[t.key];
}
function loadImage(src) {
  return new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = () => rej(new Error(src)); im.src = src; });
}
const imgCache = new Map();
function cachedImage(src) {
  if (!imgCache.has(src)) imgCache.set(src, loadImage(src));
  if (imgCache.size > 12) imgCache.delete(imgCache.keys().next().value);
  return imgCache.get(src);
}
function prefetch(i) {
  const k = S.order[i]; if (!k) return;
  const t = tileByKey[k]; cachedImage(t.image).catch(() => {}); getBundle(t).catch(() => {});
}

// ---------------------------------------------------------------- per-tile edits
function freshEdits(rec) {
  const ed = {verdicts: {}, regions: [], calls: {}, conf: 2, stillWrong: false, notes: '', seconds: 0, iterations: 0, overrides: {}};
  if (!rec) return ed;
  for (const o of rec.objects || []) ed.verdicts[o.object_id] = {verdict: o.verdict, split: !!o.split};
  ed.regions = (rec.regions || []).map((r) => ({op: r.op, cls: r.cls, polygon: r.polygon}));
  ed.calls = Object.assign({}, rec.tile_calls || {});
  ed.conf = rec.confidence || 2;
  ed.stillWrong = rec.label_ok === false;
  ed.notes = rec.notes || '';
  ed.seconds = rec.seconds || 0;
  ed.iterations = rec.iterations || 1;
  ed.overrides = rec.param_overrides || {};
  return ed;
}
function snapshot() { S.dirty = true; S.undo.push(JSON.stringify(S.ed)); if (S.undo.length > 200) S.undo.shift(); }
function undo() { if (!S.undo.length) return; S.ed = JSON.parse(S.undo.pop()); syncPanel(); draw(); }

function teacherDisplay(c) {
  if (c.teacher_class === 'macro') return 'fat_macro';
  if (c.teacher_class === 'micro') return 't_micro';
  if (c.teacher_class === 'vessel') return 't_vessel';
  return 't_rejected';
}
function currentClass(c) { const v = S.ed.verdicts[c.id]; return v ? v.verdict : teacherDisplay(c); }
function isFat(cls) { return cls === 'fat_macro'; }

function setVerdict(c, verdict) {
  snapshot();
  if (verdict === null) delete S.ed.verdicts[c.id];
  else S.ed.verdicts[c.id] = {verdict, split: (S.ed.verdicts[c.id] || {}).split || false};
  touch(); draw(); syncPanel();
}
function cycle(c) {
  const v = S.ed.verdicts[c.id];
  if (!v) return setVerdict(c, isFat(teacherDisplay(c)) ? 'vessel' : 'fat_macro');
  const i = CYCLE.indexOf(v.verdict);
  setVerdict(c, CYCLE[(i + 1) % CYCLE.length]);
}
function toggleSplit(c) {
  snapshot();
  const v = S.ed.verdicts[c.id] || {verdict: isFat(teacherDisplay(c)) ? 'fat_macro' : 'fat_macro', split: false};
  v.split = !v.split;
  S.ed.verdicts[c.id] = v; touch(); draw();
}

// ---------------------------------------------------------------- navigation
async function goto(i) {
  i = Math.max(0, Math.min(S.order.length - 1, i));
  S.pos = i; persist();
  const t = tileByKey[S.order[i]];
  S.tile = t; S.mode = null; S.draft = []; S.undo = []; S.hover = null; S.hoverRegion = -1; S.dirty = false;
  S.pstep = 0; S.skipped = new Set(); S.peeked = false; S.nudge = false;
  S.ed = freshEdits(S.practice ? S.prec[t.tile_id] : S.records[t.tile_id]);
  $('tileTitle').textContent = S.practice ? `Practice ${i + 1} of ${S.order.length}` : `Field ${i + 1} of ${S.order.length}`;
  if (S.practice) setSave('practice');
  else if (S.justSaved) { setSave(S.justSaved, S.justSaved === 'ok' ? 'previous field saved \u2713' : 'previous field saved in browser'); S.justSaved = null; }
  else setSave(S.records[t.tile_id] ? 'done' : 'todo');
  try {
    [S.img, S.bundle] = await Promise.all([cachedImage(t.image), getBundle(t)]);
  } catch (e) { setSave('err', 'could not load this field: ' + e.message); return; }
  if (S.tile !== t) return;      // a faster keypress moved on already
  S.paths = buildPaths(S.bundle);
  fit(); syncPanel(); draw(); progress();
  prefetch(i + 1); prefetch(i + 2);
}

function record() {
  const t = S.tile, b = S.bundle, ed = S.ed;
  const byId = Object.fromEntries(b.candidates.map((c) => [c.id, c]));
  const objects = Object.entries(ed.verdicts).map(([id, v]) => {
    const c = byId[id];
    const said = c ? (c.teacher_class === 'macro' ? 'macro' : `${c.teacher_class}:${c.reason}`) : '';
    return {object_id: parseInt(id, 10), verdict: v.verdict, teacher_said: said, split: !!v.split};
  });
  const calls = {};
  for (const [k, v] of Object.entries(ed.calls)) if (v) calls[k] = v;
  return {
    tile_id: t.tile_id, reviewer_id: S.reviewer, reviewer_kind: 'pathologist', round: D.round,
    teacher: b.teacher || D.teacher, objects, regions: ed.regions.map((r) => ({op: r.op, cls: r.cls, polygon: r.polygon})),
    tile_calls: calls, param_overrides: ed.overrides || {}, label_ok: !ed.stillWrong, confidence: ed.conf,
    iterations: (ed.iterations || 0) + 1, notes: ed.notes.trim(), created: Date.now() / 1000,
    schema_version: 1, seconds: Math.round(ed.seconds * 10) / 10, client: APP_VERSION,
  };
}

async function save() {
  if (S.mode && S.draft.length >= 3) closeDraft();
  const rec = record();
  if (S.practice) { S.prec[rec.tile_id] = rec; setSave('practice'); return true; }   // never stored, never sent
  S.records[rec.tile_id] = rec; S.ed.iterations = rec.iterations;
  persist();
  if (!S.server) { setSave('local'); return true; }
  try { await api('api/corrections', [rec]); setSave('ok'); return true; }
  catch (e) { setSave('err', e.message); return false; }
}
// Leaving a field any way but "Save & next" saves it only if something was
// changed: browsing back through the round must not mark fields as reviewed.
async function leave() { if (S.dirty) await save(); }
async function next() {
  if (S.practice) {
    if (!stepsDone()) { coachNudge(); return; }
    await save(); progress();
    if (S.pos < S.order.length - 1) await goto(S.pos + 1); else await finishPractice();
    return;
  }
  const ok = await save(); S.justSaved = ok ? (S.server ? 'ok' : 'local') : null; progress();
  if (S.pos < S.order.length - 1) await goto(S.pos + 1); else done();
}
function done() {
  setSave(S.server ? 'ok' : 'local', S.server ? 'all fields saved' : 'all done — please download your results');
  if (!S.server) setTimeout(() => { if (confirm('That was the last field. Download your results file now?')) exportJSONL(); }, 50);
}
function jumpTodo() {
  for (let d = 1; d <= S.order.length; d++) {
    const i = (S.pos + d) % S.order.length;
    if (!S.records[tileByKey[S.order[i]].tile_id]) return goto(i);
  }
}
function setSave(kind, msg) {
  const p = $('saveState'); p.className = 'pill';
  if (kind === 'ok') { p.classList.add('ok'); p.textContent = msg || 'saved ✓'; }
  else if (kind === 'local') { p.classList.add('local'); p.textContent = msg || 'saved in browser'; }
  else if (kind === 'err') { p.classList.add('err'); p.textContent = 'NOT saved to server — kept in browser'; p.title = msg || ''; }
  else if (kind === 'done') { p.classList.add('ok'); p.textContent = 'done earlier ✓'; }
  else if (kind === 'practice') { p.classList.add('local'); p.textContent = 'practice — not saved'; }
  else p.textContent = 'not saved yet';
}
function progress() {
  if (S.practice) {
    const d = S.order.filter((k) => S.prec[tileByKey[k].tile_id]).length;
    $('bar').style.width = `${(100 * d) / S.order.length}%`;
    $('progText').textContent = `${d} / ${S.order.length} practice fields`;
    return;
  }
  const done = S.order.filter((k) => S.records[tileByKey[k].tile_id]).length;
  $('bar').style.width = `${(100 * done) / S.order.length}%`;
  const secs = Object.values(S.records).map((r) => r.seconds).filter((x) => x > 0).sort((a, b) => a - b);
  let eta = '';
  if (secs.length >= 3) {
    const med = secs[Math.floor(secs.length / 2)];
    const left = Math.round(((S.order.length - done) * med) / 60);
    eta = ` · ~${left} min left at your pace (${Math.round(med)} s/field)`;
  }
  $('progText').textContent = `${done} / ${S.order.length} done${eta}`;
}

// ---------------------------------------------------------------- export / import
function download(name, text) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], {type: 'application/x-ndjson'}));
  a.download = name; document.body.appendChild(a); a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 500);
}
function exportJSONL() {
  const who = S.reviewer.replace(/[^A-Za-z0-9_-]/g, '_');
  const recs = Object.values(S.records).sort((a, b) => a.created - b.created);
  download(`${D.round}__${who}.jsonl`, recs.map((r) => JSON.stringify(r)).join('\n') + '\n');
  const prefs = Object.values(S.prefs);
  if (prefs.length) download(`${D.round}__${who}.prefs.jsonl`, prefs.map((r) => JSON.stringify(r)).join('\n') + '\n');
}
function importFile(f) {
  const rd = new FileReader();
  rd.onload = async () => {
    const lines = String(rd.result).split(/\r?\n/).filter((l) => l.trim());
    const recs = [], prefs = [];
    for (const l of lines) {
      try { const j = JSON.parse(l); if (j.pair_id) prefs.push(j); else if (j.tile_id && j.round === D.round) recs.push(j); } catch (e) {}
    }
    merge(S.records, recs.filter((r) => r.reviewer_id === S.reviewer), 'tile_id');
    merge(S.prefs, prefs.filter((r) => r.reviewer_id === S.reviewer), 'pair_id');
    persist();
    if (S.server && recs.length) { try { await api('api/corrections', recs.filter((r) => r.reviewer_id === S.reviewer)); } catch (e) {} }
    alert(`Restored ${recs.length} field(s) and ${prefs.length} comparison(s).`);
    goto(S.pos);
  };
  rd.readAsText(f);
}

// ---------------------------------------------------------------- geometry
function ringPath(rings) {
  const p = new Path2D();
  for (const ring of rings || []) {
    if (!ring.length) continue;
    p.moveTo(ring[0][0] + 0.5, ring[0][1] + 0.5);
    for (let i = 1; i < ring.length; i++) p.lineTo(ring[i][0] + 0.5, ring[i][1] + 0.5);
    p.closePath();
  }
  return p;
}
function buildPaths(b) {
  const out = {};
  for (const c of b.candidates) {
    const area = (c.bbox[2] - c.bbox[0]) * (c.bbox[3] - c.bbox[1]);
    out[c.id] = {full: ringPath(c.contour), label: c.label_contour ? ringPath(c.label_contour) : null, area};
  }
  return out;
}
const hitCtx = document.createElement('canvas').getContext('2d');
function hitTest(x, y) {
  let best = null, bestA = Infinity;
  for (const c of S.bundle.candidates) {
    const [x0, y0, x1, y1] = c.bbox;
    const pad = Math.max(2, 4 / S.view.s);
    if (x < x0 - pad || x > x1 + pad || y < y0 - pad || y > y1 + pad) continue;
    const P = S.paths[c.id];
    const inside = hitCtx.isPointInPath(P.full, x, y, 'evenodd');
    // Tiny droplets: a near miss counts, or they are unclickable at fit zoom.
    const near = !inside && (x1 - x0) * S.view.s < 14;
    if ((inside || near) && P.area < bestA) { best = c; bestA = P.area; }
  }
  return best;
}
function regionAt(x, y) {
  for (let i = S.ed.regions.length - 1; i >= 0; i--) {
    const r = S.ed.regions[i];
    if (hitCtx.isPointInPath(ringPath([r.polygon.map((p) => [p[0] - 0.5, p[1] - 0.5])]), x, y)) return i;
  }
  return -1;
}

// ---------------------------------------------------------------- drawing
const cv = $('cv'), ctx = cv.getContext('2d');
function resize() {
  const r = $('stage').getBoundingClientRect(), d = window.devicePixelRatio || 1;
  cv.width = Math.round(r.width * d); cv.height = Math.round(r.height * d);
  cv._d = d; cv._w = r.width; cv._h = r.height;
}
function fit() {
  resize();
  const w = S.img.naturalWidth, h = S.img.naturalHeight;
  const s = Math.min(cv._w / w, cv._h / h) * 0.97;
  S.view = {s, ox: (cv._w - w * s) / 2, oy: (cv._h - h * s) / 2};
}
function zoomAt(f, sx, sy) {
  const v = S.view, ns = Math.max(0.2, Math.min(24, v.s * f));
  v.ox = sx - ((sx - v.ox) * ns) / v.s; v.oy = sy - ((sy - v.oy) * ns) / v.s; v.s = ns; draw();
}
function zoomTo(s) {
  const cx = cv._w / 2, cy = cv._h / 2; zoomAt(s / S.view.s, cx, cy);
}
function toTile(e) {
  const r = cv.getBoundingClientRect();
  const sx = e.clientX - r.left, sy = e.clientY - r.top;
  return {sx, sy, x: (sx - S.view.ox) / S.view.s, y: (sy - S.view.oy) / S.view.s};
}
function draw() {
  if (!S.img || !S.bundle) return;
  const d = cv._d || 1, v = S.view;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = '#101113'; ctx.fillRect(0, 0, cv.width, cv.height);
  ctx.setTransform(d * v.s, 0, 0, d * v.s, d * v.ox, d * v.oy);
  ctx.imageSmoothingEnabled = v.s < 2;
  ctx.drawImage(S.img, 0, 0);
  $('zoomText').textContent = `${v.s.toFixed(v.s < 1 ? 2 : 1)}×`;
  drawCoachMarks();
  const show = S.overlay !== 'off' && !S.peek;
  $('modeBadge').className = S.peek || S.overlay !== 'all' ? 'peek' : (S.mode || '');
  $('modeBadge').textContent = S.peek ? 'overlay hidden' : S.overlay === 'off' ? 'overlay off (O)' : S.overlay === 'fat' ? 'fat only (O)' : S.mode === 'add' ? 'ADD fat — paint' : S.mode === 'remove' ? 'REMOVE fat — paint' : '';
  if (!show) return;
  const lw = 1 / v.s;
  for (const c of S.bundle.candidates) {
    const cls = currentClass(c), P = S.paths[c.id], col = COLORS[cls];
    if (S.overlay === 'fat' && cls !== 'fat_macro') continue;
    const explicit = !!S.ed.verdicts[c.id];
    const hov = S.hover && S.hover.id === c.id;
    ctx.setLineDash([]);
    if (cls === 'fat_macro') {
      ctx.fillStyle = 'rgba(255,212,0,0.30)';
      ctx.fill(!explicit && P.label ? P.label : P.full, 'evenodd');
      ctx.strokeStyle = col; ctx.lineWidth = (hov ? 3 : 1.6) * lw;
      ctx.stroke(!explicit && P.label ? P.label : P.full);
    } else if (cls.startsWith('t_')) {
      ctx.setLineDash(cls === 't_micro' ? [2 * lw, 2 * lw] : [4 * lw, 3 * lw]);
      ctx.strokeStyle = cls === 't_vessel' ? 'rgba(255,140,140,0.85)' : cls === 't_micro' ? 'rgba(34,211,238,0.7)' : 'rgba(127,178,255,0.85)';
      ctx.lineWidth = (hov ? 2.6 : 1.1) * lw; ctx.stroke(P.full);
    } else {
      if (cls === 'unsure') ctx.setLineDash([2 * lw, 2 * lw]);
      ctx.strokeStyle = col; ctx.lineWidth = (hov ? 3.2 : 2) * lw; ctx.stroke(P.full);
      ctx.fillStyle = col + '22'; ctx.fill(P.full, 'evenodd');
    }
    if (explicit) {   // a mark on everything the reviewer changed
      ctx.setLineDash([]);
      const [x0, y0] = c.bbox;
      ctx.fillStyle = '#fff'; ctx.beginPath(); ctx.arc(x0, y0, 2.6 * lw, 0, 2 * Math.PI); ctx.fill();
      if (S.ed.verdicts[c.id].split) { ctx.fillStyle = '#f97316'; ctx.font = `${11 * lw}px sans-serif`; ctx.fillText('split', x0 + 4 * lw, y0 - 2 * lw); }
    }
  }
  ctx.setLineDash([]);
  S.ed.regions.forEach((r, i) => {
    const p = ringPath([r.polygon.map((q) => [q[0] - 0.5, q[1] - 0.5])]);
    const add = r.op === 'add';
    ctx.fillStyle = add ? (r.cls === 'fat_micro' ? 'rgba(34,211,238,0.28)' : 'rgba(63,185,80,0.32)') : 'rgba(248,81,73,0.30)';
    ctx.fill(p);
    ctx.strokeStyle = add ? '#3fb950' : '#f85149'; ctx.lineWidth = (i === S.hoverRegion ? 3 : 1.5) * lw; ctx.stroke(p);
  });
  if (S.mode && S.draft.length) {
    ctx.strokeStyle = S.mode === 'add' ? '#3fb950' : '#f85149'; ctx.lineWidth = 1.8 * lw;
    ctx.beginPath(); ctx.moveTo(S.draft[0][0], S.draft[0][1]);
    for (const p of S.draft.slice(1)) ctx.lineTo(p[0], p[1]);
    if (S.cursor) ctx.lineTo(S.cursor.x, S.cursor.y);
    ctx.stroke();
    ctx.fillStyle = '#fff'; ctx.beginPath(); ctx.arc(S.draft[0][0], S.draft[0][1], 3.5 * lw, 0, 2 * Math.PI); ctx.fill();
  }
}

// ---------------------------------------------------------------- side panel
function seg(key, values, current, onPick) {
  const wrap = document.createElement('span'); wrap.className = 'seg';
  for (const v of values) {
    const b = document.createElement('button'); b.textContent = v === null ? '–' : v;
    if (v === current || (v === null && !current)) b.classList.add('on');
    b.onclick = () => onPick(v); wrap.appendChild(b);
  }
  return wrap;
}
function syncPanel() {
  const counts = {};
  for (const c of S.bundle.candidates) { const k = currentClass(c); counts[k] = (counts[k] || 0) + 1; }
  const changed = Object.keys(S.ed.verdicts).length;
  $('objCount').textContent = `${S.bundle.candidates.length} outlined · ${changed} changed`;
  $('legend').innerHTML = ['fat_macro', 't_rejected', 't_vessel', 't_micro', 'vessel', 'clearing', 'artifact', 'fat_micro', 'nonliver', 'unsure']
    .map((k, i) => `<div><span class="sw" style="border-color:${COLORS[k]};${k === 'fat_macro' ? 'background:rgba(255,212,0,.35)' : ''}${k.startsWith('t_') ? ';border-style:dashed' : ''}"></span>${LABELS[k]}${CLASSES.includes(k) ? ` <kbd>${CLASSES.indexOf(k) + 1}</kbd>` : ''} <span class="muted">${counts[k] || ''}</span></div>`).join('');
  document.querySelectorAll('.call').forEach((el) => {
    const key = el.dataset.key;
    const old = el.querySelector('.seg'); if (old) old.remove();
    if (key === '__conf') {
      el.appendChild(seg(key, [1, 2, 3], S.ed.conf, (v) => { snapshot(); S.ed.conf = v; touch(); syncPanel(); }));
    } else {
      el.appendChild(seg(key, [null, ...CALLS[key]], S.ed.calls[key] || null, (v) => { snapshot(); S.ed.calls[key] = v; touch(); syncPanel(); }));
    }
  });
  $('stillWrong').checked = S.ed.stillWrong;
  if (document.activeElement !== $('notes')) $('notes').value = S.ed.notes;
  $('addBtn').classList.toggle('on', S.mode === 'add');
  $('remBtn').classList.toggle('on', S.mode === 'remove'); $('remBtn').classList.add('rem');
  $('regionList').innerHTML = S.ed.regions.map((r, i) => `<div>${i + 1}. ${r.op} ${r.cls} · ${r.polygon.length} pts</div>`).join('');
  const rec = S.practice ? null : S.records[S.tile.tile_id];
  $('tileFlags').textContent = rec ? '· done' : '';
  if (S.practice) advance(); else coach();
}
function cycleCall(key) {
  snapshot();
  const vals = [null, ...CALLS[key]];
  const i = vals.indexOf(S.ed.calls[key] || null);
  S.ed.calls[key] = vals[(i + 1) % vals.length]; touch(); syncPanel();
}

// ---------------------------------------------------------------- painting
function startMode(m) {
  if (S.mode === m) { stopMode(); return; }
  if (S.draft.length >= 3) closeDraft();
  S.mode = m; S.draft = []; syncPanel(); draw();
}
function stopMode() { if (S.draft.length >= 3) closeDraft(); S.mode = null; S.draft = []; syncPanel(); draw(); }
function closeDraft() {
  if (S.draft.length < 3) { S.draft = []; return; }
  snapshot();
  const cls = S.mode === 'add' && $('microPaint').checked ? 'fat_micro' : 'fat_macro';
  const W = S.img.naturalWidth, H = S.img.naturalHeight;
  const poly = S.draft.map((p) => [Math.round(Math.max(0, Math.min(W, p[0])) * 10) / 10, Math.round(Math.max(0, Math.min(H, p[1])) * 10) / 10]);
  S.ed.regions.push({op: S.mode === 'remove' ? 'remove' : 'add', cls, polygon: poly});
  S.draft = []; touch(); syncPanel(); draw();
}

// ---------------------------------------------------------------- input
function touch() { S.lastInput = Date.now(); }
cv.addEventListener('wheel', (e) => { e.preventDefault(); const p = toTile(e); zoomAt(Math.exp(-e.deltaY * 0.0015), p.sx, p.sy); touch(); }, {passive: false});
cv.addEventListener('contextmenu', (e) => e.preventDefault());
cv.addEventListener('mousedown', (e) => {
  touch();
  const p = toTile(e);
  const panBtn = e.button === 1 || e.button === 2 || (S.mode && e.altKey);
  S.drag = {sx: p.sx, sy: p.sy, ox: S.view.ox, oy: S.view.oy, moved: false, pan: panBtn || !S.mode, button: e.button, start: p};
  if (S.mode && !panBtn && e.button === 0) { S.lasso = false; }
});
window.addEventListener('mousemove', (e) => {
  if (!S.img || $('main').style.display === 'none') return;
  const p = toTile(e);
  S.cursor = p;
  if (S.drag) {
    const dx = p.sx - S.drag.sx, dy = p.sy - S.drag.sy;
    if (Math.hypot(dx, dy) > 4) S.drag.moved = true;
    if (S.drag.pan && S.drag.moved) { $('stage').classList.add('panning'); S.view.ox = S.drag.ox + dx; S.view.oy = S.drag.oy + dy; draw(); return; }
    if (S.mode && S.drag.moved && !S.drag.pan) {   // freehand lasso
      if (!S.lasso) { S.lasso = true; if (!S.draft.length) S.draft.push([S.drag.start.x, S.drag.start.y]); }
      const last = S.draft[S.draft.length - 1];
      if (Math.hypot((p.x - last[0]) * S.view.s, (p.y - last[1]) * S.view.s) > 3) S.draft.push([p.x, p.y]);
      draw(); return;
    }
  }
  if (e.target !== cv) return;
  const h = S.mode ? null : hitTest(p.x, p.y);
  const hr = S.mode ? -1 : (h ? -1 : regionAt(p.x, p.y));
  if ((h && h.id) !== (S.hover && S.hover.id) || hr !== S.hoverRegion) { S.hover = h; S.hoverRegion = hr; draw(); }
  const tip = $('tip');
  if (h) {
    const cls = currentClass(h);
    tip.style.display = 'block'; tip.style.left = `${p.sx + 14}px`; tip.style.top = `${p.sy + 10}px`;
    tip.textContent = `#${h.id} · ${LABELS[cls]}${S.ed.verdicts[h.id] ? ' (yours)' : ''} · ${h.area_um2} µm²` +
      (h.diameter_um ? ` · ⌀${h.diameter_um} µm` : '') + (S.ed.verdicts[h.id] ? '' : ` · detector: ${h.teacher_class}${h.reason && h.reason !== 'accepted' ? ' (' + h.reason + ')' : ''}`);
  } else tip.style.display = 'none';
  if (S.mode && S.draft.length) draw();
});
window.addEventListener('mouseup', (e) => {
  if (!S.drag) return;
  const d = S.drag; S.drag = null; $('stage').classList.remove('panning');
  if (e.target !== cv && !d.moved) return;
  const p = toTile(e);
  if (S.mode && !d.pan) {
    if (S.lasso) { S.lasso = false; closeDraft(); return; }
    if (d.moved) return;
    if (S.draft.length >= 3) {
      const f = S.draft[0];
      if (Math.hypot((p.x - f[0]) * S.view.s, (p.y - f[1]) * S.view.s) < 9) { closeDraft(); return; }
    }
    S.draft.push([p.x, p.y]); draw(); return;
  }
  if (d.moved || d.button !== 0) return;
  const c = hitTest(p.x, p.y);
  if (c) { if (e.shiftKey) setVerdict(c, null); else cycle(c); }
});
cv.addEventListener('dblclick', () => { if (S.mode) stopMode(); });

document.addEventListener('keydown', async (e) => {
  if ($('main').style.display === 'none') return;
  if ($('help').style.display !== 'none') { if (e.key === 'Escape' || e.key === '?') $('help').style.display = 'none'; return; }
  touch();
  const inText = document.activeElement === $('notes');
  if (inText) { if (e.key === 'Escape') { $('notes').blur(); } return; }
  const k = e.key.toLowerCase();
  if ((e.metaKey || e.ctrlKey) && k === 'z') { e.preventDefault(); undo(); return; }
  if (e.metaKey || e.ctrlKey) return;
  if (e.key === ' ') { e.preventDefault(); if (!S.peek) { S.peek = true; draw(); } return; }
  if (S.mode) {
    // Enter closes the shape AND leaves paint mode, so the next Enter saves
    // the field: one A, one shape, one Enter to close, one Enter to move on.
    // (Found in rehearsal: staying in paint mode swallowed the second Enter.)
    if (e.key === 'Enter') { e.preventDefault(); stopMode(); return; }
    if (e.key === 'Escape') { stopMode(); return; }
    if (e.key === 'Backspace') { e.preventDefault(); S.draft.pop(); draw(); return; }
  }
  if (e.key === 'Enter' || e.key === 'ArrowRight') { e.preventDefault(); await next(); return; }
  if (e.key === 'ArrowLeft') { e.preventDefault(); await leave(); await goto(S.pos - 1); return; }
  if (e.key === 'Backspace' && S.hoverRegion >= 0) { e.preventDefault(); snapshot(); S.ed.regions.splice(S.hoverRegion, 1); S.hoverRegion = -1; touch(); syncPanel(); draw(); return; }
  if (e.key === '?') { $('help').style.display = ''; return; }
  if (/^[1-7]$/.test(e.key) && S.hover) { setVerdict(S.hover, CLASSES[parseInt(e.key, 10) - 1]); return; }
  if (e.key === '0') { if (S.hover) setVerdict(S.hover, null); else { fit(); draw(); } return; }
  if (k === 's' && S.hover) { toggleSplit(S.hover); return; }
  if (k === 'a') return startMode('add');
  if (k === 'e') return startMode('remove');
  if (k === 'o') { S.overlay = {all: 'fat', fat: 'off', off: 'all'}[S.overlay]; draw(); return; }
  if (k === 'z') { zoomTo(S.view.s >= 0.99 && S.view.s <= 1.01 ? 2 : 1); return; }
  if (e.key === '+' || e.key === '=') { zoomAt(1.25, cv._w / 2, cv._h / 2); return; }
  if (e.key === '-' || e.key === '_') { zoomAt(0.8, cv._w / 2, cv._h / 2); return; }
  if (k === 'j') { await leave(); jumpTodo(); return; }
  if (k === 'c') { snapshot(); S.ed.conf = (S.ed.conf % 3) + 1; syncPanel(); return; }
  if (k === 'w') { snapshot(); S.ed.stillWrong = !S.ed.stillWrong; syncPanel(); return; }
  if (k === 'n') { e.preventDefault(); $('notes').focus(); return; }
  if (CALL_KEYS[k]) { cycleCall(CALL_KEYS[k]); return; }
  if (e.key === 'Escape') { S.hover = null; draw(); }
});
document.addEventListener('keyup', (e) => { if (e.key === ' ' && S.peek) { S.peek = false; S.peeked = true; draw(); drawPairs(); if (S.practice) advance(); } });
$('coachSkipStep').onclick = () => { S.skipped.add(S.pstep); advance(); };
$('coachSkipAll').onclick = () => finishPractice();
$('coachClose').onclick = () => { S.tipShown = true; $('coach').style.display = 'none'; };
document.addEventListener('visibilitychange', () => { if (document.visibilityState === 'hidden' && S.ed) persist(); });
setInterval(() => {
  if (document.visibilityState !== 'visible' || Date.now() - S.lastInput > 60000) return;
  if ($('main').style.display !== 'none' && S.ed) S.ed.seconds += 1;
  else if ($('prefs').style.display !== 'none') S.pseconds = (S.pseconds || 0) + 1;
}, 1000);
window.addEventListener('mousemove', touch, {passive: true});
// A clicked button or checkbox keeps focus, and then Space/Enter -- which are
// shortcuts here -- would also "press" it: Enter would save twice, Space would
// tick a box. Hand focus back to the page after every pointer interaction.
document.addEventListener('mouseup', () => {
  const a = document.activeElement;
  if (a && (a.tagName === 'BUTTON' || (a.tagName === 'INPUT' && a.type === 'checkbox'))) setTimeout(() => a.blur(), 0);
});
window.addEventListener('resize', () => { if (S.img && $('main').style.display !== 'none') { fit(); draw(); } if ($('prefs').style.display !== 'none') { fitPairs(); drawPairs(); } });
window.addEventListener('beforeunload', () => persist());

$('notes').addEventListener('input', () => { S.ed.notes = $('notes').value; S.dirty = true; });
$('stillWrong').addEventListener('change', () => { S.ed.stillWrong = $('stillWrong').checked; S.dirty = true; });
$('addBtn').onclick = () => startMode('add');
$('remBtn').onclick = () => startMode('remove');
$('nextBtn').onclick = () => next();
$('prevBtn').onclick = async () => { await leave(); goto(S.pos - 1); };
$('jumpBtn').onclick = async () => { await leave(); jumpTodo(); };
$('exportBtn').onclick = exportJSONL;
$('importFile').onchange = (e) => { if (e.target.files[0]) importFile(e.target.files[0]); };
$('helpBtn').onclick = () => { $('help').style.display = ''; };
$('helpClose').onclick = () => { $('help').style.display = 'none'; };
document.querySelectorAll('.zoomctl button').forEach((b) => b.onclick = () => { const z = b.dataset.z; if (z === 'fit') { fit(); draw(); } else zoomTo(parseFloat(z)); });
$('toPrefs').onclick = async () => { await leave(); $('main').style.display = 'none'; showPrefs(); };
$('backToMain').onclick = async () => { $('prefs').style.display = 'none'; $('main').style.display = ''; if (!S.tile) { await goto(S.pos); } else { fit(); draw(); } };

// ================================================================ A/B preferences
/* Two candidate masks for one field, side by side, zoom-locked. Which mask is
 * shown on the left is a per-reviewer, per-pair coin (hash of both ids), and
 * the choice is stored in terms of the pair's own `first`/`second`, never in
 * terms of screen side -- so a left-side bias is measurable and removable. */
const P = {img: null, ov: {}, view: {s: 1, ox: 0, oy: 0}, pair: null};
function hash(s) { let h = 2166136261; for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); } return h >>> 0; }
function leftIsFirst(pair) { return hash(`${pair.pair_id}|${S.reviewer}`) % 2 === 0; }
async function showPrefs() {
  $('prefs').style.display = '';
  if (!S.reviewer) return;
  const firstTodo = D.pairs.findIndex((p) => !S.prefs[p.pair_id]);
  await gotoPair(firstTodo >= 0 ? firstTodo : 0);
}
async function gotoPair(i) {
  i = Math.max(0, Math.min(D.pairs.length - 1, i)); S.ppos = i;
  const pr = D.pairs[i]; P.pair = pr; S.pseconds = 0;
  const lf = leftIsFirst(pr);
  const [img, a, b] = await Promise.all([cachedImage(pr.image), loadImage(lf ? pr.first.overlay : pr.second.overlay), loadImage(lf ? pr.second.overlay : pr.first.overlay)]);
  P.img = img; P.ov = {A: a, B: b};
  const prev = S.prefs[pr.pair_id];
  S.pconf = prev ? prev.confidence : 2; $('pconf').textContent = S.pconf;
  $('prefTitle').textContent = `comparison ${i + 1} of ${D.pairs.length}` + (prev ? ' · done' : '');
  const n = D.pairs.filter((p) => S.prefs[p.pair_id]).length;
  $('pbar').style.width = `${(100 * n) / D.pairs.length}%`; $('pprogText').textContent = `${n} / ${D.pairs.length}`;
  fitPairs(); drawPairs();
}
function fitPairs() {
  const c = $('cvA'), r = c.getBoundingClientRect(), d = window.devicePixelRatio || 1;
  for (const id of ['cvA', 'cvB']) { const k = $(id); k.width = Math.round(r.width * d); k.height = Math.round(r.height * d); }
  if (!P.img) return;
  const s = Math.min(r.width / P.img.naturalWidth, r.height / P.img.naturalHeight) * 0.97;
  P.view = {s, ox: (r.width - P.img.naturalWidth * s) / 2, oy: (r.height - P.img.naturalHeight * s) / 2, d};
}
function drawPairs() {
  if (!P.img || $('prefs').style.display === 'none') return;
  for (const [id, side] of [['cvA', 'A'], ['cvB', 'B']]) {
    const k = $(id), c = k.getContext('2d'), v = P.view;
    c.setTransform(1, 0, 0, 1, 0, 0); c.fillStyle = '#101113'; c.fillRect(0, 0, k.width, k.height);
    c.setTransform(v.d * v.s, 0, 0, v.d * v.s, v.d * v.ox, v.d * v.oy);
    c.imageSmoothingEnabled = v.s < 2;
    c.drawImage(P.img, 0, 0);
    if (!S.peek) c.drawImage(P.ov[side], 0, 0);
  }
}
for (const id of ['cvA', 'cvB']) {
  const k = $(id);
  k.addEventListener('wheel', (e) => { e.preventDefault(); const r = k.getBoundingClientRect(); const sx = e.clientX - r.left, sy = e.clientY - r.top; const v = P.view, ns = Math.max(0.2, Math.min(24, v.s * Math.exp(-e.deltaY * 0.0015))); v.ox = sx - ((sx - v.ox) * ns) / v.s; v.oy = sy - ((sy - v.oy) * ns) / v.s; v.s = ns; drawPairs(); touch(); }, {passive: false});
  k.addEventListener('mousedown', (e) => { P.drag = {x: e.clientX, y: e.clientY, ox: P.view.ox, oy: P.view.oy}; });
}
window.addEventListener('mousemove', (e) => { if (P.drag) { P.view.ox = P.drag.ox + e.clientX - P.drag.x; P.view.oy = P.drag.oy + e.clientY - P.drag.y; drawPairs(); } });
window.addEventListener('mouseup', () => { P.drag = null; });
async function pick(screenChoice) {
  const pr = P.pair, lf = leftIsFirst(pr);
  const map = {a: lf ? 'first' : 'second', b: lf ? 'second' : 'first', tie: 'tie', both_bad: 'both_bad'};
  const rec = {pair_id: pr.pair_id, tile_id: pr.tile_id, reviewer_id: S.reviewer, reviewer_kind: 'pathologist', round: D.round,
    first_source: pr.first.source, second_source: pr.second.source, shown_left: lf ? 'first' : 'second',
    choice: map[screenChoice], confidence: S.pconf, seconds: S.pseconds || 0, created: Date.now() / 1000, client: APP_VERSION};
  S.prefs[pr.pair_id] = rec; persist();
  const st = $('psaveState'); st.className = 'pill';
  if (S.server) { try { await api('api/preferences', [rec]); st.classList.add('ok'); st.textContent = 'saved ✓'; } catch (e) { st.classList.add('err'); st.textContent = 'NOT saved to server'; } }
  else { st.classList.add('local'); st.textContent = 'saved in browser'; }
  if (S.ppos < D.pairs.length - 1) await gotoPair(S.ppos + 1); else { $('prefTitle').textContent = 'all comparisons done'; }
}
document.querySelectorAll('.pairbar button').forEach((b) => b.onclick = () => pick(b.dataset.pick));
document.addEventListener('keydown', (e) => {
  if ($('prefs').style.display === 'none' || !S.reviewer) return;
  touch();
  if (e.key === ' ') { e.preventDefault(); if (!S.peek) { S.peek = true; drawPairs(); } return; }
  if (e.key === '1') pick('a'); else if (e.key === '2') pick('b'); else if (e.key === '3') pick('tie'); else if (e.key === '4') pick('both_bad');
  else if (e.key === 'ArrowLeft') gotoPair(S.ppos - 1); else if (e.key === 'ArrowRight') gotoPair(S.ppos + 1);
  else if (e.key.toLowerCase() === 'c') { S.pconf = (S.pconf % 3) + 1; $('pconf').textContent = S.pconf; }
});

initStart();
