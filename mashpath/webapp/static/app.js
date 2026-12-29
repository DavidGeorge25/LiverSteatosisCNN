'use strict';
const $ = (s, r = document) => r.querySelector(s);
const NS = 'http://www.w3.org/2000/svg';
function h(tag, props, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else if (k === 'style') e.style.cssText = v;
    else e.setAttribute(k === 'cls' ? 'class' : k, v === true ? '' : v);
  }
  e.append(...kids.flat(9).filter(k => k != null && k !== false));
  return e;
}
function s(tag, props, ...kids) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(props || {})) if (v != null) k.startsWith('on') ? e.addEventListener(k.slice(2), v) : e.setAttribute(k === 'cls' ? 'class' : k, v);
  e.append(...kids.flat(9).filter(k => k != null));
  return e;
}
const ICON = {
  plus: 'M8 3v10M3 8h10', minus: 'M3 8h10', home: 'M2.5 6V2.5H6M10 2.5h3.5V6M13.5 10v3.5H10M6 13.5H2.5V10', back: 'M10 3 5 8l5 5', check: 'M3 8.5 6.5 12 13 4.5',
  warn: 'M8 2 14.5 13.5h-13zM8 6.5v3.2M8 11.6v.1', trash: 'M3 4.5h10M6.5 4.5V3h3v1.5M4.5 4.5l.6 8.5h5.8l.6-8.5', lasso: 'M8 3c3.3 0 6 1.6 6 3.9s-2.700 3.800-6 3.800-6-1.500-6-3.800S4.700 3 8 3zM5 10.500c-1 1 .3 2.500-1.500 3',
  no: 'M8 2.500a5.500 5.500 0 1 0 0 11 5.500 5.500 0 0 0 0-11zM4.200 4.200l7.600 7.600', file: 'M4 2h5l3 3v9H4zM9 2v3h3', down: 'M8 2.500v7.500M4.800 7 8 10.200 11.200 7M3 13.500h10', pen: 'M3 13l.6-2.800L11 2.800l2.200 2.200-7.400 7.400z', x: 'M4 4l8 8M12 4l-8 8',
};
const icon = n => s('svg', {cls: 'i', viewBox: '0 0 16 16', 'aria-hidden': 'true'}, s('path', {d: ICON[n]}));
const fmt = (v, d = 1) => v == null || isNaN(v) ? 'n/a' : Number(v).toLocaleString('en-CA', {minimumFractionDigits: d, maximumFractionDigits: d});
const pct = v => v == null ? 'n/a' : fmt(v, v < 1 ? 2 : 1) + '%';
const when = t => t ? new Date(t).toLocaleString('en-CA', {year: 'numeric', month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit'}) : '';
const size = b => b > 1e9 ? fmt(b / 1e9, 1) + ' GB' : b > 1e6 ? fmt(b / 1e6, 0) + ' MB' : fmt(b / 1e3, 0) + ' kB';
const me = {get name() { return localStorage.getItem('reviewer') || ''; }, set name(v) { localStorage.setItem('reviewer', v); }};
let STATUS = null, leave = [], route = 0;

function toast(text, bad) {
  const t = $('#toast'); t.textContent = text; t.className = 'on' + (bad ? ' bad' : '');
  clearTimeout(toast.t); toast.t = setTimeout(() => { t.className = ''; }, bad ? 7000 : 3200);
}
async function api(path, method = 'GET', body) {
  let r;
  try {
    r = await fetch('/api/' + path, {method, headers: {'X-MASHPath': '1', 'X-Reviewer': encodeURIComponent(me.name)}, body: method === 'GET' ? undefined : JSON.stringify(body || {})});
  } catch { throw new Error('The app\'s server is not answering. Check that it is still running.'); }
  if (r.status === 401) { location.reload(); throw new Error('Your session has ended. Please sign in again.'); }
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || 'The request failed.');
  return j;
}
const attempt = f => async (...a) => { try { return await f(...a); } catch (e) { toast(e.message, true); } };
function go(url) { history.pushState(null, '', url); show(); }
const link = (url, props, ...kids) => h('a', {href: url, ...props, onclick: e => { if (e.metaKey || e.ctrlKey || e.shiftKey) return; e.preventDefault(); e.stopPropagation(); go(url); }}, ...kids);
addEventListener('popstate', () => show());

function dialog(title, ...kids) {
  const d = h('dialog', {'aria-label': title}, h('form', {cls: 'dlg', method: 'dialog'}, h('h1', null, title), ...kids));
  d.addEventListener('close', () => d.remove());
  document.body.append(d); d.showModal();
  return d;
}
function confirmBox(title, text, action, run, danger) {
  const d = dialog(title, h('p', {cls: 'muted'}, text), h('div', {cls: 'bar'}, h('button', {cls: 'btn', value: 'no'}, 'Cancel'),
    h('button', {cls: 'btn ' + (danger ? 'danger' : 'main'), type: 'button', onclick: attempt(async () => { await run(); d.close(); })}, action)));
}

/* ---------- top bar ---------- */
async function status() {
  try { STATUS = await api('status'); } catch { STATUS = STATUS ? {...STATUS, state: 'offline'} : null; }
  const st = STATUS ? STATUS.state : 'offline';
  $('#top').replaceChildren(
    link('/', {cls: 'brand'}, h('img', {src: '/static/icon.svg', alt: ''}), 'Steatosis'),
    h('nav', {'aria-label': 'Main'}, [['/', 'Slides'], ['/about', 'Method and limits']].map(([u, t]) => link(u, {'aria-current': (u === '/' ? !location.pathname.startsWith('/about') : location.pathname === u) ? 'page' : null}, t))),
    h('div', {cls: 'grow'}), h('div', {cls: 'ruo'}, 'Research use only'),
    h('div', {cls: 'state ' + (st === 'ready' ? 'ready' : st === 'loading' ? '' : 'failed'), title: STATUS ? STATUS.model.name : ''},
      h('span', null, {ready: 'Model ready', loading: 'Loading model', failed: 'Model failed to load', offline: 'Server not answering'}[st])),
    ...(STATUS && STATUS.signin ? [
      h('span', {cls: 'muted small', style: 'margin-left:14px'}, STATUS.user || ''),
      h('button', {cls: 'btn small quiet', style: 'margin-left:8px',
        onclick: attempt(async () => { await api('logout', 'POST'); location.replace('/'); })}, 'Sign out')] : []));
}

/* ---------- adding slides ---------- */
async function addFiles(files) {
  const types = STATUS.types;
  for (const f of files) {
    if (!types.some(t => f.name.toLowerCase().endsWith(t))) { toast(`${f.name}: this file type is not supported.`, true); continue; }
    const u = {name: f.name, done: 0, total: f.size}; uploads.push(u);
    const x = new XMLHttpRequest();
    u.stop = () => x.abort();
    x.open('POST', '/api/upload?name=' + encodeURIComponent(f.name));
    x.setRequestHeader('X-MASHPath', '1'); x.setRequestHeader('X-Reviewer', encodeURIComponent(me.name));
    x.upload.onprogress = e => { u.done = e.loaded; drawUploads(); };
    await new Promise(ok => {
      x.onloadend = () => {
        uploads.splice(uploads.indexOf(u), 1); drawUploads();
        if (x.status === 201) { if (location.pathname === '/') refresh(); }
        else if (x.status || !u.aborted) { let m = 'The upload was stopped.'; try { m = JSON.parse(x.responseText).error; } catch {} toast(`${f.name}: ${m}`, true); }
        ok();
      };
      x.send(f); if (location.pathname !== '/') go('/'); drawUploads();
    });
  }
}
const uploads = []; let refresh = () => {}, drawUploads = () => {};
function dropZone(el, hot = el) {
  let n = 0;
  const has = e => e.dataTransfer && [...e.dataTransfer.types].includes('Files');
  el.addEventListener('dragenter', e => { if (has(e)) { e.preventDefault(); n++; hot.classList.add('on'); } });
  el.addEventListener('dragover', e => { if (has(e)) e.preventDefault(); });
  el.addEventListener('dragleave', () => { if (--n <= 0) { n = 0; hot.classList.remove('on'); } });
  el.addEventListener('drop', e => { if (has(e)) { e.preventDefault(); n = 0; hot.classList.remove('on'); $('dialog')?.close(); addFiles([...e.dataTransfer.files]); } });
}
function chooser(extra) {
  const inp = h('input', {type: 'file', multiple: true, accept: STATUS.types.join(','), hidden: true, onchange: () => { const f = [...inp.files]; $('dialog')?.close(); addFiles(f); }});
  const z = h('div', {cls: 'drop ' + (extra || '')}, h('h2', null, 'Drop H&E slides here'), h('p', null, 'SVS, NDPI, SCN and TIFF slides, or a PNG or JPEG of one field'), inp,
    h('button', {cls: 'btn main', type: 'button', onclick: () => inp.click()}, 'Choose files'));
  dropZone(z); return z;
}
const addDialog = attempt(async () => {
  let lib = null;
  if (STATUS.library) {
    const items = await api('library');
    lib = h('div', null, h('h2', {style: 'margin-bottom:6px'}, 'Slides on this computer'), items.length ? h('div', {cls: 'files'}, items.map(f => h('div', null, h('span', {title: f.path}, f.path), h('span', {cls: 'grow'}),
      h('span', {cls: 'muted small num'}, size(f.bytes)), h('button', {cls: 'btn small', type: 'button', disabled: f.added, onclick: attempt(async e => { const b = e.currentTarget; b.disabled = true; try { await api('library', 'POST', {path: f.path}); b.textContent = 'Added'; refresh(); } catch (x) { b.disabled = false; throw x; } })}, f.added ? 'Added' : 'Add')))) : h('p', {cls: 'muted'}, 'The slide folder is empty.'));
  }
  dialog('Add slides', chooser(), lib, h('p', {cls: 'muted small'}, 'Files stay on this computer. The model was trained on mouse liver H&E scanned at 0.495 µm per pixel (20×).'), h('div', {cls: 'bar'}, h('button', {cls: 'btn'}, 'Close')));
});

/* ---------- slide list ---------- */
const STATE = {needs_scale: ['Scale needed', 'warn'], queued: ['Waiting', ''], running: ['Analysing', 'blue'], failed: ['Failed', 'bad'], cancelled: ['Stopped', '']};
function stateTag(c) {
  if (c.status === 'done') return c.signed ? h('span', {cls: 'tag good'}, icon('check'), 'Signed') : h('span', {cls: 'tag'}, 'To review');
  return h('span', {cls: 'tag ' + STATE[c.status][1]}, STATE[c.status][0]);
}
async function listPage(me_) {
  let cases = [], find = '', only = 'all';
  const body = h('div'), ups = h('div'), count = h('p', {cls: 'muted'});
  const tools = h('div', {cls: 'bar'}, h('div', {cls: 'grow'}, h('h1', null, 'Slides'), count),
    h('input', {type: 'search', placeholder: 'Find by name or group', 'aria-label': 'Find by name or group', style: 'width:220px', oninput: e => { find = e.target.value.toLowerCase(); draw(); }}),
    h('select', {'aria-label': 'Show', style: 'width:auto', onchange: e => { only = e.target.value; draw(); }}, [['all', 'All slides'], ['review', 'To review'], ['signed', 'Signed'], ['flag', 'With warnings'], ['open', 'Not finished']].map(([v, t]) => h('option', {value: v}, t))),
    h('a', {cls: 'btn', href: '/api/cases.csv', download: true}, icon('down'), 'Export CSV'), h('button', {cls: 'btn main', onclick: addDialog}, icon('plus'), 'Add slides'));
  const page = h('div', {cls: 'page'}, tools, ups, body);
  dropZone(page, body); $('#main').replaceChildren(page);
  drawUploads = () => ups.replaceChildren(...uploads.map(u => h('div', {cls: 'list', style: 'padding:10px 14px'}, h('div', {cls: 'bar'}, h('b', null, u.name), h('span', {cls: 'muted num'}, u.done >= u.total ? 'Checking the file' : `Copying, ${size(u.done)} of ${size(u.total)}`), h('div', {cls: 'prog grow'}, h('i', {style: `width:${100 * u.done / u.total}%`})), h('button', {cls: 'btn small', onclick: () => { u.aborted = true; u.stop(); }}, 'Cancel')))));
  const keep = {all: () => true, review: c => c.status === 'done' && !c.signed, signed: c => c.signed, flag: c => (c.checks || []).some(k => !k.ok), open: c => c.status !== 'done'};
  function draw() {
    const rows = cases.filter(c => keep[only](c) && (c.name + ' ' + c.grp).toLowerCase().includes(find));
    const n = cases.filter(keep.review).length;
    count.textContent = cases.length ? `${cases.length} ${cases.length === 1 ? 'slide' : 'slides'}, ${n} to review` : '';
    if (!cases.length) return body.replaceChildren(chooser('empty'));
    if (!rows.length) return body.replaceChildren(h('div', {cls: 'list', style: 'padding:40px;text-align:center'}, h('p', {cls: 'muted'}, 'No slides match.')));
    body.replaceChildren(h('div', {cls: 'list'}, h('table', null, h('thead', null, h('tr', null, h('th', null, h('span', {cls: 'small'}, '')), h('th', null, 'Slide'), h('th', null, 'Group'), h('th', {cls: 'r'}, 'Steatosis'), h('th', {cls: 'r'}, 'Tissue'), h('th', {cls: 'r'}, 'Median droplet'), h('th', null, 'Status'), h('th', null, 'Warnings'), h('th', null, 'Added'))),
      h('tbody', null, rows.map(c => {
        const v = c.summary || {}, done = c.status === 'done', w = (c.checks || []).filter(k => !k.ok);
        return h('tr', {onclick: () => go('/case/' + c.id)}, h('td', {style: 'width:80px'}, c.status === 'needs_scale' ? h('div', {cls: 'thumb'}) : h('img', {cls: 'thumb', src: `/t/${c.id}/thumb.jpg`, alt: '', loading: 'lazy'})),
          h('td', null, link('/case/' + c.id, null, c.name)), h('td', {cls: 'muted'}, c.grp),
          h('td', {cls: 'r num'}, done ? h('b', null, pct(v.steatosis_pct)) : ''), h('td', {cls: 'r num'}, done ? fmt(v.tissue_mm2, v.tissue_mm2 < 1 ? 2 : 1) + ' mm²' : ''), h('td', {cls: 'r num'}, done && v.median_diam_um ? fmt(v.median_diam_um) + ' µm' : ''),
          h('td', null, c.status === 'running' && c.total ? h('div', {style: 'display:grid;gap:4px'}, h('span', {cls: 'small num'}, `${Math.round(100 * c.done / c.total)}%`), h('div', {cls: 'prog'}, h('i', {style: `width:${100 * c.done / c.total}%`}))) : stateTag(c)),
          h('td', null, done && w.length ? h('span', {cls: 'tag warn', title: w.map(k => k.name).join(', ')}, icon('warn'), w.length === 1 ? w[0].name : w.length + ' checks') : ''), h('td', {cls: 'muted small'}, when(c.created)));
      })))));
  }
  let seen = '';
  refresh = async () => { try { const r = await api('cases'); if (me_ !== route) return; const k = JSON.stringify(r); if (k !== seen) { seen = k; cases = r; draw(); } } catch (e) { if (!seen) toast(e.message, true); } };
  await refresh(); drawUploads();
  const t = setInterval(refresh, 1500); leave.push(() => { clearInterval(t); refresh = () => {}; drawUploads = () => {}; });
}

/* ---------- drawings shared by the case page and the report ---------- */
const RAMP = [[233, 240, 248], [141, 184, 220], [47, 111, 171], [12, 47, 83]];
function shade(t) { t = Math.max(0, Math.min(.9999, t)) * 3; const i = Math.floor(t), f = t - i; return 'rgb(' + RAMP[i].map((a, k) => Math.round(a + f * (RAMP[i + 1][k] - a))).join() + ')'; }
const mapTop = g => { const v = g.v.filter(x => x != null).sort((a, b) => a - b); return Math.max(5, Math.ceil(v[Math.floor(v.length * .99)] || 0)); };
function fieldMap(c, pick) {
  const g = c.summary.grid, x0 = Math.min(...g.x), y0 = Math.min(...g.y), W = (Math.max(...g.x) - x0) / g.n + 1, H = (Math.max(...g.y) - y0) / g.n + 1, top = mapTop(g);
  const k = Math.max(4, Math.min(60, Math.floor(Math.min(1000 / W, 800 / H)))), cv = h('canvas', {cls: 'map', width: W * k, height: H * k, role: 'img', 'aria-label': 'Map of local steatosis area', style: `max-width:${Math.min(W * k, 350 * W / H, 350)}px;margin:0 auto`});
  const at = new Map(), q = cv.getContext('2d');
  g.x.forEach((x, i) => at.set((x - x0) / g.n + ',' + (g.y[i] - y0) / g.n, i));
  cv.paint = box => {
    q.clearRect(0, 0, cv.width, cv.height);
    g.x.forEach((x, i) => { q.fillStyle = g.v[i] == null ? '#d5dade' : shade(g.v[i] / top); q.fillRect((x - x0) / g.n * k, (g.y[i] - y0) / g.n * k, k, k); });
    if (box && (box.width < W * g.n || box.height < H * g.n)) { q.strokeStyle = '#17212b'; q.lineWidth = Math.max(2, cv.width / 220); const m = q.lineWidth; q.strokeRect(Math.max(m / 2, (box.x - x0) / g.n * k), Math.max(m / 2, (box.y - y0) / g.n * k), Math.max(6, Math.min(cv.width - m, box.width / g.n * k)), Math.max(6, Math.min(cv.height - m, box.height / g.n * k))); }
  };
  const hit = e => { const r = cv.getBoundingClientRect(); return at.get(Math.floor((e.clientX - r.left) / r.width * W) + ',' + Math.floor((e.clientY - r.top) / r.height * H)); };
  if (pick) { cv.addEventListener('mousemove', e => { const i = hit(e); cv.title = i == null ? '' : g.v[i] == null ? 'Excluded' : pct(g.v[i]) + ' steatosis'; }); cv.addEventListener('click', e => { const i = hit(e); if (i != null) pick(g.x[i], g.y[i]); }); }
  cv.paint();
  return [cv, h('div', {cls: 'ramp num'}, '0%', h('i'), top + '% or more')];
}
const sizeBars = v => h('div', {cls: 'bars'}, v.size_share.map(b => [h('span', null, b.label), h('i', {style: `width:${100 * b.pct / Math.max(1, ...v.size_share.map(z => z.pct))}%`}), h('b', null, fmt(b.pct, 0) + '%')]));
function context(v) {
  const G = STATUS.groups, W = 350, L = 84, R = 8, top = 8, row = 24, lo = Math.log10(.03), hi = Math.log10(40);
  const X = p => L + (Math.log10(Math.max(.03, Math.min(40, p))) - lo) / (hi - lo) * (W - L - R), H = top + row * G.length;
  return s('svg', {viewBox: `0 0 ${W} ${H + 22}`, width: '100%', role: 'img', 'aria-label': 'Steatosis area of the study slides by group, with this slide marked'},
    [.1, 1, 10].map(t => [s('line', {x1: X(t), x2: X(t), y1: top - 4, y2: H, stroke: '#e3e7eb'}), s('text', {x: X(t), y: H + 15, 'text-anchor': 'middle', 'font-size': 11.5, fill: '#4d5a67'}, t + '%')]),
    G.map((g, i) => [s('text', {x: 0, y: top + row * i + 15, 'font-size': 12.5, fill: '#17212b'}, g.name), g.values.map(p => s('circle', {cx: X(p), cy: top + row * i + 11, r: 3.5, fill: '#7d8b99', 'fill-opacity': .5}, s('title', null, pct(p))))]),
    v == null ? null : s('line', {x1: X(v), x2: X(v), y1: 0, y2: H, stroke: '#1b5c96', 'stroke-width': 2.5}));
}
const version = c => encodeURIComponent(c.finished + c.regions.map(r => r.id).join(''));     // field images change with the exclusions
const kv = (rows, cls = '') => h('dl', {cls: 'kv ' + cls}, rows.filter(Boolean).map(([a, b]) => [h('dt', null, a), h('dd', null, b)]));
const numbers = v => kv([['Tissue measured', fmt(v.tissue_mm2, v.tissue_mm2 < 1 ? 3 : 1) + ' mm²'], v.excluded_mm2 > .0005 && ['Excluded', fmt(v.excluded_mm2, 2) + ' mm²'], ['Fields (254 µm)', fmt(v.fields, 0)], ['Droplets per mm²', fmt(v.droplets_per_mm2, 0)], ['Median droplet diameter', v.median_diam_um ? fmt(v.median_diam_um) + ' µm' : 'n/a'], ['Tissue with at least 5% local steatosis', pct(v.tissue_ge5_pct)]]);
const checkRow = k => h('div', {cls: 'check' + (k.ok ? '' : ' no')}, icon(k.ok ? 'check' : 'warn'), h('b', null, k.name), h('p', null, k.text));

/* ---------- one slide ---------- */
async function casePage(id, me_) {
  let c = await api('cases/' + id), tab = 'Results', viewer = null, layers = {}, mode = 'outline', alpha = 1, tool = null, path = null, map = null, order = 'high', stamp = '';
  let split = false, viewer2 = null, layers2 = {}, syncing = false;
  if (me_ !== route) return;
  const head = h('div', {cls: 'head'}), stage = h('div', {cls: 'stage'}), side = h('aside', {cls: 'side', 'aria-label': 'Results'});
  $('#main').replaceChildren(h('div', {cls: 'case'}, head, stage, side));
  const osd = h('div', {cls: 'osd left'}), osd2 = h('div', {cls: 'osd right'}), draw = s('svg', {cls: 'draw'}), scale = h('div', {cls: 'scale num', hidden: true}), mag = h('div', {cls: 'mag num', hidden: true}), tools = h('div', {cls: 'tools'}), mid = h('div', {cls: 'center', hidden: true}), hint = h('div', {cls: 'hint', hidden: true});
  const cap1 = h('div', {cls: 'cap one'}, 'Original'), cap2 = h('div', {cls: 'cap two'}, 'What the model found');
  stage.append(osd, osd2, draw, tools, scale, mag, cap1, cap2, mid, hint);
  const img = () => viewer.world.getItemAt(0), ready = () => viewer && img();
  leave.push(() => { viewer?.destroy(); viewer2?.destroy(); viewer = viewer2 = null; });

  const load = async () => { c = await api('cases/' + id); paint(); };
  const act = (path_, method, body, then) => attempt(async () => { await api(`cases/${id}${path_}`, method, body); if (then) then(); else await load(); })();
  function jump(x, y, w, hh = w) { if (ready()) viewer.viewport.fitBoundsWithConstraints(img().imageToViewportRectangle(new OpenSeadragon.Rect(x - w * .15, y - hh * .15, w * 1.3, hh * 1.3))); }

  function setSplit(on) {
    split = on;
    if (on && mode === 'off') mode = 'outline';
    stage.classList.toggle('split', on);
    if (on && !viewer2 && ready()) {
      viewer2 = OpenSeadragon({element: osd2, tileSources: `/t/${id}/slide.dzi`, showNavigationControl: false, drawer: 'canvas',
        maxZoomPixelRatio: 4, minZoomImageRatio: .7, visibilityRatio: .4, animationTime: .35,
        gestureSettingsMouse: {clickToZoom: false, dblClickToZoom: true}, showNavigator: false, imageSmoothingEnabled: true});
      viewer2.addHandler('open', () => { addOverlayTo(viewer2, layers2); follow(viewer, viewer2); });
      viewer2.addHandler('update-viewport', () => follow(viewer2, viewer));
    }
    // Both panes have to redraw at their new width before they can be lined up.
    viewer?.viewport?.resize?.(); viewer2?.viewport?.resize?.();
    setTimeout(() => { if (viewer && viewer2) follow(viewer, viewer2); overlay(); }, 0);
    setMode(mode);
  }
  function follow(from, to) {
    if (syncing || !from || !to || !from.world.getItemAt(0) || !to.world.getItemAt(0)) return;
    const z = from.viewport.getZoom(true), p = from.viewport.getCenter(true);
    if (Math.abs(to.viewport.getZoom(true) - z) < 1e-9 && to.viewport.getCenter(true).distanceTo(p) < 1e-9) return;
    syncing = true;
    try { to.viewport.zoomTo(z, null, true); to.viewport.panTo(p, true); } finally { syncing = false; }
  }
  function openViewer() {
    if (viewer || c.status === 'needs_scale') return;
    viewer = OpenSeadragon({element: osd, tileSources: `/t/${id}/slide.dzi`, showNavigationControl: false, drawer: 'canvas', maxZoomPixelRatio: 4, minZoomImageRatio: .7, visibilityRatio: .4, animationTime: .35, gestureSettingsMouse: {clickToZoom: false, dblClickToZoom: true}, showNavigator: c.kind === 'slide', navigatorPosition: 'TOP_RIGHT', navigatorSizeRatio: .16, navigatorAutoFade: false, imageSmoothingEnabled: true});
    viewer.addHandler('open', addLayers);
    viewer.addHandler('open-failed', () => toast('The image could not be opened. The file may have been moved.', true));
    viewer.addHandler('update-viewport', () => { overlay(); follow(viewer, viewer2); }); viewer.addHandler('resize', overlay);
    viewer.addHandler('animation-finish', mapBox);
  }
  function addLayers() {
    overlay();
    if (c.status !== 'done' || layers.fill || !ready()) return;
    addOverlayTo(viewer, layers);
  }
  function addOverlayTo(v, into) {
    for (const k of ['fill', 'outline']) { into[k] = true; v.addTiledImage({tileSource: `/t/${id}/${k}.dzi?v=${encodeURIComponent(c.finished)}`, opacity: 0, success: e => { into[k] = e.item; setMode(mode); }}); }
  }
  function setMode(m) {
    mode = m;
    // Side by side keeps the left pane as the slide came off the scanner, so the
    // overlay only ever goes on the right. One pane: it goes on the one there is.
    for (const k of ['fill', 'outline']) {
      layers[k]?.setOpacity?.(!split && k === m ? alpha : 0);
      layers2[k]?.setOpacity?.(k === (m === 'off' ? 'outline' : m) ? alpha : 0);
    }
    drawTools();
  }
  function overlay() {
    if (!ready()) return;
    const px = img().viewportToImageZoom(viewer.viewport.getZoom(true)), um = c.mpp / px, steps = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000], d = steps.filter(v => v / um < 130).pop() || 1;
    if (c.mpp) { scale.replaceChildren(d >= 1000 ? d / 1000 + ' mm' : d + ' µm', h('i', {style: `width:${d / um}px`})); scale.hidden = false; mag.textContent = fmt(10 * px / c.mpp, 10 * px / c.mpp < 10 ? 1 : 0) + '×'; mag.hidden = false; }
    const P = ([x, y]) => { const p = img().imageToViewerElementCoordinates(new OpenSeadragon.Point(x, y)); return [p.x, p.y]; };
    const shape = (r, pts) => { const q = pts.map(P), cx = q.reduce((a, b) => a + b[0], 0) / q.length, cy = q.reduce((a, b) => a + b[1], 0) / q.length; return [s('polygon', {cls: 'region ' + r.kind, points: q.join(' ')}), r.label && s('text', {cls: 'rlab', x: cx, y: cy, 'text-anchor': 'middle'}, r.label)]; };
    draw.replaceChildren(...c.regions.flatMap(r => shape(r, r.points)).filter(Boolean), ...(path ? shape({kind: tool}, path).filter(Boolean) : []));
  }
  function mapBox() { if (map && ready()) { const b = img().viewportToImageRectangle(viewer.viewport.getBounds(true)); map.paint(b); } }
  function setTool(t) {
    tool = tool === t ? null : t; path = null; stage.classList.toggle('tool', !!tool); viewer?.setMouseNavEnabled(!tool);
    hint.hidden = !tool; hint.textContent = tool === 'exclude' ? 'Draw around the area to leave out. Esc to stop.' : 'Draw around the area to measure. Esc to stop.'; overlay(); drawTools();
  }
  const pos = e => { const r = draw.getBoundingClientRect(), p = img().viewerElementToImageCoordinates(new OpenSeadragon.Point(e.clientX - r.left, e.clientY - r.top)); return [p.x, p.y]; };
  draw.addEventListener('pointerdown', e => { if (!tool || e.button) return; draw.setPointerCapture(e.pointerId); path = [pos(e)]; });
  draw.addEventListener('pointermove', e => { if (path && e.buttons) { const p = pos(e), l = path.at(-1), px = img().viewportToImageZoom(viewer.viewport.getZoom(true)); if (Math.hypot(p[0] - l[0], p[1] - l[1]) * px > 3) { path.push(p); overlay(); } } });
  draw.addEventListener('pointerup', () => {
    if (!path) return;
    const pts = path, k = tool;
    const area = Math.abs(pts.reduce((a, p, i) => { const q = pts[(i + 1) % pts.length]; return a + p[0] * q[1] - q[0] * p[1]; }, 0)) / 2;
    if (pts.length < 4 || area * c.mpp ** 2 < 100) { path = null; overlay(); return; }
    setTool(null);
    const nth = c.regions.filter(r => r.kind === k).length + 1, name = h('input', {type: 'text', maxlength: 80, value: (k === 'exclude' ? 'Excluded ' : 'Region ') + nth, autofocus: true});
    const save = attempt(async () => { await api(`cases/${id}/regions`, 'POST', {kind: k, label: name.value, points: pts.map(p => p.map(v => Math.round(v * 10) / 10))}); d.close(); tab = 'Regions'; await load(); });
    const d = dialog(k === 'exclude' ? 'Leave this area out' : 'Measure this area', h('label', {cls: 'f'}, k === 'exclude' ? 'Reason or name' : 'Name', name), h('div', {cls: 'bar'}, h('button', {cls: 'btn', type: 'button', onclick: () => d.close()}, 'Cancel'), h('button', {cls: 'btn main', type: 'button', onclick: save}, k === 'exclude' ? 'Exclude' : 'Measure')));
    name.select(); name.addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); save(); } });
  });
  const keys = e => {
    if ($('dialog') || /INPUT|TEXTAREA|SELECT/.test(e.target.tagName) || e.metaKey || e.ctrlKey || !viewer) return;
    const z = {'+': 1.5, '=': 1.5, '-': 1 / 1.5}[e.key];
    if (z) viewer.viewport.zoomBy(z); else if (e.key === '0') viewer.viewport.goHome(); else if (e.key === 'Escape' && tool) setTool(null);
    else if (e.key === 'o' && c.status === 'done') { if (mode !== 'off') { keys.last = mode; setMode('off'); } else setMode(keys.last || 'outline'); }
  };
  addEventListener('keydown', keys); leave.push(() => removeEventListener('keydown', keys));

  function drawTools() {
    const b = (i, t, f, on) => h('button', {type: 'button', title: t, 'aria-label': t, 'aria-pressed': on == null ? null : String(on), onclick: f}, icon(i));
    const done = c.status === 'done';
    tools.replaceChildren(...(c.status === 'needs_scale' ? [] : [h('div', {cls: 'grp'}, b('plus', 'Zoom in (+)', () => viewer.viewport.zoomBy(1.5)), b('minus', 'Zoom out (-)', () => viewer.viewport.zoomBy(1 / 1.5)), b('home', 'Whole image (0)', () => viewer.viewport.goHome()))]),
      ...(done ? [h('div', {cls: 'grp'}, h('button', {type: 'button', 'aria-pressed': String(split), title: 'Show the original beside the labelled image', onclick: () => setSplit(!split)}, 'Side by side'))] : []),
      ...(done ? [h('div', {cls: 'grp', role: 'group', 'aria-label': 'Steatosis overlay'}, (split ? [['outline', 'Outline'], ['fill', 'Fill']] : [['off', 'Off'], ['outline', 'Outline'], ['fill', 'Fill']]).map(([m, t]) => h('button', {type: 'button', 'aria-pressed': String(mode === m), title: 'Steatosis overlay (O to turn off and on)', onclick: () => setMode(m)}, t)),
        h('label', null, 'Opacity', h('input', {type: 'range', min: 10, max: 100, value: alpha * 100, 'aria-label': 'Overlay opacity', oninput: e => { alpha = e.target.value / 100; layers[mode]?.setOpacity?.(alpha); }})))] : []),
      ...(done && !c.signed ? [h('div', {cls: 'grp'}, [['measure', 'lasso', 'Measure area'], ['exclude', 'no', 'Exclude area']].map(([k, i, t]) => h('button', {type: 'button', 'aria-pressed': String(tool === k), onclick: () => setTool(k)}, icon(i), t)))] : []));
  }

  function sign() {
    const w = c.checks.filter(k => !k.ok), who = h('input', {type: 'text', maxlength: 80, value: me.name, autocomplete: 'name'}), note = h('textarea', {rows: 3, maxlength: 2000});
    const d = dialog('Sign this result', h('p', null, h('b', {cls: 'num'}, pct(c.summary.steatosis_pct)), ' steatosis area in ', h('span', {cls: 'num'}, fmt(c.summary.tissue_mm2, c.summary.tissue_mm2 < 1 ? 2 : 1)), ' mm² of tissue.'), w.length ? h('div', {cls: 'note'}, 'Warnings: ' + w.map(k => k.name.toLowerCase()).join(', ') + '.') : null,
      h('label', {cls: 'f'}, 'Your name', who), h('label', {cls: 'f'}, 'Comment (optional)', note), h('p', {cls: 'muted small'}, 'Signing records that you looked at the outlines. The result is locked until it is reopened.'),
      h('div', {cls: 'bar'}, h('button', {cls: 'btn', type: 'button', onclick: () => d.close()}, 'Cancel'), h('button', {cls: 'btn main', type: 'button', onclick: attempt(async () => { await api(`cases/${id}/sign`, 'POST', {who: who.value, comment: note.value}); me.name = who.value.trim(); d.close(); if (tool) setTool(null); await load(); })}, 'Sign')));
  }
  function reopen() { const why = h('input', {type: 'text', maxlength: 200}); const d = dialog('Reopen this result', h('label', {cls: 'f'}, 'Reason', why), h('div', {cls: 'bar'}, h('button', {cls: 'btn', type: 'button', onclick: () => d.close()}, 'Cancel'), h('button', {cls: 'btn main', type: 'button', onclick: attempt(async () => { await api(`cases/${id}/reopen`, 'POST', {reason: why.value}); d.close(); await load(); })}, 'Reopen'))); }
  function edit() {
    const n = h('input', {type: 'text', value: c.name, maxlength: 200}), g = h('input', {type: 'text', value: c.grp, maxlength: 80, placeholder: 'For example: chow, NASH diet'}), t = h('textarea', {rows: 4, maxlength: 4000}); t.value = c.notes;
    const d = dialog('Slide details', h('label', {cls: 'f'}, 'Name', n), h('label', {cls: 'f'}, 'Group', g), h('label', {cls: 'f'}, 'Notes', t), h('div', {cls: 'bar'}, h('button', {cls: 'btn', type: 'button', onclick: () => d.close()}, 'Cancel'), h('button', {cls: 'btn main', type: 'button', onclick: attempt(async () => { await api('cases/' + id, 'PATCH', {name: n.value, grp: g.value, notes: t.value}); d.close(); await load(); })}, 'Save')));
  }
  const remove = () => confirmBox('Delete this slide?', 'The result, its regions and any uploaded copy of the file are removed and cannot be recovered. The activity log keeps a record of the deletion.', 'Delete', async () => { await api('cases/' + id, 'DELETE'); go('/'); }, true);

  function drawHead() {
    const done = c.status === 'done';
    document.title = c.name + ' · Steatosis';
    head.replaceChildren(link('/', {cls: 'btn quiet icon', 'aria-label': 'Back to slides', title: 'Back to slides'}, icon('back')), h('div', {cls: 'who'}, h('h1', {title: c.name}, c.name)), ...(c.grp ? [h('span', {cls: 'muted'}, c.grp)] : []), stateTag(c), h('div', {cls: 'grow'}),
      ...[!c.signed && h('button', {cls: 'btn quiet', onclick: edit}, icon('pen'), 'Details'), done && link('/report/' + id, {cls: 'btn'}, icon('file'), 'Report'), done && (c.signed ? h('button', {cls: 'btn', onclick: reopen}, 'Reopen') : h('button', {cls: 'btn main', onclick: sign}, 'Sign'))].filter(Boolean));
  }
  function drawMid() {
    const st = c.status; mid.hidden = st === 'done'; if (st === 'done') return;
    const stopBtn = h('button', {cls: 'btn', onclick: () => act('/cancel', 'POST')}, 'Stop');
    const again = h('button', {cls: 'btn main', onclick: () => act('/run', 'POST')}, 'Run again');
    mid.replaceChildren(h('div', null, ...(st === 'needs_scale' ? [h('h2', null, 'What is the scale of this image?'), h('p', {cls: 'muted'}, 'The file does not say. Pick the objective you scanned with, or type the scale. The size underneath is what the image would cover at that scale.'), ...scaleForm()]
      : st === 'running' ? [h('h2', null, 'Analysing'), h('div', {cls: 'prog'}, h('i', {style: `width:${c.total ? 100 * c.done / c.total : 2}%`})), h('p', {cls: 'muted num'}, c.total ? `${fmt(c.done, 0)} of ${fmt(c.total, 0)} fields` : 'Finding tissue'), stopBtn]
      : st === 'queued' ? [h('h2', null, STATUS?.state === 'loading' ? 'Waiting for the model to load' : 'Waiting for the slides ahead of it'), stopBtn]
      : st === 'failed' ? [h('h2', null, 'The analysis did not finish'), h('p', {cls: 'muted'}, c.error), again] : [h('h2', null, 'Analysis stopped'), again])));
  }
  const OBJECTIVES = [['40\u00d7', .25], ['20\u00d7', .50], ['10\u00d7', 1.00]];
  // What the image would cover at a given scale. Nobody can recall a crop's
  // micrometres per pixel, but anyone who cut the crop knows roughly how wide
  // it was, so the field size is the cue that catches a scale off by a factor.
  const covers = m => `${(c.width * m / 1000).toFixed(2)} \u00d7 ${(c.height * m / 1000).toFixed(2)} mm`;
  function scaleForm() {
    const v = h('input', {type: 'number', step: 'any', min: .05, max: 4, value: '0.50', required: true, 'aria-label': 'Micrometres per pixel'});
    const pick = h('div', {cls: 'grp'});
    const says = h('p', {cls: 'muted small', style: 'margin:0'});
    const show = () => {
      const m = parseFloat(v.value);
      [...pick.children].forEach(b => b.setAttribute('aria-pressed', String(parseFloat(b.dataset.mpp) === m)));
      says.textContent = isFinite(m) && m > 0 && c.width ? `At ${m} \u00b5m per pixel this image covers ${covers(m)}.` : '';
    };
    const set = m => { v.value = String(m); show(); };
    OBJECTIVES.forEach(([name, m]) => pick.append(h('button', {type: 'button', 'data-mpp': String(m), 'aria-pressed': 'false', onclick: () => set(m)}, name)));
    v.oninput = show;
    set(.50);
    const f = h('form', {style: 'display:grid;gap:12px', onsubmit: e => { e.preventDefault(); const m = parseFloat(v.value); if (!isFinite(m)) return v.reportValidity(); act('/scale', 'POST', {mpp: m}); }},
      h('label', {cls: 'f'}, 'Objective used', pick),
      h('label', {cls: 'f'}, '\u00b5m per pixel', v),
      says,
      h('button', {cls: 'btn main'}, 'Analyse'));
    return [f];
  }

  function results() {
    const v = c.summary, w = c.checks.filter(k => !k.ok), m = fieldMap(c, (x, y) => jump(x, y, v.grid.n)); map = m[0];
    return [h('section', null, h('h2', null, 'Steatosis area'), h('div', {cls: 'big num'}, v.steatosis_pct == null ? 'n/a' : fmt(v.steatosis_pct, v.steatosis_pct < 1 ? 2 : 1), v.steatosis_pct == null ? '' : h('small', null, '% of ' + (c.kind === 'field' ? 'the image' : 'tissue'))),
      w.length ? h('button', {cls: 'tag warn', style: 'border:0;cursor:pointer;justify-self:start;align-self:flex-start', onclick: () => { tab = 'Checks'; drawSide(); }}, icon('warn'), w.length === 1 ? 'Warning: ' + w[0].name.toLowerCase() : w.length + ' warnings') : null),
      numbers(v),
      v.fields > 1 ? h('section', null, h('h2', null, 'Where it is'), ...m, h('p', {cls: 'muted small'}, 'Steatosis area of each 254 µm field. Click a field to go to it.')) : null,
      v.droplets ? h('section', null, h('h2', null, 'Steatosis area by droplet diameter (µm)'), sizeBars(v)) : null,
      c.kind === 'slide' && STATUS.groups.length ? h('section', null, h('h2', null, 'Compared with the study slides'), context(v.steatosis_pct), h('p', {cls: 'muted small'}, 'Each dot is one mouse liver slide from the study, log scale. The line is this slide.')) : null];
  }
  function regions() {
    const row = r => { const v = c.summary.regions[r.id], xs = r.points.map(p => p[0]), ys = r.points.map(p => p[1]), x = Math.min(...xs), y = Math.min(...ys);
      return h('div', null, h('button', {cls: 'name', onclick: () => jump(x, y, Math.max(...xs) - x, Math.max(...ys) - y)}, r.label), h('b', {cls: 'num'}, v ? pct(v.steatosis_pct) : ''), c.signed ? h('span') : h('button', {cls: 'btn quiet icon small', 'aria-label': 'Remove ' + r.label, title: 'Remove', onclick: () => act('/regions/' + r.id, 'DELETE')}, icon('trash')), v ? h('span', {cls: 'muted small num'}, fmt(v.tissue_mm2, 3) + ' mm² of tissue') : null); };
    const part = (k, t, none) => { const R = c.regions.filter(r => r.kind === k); return h('section', null, h('h2', null, t), R.length ? h('div', {cls: 'regs'}, R.map(row)) : h('p', {cls: 'muted'}, none)); };
    return [part('measure', 'Measured areas', 'None yet. Use Measure area above the image to get the steatosis area inside an outline.'), part('exclude', 'Excluded areas', 'None. Leave out folds, tears, other organs or large vessels with Exclude area. Every number updates.'), c.summary.excluded_mm2 > .0005 ? h('p', {cls: 'muted small num'}, `${fmt(c.summary.excluded_mm2, 2)} mm² of tissue left out. Steatosis area is now ${pct(c.summary.steatosis_pct)}.`) : null];
  }
  function fields() {
    const g = c.summary.grid, I = g.v.map((v, i) => i).filter(i => g.v[i] != null).sort((a, b) => g.v[b] - g.v[a]), n = I.length;
    const take = order === 'high' ? I.slice(0, 12) : order === 'low' ? I.slice(-12).reverse() : I.slice(Math.max(0, Math.floor(n / 2) - 6), Math.floor(n / 2) + 6);
    return [h('select', {'aria-label': 'Which fields', onchange: e => { order = e.target.value; drawSide(); }}, [['high', 'Highest steatosis'], ['mid', 'Around the median'], ['low', 'Lowest steatosis']].map(([v, t]) => h('option', {value: v, selected: v === order}, t))),
      h('div', {cls: 'shots'}, take.map(i => h('button', {onclick: () => jump(g.x[i], g.y[i], g.n)}, h('img', {src: `/t/${id}/field/${g.x[i]}_${g.y[i]}.jpg?outline=1&v=${version(c)}`, alt: 'Field with steatosis outlined', loading: 'lazy'}), h('span', null, pct(g.v[i])))))];
  }
  const checksTab = () => [h('section', null, h('div', null, c.checks.map(checkRow))), h('section', null, h('h2', null, 'File and model'), kv([['File', c.file], ['Size', `${fmt(c.width, 0)} × ${fmt(c.height, 0)} px, ${size(c.bytes)}`], ['Scale', `${c.mpp.toFixed(4)} µm per pixel, ${c.mpp_source === 'file' ? 'from the file' : 'entered by hand'}`], ['Model', c.model.name], ['Model checksum', c.model.sha256.slice(0, 16)], ['File checksum', c.sha256.slice(0, 16)], ['Analysed', when(c.finished)]], 'wide')),
    h('div', {cls: 'bar'}, h('a', {cls: 'btn small', href: `/api/cases/${id}/fields.csv`, download: true}, icon('down'), 'Fields (CSV)'), h('a', {cls: 'btn small', href: `/api/cases/${id}/result.json`, download: true}, icon('down'), 'Full record (JSON)'), c.signed ? null : h('button', {cls: 'btn small', onclick: () => act('/run', 'POST')}, 'Run again'))];
  const log = () => [h('div', {cls: 'log'}, c.history.map(e => h('div', null, h('b', null, e.what), h('span', {cls: 'muted small'}, '  ' + when(e.at) + (e.who ? ', ' + e.who : '')), e.detail ? h('p', null, e.detail) : null))), c.notes ? h('section', null, h('h2', null, 'Notes'), h('p', {style: 'white-space:pre-wrap'}, c.notes)) : null, c.signed ? null : h('div', null, h('button', {cls: 'btn small danger', onclick: remove}, icon('trash'), 'Delete slide'))];
  function drawSide() {
    const tabs = c.status === 'done' ? {Results: results, Regions: regions, Fields: fields, Checks: checksTab, History: log} : {History: log};
    if (!tabs[tab]) tab = Object.keys(tabs)[0];
    map = null; const names = Object.keys(tabs);
    side.replaceChildren(h('div', {cls: 'tabs', role: 'tablist'}, names.map((t, i) => h('button', {role: 'tab', 'aria-selected': String(t === tab), tabindex: t === tab ? 0 : -1, onclick: () => { tab = t; drawSide(); $('[aria-selected=true]', side).focus(); }, onkeydown: e => { const k = {ArrowRight: 1, ArrowLeft: -1}[e.key]; if (k) { tab = names[(i + k + names.length) % names.length]; drawSide(); $('[aria-selected=true]', side).focus(); } }}, t))), h('div', {cls: 'pane', role: 'tabpanel'}, tabs[tab]().filter(Boolean)));
    mapBox();
  }
  function paint() {
    const key = JSON.stringify([c.status, c.finished, c.mpp]);
    if (key !== stamp && viewer && c.status === 'done') { viewer.destroy(); viewer = null; layers = {}; }
    stamp = key;
    drawHead(); drawMid(); drawTools(); openViewer(); drawSide(); overlay();
  }
  paint();
  const t = setInterval(async () => {
    if (['done', 'failed', 'cancelled', 'needs_scale'].includes(c.status)) return;
    try { const n = await api('cases/' + id); if (me_ !== route) return; if (n.status !== c.status) { c = n; paint(); } else if (n.done !== c.done || n.total !== c.total) { c = n; drawMid(); } } catch {}
  }, 1000);
  leave.push(() => clearInterval(t));
}

/* ---------- report ---------- */
async function reportPage(id, me_) {
  const c = await api('cases/' + id); if (me_ !== route) return;
  if (c.status !== 'done') return go('/case/' + id);
  const v = c.summary, g = v.grid, all = g.v.map((_, i) => i).filter(i => g.v[i] != null).sort((a, b) => g.v[a] - g.v[b]), whole = all.filter(i => g.whole?.[i]), I = whole.length > 2 ? whole : all;
  const picks = I.length > 2 ? [['Lowest', I[0]], ['Median', I[I.length >> 1]], ['Highest', I.at(-1)]] : I.map(i => ['Field', i]);
  document.title = 'Report · ' + c.name;
  $('#main').replaceChildren(h('div', {cls: 'bar noprint', style: 'max-width:800px;margin:20px auto 0;padding:0 2px'}, link('/case/' + id, {cls: 'btn'}, icon('back'), 'Back to slide'), h('div', {cls: 'grow'}), h('button', {cls: 'btn main', onclick: () => print()}, 'Print or save as PDF')),
    h('article', {cls: 'paper'}, h('header', null, h('div', null, h('p', {cls: 'muted'}, 'Steatosis measurement, mouse liver H&E'), h('h1', null, c.name), c.grp ? h('p', null, 'Group: ' + c.grp) : null), h('div', {style: 'text-align:right'}, h('b', null, 'Research use only'), h('p', {cls: 'muted small'}, 'Not for diagnosis'))),
      !c.signed ? h('div', {cls: 'note'}, 'Not signed. No one has confirmed the outlines yet.') : null,
      h('div', {cls: 'two'}, h('section', null, h('h2', null, 'Steatosis area'), h('div', {cls: 'big num'}, v.steatosis_pct == null ? 'n/a' : fmt(v.steatosis_pct, v.steatosis_pct < 1 ? 2 : 1), h('small', null, '% of ' + (c.kind === 'field' ? 'the image' : 'tissue'))), h('div', {style: 'margin-top:12px'}, numbers(v))), h('section', null, h('h2', null, 'Steatosis area by droplet diameter (µm)'), sizeBars(v), c.kind === 'slide' && STATUS.groups.length ? [h('h2', {style: 'margin-top:18px'}, 'Compared with the study slides'), context(v.steatosis_pct)] : null)),
      h('div', {cls: 'two'}, h('figure', null, h('img', {cls: 'fit', src: `/t/${id}/thumb.jpg`, alt: 'Whole image'}), h('figcaption', null, 'Whole image')), h('figure', null, ...fieldMap(c), h('figcaption', null, 'Steatosis area of each 254 µm field'))),
      h('section', null, h('h2', null, 'Example fields'), h('div', {cls: 'three'}, picks.map(([t, i]) => h('figure', null, h('img', {src: `/t/${id}/field/${g.x[i]}_${g.y[i]}.jpg?outline=1&v=${version(c)}`, alt: t + ' field'}), h('figcaption', {cls: 'num'}, `${t}, ${pct(g.v[i])}`))))),
      c.regions.length ? h('section', null, h('h2', null, 'Regions'), kv(c.regions.map(r => [r.label, r.kind === 'exclude' ? 'Excluded' : `${pct(v.regions[r.id]?.steatosis_pct)} of ${fmt(v.regions[r.id]?.tissue_mm2, 3)} mm²`]))) : null,
      h('section', null, h('h2', null, 'Checks'), c.checks.map(checkRow)), c.notes ? h('section', null, h('h2', null, 'Notes'), h('p', {style: 'white-space:pre-wrap'}, c.notes)) : null,
      h('section', null, h('h2', null, 'Record'), kv([['Reviewed by', c.signed ? `${c.signed.who}, ${when(c.signed.at)}` : 'Not signed'], c.signed?.comment && ['Comment', c.signed.comment], ['File', c.file], ['File checksum', c.sha256], ['Scale', `${c.mpp.toFixed(4)} µm per pixel, ${c.mpp_source === 'file' ? 'from the file' : 'entered by hand'}`], ['Model', c.model.name], ['Model checksum', c.model.sha256], ['Settings', `Probability at least ${c.model.threshold}; areas under ${c.model.min_area_px} pixels (about ${(2 * Math.sqrt(c.model.min_area_px * c.mpp * c.mpp / Math.PI)).toFixed(1)} µm across) not counted`], ['Analysed', when(c.finished)]].filter(Boolean), 'wide'))));
}

/* ---------- method ---------- */
function aboutPage() {
  const m = STATUS?.model;
  $('#main').replaceChildren(h('div', {cls: 'page prose'}, h('h1', null, 'Method and limits'),
    h('h2', null, 'What it measures'), h('p', null, 'The app finds tissue on the slide, cuts it into 254 µm fields and runs a U-Net on every one. Steatosis area is the share of tissue covered by lipid droplets. Droplets under about 7 µm across are not counted.'), h('p', null, 'An image of a single field is measured over the whole image, so any empty glass or vessel in it counts as tissue unless you exclude it.'),
    h('h2', null, 'How well it agrees with a pathologist'), h('p', null, 'Tested on 36 fields outlined by one pathologist, each scored by a network that had not seen its staining batch. Values are the mean of two training runs.'),
    h('table', null, h('thead', null, h('tr', null, ['Fields', 'Dice', 'False-negative rate', 'False-discovery rate'].map(t => h('th', null, t)))), h('tbody', null, [['All 36', '0.79', '27%', '14%'], ['At least 5% steatosis (7)', '0.88', '20%', '2%'], ['Below 5% steatosis (29)', '0.26', '73%', '75%']].map(r => h('tr', null, r.map(x => h('td', {cls: 'num'}, x)))))),
    h('h2', null, 'Limits'), h('ul', null, ['Below 5% steatosis the outlines are unreliable. A low number means little steatosis, but do not rank slides that are all low.', 'Trained and tested on mouse liver only, from one scanner at 0.495 µm per pixel. Other species, stains and scanners are untested.', 'Some vessels are still called steatosis: 9 of the 257 the pathologist marked.', 'Lung or other organs on the slide are not removed automatically. Exclude them by hand.', 'It does not grade steatosis and does not measure ballooning, inflammation or fibrosis.', 'It is a research tool. It is not a medical device and must not be used for diagnosis.'].map(t => h('li', null, t))),
    m ? [h('h2', null, 'Model in use'), kv([['Name', m.name], ['About', m.detail], ['Checksum', m.sha256], ['Version', m.software]], 'wide')] : null,
    h('h2', null, 'Where the files are kept'), h('p', null, 'Uploads and results stay on the computer running the app. Nothing is sent anywhere else.')));
}

async function show() {
  const id = ++route; leave.forEach(f => f()); leave = []; $('dialog')?.close(); document.title = 'Steatosis';
  await status(); if (id !== route) return;
  if (!STATUS) { $('#main').replaceChildren(h('div', {cls: 'page'}, h('div', {cls: 'note bad'}, 'The app\'s server is not answering. Start it, then reload this page.'))); return; }
  const [, a, b] = location.pathname.split('/'); $('#main').scrollTop = 0;
  try { await (a === 'case' ? casePage(b, id) : a === 'report' ? reportPage(b, id) : a === 'about' ? aboutPage() : listPage(id)); }
  catch (e) { if (id === route) $('#main').replaceChildren(h('div', {cls: 'page'}, h('div', {cls: 'note bad'}, e.message), h('p', {style: 'margin-top:14px'}, link('/', {cls: 'btn'}, 'Back to slides')))); }
}
setInterval(() => { if (!STATUS || STATUS.state !== 'ready') status(); }, 2000); setInterval(status, 15000);
show();
