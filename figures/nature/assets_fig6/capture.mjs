// Screenshots for Figure 6, taken from the two running pages in headless Chrome.
// Start both pages on 127.0.0.1 first, the review app on a COPY of the round
// (serve.py serve --rounds-dir <copy> --prefs-dir <copy>), then:
//   node capture.mjs --review http://127.0.0.1:18765 --viewer http://127.0.0.1:18766 \
//        --port 19333 --ini <initials> --field 14 --out .
import fs from 'node:fs';
import path from 'node:path';
const A = Object.fromEntries(process.argv.slice(2).reduce((a, x, i, v) => (x.startsWith('--') && a.push([x.slice(2), v[i + 1]]), a), []));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const DSF = 4;

const tab = await (await fetch(`http://127.0.0.1:${A.port}/json/new?about:blank`, {method: 'PUT'})).json();
const ws = new WebSocket(tab.webSocketDebuggerUrl);
await new Promise((r) => { ws.onopen = r; });
let id = 0; const wait = new Map();
ws.onmessage = (e) => { const m = JSON.parse(e.data); if (m.id) { const w = wait.get(m.id); wait.delete(m.id); m.error ? w[1](new Error(JSON.stringify(m.error))) : w[0](m.result); } };
const send = (method, params = {}) => new Promise((a, b) => { wait.set(++id, [a, b]); ws.send(JSON.stringify({id, method, params})); });
const ev = async (x) => { const r = await send('Runtime.evaluate', {expression: x, awaitPromise: true, returnByValue: true});
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails.exception || r.exceptionDetails)); return r.result.value; };
const until = async (x, ms = 20000) => { const t = Date.now(); while (!(await ev(x))) { if (Date.now() - t > ms) throw new Error('timeout ' + x); await sleep(100); } };
const size = (width, height) => send('Emulation.setDeviceMetricsOverride', {width, height, deviceScaleFactor: DSF, mobile: false});
const shot = async (name, clip) => { const r = await send('Page.captureScreenshot', {format: 'png', clip: {...clip, scale: 1}});
  fs.writeFileSync(path.join(A.out, name), Buffer.from(r.data, 'base64')); console.log(name, JSON.stringify(clip)); };
const mouse = (x, y) => send('Input.dispatchMouseEvent', {type: 'mouseMoved', x, y});
const box = (sel) => ev(`(()=>{const r=document.querySelector(${JSON.stringify(sel)}).getBoundingClientRect();return {x:r.x,y:r.y,width:r.width,height:r.height}})()`);
await send('Page.enable'); await send('Runtime.enable');
const meta = {};

if (A.review) {
  await size(800, 430);
  await send('Page.navigate', {url: `${A.review}/?initials=${A.ini}`});
  await until(`document.readyState==='complete' && typeof begin==='function'`);
  await ev(`begin('main')`); await until(`!!(S.bundle && S.img)`);
  await ev(`goto(${A.field})`); await sleep(600);
  if (A.hover) { // rest the pointer on one outline, as a reader would
    const p = await ev(`(()=>{const c=S.bundle.candidates.find(c=>c.id===${A.hover});const r=cv.getBoundingClientRect();
      return [r.left+S.view.ox+S.view.s*(c.bbox[0]+c.bbox[2])/2, r.top+S.view.oy+S.view.s*(c.bbox[1]+c.bbox[3])/2]})()`);
    await mouse(p[0], p[1]); await sleep(300);
  }
  meta.review = await ev(`({pos:S.pos, n:S.bundle.candidates.length, changed:Object.keys(S.ed.verdicts).length, server:S.server, view:S.view, hover:S.hover&&S.hover.id,
     coach:document.getElementById('coach').style.display, pill:document.getElementById('saveState').textContent, prog:document.getElementById('progText').textContent})`);
  await shot('review.png', {x: 0, y: 0, width: 800, height: 430});
}

if (A.viewer) {
  const loaded = `(()=>{const w=viewer&&viewer.world;return !!w&&w.getItemCount()===2&&w.getItemAt(0).getFullyLoaded()&&w.getItemAt(1).getFullyLoaded()})()`;
  // OpenSeadragon 5.0.1 draws with WebGL by default, and that drawer paints a
  // partly covered overlay pixel as fully covered: zoomed out, 12% fat looks
  // like more than half. Its canvas drawer is right, so it is used here.
  const open = async (w, h) => { await size(w, h); await send('Page.navigate', {url: `${A.viewer}/?${w}#${A.slide}`});
    await until(`document.readyState==='complete' && typeof viewer!=='undefined' && !!viewer && !!M`);
    await ev(`OpenSeadragon.DEFAULT_SETTINGS.drawer='canvas'; document.documentElement.setAttribute('data-theme','light'); document.querySelector('#hint')?.remove(); load(NAME)`);
    await sleep(800); await until(loaded); await sleep(1500); };
  const rect = `(()=>{const it=viewer.world.getItemAt(0),r=it.viewportToImageRectangle(viewer.viewport.getBounds());return [r.x,r.y,r.width,r.height]})()`;
  // whole slide: a window as narrow as the panel, the page puts the cards below
  await open(380, 852);
  const top = await box('#osd');
  meta.map = {box: top, level0: await ev(rect), drawer: await ev('viewer.drawer.getType()')};
  await shot('viewer_map.png', {x: top.x, y: top.y, width: 380, height: 443});
  // side cards, at the normal window size
  await open(960, 800);
  await ev(`document.querySelector('#pct').closest('.card').scrollIntoView();1`); await sleep(300);
  await shot('card_pct.png', await box('.card.hero'));
  await ev(`document.querySelector('#zonal').closest('.card').scrollIntoView();1`); await sleep(300);
  meta.cards = {pct: await ev(`$('#pct').textContent`), max: await ev(`$('#zhi').textContent`)};
  await ev(`document.querySelector('#zonal').closest('.card').id='zcard';1`);
  await shot('card_where.png', await box('#zcard'));
  // one field, x,y,w in level-0 pixels, overlay on and off
  const [x, y, w] = A.zoom.split(',').map(Number), W = 250, H = 443;
  const o = await box('#osd'), f = w / W;                   // level-0 pixels per screen pixel
  await ev(`viewer.viewport.fitBounds(viewer.world.getItemAt(0).imageToViewportRectangle(new OpenSeadragon.Rect(${x - f * (o.width - W) / 2},${y - f * (o.height - H) / 2},${f * o.width},${f * o.height})),true);1`);
  await sleep(1500); await until(loaded); await sleep(1500);
  const k = (await ev(rect)), per = k[2] / o.width;
  const clip = {x: o.x + (o.width - W) / 2, y: o.y + (o.height - H) / 2, width: W, height: H};
  meta.zoom = {level0: [k[0] + (clip.x - o.x) * per, k[1] + (clip.y - o.y) * per, W * per, H * per]};
  await shot('viewer_on.png', clip);
  await ev(`$('#ov').click();1`); await sleep(1000); await shot('viewer_off.png', clip);
}
fs.writeFileSync(path.join(A.out, `${A.review ? 'review' : 'viewer'}.json`), JSON.stringify(meta, null, 1)); console.log(JSON.stringify(meta));
await fetch(`http://127.0.0.1:${A.port}/json/close/${tab.id}`); process.exit(0);
