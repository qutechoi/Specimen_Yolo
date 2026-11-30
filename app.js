/* 검체 카운터 — 브라우저 안에서 도는 YOLO 검체 계수
 *
 * 두 가지 모델을 쓴다.
 *  cap : 위에서 본 튜브 뚜껑 전용으로 학습한 YOLO11s. 사진만 넣으면 바로 센다.
 *        images (1,3,H,W) → output0 (1,5,N)  cx,cy,w,h,score (NMS 전), H·W 는 32의 배수면 자유
 *  vp  : YOLOE-11s 시각 프롬프트. 사용자가 예시를 표시한 검체와 같은 것을 찾는다.
 *
 * vp 모델 입출력 (tools/export_yoloe.py 참고)
 *   images  (1,3,640,640)  RGB 0~1, 레터박스
 *   vp_mask (1,1,80,80)    예시 박스 내부 = 1
 *   emb_in  (1,1,512)      저장해 둔 예시 임베딩 (use_vp = 0 일 때 사용)
 *   use_vp  (1)            1: vp_mask 로 임베딩 계산, 0: emb_in 사용
 *   → output0 (1,5,8400)   cx,cy,w,h,score (NMS 전)
 *   → emb     (1,1,512)    실제 사용된 임베딩
 */
'use strict';

const MODELS = {
  cap: { url: 'models/cap-yolo11s.onnx', bytes: 38088924, name: '튜브 뚜껑 모델' },
  vp: { url: 'models/yoloe-11s-vp.onnx', bytes: 46141430, name: '예시 지정 모델' },
};
const MODEL_CACHE = 'specimen-yolo-model-v3';
const LS_KIND = 'specimen_kind_v1';
const SIZE = 640;          // 모델 입력 한 변
const MASK = 80;           // 시각 프롬프트 마스크 한 변 (SIZE / 8)
const NUM = 8400;          // 후보 박스 수
const MIN_SCORE = { cap: 0.05, vp: 0.02 };   // 이 점수 이상인 후보만 보관
// 민감도는 고정값 하나로 쓴다(슬라이더 없음). 놓치는 것을 줄이려고 높게(= 낮은 점수 기준) 잡았다.
const SCORE_THR = { cap: 0.15, vp: 0.05 };
const APP_VERSION = 'v5';
const MAX_SRC = 3200;      // 원본 사진 최대 변
const MAX_WORK = 2400;     // 잘라낸 작업 이미지 최대 변
const LS_PROFILES = 'specimen_profiles_v1';
const LS_HISTORY = 'specimen_history_v1';

const $ = (id) => document.getElementById(id);

const state = {
  kind: 'cap',          // 'cap' 튜브 뚜껑 자동 | 'vp' 예시 지정
  sessions: {},
  modelPromises: {},
  src: null,            // 원본 사진 canvas
  crop: null,           // {x,y,w,h} 원본 좌표
  work: null,           // 잘라낸 작업 canvas
  mode: 'ex',           // 'ex' 예시 지정 | 'edit' 탭 수정
  exemplars: [],        // [{x,y,w,h,hidden}] 작업 좌표
  dets: [],             // [{x,y,w,h,score,removed}]
  manual: [],           // [{x,y}]
  counted: false,       // 한 번이라도 분석했는지
  stale: false,         // 예시가 바뀌어 다시 세어야 하는지
  refSize: 40,          // 표시용 기준 크기
  drag: null,
};

/* ───────────── 공통 ───────────── */

let toastTimer;
function toast(msg, ms = 2600) {
  const t = $('toast');
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.hidden = true; }, ms);
}

function loadJSON(key, fallback) {
  try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; }
}
function saveJSON(key, value) {
  try { localStorage.setItem(key, JSON.stringify(value)); return true; } catch { return false; }
}

function showStep(n) {
  for (const i of [1, 2, 3]) $('panel' + i).hidden = i !== n;
  document.querySelectorAll('.step').forEach((el) => {
    const s = +el.dataset.step;
    el.classList.toggle('on', s === n);
    el.classList.toggle('done', s < n);
  });
  window.scrollTo({ top: 0 });
}

function currentDesc() {
  return $('desc').value.trim() || '이름 없는 검체';
}

function pointerPos(canvas, e) {
  const r = canvas.getBoundingClientRect();
  return {
    x: (e.clientX - r.left) * (canvas.width / r.width),
    y: (e.clientY - r.top) * (canvas.height / r.height),
    scale: canvas.width / r.width,
  };
}

/* ───────────── 모델 ───────────── */

function setModelStatus(text, cls) {
  const el = $('modelStatus');
  el.textContent = text;
  el.className = 'model-status' + (cls ? ' ' + cls : '');
}

async function fetchModel(kind) {
  const { url, bytes, name } = MODELS[kind];
  let cache = null;
  try {
    cache = await caches.open(MODEL_CACHE);
    const hit = await cache.match(url);
    if (hit) return await hit.arrayBuffer();
  } catch { /* Cache API 를 못 쓰는 환경이면 그냥 내려받는다 */ }

  const res = await fetch(url);
  if (!res.ok || !res.body) throw new Error('모델 다운로드 실패 (' + res.status + ')');
  const reader = res.body.getReader();
  const chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    if (kind === state.kind) setModelStatus(name + ' 내려받는 중 ' + Math.min(99, Math.round((got / bytes) * 100)) + '%');
  }
  const buf = new Uint8Array(got);
  let off = 0;
  for (const c of chunks) { buf.set(c, off); off += c.length; }
  if (cache) {
    try { await cache.put(url, new Response(buf.slice(), { headers: { 'content-type': 'application/octet-stream' } })); } catch { /* 저장 공간 부족 등은 무시 */ }
  }
  return buf.buffer;
}

function loadModel(kind = state.kind) {
  if (state.modelPromises[kind]) return state.modelPromises[kind];
  state.modelPromises[kind] = (async () => {
    try {
      ort.env.wasm.wasmPaths = new URL('vendor/', location.href).href;
      const buf = await fetchModel(kind);
      if (kind === state.kind) setModelStatus('모델 초기화 중…');
      state.sessions[kind] = await ort.InferenceSession.create(buf, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
      if (kind === state.kind) setModelStatus('모델 준비 완료', 'ready');
      return state.sessions[kind];
    } catch (err) {
      console.error(err);
      state.modelPromises[kind] = null;
      if (kind === state.kind) setModelStatus('모델 로드 실패 · 탭하여 재시도', 'error');
      throw err;
    }
  })();
  return state.modelPromises[kind];
}

function setKind(kind, user) {
  state.kind = kind;
  if (user) saveJSON(LS_KIND, kind);
  $('kindCap').classList.toggle('on', kind === 'cap');
  $('kindVp').classList.toggle('on', kind === 'vp');
  $('kindHint').textContent = kind === 'cap'
    ? '위에서 내려다본 튜브 뚜껑을 사진만으로 바로 셉니다. 예시를 지정할 필요가 없습니다.'
    : '그 밖의 검체용입니다. 사진에서 검체 1~3개를 표시하면 같은 모양을 찾아 셉니다.';
  $('profilesBox').hidden = kind !== 'vp';
  if (state.sessions[kind]) setModelStatus('모델 준비 완료', 'ready');
  else { setModelStatus('모델 준비 중…'); loadModel(kind).catch(() => {}); }
}

/* ───────────── 프로필(설명 ↔ 저장된 예시) ───────────── */

function encodeEmb(f32) {
  const u8 = new Uint8Array(f32.buffer, f32.byteOffset, f32.byteLength);
  let s = '';
  for (let i = 0; i < u8.length; i++) s += String.fromCharCode(u8[i]);
  return btoa(s);
}
function decodeEmb(b64) {
  const s = atob(b64);
  const u8 = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) u8[i] = s.charCodeAt(i);
  return new Float32Array(u8.buffer);
}
function getProfiles() { return loadJSON(LS_PROFILES, {}); }
function getProfile(desc) { return getProfiles()[desc] || null; }

function renderProfiles() {
  const profiles = getProfiles();
  const names = Object.keys(profiles).sort((a, b) => profiles[b].t - profiles[a].t);
  const box = $('profiles');
  box.textContent = '';
  box.hidden = names.length === 0;
  for (const name of names) {
    const chip = document.createElement('span');
    chip.className = 'chip';
    chip.textContent = name;
    chip.addEventListener('click', () => { $('desc').value = name; updateProfileHint(); });
    const x = document.createElement('button');
    x.className = 'x';
    x.textContent = '×';
    x.setAttribute('aria-label', name + ' 예시 삭제');
    x.addEventListener('click', (e) => {
      e.stopPropagation();
      if (!confirm('"' + name + '"의 저장된 예시를 삭제할까요?')) return;
      const p = getProfiles();
      delete p[name];
      saveJSON(LS_PROFILES, p);
      renderProfiles();
    });
    chip.appendChild(x);
    box.appendChild(chip);
  }
  updateProfileHint();
}

function updateProfileHint() {
  const desc = $('desc').value.trim();
  $('profileHint').textContent = desc && getProfile(desc)
    ? '저장된 예시가 있습니다. 사진을 자르면 바로 개수를 셉니다.'
    : (Object.keys(getProfiles()).length ? '위 이름을 누르면 저장된 예시를 다시 씁니다.' : '');
}

/* ───────────── 1. 촬영 / 사진 선택 ───────────── */

let stream = null;

async function openCamera() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    toast('이 브라우저에서는 카메라를 열 수 없습니다. "사진 선택"을 이용하세요.');
    return;
  }
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: { ideal: 'environment' }, width: { ideal: 2560 }, height: { ideal: 1440 } },
    });
    const v = $('video');
    v.srcObject = stream;
    await v.play();
    $('cameraBox').hidden = false;
    $('cameraBox').scrollIntoView({ behavior: 'smooth', block: 'center' });
  } catch (err) {
    console.error(err);
    toast('카메라 권한이 없거나 사용할 수 없습니다. "사진 선택"을 이용하세요.', 4000);
  }
}

function closeCamera() {
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
  $('video').srcObject = null;
  $('cameraBox').hidden = true;
}

function shoot() {
  const v = $('video');
  if (!v.videoWidth) return;
  setSource(v, v.videoWidth, v.videoHeight);
  closeCamera();
}

function onFile(e) {
  const file = e.target.files && e.target.files[0];
  e.target.value = '';
  if (!file) return;
  const url = URL.createObjectURL(file);
  const img = new Image();
  img.onload = () => { setSource(img, img.naturalWidth, img.naturalHeight); URL.revokeObjectURL(url); };
  img.onerror = () => { URL.revokeObjectURL(url); toast('이미지를 열 수 없습니다.'); };
  img.src = url;
}

function setSource(drawable, w, h) {
  const k = Math.min(1, MAX_SRC / Math.max(w, h));
  const c = document.createElement('canvas');
  c.width = Math.round(w * k);
  c.height = Math.round(h * k);
  c.getContext('2d').drawImage(drawable, 0, 0, c.width, c.height);
  state.src = c;
  state.srcInfo = w + '×' + h;
  const mx = c.width * 0.06, my = c.height * 0.06;
  state.crop = { x: mx, y: my, w: c.width - 2 * mx, h: c.height - 2 * my };
  $('resDesc').textContent = currentDesc();
  showStep(2);
  drawCrop();
  loadModel().catch(() => {});
}

/* ───────────── 2. 자르기 ───────────── */

function drawCrop() {
  const cv = $('cropCanvas');
  const src = state.src;
  if (!src) return;
  if (cv.width !== src.width || cv.height !== src.height) { cv.width = src.width; cv.height = src.height; }
  const ctx = cv.getContext('2d');
  const scale = cv.width / (cv.getBoundingClientRect().width || cv.width);
  const { x, y, w, h } = state.crop;
  ctx.drawImage(src, 0, 0);
  ctx.fillStyle = 'rgba(0,0,0,0.55)';
  ctx.beginPath();
  ctx.rect(0, 0, cv.width, cv.height);
  ctx.rect(x, y, w, h);
  ctx.fill('evenodd');
  ctx.strokeStyle = '#fff';
  ctx.lineWidth = 2 * scale;
  ctx.strokeRect(x, y, w, h);
  ctx.lineWidth = 1 * scale;
  ctx.strokeStyle = 'rgba(255,255,255,0.45)';
  ctx.beginPath();
  for (const t of [1 / 3, 2 / 3]) {
    ctx.moveTo(x + w * t, y); ctx.lineTo(x + w * t, y + h);
    ctx.moveTo(x, y + h * t); ctx.lineTo(x + w, y + h * t);
  }
  ctx.stroke();
  const hs = 9 * scale;
  ctx.fillStyle = '#fff';
  for (const [hx, hy] of [[x, y], [x + w, y], [x, y + h], [x + w, y + h]]) {
    ctx.beginPath(); ctx.arc(hx, hy, hs, 0, Math.PI * 2); ctx.fill();
  }
}

function cropPointerDown(e) {
  const cv = $('cropCanvas');
  const p = pointerPos(cv, e);
  const c = state.crop;
  const grab = 26 * p.scale;
  const corners = [
    { cx: c.x, cy: c.y, ax: c.x + c.w, ay: c.y + c.h },
    { cx: c.x + c.w, cy: c.y, ax: c.x, ay: c.y + c.h },
    { cx: c.x, cy: c.y + c.h, ax: c.x + c.w, ay: c.y },
    { cx: c.x + c.w, cy: c.y + c.h, ax: c.x, ay: c.y },
  ];
  let best = null;
  for (const k of corners) {
    const d = Math.hypot(p.x - k.cx, p.y - k.cy);
    if (d < grab && (!best || d < best.d)) best = { d, k };
  }
  if (best) state.drag = { kind: 'corner', ax: best.k.ax, ay: best.k.ay };
  else if (p.x > c.x && p.x < c.x + c.w && p.y > c.y && p.y < c.y + c.h) state.drag = { kind: 'move', ox: p.x - c.x, oy: p.y - c.y };
  else state.drag = { kind: 'corner', ax: p.x, ay: p.y };
  cv.setPointerCapture(e.pointerId);
  e.preventDefault();
}

function cropPointerMove(e) {
  const d = state.drag;
  if (!d) return;
  const cv = $('cropCanvas');
  const p = pointerPos(cv, e);
  const W = cv.width, H = cv.height;
  const px = Math.max(0, Math.min(W, p.x)), py = Math.max(0, Math.min(H, p.y));
  const c = state.crop;
  if (d.kind === 'move') {
    c.x = Math.max(0, Math.min(W - c.w, p.x - d.ox));
    c.y = Math.max(0, Math.min(H - c.h, p.y - d.oy));
  } else {
    const min = 24 * p.scale;
    c.x = Math.min(px, d.ax); c.y = Math.min(py, d.ay);
    c.w = Math.max(min, Math.abs(px - d.ax)); c.h = Math.max(min, Math.abs(py - d.ay));
    if (c.x + c.w > W) c.x = W - c.w;
    if (c.y + c.h > H) c.y = H - c.h;
  }
  drawCrop();
}

function applyCrop(all) {
  const src = state.src;
  const c = all ? { x: 0, y: 0, w: src.width, h: src.height } : state.crop;
  const x = Math.round(c.x), y = Math.round(c.y);
  const w = Math.max(8, Math.round(c.w)), h = Math.max(8, Math.round(c.h));
  const k = Math.min(1, MAX_WORK / Math.max(w, h));
  const work = document.createElement('canvas');
  work.width = Math.round(w * k);
  work.height = Math.round(h * k);
  work.getContext('2d').drawImage(src, x, y, w, h, 0, 0, work.width, work.height);
  state.work = work;
  state.exemplars = [];
  state.dets = [];
  state.manual = [];
  state.counted = false;
  state.stale = false;
  state.refSize = Math.max(work.width, work.height) / 16;
  $('resDesc').textContent = currentDesc();
  $('btnSave').disabled = true;
  $('btnImage').disabled = true;
  const cap = state.kind === 'cap';
  $('modeSeg').hidden = cap;
  $('btnClearEx').hidden = cap;
  setMode(cap ? 'edit' : 'ex');
  showStep(3);
  drawView();
  updateResult();
  if (cap || getProfile(currentDesc())) runCount();
}

/* ───────────── 3. 검출 ───────────── */

function preprocess(work) {
  const r = Math.min(SIZE / work.width, SIZE / work.height);
  const nw = Math.round(work.width * r), nh = Math.round(work.height * r);
  const dx = Math.floor((SIZE - nw) / 2), dy = Math.floor((SIZE - nh) / 2);
  const c = document.createElement('canvas');
  c.width = SIZE; c.height = SIZE;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.fillStyle = 'rgb(114,114,114)';
  ctx.fillRect(0, 0, SIZE, SIZE);
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(work, 0, 0, work.width, work.height, dx, dy, nw, nh);
  const px = ctx.getImageData(0, 0, SIZE, SIZE).data;
  const n = SIZE * SIZE;
  const data = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    data[i] = px[4 * i] / 255;
    data[n + i] = px[4 * i + 1] / 255;
    data[2 * n + i] = px[4 * i + 2] / 255;
  }
  return { data, r, dx, dy };
}

function buildMask(boxes, r, dx, dy) {
  const m = new Float32Array(MASK * MASK);
  const k = MASK / SIZE;
  for (const b of boxes) {
    const x1 = (b.x * r + dx) * k, y1 = (b.y * r + dy) * k;
    const x2 = ((b.x + b.w) * r + dx) * k, y2 = ((b.y + b.h) * r + dy) * k;
    let c0 = Math.ceil(x1), c1 = Math.ceil(x2), r0 = Math.ceil(y1), r1 = Math.ceil(y2);
    if (c1 <= c0) { c0 = Math.floor((x1 + x2) / 2); c1 = c0 + 1; }   // 아주 작은 박스도 최소 한 칸
    if (r1 <= r0) { r0 = Math.floor((y1 + y2) / 2); r1 = r0 + 1; }
    c0 = Math.max(0, c0); r0 = Math.max(0, r0); c1 = Math.min(MASK, c1); r1 = Math.min(MASK, r1);
    for (let y = r0; y < r1; y++) for (let x = c0; x < c1; x++) m[y * MASK + x] = 1;
  }
  return m;
}

function iouAndCover(a, b) {
  const ix = Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x));
  const iy = Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));
  const inter = ix * iy;
  const aa = a.w * a.h, ab = b.w * b.h;
  return { iou: inter / (aa + ab - inter + 1e-9), cover: inter / (Math.min(aa, ab) + 1e-9) };
}

// 점수순 NMS. 겹침(IoU)뿐 아니라 한 박스가 다른 박스에 거의 포함되는 경우도 중복으로 본다.
function nms(boxes, iouThr = 0.5, coverThr = 0.8) {
  boxes.sort((a, b) => b.score - a.score);
  const keep = [];
  for (const b of boxes) {
    let ok = true;
    for (const k of keep) {
      const o = iouAndCover(b, k);
      if (o.iou > iouThr || o.cover > coverThr) { ok = false; break; }
    }
    if (ok) keep.push(b);
  }
  return keep;
}

function median(arr) {
  const s = [...arr].sort((a, b) => a - b);
  return s.length ? s[Math.floor(s.length / 2)] : 0;
}

async function detectVp(work, exemplars, emb) {
  const session = await loadModel('vp');
  const { data, r, dx, dy } = preprocess(work);
  const useVp = exemplars.length > 0;
  const feeds = {
    images: new ort.Tensor('float32', data, [1, 3, SIZE, SIZE]),
    vp_mask: new ort.Tensor('float32', buildMask(exemplars, r, dx, dy), [1, 1, MASK, MASK]),
    emb_in: new ort.Tensor('float32', emb || new Float32Array(512), [1, 1, 512]),
    use_vp: new ort.Tensor('float32', new Float32Array([useVp ? 1 : 0]), [1]),
  };
  const out = await session.run(feeds);
  const o = out.output0.data;
  let boxes = [];
  for (let i = 0; i < NUM; i++) {
    const score = o[4 * NUM + i];
    if (score < MIN_SCORE.vp) continue;
    const w = o[2 * NUM + i] / r, h = o[3 * NUM + i] / r;
    const x = (o[i] - dx) / r - w / 2, y = (o[NUM + i] - dy) / r - h / 2;
    boxes.push({ x, y, w, h, score, removed: false });
  }
  boxes = nms(boxes);

  // 같은 종류의 검체는 크기가 비슷하다 — 기준 넓이에서 크게 벗어난 박스는 버린다.
  let refArea;
  if (useVp) refArea = exemplars.reduce((s, b) => s + b.w * b.h, 0) / exemplars.length;
  else {
    const strong = boxes.filter((b) => b.score >= 0.1);
    refArea = median((strong.length >= 3 ? strong : boxes).map((b) => b.w * b.h));
  }
  if (refArea > 0) boxes = boxes.filter((b) => { const a = (b.w * b.h) / refArea; return a > 0.2 && a < 5; });
  return { boxes, emb: new Float32Array(out.emb.data), refSize: Math.sqrt(refArea) || state.refSize };
}

/* ── 튜브 뚜껑 전용 모델 ── */

// 긴 변이 target 이 되도록 줄이고(또는 늘리고) 32의 배수 크기로 패딩한다.
function preprocessRect(work, target) {
  const r = target / Math.max(work.width, work.height);
  const nw = Math.max(1, Math.round(work.width * r)), nh = Math.max(1, Math.round(work.height * r));
  const W = Math.ceil(nw / 32) * 32, H = Math.ceil(nh / 32) * 32;
  const c = document.createElement('canvas');
  c.width = W; c.height = H;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.fillStyle = 'rgb(114,114,114)';
  ctx.fillRect(0, 0, W, H);
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(work, 0, 0, work.width, work.height, 0, 0, nw, nh);
  const px = ctx.getImageData(0, 0, W, H).data;
  const n = W * H;
  const data = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    data[i] = px[4 * i] / 255;
    data[n + i] = px[4 * i + 1] / 255;
    data[2 * n + i] = px[4 * i + 2] / 255;
  }
  return { data, r, W, H };
}

async function capPass(session, work, target) {
  const { data, r, W, H } = preprocessRect(work, target);
  const out = await session.run({ images: new ort.Tensor('float32', data, [1, 3, H, W]) });
  const o = out.output0.data;
  const N = out.output0.dims[2];
  let boxes = [];
  for (let i = 0; i < N; i++) {
    const score = o[4 * N + i];
    if (score < MIN_SCORE.cap) continue;
    const w = o[2 * N + i] / r, h = o[3 * N + i] / r;
    boxes.push({ x: o[i] / r - w / 2, y: o[N + i] / r - h / 2, w, h, score, removed: false });
  }
  boxes = nms(boxes);
  const strong = boxes.filter((b) => b.score >= 0.25);
  return { boxes, strong: strong.length, d: median(strong.map((b) => Math.min(b.w, b.h))) * r };
}

// 1차로 긴 변 1024 로 보고, 뚜껑이 모델 입력에서 너무 작거나 크게 보이면
// 뚜껑 지름이 50~60px 쯤 되도록 해상도를 바꿔 한 번 더 본다.
async function detectCap(work) {
  const session = await loadModel('cap');
  let target = 1024;
  let res = await capPass(session, work, target);
  if (res.strong < 3) {
    const hi = await capPass(session, work, 1536);
    if (hi.strong > res.strong) { res = hi; target = 1536; }
  }
  if (res.strong >= 3) {
    let t = target;
    if (res.d < 30) t = Math.min(1920, (target * 48) / res.d);
    else if (res.d > 130) t = Math.max(416, (target * 64) / res.d);
    t = Math.round(t / 32) * 32;
    if (Math.abs(t - target) / target > 0.2) {
      const again = await capPass(session, work, t);
      if (again.strong >= 3) { res = again; res.target = t; }
    }
  }
  let boxes = res.boxes;
  state.diag = '분석 ' + (res.target || target) + 'px · 후보 ' + boxes.length;
  const strong = boxes.filter((b) => b.score >= 0.25);
  const refArea = median((strong.length >= 3 ? strong : boxes).map((b) => b.w * b.h));
  // 같은 사진의 뚜껑은 크기가 거의 같다. 랙의 빈 구멍처럼 눈에 띄게 작거나 큰 것은 버린다.
  if (refArea > 0) boxes = boxes.filter((b) => { const a = (b.w * b.h) / refArea; return a > 0.45 && a < 2.5; });
  return { boxes, refSize: Math.sqrt(refArea) || state.refSize };
}

function threshold() {
  return SCORE_THR[state.kind];
}

// 현재 세어지는 항목: 검출(임계값 이상·삭제 안 됨) + 검출이 놓친 예시 + 직접 추가한 점
function countedItems() {
  const thr = threshold();
  const items = [];
  const dets = state.dets.filter((d) => d.score >= thr && !d.removed);
  for (const d of dets) items.push({ kind: 'det', ref: d, cx: d.x + d.w / 2, cy: d.y + d.h / 2 });
  for (const ex of state.exemplars) {
    if (ex.hidden) continue;
    const cx = ex.x + ex.w / 2, cy = ex.y + ex.h / 2;
    const covered = state.dets.some((d) => d.score >= thr &&
      ((cx > d.x && cx < d.x + d.w && cy > d.y && cy < d.y + d.h) || iouAndCover(ex, d).iou > 0.3));
    if (!covered) items.push({ kind: 'ex', ref: ex, cx, cy });
  }
  for (const m of state.manual) items.push({ kind: 'manual', ref: m, cx: m.x, cy: m.y });
  const row = Math.max(8, state.refSize * 0.7);
  items.sort((a, b) => (Math.round(a.cy / row) - Math.round(b.cy / row)) || (a.cx - b.cx));
  return items;
}

async function runCount() {
  const cap = state.kind === 'cap';
  const desc = currentDesc();
  const profile = cap ? null : getProfile(desc);
  const ex = cap ? [] : state.exemplars;
  if (!cap && !ex.length && !profile) {
    toast('먼저 사진에서 검체 1~3개를 드래그해 네모로 표시해 주세요.', 3500);
    setMode('ex');
    return;
  }
  $('busy').hidden = false;
  $('btnCount').disabled = true;
  await new Promise((res) => requestAnimationFrame(() => setTimeout(res, 30)));
  try {
    const res = cap
      ? await detectCap(state.work)
      : await detectVp(state.work, ex, profile ? decodeEmb(profile.emb) : null);
    state.dets = res.boxes;
    state.refSize = res.refSize;
    state.manual = [];
    state.counted = true;
    state.stale = false;
    for (const e of ex) e.hidden = false;
    if (ex.length) {
      const p = getProfiles();
      p[desc] = { emb: encodeEmb(res.emb), t: Date.now() };
      saveJSON(LS_PROFILES, p);
      renderProfiles();
    }
    setMode('edit');
    $('btnSave').disabled = false;
    $('btnImage').disabled = false;
    if (!countedItems().length) {
      toast(cap ? '튜브 뚜껑을 찾지 못했습니다. 다른 검체라면 처음 화면에서 "그 외 검체"를 선택하세요.'
        : '찾지 못했습니다. 민감도를 올리거나 예시를 다시 지정해 보세요.', 5000);
    }
  } catch (err) {
    console.error(err);
    toast('분석에 실패했습니다: ' + (err && err.message ? err.message : err), 5000);
  } finally {
    $('busy').hidden = true;
    $('btnCount').disabled = false;
    drawView();
    updateResult();
  }
}

/* ───────────── 3. 화면 표시 / 수정 ───────────── */

function setMode(mode) {
  state.mode = mode;
  $('modeEx').classList.toggle('on', mode === 'ex');
  $('modeEdit').classList.toggle('on', mode === 'edit');
  // 수정 모드는 탭만 쓰므로 화면 확대(핀치)·스크롤을 허용한다. 예시 지정은 드래그가 필요하다.
  $('viewCanvas').classList.toggle('pan', mode === 'edit');
  $('modeHint').textContent = mode === 'ex'
    ? '검체 1~3개를 각각 드래그해 네모로 감싸세요. 네모를 탭하면 지워집니다. 색·모양이 다른 것이 섞여 있으면 종류별로 하나씩 표시하면 더 잘 찾습니다.'
    : '빠진 검체는 빈 곳을 탭해 추가하고, 잘못 잡힌 표시는 탭해서 지웁니다. 작게 보이면 두 손가락으로 화면을 확대하세요.';
  drawView();
}

function updateResult() {
  const items = countedItems();
  const profile = getProfile(currentDesc());
  $('btnCount').textContent = state.counted ? '다시 세기' : '개수 세기';
  if (!state.counted) {
    $('count').textContent = '–';
    $('resDetail').textContent = state.kind === 'cap' ? '세는 중…'
      : (profile && !state.exemplars.length ? '저장된 예시로 세는 중…' : '예시를 지정한 뒤 "개수 세기"를 누르세요.');
    return;
  }
  $('count').textContent = items.length;
  const auto = items.filter((i) => i.kind === 'det').length;
  const added = items.length - auto;
  const removed = state.dets.filter((d) => d.removed && d.score >= threshold()).length;
  const parts = ['자동 ' + auto];
  if (added) parts.push('추가 ' + added);
  if (removed) parts.push('제외 ' + removed);
  $('resDetail').textContent = parts.join(' · ') + (state.stale ? ' — 예시가 바뀌었습니다. "다시 세기"를 누르세요.' : '');
  // 문제 보고용 진단 정보: 어떤 모델·해상도로 분석했는지
  $('diag').textContent = [APP_VERSION, state.kind === 'cap' ? '튜브 뚜껑 모델' : '예시 지정 모델 (예시 ' + state.exemplars.length + ')',
    '원본 ' + (state.srcInfo || '?'), '작업 ' + state.work.width + '×' + state.work.height,
    state.kind === 'cap' ? state.diag : ''].filter(Boolean).join(' · ');
}

function paintOverlay(ctx, scale, opts = {}) {
  const items = state.counted ? countedItems() : [];
  // 표시는 검체 크기에 맞춘다. 화면에서 너무 작아지면 번호·테두리를 빼고 점만 찍는다.
  const rad = Math.max(3 * scale, Math.min(16 * scale, state.refSize * 0.3));
  const dense = rad / scale < 7;
  ctx.lineJoin = 'round';

  if (opts.showExemplars !== false) {
    ctx.setLineDash([6 * scale, 4 * scale]);
    ctx.lineWidth = 2.5 * scale;
    ctx.strokeStyle = '#fde047';
    for (const ex of state.exemplars) ctx.strokeRect(ex.x, ex.y, ex.w, ex.h);
    if (state.drag && state.drag.kind === 'ex') {
      const d = state.drag;
      ctx.strokeRect(Math.min(d.x0, d.x1), Math.min(d.y0, d.y1), Math.abs(d.x1 - d.x0), Math.abs(d.y1 - d.y0));
    }
    ctx.setLineDash([]);
  }

  if (!dense) {
    ctx.lineWidth = 1.5 * scale;
    ctx.strokeStyle = 'rgba(45,212,191,0.9)';
    for (const it of items) if (it.kind === 'det') ctx.strokeRect(it.ref.x, it.ref.y, it.ref.w, it.ref.h);
  }

  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  items.forEach((it, i) => {
    ctx.beginPath();
    ctx.arc(it.cx, it.cy, rad, 0, Math.PI * 2);
    ctx.fillStyle = it.kind === 'det' ? 'rgba(15,118,110,0.92)' : 'rgba(217,119,6,0.95)';
    ctx.fill();
    ctx.lineWidth = (dense ? 1 : 1.5) * scale;
    ctx.strokeStyle = '#fff';
    ctx.stroke();
    if (dense) return;
    const label = String(i + 1);
    ctx.font = '700 ' + Math.round(rad * (label.length > 2 ? 0.82 : 1.05)) + 'px system-ui, sans-serif';
    ctx.fillStyle = '#fff';
    ctx.fillText(label, it.cx, it.cy + rad * 0.06);
  });
}

function drawView() {
  const cv = $('viewCanvas');
  const work = state.work;
  if (!work) return;
  if (cv.width !== work.width || cv.height !== work.height) { cv.width = work.width; cv.height = work.height; }
  const ctx = cv.getContext('2d');
  ctx.drawImage(work, 0, 0);
  const scale = cv.width / (cv.getBoundingClientRect().width || cv.width);
  paintOverlay(ctx, scale);
}

function viewPointerDown(e) {
  if (!state.work || !$('busy').hidden) return;
  const cv = $('viewCanvas');
  const p = pointerPos(cv, e);
  state.drag = { kind: state.mode === 'ex' ? 'ex' : 'tap', x0: p.x, y0: p.y, x1: p.x, y1: p.y, scale: p.scale };
  cv.setPointerCapture(e.pointerId);
  e.preventDefault();
}

function viewPointerMove(e) {
  const d = state.drag;
  if (!d || (d.kind !== 'ex' && d.kind !== 'tap')) return;
  const cv = $('viewCanvas');
  const p = pointerPos(cv, e);
  d.x1 = Math.max(0, Math.min(cv.width, p.x));
  d.y1 = Math.max(0, Math.min(cv.height, p.y));
  if (d.kind === 'ex') drawView();
}

function viewPointerUp() {
  const d = state.drag;
  state.drag = null;
  if (!d || (d.kind !== 'ex' && d.kind !== 'tap')) return;
  const moved = Math.hypot(d.x1 - d.x0, d.y1 - d.y0) / d.scale;   // 화면 px 기준 이동량

  if (d.kind === 'ex') {
    const w = Math.abs(d.x1 - d.x0), h = Math.abs(d.y1 - d.y0);
    if (w / d.scale >= 10 && h / d.scale >= 10) {
      state.exemplars.push({ x: Math.min(d.x0, d.x1), y: Math.min(d.y0, d.y1), w, h, hidden: false });
      state.stale = state.counted;
    } else if (moved < 8) {
      const i = state.exemplars.findIndex((b) => d.x0 >= b.x && d.x0 <= b.x + b.w && d.y0 >= b.y && d.y0 <= b.y + b.h);
      if (i >= 0) { state.exemplars.splice(i, 1); state.stale = state.counted; }
      else toast('탭이 아니라 드래그해서 검체 하나를 네모로 감싸 주세요.');
    }
  } else if (moved < 12) {
    if (!state.counted) { toast('먼저 "개수 세기"를 눌러 주세요.'); return; }
    editTap(d.x0, d.y0, d.scale);
  }
  drawView();
  updateResult();
}

function editTap(x, y, scale) {
  const items = countedItems();
  const reach = Math.min(18 * scale, state.refSize * 0.45);
  let hit = null, best = Infinity;
  for (const it of items) {
    const dist = Math.hypot(it.cx - x, it.cy - y);
    const r = it.ref;
    const inside = it.kind !== 'manual' && x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h;
    if ((inside || dist < reach) && dist < best) { best = dist; hit = it; }
  }
  if (!hit) { state.manual.push({ x, y }); return; }
  if (hit.kind === 'det') hit.ref.removed = true;
  else if (hit.kind === 'ex') hit.ref.hidden = true;
  else state.manual.splice(state.manual.indexOf(hit.ref), 1);
}

/* ───────────── 기록 ───────────── */

function fmtTime(t) {
  const d = new Date(t);
  const p = (n) => String(n).padStart(2, '0');
  return d.getFullYear() + '-' + p(d.getMonth() + 1) + '-' + p(d.getDate()) + ' ' + p(d.getHours()) + ':' + p(d.getMinutes());
}

function annotatedCanvas() {
  const work = state.work;
  const bar = Math.max(44, Math.round(work.width * 0.06));
  const c = document.createElement('canvas');
  c.width = work.width;
  c.height = work.height + bar;
  const ctx = c.getContext('2d');
  ctx.drawImage(work, 0, 0);
  paintOverlay(ctx, Math.max(1, work.width / 1400), { showExemplars: false });
  ctx.fillStyle = '#0f172a';
  ctx.fillRect(0, work.height, c.width, bar);
  ctx.fillStyle = '#fff';
  ctx.textBaseline = 'middle';
  ctx.font = '700 ' + Math.round(bar * 0.42) + 'px system-ui, sans-serif';
  ctx.textAlign = 'left';
  ctx.fillText(currentDesc() + '  ' + countedItems().length + '개', bar * 0.3, work.height + bar / 2, c.width * 0.62);
  ctx.textAlign = 'right';
  ctx.font = Math.round(bar * 0.32) + 'px system-ui, sans-serif';
  ctx.fillText(fmtTime(Date.now()), c.width - bar * 0.3, work.height + bar / 2);
  return c;
}

function saveRecord() {
  if (!state.counted) return;
  const full = annotatedCanvas();
  const k = 160 / Math.max(full.width, full.height);
  const th = document.createElement('canvas');
  th.width = Math.round(full.width * k);
  th.height = Math.round(full.height * k);
  th.getContext('2d').drawImage(full, 0, 0, th.width, th.height);
  const items = countedItems();
  const auto = items.filter((i) => i.kind === 'det').length;
  const hist = loadJSON(LS_HISTORY, []);
  hist.unshift({
    id: Date.now(), desc: currentDesc(), count: items.length, auto,
    added: items.length - auto, time: Date.now(), thumb: th.toDataURL('image/jpeg', 0.6),
  });
  if (!saveJSON(LS_HISTORY, hist.slice(0, 200))) { toast('저장 공간이 부족합니다. 오래된 기록을 지워 주세요.'); return; }
  renderHistory();
  toast('기록을 저장했습니다: ' + currentDesc() + ' ' + items.length + '개');
}

function renderHistory() {
  const hist = loadJSON(LS_HISTORY, []);
  const ul = $('history');
  ul.textContent = '';
  $('historyEmpty').hidden = hist.length > 0;
  for (const h of hist) {
    const li = document.createElement('li');
    const img = document.createElement('img');
    img.src = h.thumb; img.alt = '';
    const main = document.createElement('div');
    main.className = 'h-main';
    const d = document.createElement('div');
    d.className = 'h-desc'; d.textContent = h.desc;
    const t = document.createElement('div');
    t.className = 'h-time'; t.textContent = fmtTime(h.time) + (h.added ? ' · 수동 추가 ' + h.added : '');
    main.append(d, t);
    const c = document.createElement('div');
    c.className = 'h-count'; c.textContent = h.count + '개';
    const del = document.createElement('button');
    del.className = 'h-del'; del.textContent = '×'; del.setAttribute('aria-label', '기록 삭제');
    del.addEventListener('click', () => {
      saveJSON(LS_HISTORY, loadJSON(LS_HISTORY, []).filter((x) => x.id !== h.id));
      renderHistory();
    });
    li.append(img, main, c, del);
    ul.appendChild(li);
  }
}

function download(blob, name) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}

function exportCsv() {
  const hist = loadJSON(LS_HISTORY, []);
  if (!hist.length) { toast('내보낼 기록이 없습니다.'); return; }
  const q = (s) => '"' + String(s).replace(/"/g, '""') + '"';
  const rows = [['일시', '검체 설명', '개수', '자동 검출', '수동 추가'].join(',')];
  for (const h of hist) rows.push([q(fmtTime(h.time)), q(h.desc), h.count, h.auto, h.added].join(','));
  download(new Blob(['﻿' + rows.join('\r\n')], { type: 'text/csv;charset=utf-8' }), 'specimen_counts.csv');
}

function saveImage() {
  if (!state.counted) return;
  annotatedCanvas().toBlob((b) => {
    if (b) download(b, 'specimen_' + fmtTime(Date.now()).replace(/[^0-9]/g, '') + '.jpg');
  }, 'image/jpeg', 0.9);
}

/* ───────────── 이벤트 연결 ───────────── */

function init() {
  $('desc').addEventListener('input', updateProfileHint);
  $('btnCamera').addEventListener('click', openCamera);
  $('btnCamClose').addEventListener('click', closeCamera);
  $('btnShoot').addEventListener('click', shoot);
  $('file').addEventListener('change', onFile);
  $('modelStatus').addEventListener('click', () => { if (!state.sessions[state.kind]) loadModel().catch(() => {}); });
  $('kindCap').addEventListener('click', () => setKind('cap', true));
  $('kindVp').addEventListener('click', () => setKind('vp', true));

  const crop = $('cropCanvas');
  crop.addEventListener('pointerdown', cropPointerDown);
  crop.addEventListener('pointermove', cropPointerMove);
  crop.addEventListener('pointerup', () => { state.drag = null; });
  crop.addEventListener('pointercancel', () => { state.drag = null; });
  $('btnCropOk').addEventListener('click', () => applyCrop(false));
  $('btnCropAll').addEventListener('click', () => applyCrop(true));
  $('btnRetake').addEventListener('click', () => showStep(1));

  const view = $('viewCanvas');
  view.addEventListener('pointerdown', viewPointerDown);
  view.addEventListener('pointermove', viewPointerMove);
  view.addEventListener('pointerup', viewPointerUp);
  view.addEventListener('pointercancel', () => { state.drag = null; drawView(); });
  $('modeEx').addEventListener('click', () => setMode('ex'));
  $('modeEdit').addEventListener('click', () => setMode('edit'));
  $('btnCount').addEventListener('click', runCount);
  $('btnSave').addEventListener('click', saveRecord);
  $('btnImage').addEventListener('click', saveImage);
  $('btnClearEx').addEventListener('click', () => {
    state.exemplars = [];
    state.stale = state.counted;
    setMode('ex');
    updateResult();
  });
  $('btnRecrop').addEventListener('click', () => { showStep(2); drawCrop(); });
  $('btnNew').addEventListener('click', () => showStep(1));

  $('btnCsv').addEventListener('click', exportCsv);
  $('btnHistClear').addEventListener('click', () => {
    if (!loadJSON(LS_HISTORY, []).length || !confirm('저장된 기록을 모두 삭제할까요?')) return;
    saveJSON(LS_HISTORY, []);
    renderHistory();
  });

  window.addEventListener('resize', () => {
    if (!$('panel2').hidden) drawCrop();
    if (!$('panel3').hidden) drawView();
  });

  renderProfiles();
  renderHistory();
  setKind(loadJSON(LS_KIND, 'cap') === 'vp' ? 'vp' : 'cap', false);
}

init();
