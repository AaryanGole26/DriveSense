/* The camera, on the visitor's own device. Nothing here sends a picture anywhere.
   MediaPipe finds the face, eye.js reads the eyes, and the Python engine decides. */
import { makeEyeModel, eyeInput } from './eye.js';

const VISION = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0';
const PYODIDE = 'https://cdn.jsdelivr.net/npm/pyodide@314.0.8/';
const MODELS = 'https://storage.googleapis.com/mediapipe-models';
const R_EYE = [33, 160, 158, 133, 153, 144], L_EYE = [362, 385, 387, 263, 373, 380];
const SKETCH = {
  face: [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109],
  r_eye: R_EYE, l_eye: L_EYE, r_brow: [70, 63, 105, 66, 107], l_brow: [336, 296, 334, 293, 300], nose: [168, 6, 197, 195, 4], lips: [78, 81, 13, 311, 308, 402, 14, 178]
};

/* ---- geometry: the same measurements as perception/geometry.py ---- */
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]), deg = r => r * 180 / Math.PI, clip = v => Math.max(-1, Math.min(1, v));
const eyeRatio = (p, [a, b, c, d, e, f]) => (dist(p[b], p[f]) + dist(p[c], p[e])) / (2 * dist(p[a], p[d]) + 1e-6);
const mouthRatio = p => dist(p[13], p[14]) / (dist(p[78], p[308]) + 1e-6);
export function headPose(p) {
  const u = [0, 1, 2].map(i => p[454][i] - p[234][i]), v = [0, 1, 2].map(i => p[152][i] - p[10][i]);
  let o = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
  const n = Math.hypot(...o) + 1e-9; o = o.map(x => -x / n);
  return [deg(Math.atan2(-o[0], -o[2])), deg(Math.asin(clip(-o[1]))), deg(Math.atan2(u[1], u[0]))];
}
function iris(p) {
  let x = 0, y = 0;
  for (const [i, a, b] of [[468, 33, 133], [473, 362, 263]]) {
    const ax = p[b][0] - p[a][0], ay = p[b][1] - p[a][1], w = ax * ax + ay * ay + 1e-6, rx = p[i][0] - (p[a][0] + p[b][0]) / 2, ry = p[i][1] - (p[a][1] + p[b][1]) / 2;
    x -= (rx * ax + ry * ay) / w; y -= (ry * ax - rx * ay) / w;
  }
  return [clip(3.5 * x / 2), clip(3.5 * y / 2)];
}
function eyeBox(p, idx) {
  const a = p[idx[0]], d = p[idx[3]], cx = (a[0] + d[0]) / 2, cy = (a[1] + d[1]) / 2, h = dist(a, d) * .95;
  return h < 6 ? null : [Math.trunc(cx - h), Math.trunc(cy - h), Math.trunc(2 * h)];
}

/* ---- loading, once per visit ---- */
let ready;
async function load(note) {
  note('Loading the face tracker. The first time takes a while...');
  const vision = await import(VISION + '/vision_bundle.mjs');
  const files = await vision.FilesetResolver.forVisionTasks(VISION + '/wasm');
  const make = (cls, path, opts) => {
    const go = delegate => cls.createFromOptions(files, { baseOptions: { modelAssetPath: `${MODELS}/${path}`, delegate }, runningMode: 'VIDEO', ...opts });
    return go('GPU').catch(() => go('CPU'));      // not every laptop has usable WebGL
  };
  const face = await make(vision.FaceLandmarker, 'face_landmarker/face_landmarker/float16/1/face_landmarker.task', { numFaces: 2 });
  const phone = await make(vision.ObjectDetector, 'object_detector/efficientdet_lite0/int8/1/efficientdet_lite0.tflite', { categoryAllowlist: ['cell phone'], scoreThreshold: .35, maxResults: 1 }).catch(() => null);
  note('Loading the decision engine...');
  const here = f => fetch(new URL(f, import.meta.url)).then(r => { if (!r.ok) throw Error(`${f} did not load`); return r.json(); });
  const [{ loadPyodide }, source, eye] = await Promise.all([import(PYODIDE + 'pyodide.mjs'), here('engine.json'), here('eye.json')]);
  const py = await loadPyodide({ indexURL: PYODIDE });
  py.FS.mkdirTree('/app/drivesense/engine');
  for (const [name, text] of Object.entries(source)) py.FS.writeFile('/app/' + name, text);
  py.runPython('import sys; sys.path.insert(0, "/app")');
  return { face, phone, engine: py.pyimport('drivesense.browser'), eye: makeEyeModel(eye) };
}

export async function startCamera({ video, lang, speed, onState, onNote, onEnd }) {
  if (!navigator.mediaDevices?.getUserMedia) throw Error('This browser cannot open a camera here. Try Chrome or Edge.');
  onNote('Asking for your camera...');
  let stream;
  try { stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false }); }
  catch (e) {
    throw Error(e.name === 'NotAllowedError' ? 'The camera is blocked. Allow it from the icon in the address bar, then press Start camera.'
      : e.name === 'NotFoundError' ? 'No camera found.' : e.name === 'NotReadableError' ? 'Another app is using the camera. Close it and try again.' : e.message);
  }
  let on = true;
  const off = () => { on = false; stream.getTracks().forEach(t => t.stop()); video.srcObject = null; };
  try {
    video.srcObject = stream; await video.play();
    ready ||= load(onNote); ready.catch(() => { ready = null; });      // a failed download can be tried again
    const m = await ready;
    if (!on) return { stop() {} };
    let saved = 'null'; try { saved = localStorage.getItem('drivesense-styles') || 'null'; } catch { }
    const live = m.engine.Live(lang, saved), cv = document.createElement('canvas'), g = cv.getContext('2d', { willReadFrequently: true });
    let t0 = performance.now(), seen = -1, n = 0, centre = null, phoneP = 0, held = {}, ms = 40, gray, stamp = 0;

    function measure(t) {
      const W = video.videoWidth, H = video.videoHeight;
      if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; gray = new Uint8ClampedArray(W * H); }
      g.drawImage(video, 0, 0); const px = g.getImageData(0, 0, W, H).data; let sum = 0;
      for (let i = 0, j = 0; j < gray.length; i += 4, j++) sum += gray[j] = .299 * px[i] + .587 * px[i + 1] + .114 * px[i + 2];
      stamp = Math.max(stamp + 1, performance.now());
      const faces = m.face.detectForVideo(video, stamp).faceLandmarks, d = new Date();
      if (m.phone && ++n % 6 === 0) { const s = m.phone.detectForVideo(video, stamp).detections[0]?.categories[0].score || 0; phoneP = phoneP < .9 ? (phoneP + s) / 2 : s; }
      const f = { t, face: false, speed: speed(), hour: d.getHours() + d.getMinutes() / 60, light: sum / gray.length / 255, phone: phoneP };
      // follow one person: the biggest face first, then whoever stays closest to them
      const mid = q => [q.reduce((a, b) => a + b.x, 0) / q.length, q.reduce((a, b) => a + b.y, 0) / q.length], width = q => Math.max(...q.map(b => b.x)) - Math.min(...q.map(b => b.x));
      let who = null;
      if (faces.length) {
        who = centre ? faces.reduce((a, b) => dist(mid(b), centre) < dist(mid(a), centre) ? b : a) : faces.reduce((a, b) => width(b) > width(a) ? b : a);
        if (centre && dist(mid(who), centre) > .35) who = null; else centre = mid(who);
      }
      if (!who) return [f, null];
      const p = who.map(q => [q.x * W, q.y * H, q.z * W]), [yaw, pitch, roll] = headPose(p), [gx, gy] = iris(p);
      const use = yaw < -25 ? [R_EYE] : yaw > 25 ? [L_EYE] : [R_EYE, L_EYE], avg = a => a.reduce((x, y) => x + y, 0) / a.length;
      let ear = avg(use.map(e => eyeRatio(p, e))), open = null;
      const boxes = use.map(e => eyeBox(p, e)).filter(Boolean), eyes = boxes.map(b => eyeInput(gray, W, H, ...b)).filter(Boolean);
      if (eyes.length) {
        open = avg(eyes.map(m.eye));
        // a dark lens instead of an eye: say so rather than guess
        const vals = [], cx = p[50][0] | 0, cy = p[50][1] | 0; let cheek = 0, k = 0;
        for (const [x0, y0, s] of boxes) for (let y = Math.max(0, y0); y < Math.min(H, y0 + s); y += 2) for (let x = Math.max(0, x0); x < Math.min(W, x0 + s); x += 2) vals.push(gray[y * W + x]);
        for (let y = Math.max(0, cy - 6); y < Math.min(H, cy + 6); y++) for (let x = Math.max(0, cx - 6); x < Math.min(W, cx + 6); x++) { cheek += gray[y * W + x]; k++; }
        cheek /= k || 1; vals.sort((a, b) => a - b);
        if (cheek > 30 && vals[vals.length * .9 | 0] < .45 * cheek) ear = open = null;
      }
      const sketch = Object.fromEntries(Object.entries(SKETCH).map(([key, ids]) => [key, ids.map(i => [who[i].x, who[i].y])]));
      return [{ ...f, face: true, ear, p_open: open, mouth: mouthRatio(p), yaw, pitch, roll, gaze_x: gx, gaze_y: gy }, sketch];
    }
    let i = 0;
    function tick() {
      if (!on) return;
      try {
        if (video.currentTime !== seen && video.videoWidth) {
          seen = video.currentTime; const a = performance.now(), [f, sketch] = measure((a - t0) / 1000);
          const s = JSON.parse(live.step(JSON.stringify(f))); ms += (performance.now() - a - ms) * .1;
          for (const k of ['say', 'sound', 'seat']) if (s[k]) held[k] = s[k];
          if (i++ % 2 === 0) { onState({ ...s, ...{ say: held.say, sound: held.sound, seat: held.seat }, sketch, fps: Math.min(60, Math.round(1000 / ms)) }); held = {}; }
        }
      } catch (e) { stop(); onNote('The camera stopped: ' + e.message); return; }
      requestAnimationFrame(tick);
    }
    function stop() {
      if (!on) return; off();
      const end = JSON.parse(live.end()); live.destroy?.();
      try { localStorage.setItem('drivesense-styles', JSON.stringify(end.styles)); } catch { }
      onEnd(end.summary);
    }
    stream.getVideoTracks()[0].onended = stop;
    tick();
    return { stop, ack: () => live.acknowledge(), async stops(lat, lon) {
      const r = await fetch('https://overpass-api.de/api/interpreter', { method: 'POST', body: new URLSearchParams({ data: m.engine.stops_query(lat, lon) }) });
      if (!r.ok) throw Error('map'); return JSON.parse(m.engine.stops(lat, lon, await r.text()));
    } };
  } catch (e) { off(); throw e; }
}
