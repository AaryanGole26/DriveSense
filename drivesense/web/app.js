const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const SIGN = ['#00694a', '#ffc91a', '#ff8a1f', '#c9202c', '#c9202c'];
const LEVELS = ['No alert', 'Nudge', 'Warning', 'Alarm', 'Car takes over'];
const clock = t => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, '0')}`;

const ICON = {
  road: '<path d="M16 42 21 6M32 42 27 6M24 38v-6M24 26v-5M24 15v-4"/>',
  eye: '<path d="M4 24s8-13 20-13 20 13 20 13-8 13-20 13S4 24 4 24z"/><circle cx="24" cy="24" r="5.5"/>',
  shut: '<path d="M4 20s7 11 20 11 20-11 20-11M12 28l-4 6M24 31v7M36 28l4 6"/>',
  phone: '<rect x="15" y="5" width="18" height="38" rx="3"/><path d="M22 37h4M6 6l36 36"/>',
  cup: '<path d="M9 18h24v12a9 9 0 0 1-9 9h-6a9 9 0 0 1-9-9zM33 21h3a5 5 0 0 1 0 11h-3M17 6v6M25 6v6"/>',
  stop: '<path d="M16 5h16l11 11v16L32 43H16L5 32V16z"/><path d="M24 14v13M24 34v.1"/>',
  car: '<path d="M7 30v-7l5-11h24l5 11v7zM7 23h34M12 30v5M36 30v5M14 27v.1M34 27v.1"/>',
  breath: '<path d="M6 18h24a6 6 0 1 0-6-6M6 26h32a6 6 0 1 1-6 6M6 34h14a4 4 0 1 1-4 4"/>',
  glasses: '<path d="M3 18h42M7 18v7a7 7 0 0 0 14 0v-7M27 18v7a7 7 0 0 0 14 0v-7"/>',
  park: '<rect x="6" y="6" width="36" height="36" rx="5"/><path d="M19 35V13h7a7 7 0 0 1 0 14h-7"/>'
};
const STATE_ICON = { attentive: 'road', calibrating: 'eye', parked: 'park', eyes_hidden: 'glasses', tense: 'breath', away: 'eye', tired: 'cup', distracted: 'eye', phone: 'phone', drowsy: 'cup', unseen: 'eye', microsleep: 'shut', asleep: 'shut', unresponsive: 'stop', takeover: 'car' };
const CAR = [
  ['seat', 'Seat vibrating', '<path d="M8 3v11h9l2 7M6 21h14M2 7v5M22 7v5"/>'],
  ['keep_lane', 'Lane keeping tightened', '<path d="M4 21 8 3M20 21 16 3M12 5v3M12 11v3M12 17v3"/>'],
  ['hazards', 'Hazard lights on', '<path d="M12 3 2 20h20zM12 8.500 6.500 17.500h11z"/>'],
  ['slow', 'Braking to a stop', '<circle cx="12" cy="12" r="6"/><path d="M12 9v3M12 15v.1M4 5a11 11 0 0 0 0 14M20 5a11 11 0 0 1 0 14"/>'],
  ['cool_air', 'Cabin cooled', '<path d="M12 2v20M3.500 7l17 10M20.500 7l-17 10"/>'],
  ['calm_audio', 'Calm audio playing', '<path d="M9 18V5l11-2v13"/><circle cx="6" cy="18" r="3"/><circle cx="17" cy="16" r="3"/>'],
  ['help_message', 'Help message ready to send', '<path d="M3 5h18v13H9l-5 4v-4H3zM12 8v5M12 15.500v.1"/>']];

let scenes = [], cur = null, socket = null, mode = 'replay', lang = 'en', soundOn = false;
let S = { t: 0, state: 'attentive', level: 0, headline: 'Clear road ahead', reason: '', speed: 0, hour: 2.67, face: true, open: 1, yaw: 0, pitch: 0, roll: 0, gx: 0, gy: 0, mouth: 0, budget: 2, score: 0, car: {}, shut: 0 };
let track = [], logRows = [], seatUntil = 0, stopsFor = null;

/* ---- sound: made here, so it works with no files ---- */
const Sound = (() => {
  let ac, calm, songs = [], player;
  const on = () => (ac ||= new (window.AudioContext || webkitAudioContext)());
  function beep(f, at, len, vol, type = 'sine') {
    const o = ac.createOscillator(), a = ac.createGain(); o.type = type; o.frequency.value = f;
    a.gain.setValueAtTime(0, at); a.gain.linearRampToValueAtTime(vol, at + .015); a.gain.setValueAtTime(vol, at + len * .6); a.gain.exponentialRampToValueAtTime(.0001, at + len);
    o.connect(a).connect(ac.destination); o.start(at); o.stop(at + len);
  }
  const play = {
    chime() { const t = ac.currentTime; beep(784, t, .5, .16); beep(1047, t + .14, .6, .14); },
    warn() { const t = ac.currentTime; for (const i of [0, 1, 2]) beep(i % 2 ? 660 : 880, t + i * .19, .16, .24, 'triangle'); },
    alarm() { const t = ac.currentTime; for (let i = 0; i < 6; i++) beep(i % 2 ? 1480 : 1110, t + i * .13, .12, .26, 'square'); }
  };
  function setCalm(want) {
    if (want && !calm && soundOn) {
      if (songs.length) { player = new Audio('songs/' + encodeURIComponent(songs[Math.floor(Math.random() * songs.length)])); player.volume = .5; player.loop = true; player.play().catch(() => {}); calm = { stop: () => player.pause() }; return; }
      // a slow swell at six breaths a minute: in for four seconds, out for six
      const out = ac.createGain(), os = [], t0 = ac.currentTime; out.gain.value = 0; out.connect(ac.destination);
      for (const f of [130.8, 196, 261.6, 329.6]) { const o = ac.createOscillator(); o.frequency.value = f; o.connect(out); o.start(); os.push(o); }
      for (let i = 0; i < 40; i++) { out.gain.linearRampToValueAtTime(.05, t0 + i * 10 + 4); out.gain.linearRampToValueAtTime(.008, t0 + i * 10 + 10); }
      calm = { stop() { out.gain.cancelScheduledValues(0); out.gain.setTargetAtTime(0, ac.currentTime, .6); os.forEach(o => o.stop(ac.currentTime + 3)); } };
    } else if ((!want || !soundOn) && calm) { calm.stop(); calm = null; }
  }
  function say(text) {
    if (!window.speechSynthesis || !text) return;
    const u = new SpeechSynthesisUtterance(text); u.lang = lang === 'hi' ? 'hi-IN' : 'en-IN'; u.rate = 1.05;
    const v = speechSynthesis.getVoices().find(v => v.lang.replace('_', '-').startsWith(lang === 'hi' ? 'hi' : 'en-IN')); if (v) u.voice = v;
    speechSynthesis.cancel(); setTimeout(() => speechSynthesis.speak(u), 380);
  }
  return {
    enable() { on().resume(); }, off() { setCalm(false); window.speechSynthesis?.cancel(); },
    cue(s) { if (!soundOn) return; if (s.sound) play[s.sound]?.(); if (s.say) say(lang === 'hi' && s.say_hi ? s.say_hi : s.say); },
    calm: setCalm, songs(v) { songs = v; }
  };
})();

/* ---- what is on screen ---- */
function setText(id, v) { const e = $(id); if (e.textContent !== v) e.textContent = v; }
let shownState = '';
function show(s) {
  S = { ...S, ...s };
  if (S.state !== shownState) { shownState = S.state; $('icon').innerHTML = ICON[STATE_ICON[S.state]] || ICON.road; }
  $('gantry').dataset.level = S.level;
  setText('headline', S.headline); setText('reason', S.reason); setText('speed', String(Math.round(S.speed)));
  if (s.seat) { seatUntil = performance.now() + 1200; navigator.vibrate?.([200, 80, 200]); }
  Sound.calm(!!S.car.calm_audio);
  $('ack').hidden = mode === 'replay' || S.level < 3;
  const needStop = S.stop && S.state !== 'parked' && S.state !== 'microsleep' && S.state !== 'asleep';
  $('service').hidden = !needStop; if (needStop) stops();
  gauges(); car();
}

function gauges() {
  const g = [];
  const hid = S.state === 'eyes_hidden' || (S.face && S.open == null);
  const pc = S.perclos == null ? null : S.perclos * 100;
  g.push(['Eyes shut', hid ? 'Hidden' : pc == null ? 'Measuring' : pc.toFixed(1) + '%', pc == null ? 0 : pc / 25, .6, 'of the last minute. Drowsy: 15%', pc > 15]);
  const ratio = S.blink_ref ? S.blink / S.blink_ref : null;
  g.push(['Blink length', hid ? 'Hidden' : S.blink ? S.blink.toFixed(2) + ' s' : 'Measuring', ratio && !hid ? ratio / 3.2 : 0, .56, hid ? 'Using head movement' : S.blink_ref ? `Yours awake: ${S.blink_ref.toFixed(2)} s` : 'Learning your normal', ratio > 1.8]);
  g.push(['Look-away budget', S.face ? S.budget.toFixed(1) + ' s' : 'No face', S.budget / 2, null, `${(S.away30 ?? 0).toFixed(0)} of last 30 s spent away`, S.budget < .7]);
  g.push(['Yawns and nods', `${S.yawns ?? 0} and ${S.nods ?? 0}`, ((S.yawns ?? 0) + (S.nods ?? 0)) / 8, null, S.microsleeps ? `Fell asleep: ${S.microsleeps}` : 'No microsleeps', (S.yawns ?? 0) + 2 * (S.nods ?? 0) >= 4]);
  const el = $('gauges');
  if (!el.children.length) el.innerHTML = g.map(() => '<div class="gauge"><p></p><b></b><i><u></u><s></s></i><p></p></div>').join('');
  g.forEach(([name, v, fill, mark, note, over], i) => {
    const d = el.children[i], [a, b, bar, c] = d.children;
    a.textContent = name; b.textContent = v; c.textContent = note; d.classList.toggle('over', !!over);
    bar.children[0].style.width = Math.max(0, Math.min(1, fill || 0)) * 100 + '%';
    bar.children[1].style.cssText = mark == null ? 'display:none' : `left:${mark * 100}%`;
  });
}
function car() {
  const el = $('car');
  if (!el.children.length) el.innerHTML = CAR.map(([, t, p]) => `<li><svg viewBox="0 0 24 24" aria-hidden="true">${p}</svg><span>${t}</span></li>`).join('');
  CAR.forEach(([k], i) => el.children[i].classList.toggle('on', k === 'seat' ? performance.now() < seatUntil : !!S.car[k]));
}
let logKey = '';
function log(rows) {
  const key = rows.length + '|' + (rows.at(-1)?.t ?? '') + (rows.at(-1)?.reason ?? ''); if (key === logKey) return; logKey = key; logRows = rows;
  $('log').innerHTML = rows.length ? [...rows].reverse().map(e => `<li><time>${clock(Math.max(0, e.t))}</time><span><b style="--c:${SIGN[e.level]}">${esc(e.title)}</b>${esc(e.reason)}</span></li>`).join('')
    : '<li class="none">Nothing yet. Good.</li>';
}
function report(s) {
  $('report').hidden = !s; if (!s) return;
  const lines = [];
  if (s.on_road != null) lines.push(`Eyes on the road ${Math.round(s.on_road * 100)}% of the time.`);
  if (s.blind_m) lines.push(`${s.blind_m} metres driven with eyes shut.`);
  if (s.longest_away >= 2) lines.push(`Longest look away: ${s.longest_away} seconds.`);
  if (s.peak >= 30) lines.push(`Drowsiness peaked at ${s.peak} of 100.`);
  if (s.sleeps) lines.push(`Fell asleep ${s.sleeps === 1 ? 'once' : s.sleeps + ' times'}.`);
  $('report').innerHTML = `<h2>Trip report</h2>${lines.length ? lines.map(l => `<p>${esc(l)}</p>`).join('') : '<p>The car never moved.</p>'}`;
}

/* ---- rest stops: real ones on the camera, a labelled example in a replay ---- */
async function stops() {
  if (stopsFor === cur + mode) return; stopsFor = cur + mode;
  const box = $('stops'), draw = (b, s) => box.innerHTML = `<b>${esc(b)}</b><small>${esc(s)}</small>`;
  if (mode !== 'camera') return draw('Rest area 6 km', 'Example stop. Coffee, then a 15 minute nap.');
  draw('Finding a rest stop', 'Coffee, then a 15 minute nap.');
  navigator.geolocation?.getCurrentPosition(async p => {
    try {
      let list;
      if (browserCam) list = await browserCam.stops(p.coords.latitude, p.coords.longitude);
      else {
        const r = await fetch('api/rest-stops', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ lat: p.coords.latitude, lon: p.coords.longitude }) });
        list = await r.json(); if (!r.ok) throw 0;
      }
      if (list.length) box.innerHTML = list.map((x, i) => i ? `<small>${esc(x.name)}, ${x.km} km</small>` : `<b>${esc(x.name)} ${x.km} km</b><small>${esc(x.kind)}. Coffee, then a 15 minute nap.</small>`).join('');
      else draw('Pull over somewhere safe', 'No rest stop on the map within 12 km.');
    } catch { draw('Pull over somewhere safe', 'The map did not answer.'); }
  }, () => draw('Pull over somewhere safe', 'Allow location to see nearby stops.'), { maximumAge: 60000, timeout: 8000 });
}

/* ---- timeline ---- */
const chart = $('chart'), X0 = 4, TOP = 30, BAND = 26, BASE = 152;
let total = 60;
function drawChart() {
  const W = chart.clientWidth; if (!W) return;
  const live = mode === 'camera', now = S.t, span = live ? 300 : total, from = live ? Math.max(0, now - span) : 0;
  const x = t => X0 + (t - from) / span * (W - 2 * X0), y = v => BASE - v / 100 * (BASE - TOP - BAND - 8);
  const pts = track.filter(p => p.t >= from), upto = pts.filter(p => p.t <= now + .05);
  let h = `<text x="${X0}" y="16">Alerts</text>`;
  h += `<rect x="${X0}" y="${TOP - 6}" width="${W - 2 * X0}" height="${BAND}" fill="#1b2d2a"/>`;
  for (let i = 0; i < pts.length;) {
    let j = i; while (j < pts.length && pts[j].level === pts[i].level) j++;
    const a = x(pts[i].t), b = x(pts[Math.min(j, pts.length - 1)].t), past = pts[i].t <= now;
    if (pts[i].level) h += `<rect x="${a}" y="${TOP - 6}" width="${Math.max(2, b - a)}" height="${BAND}" fill="${SIGN[pts[i].level]}" opacity="${past ? 1 : .38}"/>`;
    i = j;
  }
  for (const [v, name, dy] of [[60, 'stop now', -5], [40, 'plan a stop', 16]]) h += `<line x1="${X0}" x2="${W - X0}" y1="${y(v)}" y2="${y(v)}" stroke="#34504a"/><text x="${W - X0}" y="${y(v) + dy}" text-anchor="end">${name}</text>`;
  h += `<line x1="${X0}" x2="${W - X0}" y1="${BASE}" y2="${BASE}" stroke="#34504a"/>`;
  const path = a => a.filter((_, i) => i % 3 === 0 || i === a.length - 1).map((p, i) => (i ? 'L' : 'M') + x(p.t).toFixed(1) + ' ' + y(p.score).toFixed(1)).join('');
  if (pts.length > 1) h += `<path d="${path(pts)}" fill="none" stroke="#f3f5ec" stroke-width="2" opacity=".3"/>`;
  if (upto.length > 1) h += `<path d="${path(upto)}" fill="none" stroke="#f3f5ec" stroke-width="2.5" stroke-linejoin="round"/>`;
  h += `<text x="${X0}" y="${TOP + BAND + 14}">Drowsiness</text>`;
  h += `<line x1="${x(now)}" x2="${x(now)}" y1="${TOP - 10}" y2="${BASE}" stroke="#f3f5ec" stroke-width="2"/>`;
  h += `<text x="${X0}" y="${BASE + 20}">${clock(from)}</text><text x="${W - X0}" y="${BASE + 20}" text-anchor="end">${clock(from + span)}</text>`;
  chart.innerHTML = h;
}
const timeAt = ev => { const r = chart.getBoundingClientRect(); return Math.max(0, Math.min(1, (ev.clientX - r.left - X0) / (r.width - 2 * X0))) * (mode === 'camera' ? 300 : total) + (mode === 'camera' ? Math.max(0, S.t - 300) : 0); };
chart.addEventListener('pointermove', ev => {
  const t = timeAt(ev), p = track.reduce((a, b) => Math.abs(b.t - t) < Math.abs(a.t - t) ? b : a, track[0]); if (!p) return;
  const tip = $('tip'), r = chart.getBoundingClientRect(), px = Math.max(100, Math.min(r.width - 100, ev.clientX - r.left));
  tip.hidden = false; tip.style.left = px + 'px'; tip.innerHTML = `<b>${esc(p.headline)}</b><br>${clock(p.t)}, drowsiness ${Math.round(p.score)}<br>${LEVELS[p.level]}`;
});
chart.addEventListener('pointerleave', () => $('tip').hidden = true);
chart.addEventListener('click', ev => mode === 'replay' && Replay.seek(timeAt(ev)));

/* ---- replay: the engine's own output, recorded by drivesense.export_demo ---- */
const Replay = (() => {
  const cache = {}; let data, i = 0, t = 0, playing = false, ended = false;
  async function load(key) {
    if (!cache[key]) {
      const d = await (await fetch(`demo/${key}.json`)).json(); let p = {};
      d.frames = d.frames.map(f => p = { ...p, ...f }); cache[key] = d;
    }
    return cache[key];
  }
  function paint() { log(data.log.filter(e => e.t <= t)); report(ended ? data.summary : null); }
  return {
    async start(key) {
      playing = false; const d = await load(key); if (cur !== key || mode !== 'replay') return;
      data = d; i = 0; t = 0; ended = false; playing = true; total = scenes.find(s => s.key === key).seconds;
      track = data.frames.map(f => ({ t: f.t, level: f.level, score: f.score, headline: f.headline }));
      show({ ...data.frames[0], sketch: null }); paint(); $('play').textContent = 'Pause'; drawChart();
    },
    tick(dt) {
      if (!playing || !data) return;
      t += dt;
      while (i < data.frames.length - 1 && data.frames[i + 1].t <= t) { i++; const f = data.frames[i]; show(f); if (f.sound || f.say) Sound.cue(f); }
      if (i >= data.frames.length - 1) { playing = false; ended = true; Sound.calm(false); if (S.shut > 0 && S.shut < .4) show({ open: .9, shut: 0 }); $('play').textContent = 'Play again'; }
      paint();
    },
    seek(to) { if (!data) return; t = to; i = Math.max(0, data.frames.findIndex(f => f.t >= to)); ended = false; if (!playing) { playing = true; $('play').textContent = 'Pause'; } show(data.frames[i]); paint(); },
    toggle() { if (ended) return this.start(cur); playing = !playing; if (!playing) Sound.off(); $('play').textContent = playing ? 'Pause' : 'Play'; },
    stop() { playing = false; }
  };
})();

/* ---- live: in this browser on the website, or in Python when the desktop app serves the page ---- */
let browserCam = null;
function onMessage(m) {
  if (m.type === 'state') { if (mode === 'camera') { track.push({ t: m.t, level: m.level, score: m.score, headline: m.headline }); if (track.length > 4000) track.splice(0, 1000); show(m); log(m.log); Sound.cue(m); setText('livetext', `Watching at ${m.fps} frames a second. Nothing is recorded: only the measurements are kept.`); } }
  else if (m.type === 'note') setText('livetext', m.message);
  else if (m.type === 'error') { setText('livetext', m.message); endCamera(); }
  else if (m.type === 'end') { if (mode === 'camera') { report(m.summary); endCamera(); } }
}
function endCamera() { $('camera').textContent = 'Start camera'; $('camtop').textContent = 'Use my camera'; $('cam').classList.remove('on'); $('video').hidden = true; $('video').removeAttribute('src'); $('preview').setAttribute('aria-pressed', 'false'); $('preview').textContent = 'Show video'; Sound.off(); camOn = false; }
let camOn = false;
const tell = m => socket?.readyState === 1 && socket.send(JSON.stringify(m));
$('camera').onclick = () => {
  if (camOn) { stopCamera(); setText('livetext', 'Camera off.'); return; }
  Replay.stop(); mode = 'camera'; cur = 'camera'; camOn = true; track = []; stopsFor = null; report(null); log([]);
  for (const b of $('scenes').children) b.setAttribute('aria-selected', 'false');
  setText('title', 'Your camera'); setText('where', 'Live, on this device'); setText('what', 'Look at the road for the first 20 seconds so it can learn your face.'); setText('helps', 'Then try closing your eyes for a second, or picking up your phone.');
  $('play').hidden = true; $('camera').textContent = $('camtop').textContent = 'Stop camera'; scrollTo({ top: 0, behavior: 'smooth' });
  if (socket?.readyState === 1) tell({ cmd: 'start', source: 'camera', lang, speed: +$('setspeed').value }); else startHere();
};
$('camtop').onclick = () => $('camera').click();
let attempt = 0;
async function startHere() {
  const mine = ++attempt, note = t => { if (mine === attempt) { setText('livetext', t); setText('where', t); } };
  show({ t: 0, state: 'calibrating', level: 0, headline: 'Getting ready', reason: 'Loading. This is slower the first time.', speed: +$('setspeed').value, hour: new Date().getHours() + new Date().getMinutes() / 60, face: false, open: 1, shut: 0, score: 0, perclos: null, blink: 0, blink_ref: null, yawns: 0, nods: 0, microsleeps: 0, away30: 0, budget: 2, phone: false, car: {}, stop: false, sketch: null });
  try {
    const { startCamera } = await import('./live/camera.js');
    const c = await startCamera({ video: $('cam'), lang, speed: () => +$('setspeed').value, onNote: note,
      onState: m => { if (mine !== attempt) return; if (m.t < 1) setText('where', 'Live, on this device'); onMessage({ type: 'state', ...m }); },
      onEnd: s => { if (mine === attempt) onMessage({ type: 'end', summary: s }); } });
    if (mine === attempt && camOn) browserCam = c; else c.stop();
  } catch (e) { if (mine === attempt) { note(e.message || 'The camera could not start.'); show({ headline: 'Camera off', reason: e.message || '' }); endCamera(); } }
}
function stopCamera() { if (browserCam) { const c = browserCam; browserCam = null; c.stop(); } else tell({ cmd: 'stop' }); attempt++; endCamera(); }
$('setspeed').oninput = e => { setText('speedout', e.target.value); tell({ cmd: 'speed', value: +e.target.value }); };
$('preview').onclick = () => {
  const on = $('preview').getAttribute('aria-pressed') !== 'true' && camOn; $('preview').setAttribute('aria-pressed', on); $('preview').textContent = on ? 'Hide video' : 'Show video';
  if (socket?.readyState !== 1) { $('cam').classList.toggle('on', on); return; }
  tell({ cmd: 'video', on }); const v = $('video'); v.hidden = !on; if (on) setTimeout(() => v.src = 'video?' + Date.now(), 150); else v.removeAttribute('src');
};
const ack = () => browserCam ? browserCam.ack() : tell({ cmd: 'ack' });
$('ack').onclick = ack;

/* ---- controls ---- */
$('sound').onclick = () => { soundOn = !soundOn; $('sound').setAttribute('aria-pressed', soundOn); $('sound').textContent = soundOn ? 'Sound is on' : 'Turn sound on'; soundOn ? Sound.enable() : Sound.off(); };
$('lang').onclick = () => { lang = lang === 'en' ? 'hi' : 'en'; $('lang').textContent = lang === 'hi' ? 'Voice: हिन्दी' : 'Voice: English';
  const v = window.speechSynthesis?.getVoices() || [];
  if (lang === 'hi' && v.length && !v.some(x => /^hi/i.test(x.lang))) setText('livetext', 'This computer has no Hindi voice, so Hindi prompts may be silent. On Windows, add one in Settings, Time and language, Speech.'); };
$('drive').onclick = () => { const on = document.body.classList.toggle('driving'); $('drive').setAttribute('aria-pressed', on); $('drive').textContent = on ? 'Leave drive view' : 'Drive view'; };
$('play').onclick = () => Replay.toggle();
addEventListener('keydown', e => {
  if (e.target.closest?.('button,input')) return;
  if (e.code === 'Space') { e.preventDefault(); mode === 'camera' ? ack() : Replay.toggle(); }
  if (e.key === 'Escape' && document.body.classList.contains('driving')) $('drive').click();
});

function pick(key) {
  const s = scenes.find(s => s.key === key); if (!s) return;
  if (camOn) stopCamera();
  mode = 'replay'; cur = key; stopsFor = null; Sound.off(); $('play').hidden = false;
  for (const b of $('scenes').children) { const on = b.dataset.key === key; b.setAttribute('aria-selected', on); if (on) b.parentNode.scrollTo({ left: b.offsetLeft - 20 }); }
  setText('title', s.title); setText('where', s.where); setText('what', s.what); setText('helps', s.helps);
  Replay.start(key).catch(() => setText('where', 'This recording did not load. Run python -m drivesense.export_demo.'));
}

let last = performance.now(), n = 0;
function loop(now) {
  const dt = Math.min(.1, (now - last) / 1000); last = now;
  if (mode === 'replay') Replay.tick(dt);
  Road.draw(S, dt); Face.draw(S, dt);
  if (n++ % 6 === 0) { drawChart(); car(); }
  requestAnimationFrame(loop);
}

(async () => {
  scenes = await (await fetch('demo/index.json')).json();
  $('scenes').innerHTML = scenes.map(s => `<button role="option" data-key="${esc(s.key)}" aria-selected="false">${esc(s.title)}</button>`).join('');
  $('scenes').onclick = e => { const b = e.target.closest('button'); if (b) pick(b.dataset.key); };
  const want = location.hash.slice(1); pick(scenes.some(s => s.key === want) ? want : scenes[0].key);
  requestAnimationFrame(loop);
  setText('livetext', 'Try it on your own face, right here. The video stays on this device: only measurements are used, and nothing is recorded. Set a speed, start the camera, then close your eyes for a second.');
  try {
    const r = await fetch('api/songs'); if (!r.ok) return;
    Sound.songs(await r.json());
    socket = new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/ws');
    socket.onopen = () => { setText('livetext', 'Runs on this computer only. No video is saved or sent anywhere. Pretend to drive: set a speed, then close your eyes for a second.'); };
    socket.onmessage = e => onMessage(JSON.parse(e.data));
    socket.onclose = () => { endCamera(); setText('livetext', 'The DriveSense app has stopped. Start it again with python -m drivesense.'); };
  } catch { /* no server here: the replay is all there is */ }
})();
