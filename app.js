'use strict';
const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const nav = $('#nav'), menu = $('#menuBtn');
const sections = $$('nav a').map(link => $(link.hash));
function toggleMenu(open) {
  nav.classList.toggle('open', open);
  menu.setAttribute('aria-expanded', open);
  $('use', menu).setAttribute('href', open ? '#close' : '#menu');
}
menu.onclick = () => toggleMenu(!nav.classList.contains('open'));
document.addEventListener('click', e => {
  if (!menu.contains(e.target)) toggleMenu(false);
});
document.addEventListener('keydown', e => {
  if (e.key === 'Escape' && nav.classList.contains('open')) {
    toggleMenu(false);
    menu.focus();
  }
});
function highlight() {
  let active = sections.filter(s => s.getBoundingClientRect().top <= innerHeight * .32 + 58).pop() || sections[0];
  if (innerHeight + scrollY >= document.documentElement.scrollHeight - 3) active = sections.at(-1);
  $$('a', nav).forEach(link => {
    if (link.hash === '#' + active.id) link.setAttribute('aria-current','location');
    else link.removeAttribute('aria-current');
  });
}
addEventListener('scroll', highlight, {passive:true});
addEventListener('resize', highlight);
const slides = $$('.slides button');
let pose = 0;
function showPose(idx) {
  pose = (idx + slides.length) % slides.length;
  slides.forEach((el,i) => el.setAttribute('aria-pressed', i === pose));
  $$('.pose').forEach((img,i) => {
    img.classList.toggle('is-on', i === pose);
    img.setAttribute('aria-hidden', i !== pose);
  });
}
slides.forEach((button,i) => {
  button.onclick = () => showPose(i);
  button.onkeydown = e => {
    if (['ArrowLeft','ArrowRight'].includes(e.key)) {
      e.preventDefault();
      showPose(i + (e.key === 'ArrowRight' ? 1 : -1));
      slides[pose].focus();
    }
  };
});
let drag = null;
$('.art').addEventListener('pointerdown', e => { drag = e.clientX; });
$('.art').addEventListener('pointercancel', () => { drag = null; });
$('.art').addEventListener('pointerup', e => {
  if (drag !== null && Math.abs(e.clientX - drag) > 42) showPose(pose + (e.clientX < drag ? 1 : -1));
  drag = null;
});

// The timestamps refer to the supplied video, including its original accelerated passages.
const chapters = [
  [0,'Introduction'],
  [6.47,'Shake hands'],
  [10.64,'Bow'],
  [14.67,'Kick'],
  [18.68,'Kneel down with the right hand'],
  [25.93,'Raise both hands'],
  [35.97,'Jog'],
  [38.45,'Walk backward'],
  [41.84,'Turn around and walk back'],
  [51.44,'Walk forward and turn left'],
  [55.2,'Pace back and forth'],
  [74.74,'Walk in a circle'],
  [92.54,'Feedback','Janet Jackson'],
  [153.19,'I NEED U','BTS'],
  [214.04,'Freakshow on the Dance Floor','The Bar-Kays']
];
const cards = {text:[[5,2],[4,5],[11,7]],music:[[12,10],[13,11],[14,12]]};
const movie = $('#movie'), viewer = $('#viewer'), chapterList = $('#chapters');
const time = value => [Math.floor(value/60),Math.floor(value%60)].map(x => String(x).padStart(2,'0')).join(':');
let currentChapter = -1, demo = 'text', result = 'text';
function updateChapter(index, reveal = true) {
  if (currentChapter === index) return;
  currentChapter = index;
  $$('button',chapterList).forEach((el,i) => {
    if (i === index) el.setAttribute('aria-current','true');
    else el.removeAttribute('aria-current');
  });
  const el = chapterList.children[index];
  if (!el || !reveal) return;
  const top = el.getBoundingClientRect().top - chapterList.getBoundingClientRect().top;
  if (top < 0 || top + el.offsetHeight > chapterList.clientHeight) chapterList.scrollTop += top - 24;
}
function renderChapters(){
  chapterList.replaceChildren();
  currentChapter = -1;
  chapters.forEach(([start,label,artist],i) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.innerHTML = '<small>' + time(start) + '</small><span>' + label + (artist ? ' · ' + artist : '') + '</span>';
    button.onclick = () => playChapter(i);
    chapterList.append(button);
  });
}
movie.addEventListener('timeupdate', () => {
  if (viewer.open) updateChapter(chapters.findLastIndex(([start]) => start <= movie.currentTime + .015));
});
movie.addEventListener('error', () => { $('#videoError').hidden = false; });
function playChapter(i) {
  stopPreview();
  if (!viewer.open) viewer.showModal();
  const at = chapters[i][0];
  movie.currentTime = at;
  movie.play().catch(() => {
    if (movie.error) $('#videoError').hidden = false;
  });
  updateChapter(i);
}
viewer.addEventListener('close', () => movie.pause());
$$('[data-play]').forEach(b => { b.onclick = () => playChapter(+b.dataset.play); });
$$('dialog').forEach(dialog => {
  $('.dismiss',dialog).onclick = () => dialog.close();
  dialog.onclick = event => {
    if (event.target !== dialog) return;
    const r = dialog.getBoundingClientRect();
    if (event.clientX < r.left || event.clientX > r.right || event.clientY < r.top || event.clientY > r.bottom) dialog.close();
  };
});
const zoom = $('#zoom'), frame = $('.zoom-frame');
$('#readAbstract').onclick = () => $('#abstract').showModal();
$('.diagram').onclick = () => { frame.classList.remove('large'); zoom.showModal(); };
$('img',frame).onclick = () => frame.classList.toggle('large');

const preview = document.createElement('video');
preview.muted = true;
preview.playsInline = true;
preview.preload = 'none';
preview.setAttribute('aria-hidden','true');
let hoverTimer = null, previewAt = -1;
function stopPreview(){
  clearTimeout(hoverTimer);
  previewAt = -1;
  preview.pause();
  preview.classList.remove('live');
  preview.remove();
}
function startPreview(shot,chapter){
  stopPreview();
  if (viewer.open || !matchMedia('(hover:hover) and (prefers-reduced-motion:no-preference)').matches || navigator.connection?.saveData) return;
  hoverTimer = setTimeout(() => {
    previewAt = chapter;
    shot.append(preview);
    if (!preview.getAttribute('src')) preview.src = movie.getAttribute('src');
    preview.currentTime = chapters[chapter][0] + .18;
    preview.play().catch(() => {});
  },280);
}
preview.onplaying = () => { if (previewAt >= 0 && !preview.seeking) preview.classList.add('live'); };
preview.onseeked = () => { if (previewAt >= 0 && !preview.paused) preview.classList.add('live'); };
preview.ontimeupdate = () => {
  if (previewAt < 0) return;
  const start = chapters[previewAt][0];
  const end = chapters[previewAt+1]?.[0] ?? preview.duration;
  if (preview.currentTime >= Math.min(start + 10, end - .58)) preview.currentTime = start + .18;
};
function renderGallery(){
  stopPreview();
  const gallery = $('#gallery');
  gallery.replaceChildren();
  cards[demo].forEach(([i,image]) => {
    const [start,label,artist] = chapters[i];
    const clip = document.createElement('button');
    clip.type = 'button';
    clip.className = 'clip';
    clip.setAttribute('aria-label','Play ' + label + (artist ? ' · ' + artist : '') + ' ' + time(start));
    clip.innerHTML = '<span class="shot"><img src="assets/demo-' + image + '.webp" alt=""><span class="play-circle"><svg><use href="#play"/></svg></span></span>' +
      '<span class="clip-label">' + label + (artist ? '<small>' + artist + '</small>' : '') + '</span>';
    clip.onclick = () => playChapter(i);
    clip.onpointerenter = () => startPreview($('.shot',clip),i);
    clip.onpointerleave = stopPreview;
    gallery.append(clip);
  });
}
document.addEventListener('visibilitychange', () => { if (document.hidden) stopPreview(); });

// Generation benchmarks are from Table 3. Physical end-to-end latencies are from Table S2.
const scores = {
  text: {teacher:'0.8276',student:'0.1170',factor:'7.1',root:['1.894','0.107'],jerk:['51.71','1.52'],mean:'110.9',max:'131.3'},
  music:{teacher:'2.4365',student:'0.1913',factor:'12.7',root:['2.525','0.159'],jerk:['101.13','3.23'],mean:'163.7',max:'183.7'}
};
// Preserve the published significant figures and the order of baselines in Table 2.
const benchmarks = {
  text: [
    ['FID ↓','Match ↓','R@3 (%) ↑','C-Slide (m/s) ↓'],
    ['GENMO + GMR','61.35','1.27','48.54','0.246','3.34','39.91','4.83'],
    ['TextOp','44.05','1.27','37.87','0.447','2.51','29.39','3.51'],
    ['Kimodo','28.46','1.24','52.87','0.405','1.36','27.81','4.28'],
    ['OMG-DiT','76.51','1.35','26.90','0.664','5.29','126.83','32.66'],
    ['MotionRelay (Student-4)','4.61','1.10','74.83','0.335','1.68','29.30','3.24']
  ],
  music: [
    ['FID-K ↓','FID-G ↓','BeatAlign ↑','PFC ↓'],
    ['GENMO + GMR','92.45','4.30','0.4016','0.0429','8.04','146.92','35.85'],
    ['LODGE + GMR','91.04','1.55','0.3960','0.0473','2.45','156.87','52.83'],
    ['Bailando + GMR','180.75','7.33','0.3879','0.2571','17.34','219.53','60.38'],
    ['OMG-DiT','181.86','5.20','0.3709','0.1272','18.82','222.79','79.25'],
    ['MotionRelay (Student-4)','40.05','2.68','0.4257','0.0634','3.48','104.22','26.42']
  ]
};
function renderBenchmarks(){
  const [fields,...rows] = benchmarks[result];
  const head = ['Method',...fields,'Ground (cm) ↓','MPJPE (mm) ↓','Fall* (%) ↓'];
  $('#dataset').textContent = result === 'text' ? 'HumanML3D' : 'FineDance';
  $('#tableWrap').innerHTML = '<table><thead><tr>' + head.map(h=>'<th scope="col">'+h+'</th>').join('') +
    '</tr></thead><tbody>' + rows.map(row=>'<tr>' + row.map(v=>'<td>'+v+'</td>').join('') + '</tr>').join('') + '</tbody></table>';
  $('#notes').textContent = (result === 'text' ? 'Text FID is scaled by 100. ' : '') +
    'All methods use the same simulated G1 and tracking policy. Fall* counts sequences where root tilt exceeds 60° for at least one second. Hardware testing was limited to the Unitree G1.';
}
function renderResults() {
  renderBenchmarks();
  const s = scores[result];
  $('#faster').textContent = s.factor + '×';
  $('#bars').innerHTML = [['Teacher · 50 steps',s.teacher],['MotionRelay · 4 steps',s.student]].map(([label,value]) =>
    '<div class="bar-label"><span>' + label + '</span><b>' + value + ' s</b></div>' +
    '<div class="bar"><i style="width:' + 100*value/s.teacher + '%"></i></div>').join('');
  $('#comparison').innerHTML = '<table><thead><tr><th>Metric</th><th>Delay only</th><th>MotionRelay</th></tr></thead><tbody>' +
    [['Root velocity jump','m/s',s.root],['Transition jerk','10³ rad/s³',s.jerk]].map(([label,unit,vs]) =>
    '<tr><td>' + label + '<small>' + unit + '</small></td><td>' + vs[0] + '</td><td>' + vs[1] + '</td></tr>').join('') + '</tbody></table>';
  $('#hardwareText').textContent = 'For ' + (result === 'text' ? 'text commands' : 'music') + ', the time from request to response on the Unitree G1 averaged ' + s.mean + ' ms and peaked at ' + s.max + ' ms, including communication and scheduling.';
}
for (const key of ['demo','result']) {
  const buttons = $$('[data-' + key + ']');
  buttons.forEach(button => {
    button.onclick = () => {
      buttons.forEach(el => el.setAttribute('aria-pressed',el === button));
      if (key === 'demo') { demo = button.dataset.demo; renderGallery(); }
      else { result = button.dataset.result; renderResults(); }
    };
  });
}
let copyTimer;
$('#copyBtn').onclick = async () => {
  const bib = $('#bib'), status = $('#copyBtn span');
  let ok = false;
  try {
    await navigator.clipboard.writeText(bib.textContent);
    ok = true;
  } catch {
    const r = new Range();
    r.selectNodeContents(bib);
    const sel = getSelection();
    sel.removeAllRanges();
    sel.addRange(r);
    try { ok = document.execCommand('copy'); } catch {}
    if (ok) sel.removeAllRanges();
  }
  status.textContent = ok ? 'Copied' : 'Select and copy';
  clearTimeout(copyTimer);
  copyTimer = setTimeout(() => { status.textContent = 'Copy BibTeX'; },2200);
};
renderChapters();
renderGallery();
renderResults();
highlight();
