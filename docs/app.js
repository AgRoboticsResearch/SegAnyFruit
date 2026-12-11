'use strict';
for (const range of document.querySelectorAll('.compare input')) {
  range.addEventListener('input', () => range.parentElement.style.setProperty('--split',range.value+'%'));
}

// On touchscreens the handle adjusts the reveal; a swipe on the image changes examples.
for(const frame of document.querySelectorAll('.compare')){
  const handle=frame.querySelector('.divider'),range=frame.querySelector('input');
  function move(e){
    const rect=frame.getBoundingClientRect();
    range.value=Math.round(100*(e.clientX-rect.left)/rect.width);
    range.dispatchEvent(new Event('input'));
  }
  handle.addEventListener('pointerdown',e=>{handle.setPointerCapture(e.pointerId);move(e);});
  handle.addEventListener('pointermove',e=>{if(handle.hasPointerCapture(e.pointerId))move(e);});
}
// The benchmark and paper tables retain their static HTML for offline viewing.
for(const group of document.querySelectorAll('.collection')){
  group.classList.add('slider');
  const picks=group.querySelector('.choices');
  picks.classList.add('picks');
  picks.querySelectorAll('button').forEach(b=>b.classList.add('pick'));
  const stage=document.createElement('div'),slides=document.createElement('div');
  stage.className='stage';stage.tabIndex=0;slides.className='slides';
  stage.setAttribute('aria-label',group.id+' gallery');
  for(const panel of group.querySelectorAll('.panel')){panel.classList.add('slide');slides.append(panel);}
  stage.append(slides);
  for(const [cls,label,char] of [['prev','Previous','‹'],['next','Next','›']]){
    const b=document.createElement('button');b.className=cls;b.textContent=char;b.setAttribute('aria-label',label+' '+group.id);stage.append(b);
  }
  group.append(stage);
}
const reduce=matchMedia('(prefers-reduced-motion: reduce)');
let wallEnabled=!reduce.matches,wallVisible=false,wallRun=0;
const wallGroup=document.querySelector('#BLOOM'),toggle=document.querySelector('#playwall');
async function updateWall(){
  const run=++wallRun;
  toggle.textContent=wallEnabled?'Pause clips':'Play clips';
  toggle.setAttribute('aria-pressed',String(wallEnabled));
  const active=wallGroup.querySelector('.slide:not([hidden])');
  for(const v of wallGroup.querySelectorAll('video'))if(!active.contains(v)||!wallVisible||!wallEnabled||document.hidden)v.pause();
  if(!wallVisible||!wallEnabled||document.hidden)return;
  const film=active.querySelector('video');
  if(!film.hasAttribute('src'))film.src=film.dataset.src;
  try{await film.play();}
  catch{if(run===wallRun){wallEnabled=false;updateWall();}}
}
toggle.onclick=()=>{wallEnabled=!wallEnabled;updateWall();};
new IntersectionObserver(([entry])=>{wallVisible=entry.isIntersecting;updateWall();},{threshold:.05}).observe(wallGroup);
document.addEventListener('visibilitychange',updateWall);
for(const gallery of document.querySelectorAll('.slider')){
  const stage=gallery.querySelector('.stage'),slides=[...stage.querySelector('.slides').children],picks=[...gallery.querySelectorAll('.pick')];
  let current=0,start=null;
  function show(index){
    current=(index+slides.length)%slides.length;
    slides.forEach((slide,i)=>{
      slide.hidden=i!==current;picks[i].setAttribute('aria-pressed',String(i===current));
      if(slide.hidden)slide.querySelectorAll('video').forEach(v=>v.pause());
    });
    if(gallery===wallGroup)updateWall();
  }
  picks.forEach((p,i)=>p.onclick=()=>show(i));
  stage.querySelector('.prev').onclick=()=>show(current-1);
  stage.querySelector('.next').onclick=()=>show(current+1);
  stage.addEventListener('keydown',e=>{
    if(e.target.matches('input,video')||!['ArrowLeft','ArrowRight'].includes(e.key))return;
    e.preventDefault();show(current+(e.key==='ArrowLeft'?-1:1));
  });
  stage.addEventListener('touchstart',e=>{start=e.target.closest('input,button,.divider,video[controls],.tablebox')?null:e.touches[0];},{passive:true});
  stage.addEventListener('touchend',e=>{if(!start)return;const dx=e.changedTouches[0].clientX-start.clientX,dy=e.changedTouches[0].clientY-start.clientY;start=null;if(Math.abs(dx)>45&&Math.abs(dx)>2*Math.abs(dy))show(current+(dx<0?1:-1));},{passive:true});
}
const domains=document.querySelector('#domains'),tabs=[...domains.querySelectorAll('.choices button')];
tabs.forEach((tab,i)=>tab.onclick=()=>{[...domains.querySelectorAll('.domain-panel')].forEach((panel,j)=>{panel.hidden=i!==j;tabs[j].setAttribute('aria-pressed',String(i===j));});});
document.querySelector('#copy').onclick=async e=>{
  const button=e.currentTarget,pre=document.querySelector('#bibtex');
  try{await navigator.clipboard.writeText(pre.textContent);button.textContent='Copied';}
  catch{const r=document.createRange();r.selectNodeContents(pre);getSelection().removeAllRanges();getSelection().addRange(r);button.textContent='Citation selected';}
};
const themeButton=document.querySelector('#theme-toggle');
function themeLabel(){themeButton.textContent=document.documentElement.dataset.theme==='dark'?'Light view':'Dark view';}
themeLabel();
themeButton.onclick=()=>{
 const dark=document.documentElement.dataset.theme!=='dark';
 document.documentElement.dataset.theme=dark?'dark':'light';
 const url=new URL(location.href);if(dark)url.searchParams.set('theme','dark');else url.searchParams.delete('theme');
 history.replaceState(null,'',url);themeLabel();
};
const plateView=document.querySelector('#plate-view'),expand=document.querySelector('#expand-plate');
function expandedLabel(){expand.textContent=document.fullscreenElement===plateView||plateView.classList.contains('expanded')?'Close comparison':'Enlarge comparison';}
expand.onclick=async()=>{
 if(document.fullscreenElement===plateView)await document.exitFullscreen();
 else if(plateView.classList.contains('expanded'))plateView.classList.remove('expanded');
 else {try{await plateView.requestFullscreen();}catch{plateView.classList.add('expanded');}}
 expandedLabel();
};
document.addEventListener('fullscreenchange',expandedLabel);
document.addEventListener('keydown',e=>{if(e.key==='Escape'){plateView.classList.remove('expanded');expandedLabel();}});

for (const clip of document.querySelectorAll('.fieldclip')) {
  const frame = clip.querySelector('.fieldframe');
  const canvas = frame.querySelector('canvas');
  const ctx = canvas.getContext('2d');
  const video = clip.querySelector('video');
  const range = clip.querySelector('input');
  const button = clip.querySelector('button');
  const poster = new Image();
  let animation;
  function draw() {
    const source = video.readyState >= 2 ? video : poster;
    const w = (source.videoWidth || source.naturalWidth) / 2;
    const h = source.videoHeight || source.naturalHeight;
    if (!w || !h || !frame.clientWidth) return;
    const scale = Math.min(devicePixelRatio || 1, 2);
    const cw = Math.round(frame.clientWidth * scale), ch = Math.round(frame.clientHeight * scale);
    if (canvas.width !== cw || canvas.height !== ch) {
      canvas.width = cw;
      canvas.height = ch;
    }
    const zoom = Math.min(cw / w, ch / h);
    const dw = w * zoom, dh = h * zoom, x = (cw-dw)/2, y = (ch-dh)/2;
    ctx.drawImage(source, w, 0, w, h, x, y, dw, dh);
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, cw * range.valueAsNumber / 100, ch);
    ctx.clip();
    ctx.drawImage(source, 0, 0, w, h, x, y, dw, dh);
    ctx.restore();
  }
  function tick() {
    draw();
    if (!video.paused) animation = requestAnimationFrame(tick);
  }
  range.oninput = () => {
    frame.style.setProperty('--split', range.value + '%');
    draw();
  };
  poster.onload = draw;
  poster.src = video.getAttribute('src').replace(/\.mp4$/, '.jpg');
  button.onclick = () => video.paused ? video.play().catch(() => {button.textContent='Retry';}) : video.pause();
  for (const event of ['play', 'pause']) video.addEventListener(event, () => {
    cancelAnimationFrame(animation);
    button.textContent = video.paused ? 'Play' : 'Pause';
    button.setAttribute('aria-label', button.textContent + ' ' + canvas.getAttribute('aria-label').split(',')[0]);
    tick();
  });
  new ResizeObserver(draw).observe(frame);
}
