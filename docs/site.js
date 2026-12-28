'use strict';
const byId = id => document.getElementById(id);
const gallery = document.querySelector('.gallery');
const assets = typeof localFigures === 'undefined' ? {} : localFigures;
const source = name => assets[name] || 'static/images/' + name;

// Coordinates locate the labeled regions within the examples from Figure 5.
const examples = [
  {
    file:'horse', title:'Grounded conversation',
    alt:'A rider on a horse passes a person standing beside the fence.',
    text:'A [rider] on a [horse] crosses the dirt arena. A [second person] stands beside the [fence], with [trees] in the background.',
    regions:[['purple',59,27],['brown',65,48],['orange',10,43],['blue',81,46],['green',27,18]]
  },
  {
    file:'tennis', title:'Grounded conversation',
    alt:'Two players on a tennis court, with the ball and racket highlighted.',
    text:'One [player] watches the [ball]. A [second player] swings a [tennis racket] on the other side of the court.',
    regions:[['brown',4,47],['green',53,67],['blue',78,53],['pink',92,52]]
  },
  {
    file:'street', title:'Detailed localized RES',
    alt:'The illuminated hand on a pedestrian signal is marked in blue.',
    text:'Find the [pedestrian signal] with a black background and a red hand on the left side of the street. The hand indicates “Don’t Walk.”',
    regions:[['purple',20,46]]
  },
  {
    file:'tools', title:'Detailed localized captioning',
    alt:'A small screwdriver is marked among pliers, scissors and tools.',
    text:'The [marked tool] is a slender, metallic screwdriver with a flathead tip and a cylindrical handle that tapers slightly towards the end.',
    regions:[['blue',70,29]]
  },
  {
    file:'clock', title:'Referring object classification',
    alt:'A clock is mounted on a wall above a corridor.',
    text:'Identify the marked part of the clock at the end of the hallway. FCLM recognizes the [hand of the clock].',
    regions:[['orange',91,19]]
  },
  {
    file:'kids', title:'Referring expression segmentation',
    alt:'The boy on the right is highlighted in blue.',
    text:'Find the [boy] wearing a red shirt with grey sleeves. The predicted mask separates him from the other child at the table.',
    regions:[['purple',53,48]]
  },
  {
    file:'hearing', title:'Reasoning segmentation',
    alt:'An earmuff is highlighted on the person facing away from the camera.',
    text:'What is used to protect the ears in this image? The blue region marks the [hearing protection].',
    regions:[['purple',52,46]]
  },
  {
    file:'bath', title:'Multi-target reasoning segmentation',
    alt:'A bathtub and a shower curtain are highlighted in a bathroom.',
    text:'Which two items would you use to fill with water and maintain privacy? FCLM identifies the [bathtub] and the [shower curtain].',
    regions:[['blue',33,68],['pink',93,57]]
  }
];
let index = 0;
let pinned = null;
const point = byId('point');
function mark(i) {
  gallery.querySelectorAll('.word').forEach((el,j)=>el.classList.toggle('matched',j===i));

  point.hidden = i === null;
  if (i === null) return;
  const [color,x,y] = examples[index].regions[i];
  const image = byId('example');
  const ratio = image.naturalWidth / image.naturalHeight;
  const width = index < 2 || !ratio ? 100 : Math.min(100, ratio * 75);
  point.className = color;
  point.style.left = 50 + (x - 50) * width / 100 + '%';
  point.style.top = y + '%';
  point.style.setProperty('--pin','var(--tone)');
}
function choose(i) {
  pinned = pinned === i ? null : i;
  gallery.querySelectorAll('.word').forEach((word,j) => word.setAttribute('aria-pressed', String(pinned === j)));
  mark(pinned);
}
function showExample(n) {
  index = (n + examples.length) % examples.length;
  const item = document.documentElement.lang==="zh-CN" ? {...examples[index],text:window.zhSamples[index]} : examples[index];
  pinned = null;
  mark(null);
  byId('example-view').classList.toggle('inset',index >= 2);
  byId('example').src = source(item.file+'.webp');
  byId('example').alt = item.alt;
  byId('task').textContent = item.title;
  byId('count').textContent = String(index+1).padStart(2,'0') + ' / ' + String(examples.length).padStart(2,'0');
  const caption = byId('explanation');
  caption.replaceChildren();
  item.text.split(/\[([^\]]+)\]/).forEach((part,j) => {
    if (j%2 === 0) { caption.append(part); return; }
    const i = (j-1)/2;
    const word = document.createElement('button');
    word.className = 'word '+item.regions[i][0];
    word.type = 'button';
    word.textContent = part;
    word.setAttribute('aria-pressed','false');
    word.title = 'Locate '+part;
    word.addEventListener('pointerenter',e => {if (e.pointerType === 'mouse') mark(i)});
    word.addEventListener('pointerleave',()=>mark(pinned));
    word.addEventListener('focus',()=>mark(i));
    word.addEventListener('blur',()=>mark(pinned));
    word.addEventListener('click',()=>choose(i));
    caption.append(word);
  });
}
byId('example').addEventListener('load',()=>mark(pinned));
// Use the same normalized locations for image and caption interactions.
const sampleImage=byId('example');
function regionAt(e) {
 const r=sampleImage.getBoundingClientRect();
 const ratio=sampleImage.naturalWidth/sampleImage.naturalHeight;
 if(!ratio)return null;
 const w=index<2?r.width:Math.min(r.width,ratio*r.height);
 const h=index<2?r.height:Math.min(r.height,r.width/ratio);
 const px=e.clientX-r.left-r.width/2, py=e.clientY-r.top-r.height/2;
 let best=null, distance=Math.max(23,Math.min(w,h)*.15);
 examples[index].regions.forEach(([,x,y],i)=>{
   const d=Math.hypot(px-(x-50)*w/100,py-(y-50)*h/100);
   if(d<distance){best=i; distance=d;}
 });
 return best;
}
sampleImage.addEventListener('pointermove',e=>{
 if(e.pointerType!=='mouse')return;
 const i=regionAt(e);
 sampleImage.style.cursor=i===null?'default':'pointer';
 mark(i??pinned);
});
sampleImage.addEventListener('pointerleave',()=>mark(pinned));
sampleImage.addEventListener('click',e=>choose(regionAt(e)));

byId('prev').onclick = ()=>showExample(index-1);
byId('next').onclick = ()=>showExample(index+1);
gallery.addEventListener('keydown',e=>{
  if(e.key === 'Escape') choose(null);
  if(!['ArrowRight','ArrowLeft'].includes(e.key))return;
  e.preventDefault();
  if(e.target.classList.contains('word'))gallery.focus({preventScroll:true});
  showExample(index+(e.key==='ArrowRight'?1:-1));
});
let start;
const photo=byId('example-view');
photo.addEventListener('touchstart',e=>{
  const touch=e.touches[0];
  start=e.touches.length===1 && !e.target.closest('button') ? {x:touch.clientX,y:touch.clientY} : null;
},{passive:true});
photo.addEventListener('touchcancel',()=>{start=null},{passive:true});
photo.addEventListener('touchend',e=>{
  if(!start)return;
  const dx=e.changedTouches[0].clientX-start.x;
  const dy=e.changedTouches[0].clientY-start.y;
  if(Math.abs(dx)>50 && Math.abs(dx)>Math.abs(dy)*1.4)showExample(index+(dx<0?1:-1));
  start=null;
},{passive:true});
showExample(0);

const descriptions = {
  van:byId('description').textContent,
  toy:'A plush toy with large, round, black eyes outlined in white, a small black nose, and two pointed ears. The toy has a light blue body with a darker blue head.'
};
const mapping = {'image':'image','prev-map':'prev','pos-map':'pos','seg-map':'seg'};
const sceneButtons = document.querySelectorAll('[data-scene]');
sceneButtons.forEach(button=>button.addEventListener('click',()=>{
  const scene=button.dataset.scene;
  sceneButtons.forEach(b=>b.setAttribute('aria-pressed',String(b===button)));
  byId('maps').classList.toggle('toy',scene==='toy');
  byId('description').textContent=descriptions[scene];
  byId('image').alt=scene==='toy'?'A plush toy highlighted at the back of the dining table.':'A black van highlighted beside a red bus.';
  for (const [id,key] of Object.entries(mapping)) byId(id).src=source(scene+'-'+key+'.webp');
}));

const originals = {
  overview:['Figure 1 · Model overview','static/images/overview.png'],
  extractor:['Figure 3 · Hybrid Region Extractor','static/images/extractor.png'],
  tokens:['Figure 4 · Token visualizations','static/images/tokens.png'],
  examples:['Figure 5 · Seven visual tasks','static/images/examples.png']
};
const dialog = byId('lightbox');
const viewport = dialog.querySelector('.viewport');
const full = byId('full');
function openFigure(title,src,alt){
  byId('light-title').textContent=title;
  full.alt=alt||title;
  full.src=src;
  viewport.classList.remove('large');
  full.style.width='';
  byId('zoom').setAttribute('aria-pressed','false');
  dialog.showModal();
  viewport.scrollTo(0,0);
}
document.querySelectorAll('[data-figure]').forEach(b=>b.onclick=()=>openFigure(...originals[b.dataset.figure]));
document.querySelectorAll('[data-view]').forEach(b=>b.onclick=()=>{
  const im=byId(b.dataset.view);
  const title=im.id==='example'?examples[index].title:im.id==='training'?'Figure 2 · Two-stage training':b.nextElementSibling.textContent;
  openFigure(title,im.src,im.alt);
});
function toggleZoom(e){
  if(!full.naturalWidth)return;
  const rect=full.getBoundingClientRect();
  const x=e.currentTarget===full?(e.clientX-rect.left)/rect.width:.5;
  const y=e.currentTarget===full?(e.clientY-rect.top)/rect.height:.5;
  const enlarged=viewport.classList.toggle('large');
  full.style.width=enlarged ? Math.max(full.naturalWidth,rect.width*2)+'px' : '';
  byId('zoom').setAttribute('aria-pressed',String(enlarged));
  viewport.scrollTo(full.clientWidth*x-viewport.clientWidth/2,full.clientHeight*y-viewport.clientHeight/2);
}
byId('zoom').onclick=full.onclick=toggleZoom;
byId('close').onclick=()=>dialog.close();
dialog.addEventListener('click',e=>{if(e.target===dialog)dialog.close()});

const copy=byId('copy'), label=copy.querySelector('span'), bib=byId('bibtex');
let timer;
copy.onclick=async()=>{
  clearTimeout(timer);
  try{
    await navigator.clipboard.writeText(bib.textContent);
    label.textContent=document.documentElement.lang==='zh-CN'?'已复制':'Copied';
  }catch{
    const range=document.createRange();
    range.selectNodeContents(bib);
    const s=window.getSelection();
    s.removeAllRanges(); s.addRange(range);
    label.textContent=document.documentElement.lang==='zh-CN'?'已选中文本':'Text selected';
  }
  timer=setTimeout(()=>{label.textContent='Copy BibTeX'},2400);
};
