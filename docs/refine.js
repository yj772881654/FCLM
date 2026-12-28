// The local five-page bundle also works when opened directly from disk.
if(location.protocol==='file:'){
 for(const a of document.querySelectorAll('a[href^="../"]')) {
   if(a.pathname.endsWith('/'))a.pathname+='index.html';
 }
}
(()=>{
 const q=new URLSearchParams(location.search);
 const root=document.documentElement;
 const picker=document.getElementById('language');
 const home=!!document.querySelector('#experience');
 let pref=q.get('lang');
 if(!pref && !home){try{pref=localStorage.getItem('jy.site.lang')}catch{}}
 if(pref && (pref.startsWith('zh')!==root.lang.startsWith('zh'))) picker.click();
 if(!home)picker.addEventListener('click',()=>{
   try{localStorage.setItem('jy.site.lang',root.lang)}catch{}
 });
})();

(()=>{
 const buttons=[...document.querySelectorAll('.stage-select button')];
 const diagram=document.querySelector('#method .diagram');
 const articles=[...document.querySelectorAll('.stages article')];
 buttons.forEach((button,i)=>button.onclick=()=>{
   buttons.forEach((b,j)=>b.setAttribute('aria-pressed',String(i===j)));
   diagram.dataset.stage=i;
   articles.forEach((el,k)=>el.classList.toggle('chosen-step',i===k+1));
 });
})();
