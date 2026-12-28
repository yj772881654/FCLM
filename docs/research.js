(() => {
'use strict';
const $=s=>document.querySelector(s),all=s=>[...document.querySelectorAll(s)];
const menu = $('#menu');
function toggleMenu(open){
  menu.setAttribute('aria-expanded', String(open));
  $('#navigation').classList.toggle('open',open);
}
menu.onclick=()=>toggleMenu(!$('#navigation').classList.contains('open'));
document.addEventListener('click', e => {
  if(!menu.contains(e.target)) toggleMenu(false);
});
document.addEventListener('keydown',e=>{
  if(e.key==='Escape' && $('#navigation').classList.contains('open')){
    toggleMenu(false);
    menu.focus();
  }
});
const navLinks=all('nav a');
const sections=navLinks.map(link=>$(link.hash));
function updateNav(){
  const offset=$('.top').offsetHeight+window.innerHeight*.18;
  const section=window.scrollY+window.innerHeight>=document.documentElement.scrollHeight-2?sections.at(-1):sections.filter(s=>s.getBoundingClientRect().top<=offset).pop();
  navLinks.forEach((a,i)=>{
    if(section===sections[i]) a.setAttribute('aria-current','location');
    else a.removeAttribute('aria-current');
  });
}
window.addEventListener('scroll',updateNav,{passive:true});
window.addEventListener('resize',updateNav);


const title=document.title;
const labels=all('[data-zh]').map(el=>[el,el.textContent]);
const names=all('[data-label-zh]').map(el=>[el,el.getAttribute('aria-label')]);
let zh=false;
// Localize page text without replacing the interactive elements or BibTeX.
const dict={
 'Back to top':'回到顶部','Copy BibTeX':'复制 BibTeX','Citation':'引用','Model':'模型','Benchmark results':'定量对比',
 'Zoom in':'放大','Zoom out':'缩小','Close':'关闭','Next example':'下一个示例','Previous example':'上一个示例',
 'Enlarge example':'放大示例','Ground truth':'真实标注','Input image':'输入图像','Street':'街景','Dining table':'餐桌',
 'Two tokens, one region':'两个标记，同一区域','View original figure':'查看原图','Consistency learning in two stages':'两阶段一致性学习','Training guide':'训练指南',
 'Self-reconstruction loss':'自重建损失','Latent loss':'潜空间损失','Model overview':'模型概览','Hybrid Region Extractor':'混合区域提取器',
 'All seven tasks':'全部七项任务','Selected results from':'结果节选自','Tables 1 and 3':'表 1 和表 3',
 '. We report cumulative IoU (cIoU) for segmentation and semantic IoU (sIoU) for classification. Higher is better.':'。分割任务采用累积交并比（cIoU），分类任务采用语义交并比（sIoU），数值越高越好。',
 'Detailed Localized Referring Expression Segmentation (DL-RES) asks a model to segment a region given a detailed description. FCLM achieves':'在详细描述指代分割（DL-RES）任务中，模型根据详细描述分割目标区域。FCLM 的 3B 版本达到',
 'cIoU with 3B parameters and':'cIoU，7B 版本达到','with 7B.':'cIoU。',
 'Grounded conversation':'带区域定位的对话','Detailed localized RES':'详细描述指代分割','Detailed localized captioning':'局部细节描述','Referring object classification':'指代目标分类','Referring expression segmentation':'指代表达分割','Reasoning segmentation':'推理分割','Multi-target reasoning segmentation':'多目标推理分割',
 'FCLM learns to describe a marked region and to find it again from a description. The position token':'FCLM 学习描述标注区域，再根据描述定位该区域。位置标记',
 'and the segmentation token':'和分割标记','focus on the same target.':'聚焦于同一目标。',
 'The Hybrid Region Extractor encodes a visual prompt as a mask token':'混合区域提取器将视觉提示编码为两个标记。掩码标记',
 'for semantic detail and a position token':'表示语义细节，位置标记',
 'for shape and location. A shared language model connects these representations to the segmentation token':'表示形状与位置。共享语言模型将两者与分割标记',
 'The mask decoder reconstructs the visual prompt mask from':'掩码解码器从',
 '.':' 关联起来。','. This teaches the position token to preserve the region’s shape and location.':'重建输入掩码，使位置标记保留区域的形状与位置。',
 'We fine-tune only the LLM. Each detailed description becomes a referring expression for grounding. A cosine similarity loss aligns':'这一阶段只微调大语言模型，将详细描述用作定位目标的指代表达。余弦相似度损失对齐',
 'with the corresponding':'与对应的',
 'A black van with a rear window featuring a yellow “TAXI” sign on the right side. The van has a yellow license plate and a small white sticker below it. The rear lights are vertically aligned on both sides of the van.':'一辆黑色厢型车，后窗右侧有黄色的“TAXI”字样。黄色车牌下方贴着一张白色小贴纸，车尾两侧的尾灯竖向排列。',
 'A plush toy with large, round, black eyes outlined in white, a small black nose, and two pointed ears. The toy has a light blue body with a darker blue head.':'一只毛绒玩具，圆圆的黑眼睛带着白色外圈，还有小黑鼻子和两只尖耳朵。身体呈浅蓝色，头部的蓝色更深。',
 };
window.zhSamples=[
 '一位[骑手]骑着[马]穿过沙地。另一位[行人]站在[围栏]旁，身后是[树木]。',
 '一名[球员]注视着[网球]。另一名[球员]在球场对面挥动[网球拍]。',
 '找到街道左侧黑底、亮着红色手掌的[行人信号灯]。红色手掌表示禁止通行。',
 '这件[工具]是一把细长的金属一字螺丝刀，圆柱形手柄向末端略微收窄。',
 '识别走廊尽头时钟上标注的部件。FCLM 识别出了[指针]。',
 '找出穿红衣服、灰袖子的[男孩]。掩码将他与桌边另一个孩子区分开。',
 '图中用什么保护耳朵？蓝色区域标出了[防护耳罩]。',
 '哪些物品可以用来盛水和保护隐私？FCLM 找到了[浴缸]和[浴帘]。'
];
const original=new WeakMap();
function translate(root){
 const walk=document.createTreeWalker(root,NodeFilter.SHOW_TEXT);
 let n;
 while(n=walk.nextNode()){
  if(n.parentElement?.closest('[data-zh],pre,script,style,#explanation'))continue;
  const en=original.get(n)||n.data,k=en.trim();
  if(!Object.hasOwn(dict,k))continue;
  original.set(n,en);
  if(n.data!==(zh?en.replace(k,dict[k]):en))n.data=zh?en.replace(k,dict[k]):en;
 }
}
const observer=new MutationObserver(records=>{if(!zh)return;for(const r of records)translate(r.target)});
observer.observe(document.body,{childList:true,subtree:true});
$('#language').onclick=()=>{
 const active=sections.filter(s=>s.getBoundingClientRect().top<=$('.top').offsetHeight+3).pop();
 const top=active?.getBoundingClientRect().top;
 zh=!zh;document.documentElement.lang=zh?'zh-CN':'en';
 $('#language span').textContent=zh?'English':'中文';$('#language span').lang=zh?'en':'zh-CN';
 document.title=zh?$('h1').textContent+' — '+$('.subtitle').dataset.zh:title;
 labels.forEach(([el,en])=>el.textContent=zh?el.dataset.zh:en);
 names.forEach(([el,en])=>el.setAttribute('aria-label',zh?el.dataset.labelZh:en));
 if(typeof showExample==='function')showExample(index);
 translate(document.body);
 document.dispatchEvent(new Event('researchlanguage'));
 if(active)scrollBy({top:active.getBoundingClientRect().top-top,behavior:'instant'});
 updateNav();
};
updateNav();
window.addEventListener('load',updateNav);
})();
