/* ============================================================
   STAT 102 Data Lab — app.js
   Features: Statistics + Plots + Python/R Code Generation
   ============================================================ */

const $ = (id) => document.getElementById(id);

function el(tag, attrs={}, html=""){
  const e = document.createElement(tag);
  for (const [k,v] of Object.entries(attrs)) e.setAttribute(k,v);
  if (html !== null && html !== undefined) e.innerHTML = html;
  return e;
}

function fmt(x, d=4){
  if (x === null || x === undefined || Number.isNaN(x)) return "—";
  if (typeof x === "number" && Number.isFinite(x)){
    const abs = Math.abs(x);
    if (abs >= 1000) return x.toFixed(2);
    if (abs >= 10)   return x.toFixed(3);
    return x.toFixed(d);
  }
  return String(x);
}

function isBlank(v){ return v === null || v === undefined || String(v).trim() === ""; }
function isNumericValue(v){ if (isBlank(v)) return false; const n = Number(String(v).trim()); return Number.isFinite(n); }
function toNumArray(values){ const out=[]; for(const v of values) if(isNumericValue(v)) out.push(Number(String(v).trim())); return out; }

function detectType(values){
  const clean = values.filter(v=>!isBlank(v));
  if(!clean.length) return "unknown";
  let numC=0; for(const v of clean) if(isNumericValue(v)) numC++;
  const numR = numC/clean.length;
  let dtC=0; for(const v of clean){ const s=String(v).trim(); if(!Number.isNaN(Date.parse(s))&&s.length>=6) dtC++; }
  const dtR=dtC/clean.length;
  const uniq=new Set(clean.map(v=>String(v).trim())).size;
  if(dtR>0.8) return "date";
  if(numR>0.9){ if(uniq<=2) return "binary"; return "numeric"; }
  if(uniq<=60) return "categorical";
  return "text";
}

async function fetchJSON(path){ const r=await fetch(path,{cache:"no-store"}); if(!r.ok) throw new Error("تعذر تحميل الملف: "+path); return r.json(); }
async function fetchCSV(path){
  const r=await fetch(path,{cache:"no-store"}); if(!r.ok) throw new Error("تعذر تحميل الملف: "+path);
  const text=await r.text();
  return Papa.parse(text,{header:true,dynamicTyping:false,skipEmptyLines:true}).data;
}

function makeTable(columns, rows){
  const wrap=el("div",{class:"table-wrap"});
  wrap.style.maxWidth="100%";
  wrap.style.overflowX="auto";
  const table=el("table",{class:"table-min"});
  const thead=el("thead"); const trh=el("tr");
  for(const c of columns) trh.appendChild(el("th",{},c));
  thead.appendChild(trh);
  const tbody=el("tbody");
  for(const r of rows){ const tr=el("tr"); for(const c of columns) tr.appendChild(el("td",{},(r[c]??"").toString())); tbody.appendChild(tr); }
  table.appendChild(thead); table.appendChild(tbody); wrap.appendChild(table);
  return wrap;
}

function kpiBlock(items){
  const box=el("div",{class:"kpi"});
  for(const it of items){
    const item=el("div",{class:"item"});
    item.appendChild(el("div",{class:"klabel"},it.label));
    item.appendChild(el("div",{class:"kvalue"},it.value));
    box.appendChild(item);
  }
  return box;
}

function card(title, contentNode){
  const c=el("div",{class:"card"});
  c.style.maxWidth="100%";
  c.style.overflowX="hidden";
  c.appendChild(el("div",{class:"section-title"},title));
  c.appendChild(contentNode);
  return c;
}

function renderKatex(tex, displayMode=true){
  const span=el("div",{class:"math-row"});
  try{ katex.render(tex,span,{displayMode,throwOnError:false,strict:"ignore"}); } catch(e){ span.textContent=tex; }
  return span;
}

function mathBox(title, texLines){
  const box=el("div",{class:"math-box"});
  box.appendChild(el("div",{class:"title"},title));
  for(const line of texLines) box.appendChild(renderKatex(line,true));
  return box;
}

function debounce(fn, delay=250){ let t=null; return (...args)=>{ if(t) clearTimeout(t); t=setTimeout(()=>fn(...args),delay); }; }

/* ══════════════════════════════════════════════════════════════════
   بانيو لوحات الذكاء الاصطناعي — 3 نماذج حقيقية
   Naive Bayes | Neural Network (MLP) | Markov Chain
   ══════════════════════════════════════════════════════════════════ */

function buildAIPanel(runFn, panelType) {
  const panel = el('div', { class: 'aiml-panel' });

  // الهيدر — صف العنوان
  const hdr = el('div', { class: 'aiml-header' });
  const titleRow = el('div', { class: 'aiml-header-top' });
  titleRow.appendChild(el('span', {}, '🤖'));
  titleRow.appendChild(el('span', { class: 'aiml-title' },
    panelType === 'stats' ? 'تفسير النتائج — نماذج الذكاء الاصطناعي'
                         : 'تحليل الرسم — نماذج الذكاء الاصطناعي'));
  hdr.appendChild(titleRow);

  // الصف الثاني: الشارات + الزر
  const ctrlRow = el('div', { class: 'aiml-header-ctrl' });
  const badges = el('div', { class: 'aiml-badges' });
  [['nb','Naive Bayes'],['mlp','Neural Net'],['mc','Markov Chain']].forEach(([cls,txt])=>{
    badges.appendChild(el('span',{class:`aiml-badge ${cls}`},txt));
  });
  ctrlRow.appendChild(badges);
  const btn = el('button', { class: 'aiml-btn' }, '✨ شغّل النماذج');
  ctrlRow.appendChild(btn);
  hdr.appendChild(ctrlRow);

  panel.appendChild(hdr);

  // الجسم
  const body = el('div', { class: 'aiml-body' });
  const idleMsg = panelType === 'stats'
    ? 'اضغط لتشغيل النماذج الثلاثة: Naive Bayes · Neural Network · Markov Chain'
    : 'اضغط لقراءة هذا الرسم باستخدام 3 نماذج ذكاء اصطناعي حقيقية';
  body.appendChild(el('div', { class: 'aiml-idle' }, idleMsg));
  panel.appendChild(body);

  // الفوتر
  const footer = el('div', { class: 'aiml-footer' });
  footer.appendChild(el('span',{class:'aiml-footer-text'},'يعمل بـ:'));
  footer.appendChild(el('span',{class:'aiml-footer-models'},'Naive Bayes Classifier · Multi-Layer Perceptron · Markov Chain LM'));
  panel.appendChild(footer);

  let shown = false;
  btn.onclick = () => {
    if (shown) {
      body.innerHTML = '';
      body.appendChild(el('div',{class:'aiml-idle'},idleMsg));
      shown = false; btn.classList.remove('done'); btn.textContent = '✨ شغّل النماذج';
      return;
    }
    try {
      const result = runFn();
      body.innerHTML = '';
      body.appendChild(buildResultTabs(result));
      btn.classList.add('done'); btn.textContent = '🔄 إعادة'; shown = true;
    } catch(e) {
      body.innerHTML = '';
      body.appendChild(el('div',{class:'aiml-idle'},'⚠️ تعذّر التحليل: ' + e.message));
    }
  };
  return panel;
}

function buildResultTabs(result) {
  const wrap = el('div', {});
  const nb  = result.models && result.models.nb;
  const mlp = result.models && result.models.mlp;
  const text = result.text || '';

  const tabs = el('div', { class: 'aiml-model-tabs' });
  const tabNB  = el('button',{class:'aiml-tab active-nb'},'📊 Naive Bayes');
  const tabMLP = el('button',{class:'aiml-tab'},'🧠 Neural Net');
  const tabMC  = el('button',{class:'aiml-tab'},'🔗 Markov Chain');
  tabs.appendChild(tabNB); tabs.appendChild(tabMLP); tabs.appendChild(tabMC);
  wrap.appendChild(tabs);

  const content = el('div', { class: 'aiml-tab-content' });
  wrap.appendChild(content);

  function typewrite(element, text, speed) {
    element.textContent = '';
    let i = 0;
    /* نستخدم textNode واحداً بدل node لكل حرف —
       العربية تحتاج text run متصل لعرض الحروف بشكلها الصحيح */
    const textNode = document.createTextNode('');
    const cursor   = el('span', { class: 'tw-cursor' }, '|');
    element.appendChild(textNode);
    element.appendChild(cursor);
    const interval = setInterval(() => {
      if (i < text.length) {
        textNode.textContent = text.slice(0, ++i);
      } else {
        clearInterval(interval);
        cursor.remove();
      }
    }, speed);
  }

  function showNB() {
    content.innerHTML = '';
    tabNB.className='aiml-tab active-nb'; tabMLP.className='aiml-tab'; tabMC.className='aiml-tab';
    if (!nb) { content.appendChild(el('div',{class:'aiml-idle'},'لا يتوفر تصنيف لهذا النوع')); return; }

    // نص النتيجة مع تأثير الكتابة
    const resText = el('div',{class:'nb-result-text'});
    content.appendChild(resText);
    typewrite(resText, `التصنيف: "${nb.label}" — ثقة النموذج: ${(nb.confidence*100).toFixed(1)}%`, 18);

    // أشرطة الاحتمالات تظهر بعد انتهاء الكتابة تقريباً
    const barsWrap = el('div',{class:'nb-bars', style:'opacity:0;transition:opacity .5s;'});
    Object.entries(nb.probabilities).sort((a,b)=>b[1]-a[1]).forEach(([label,prob],idx)=>{
      const row=el('div',{class:'nb-bar-row'});
      row.appendChild(el('div',{class:'nb-bar-label'},label));
      const track=el('div',{class:'nb-bar-track'}); const fill=el('div',{class:`nb-bar-fill${idx===0?' top':''}`});
      fill.style.width='0%'; track.appendChild(fill); row.appendChild(track);
      row.appendChild(el('div',{class:'nb-bar-pct'},(prob*100).toFixed(1)+'%'));
      barsWrap.appendChild(row);
    });
    content.appendChild(barsWrap);

    const confBox = el('div',{class:'nb-confidence', style:'opacity:0;transition:opacity .5s;'});
    confBox.textContent = `🎯 "${nb.label}" | المميزات: Skewness, CV, IQR/Range, Mean/Median ratio, Kurtosis`;
    content.appendChild(confBox);

    // تحريك الأشرطة بعد الكتابة
    const delay = nb.label.length * 18 + 200;
    setTimeout(() => {
      barsWrap.style.opacity = '1';
      confBox.style.opacity = '1';
      // تحريك أشرطة الاحتمالات
      barsWrap.querySelectorAll('.nb-bar-fill').forEach((fill, idx) => {
        const prob = Object.entries(nb.probabilities).sort((a,b)=>b[1]-a[1])[idx][1];
        setTimeout(() => { fill.style.transition='width .7s ease'; fill.style.width=(prob*100).toFixed(1)+'%'; }, idx * 80);
      });
    }, delay);
  }

  function showMLP() {
    content.innerHTML = '';
    tabNB.className='aiml-tab'; tabMLP.className='aiml-tab active-mlp'; tabMC.className='aiml-tab';
    if (!mlp) { content.appendChild(el('div',{class:'aiml-idle'},'لا يتوفر تقييم شبكة عصبية لهذا النوع')); return; }

    const grid=el('div',{class:'mlp-scores'});
    const entries = Object.entries(mlp.scores);
    entries.forEach(([name,val])=>{
      const card=el('div',{class:'mlp-score-card', style:'opacity:0;transform:translateY(8px);transition:opacity .4s,transform .4s;'});
      card.appendChild(el('div',{class:'mlp-score-name'},name));
      card.appendChild(el('div',{class:'mlp-score-val'},'0%'));
      const bw=el('div',{class:'mlp-score-bar'}); const bf=el('div',{class:'mlp-score-bar-fill'});
      bf.style.width='0%'; bw.appendChild(bf); card.appendChild(bw); grid.appendChild(card);
    });
    content.appendChild(grid);

    const ov=el('div',{class:'mlp-overall', style:'opacity:0;transition:opacity .5s;'});
    const ovScore = el('div',{class:'mlp-overall-score'},'0%');
    ov.appendChild(ovScore);
    const info=el('div',{}); info.appendChild(el('div',{class:'mlp-overall-label'},'التقييم الكلي'));
    info.appendChild(el('div',{class:'mlp-overall-grade'},mlp.grade)); ov.appendChild(info);
    content.appendChild(ov);

    const interp=el('div',{class:'mlp-interp'});
    content.appendChild(interp);

    // تحريك البطاقات بتتابع
    grid.querySelectorAll('.mlp-score-card').forEach((card, idx) => {
      setTimeout(() => {
        card.style.opacity = '1'; card.style.transform = 'translateY(0)';
        const val = entries[idx][1];
        card.querySelector('.mlp-score-val').textContent = (val*100).toFixed(1)+'%';
        const fill = card.querySelector('.mlp-score-bar-fill');
        setTimeout(() => { fill.style.transition='width .6s ease'; fill.style.width=(val*100).toFixed(1)+'%'; }, 100);
      }, idx * 150);
    });

    setTimeout(() => {
      ov.style.opacity = '1';
      // عدّاد متحرك للنتيجة الكلية
      const target = mlp.overallScore * 100;
      let current = 0;
      const counter = setInterval(() => {
        current = Math.min(current + 2, target);
        ovScore.textContent = current.toFixed(1) + '%';
        if (current >= target) clearInterval(counter);
      }, 20);
    }, entries.length * 150 + 100);

    // نص الشبكة بتأثير الكتابة
    setTimeout(() => {
      typewrite(interp, mlp.interpretation, 14);
    }, entries.length * 150 + 400);
  }

  function showMC() {
    content.innerHTML = '';
    tabNB.className='aiml-tab'; tabMLP.className='aiml-tab'; tabMC.className='aiml-tab active-mc';
    const out=el('div',{class:'mc-output'});
    content.appendChild(out);
    const mcText = text.split('\n\n◈')[0].trim() || 'تعذّر توليد النص.';
    typewrite(out, mcText, 16);
  }

  tabNB.onclick=showNB; tabMLP.onclick=showMLP; tabMC.onclick=showMC;
  showNB();
  return wrap;
}

function createChartAIPanel(runFn) { return buildAIPanel(runFn, 'chart'); }
function createStatsAIPanel(runFn) { return buildAIPanel(runFn, 'stats'); }

/* ── Modal ──────────────────────────────────────────────── */
let _modalMode="steps";

function openModal(title, stepsData){
  _modalMode="steps";
  $("modalTitle").textContent=title;
  const body=$("modalBody"); body.innerHTML="";
  for(const step of stepsData) body.appendChild(mathBox(step.title, step.lines));
  const scrollY = window.scrollY;
  document.body.style.position='fixed';
  document.body.style.top=`-${scrollY}px`;
  document.body.style.width='100%';
  document.body.dataset.scrollY = scrollY;
  $("stepsModal").style.display="flex";
}

function openCodeModal(title, pythonCode, rCode){
  _modalMode="code";
  $("modalTitle").textContent=title;
  const body=$("modalBody"); body.innerHTML="";

  // Tabs
  const tabs=el("div",{class:"modal-tabs"});
  const tabPy=el("button",{class:"modal-tab active","data-lang":"python"},"🐍 Python");
  const tabR=el("button",{class:"modal-tab","data-lang":"r"},"📊 R");
  tabs.appendChild(tabPy); tabs.appendChild(tabR);
  body.appendChild(tabs);

  const panelArea=el("div");
  body.appendChild(panelArea);

  function showPanel(lang){
    panelArea.innerHTML="";
    tabPy.className="modal-tab"+(lang==="python"?" active":"");
    tabR.className="modal-tab"+(lang==="r"?" active":"");
    const code=lang==="python"?pythonCode:rCode;
    const langLabel=lang==="python"?"Python":"R";
    const panel=buildCodePanel(code, lang, langLabel);
    panelArea.appendChild(panel);
  }

  tabPy.onclick=()=>showPanel("python");
  tabR.onclick=()=>showPanel("r");
  showPanel("python");

  const scrollY = window.scrollY;
  document.body.style.position='fixed';
  document.body.style.top=`-${scrollY}px`;
  document.body.style.width='100%';
  document.body.dataset.scrollY = scrollY;
  $("stepsModal").style.display="flex";
}

function buildCodePanel(code, lang, label){
  const panel=el("div",{class:"code-panel"});
  const header=el("div",{class:"code-panel-header"});
  header.appendChild(el("span",{class:`code-lang-badge code-lang-${lang}`},label));
  const copyBtn=el("button",{class:"copy-code-btn"},"📋 نسخ الكود");
  copyBtn.onclick=()=>{
    navigator.clipboard.writeText(code).then(()=>{
      copyBtn.textContent="✅ تم النسخ"; copyBtn.classList.add("copied");
      setTimeout(()=>{ copyBtn.textContent="📋 نسخ الكود"; copyBtn.classList.remove("copied"); },2000);
    });
  };
  header.appendChild(copyBtn);
  panel.appendChild(header);
  const content=el("div",{class:"code-content"});
  content.textContent=code;
  panel.appendChild(content);
  return panel;
}

function closeModal(){
  $("stepsModal").style.display="none";
  const scrollY = parseInt(document.body.dataset.scrollY || '0');
  document.body.style.position='';
  document.body.style.top='';
  document.body.style.width='';
  window.scrollTo(0, scrollY);
}

document.addEventListener("click",(e)=>{ if(e.target.id==="stepsModal") closeModal(); });
document.addEventListener("keydown",(e)=>{ if(e.key==="Escape") closeModal(); });

function stepsButton(title, stepsData){
  const btn=el("button",{class:"steps-btn"},"📐 عرض خطوات الحساب");
  btn.onclick=()=>openModal(title,stepsData);
  return btn;
}

function codeButtons(label, pythonCode, rCode){
  const group=el("div",{class:"code-btn-group"});
  const py=el("button",{class:"code-btn code-btn-python"},"🐍 كود Python");
  py.onclick=()=>openCodeModal(`كود Python — ${label}`,pythonCode,rCode);
  const r=el("button",{class:"code-btn code-btn-r"},"📊 كود R");
  r.onclick=()=>openCodeModal(`كود R — ${label}`,pythonCode,rCode);
  group.appendChild(py); group.appendChild(r);
  return group;
}

/* ── Statistics ──────────────────────────────────────────── */
function quantile(sorted,q){ if(!sorted.length) return null; const pos=(sorted.length-1)*q; const base=Math.floor(pos); const rest=pos-base; if(sorted[base+1]!==undefined) return sorted[base]+rest*(sorted[base+1]-sorted[base]); return sorted[base]; }

function descriptiveNumeric(arr){
  const n=arr.length; if(!n) return {n:0};
  const sorted=[...arr].sort((a,b)=>a-b);
  const sum=arr.reduce((a,b)=>a+b,0); const mean=sum/n;
  const median=(n%2===1)?sorted[(n-1)/2]:(sorted[n/2-1]+sorted[n/2])/2;
  const freq=new Map(); for(const x of arr) freq.set(x,(freq.get(x)||0)+1);
  let mode=null,modeCount=-1;
  for(const[k,v]of freq.entries()){ if(v>modeCount){ modeCount=v; mode=k; } }
  const min=sorted[0],max=sorted[n-1],range=max-min;
  const sse=arr.reduce((a,b)=>a+Math.pow(b-mean,2),0);
  const varS=(n>1)?sse/(n-1):0; const std=Math.sqrt(varS);
  const q1=quantile(sorted,0.25); const q3=quantile(sorted,0.75);
  const iqr=(q3!==null&&q1!==null)?(q3-q1):null;
  const cv=(mean!==0)?(std/mean):null;
  return {n,sorted,sum,mean,median,mode,modeCount,min,max,range,sse,variance:varS,std_dev:std,q1,q3,iqr,cv,freq};
}

function frequencyTable(values,topK=80){
  const clean=values.filter(v=>!isBlank(v)); const n=clean.length;
  const map=new Map(); for(const v of clean){ const key=String(v).trim(); map.set(key,(map.get(key)||0)+1); }
  const rows=[...map.entries()].sort((a,b)=>b[1]-a[1]).slice(0,topK).map(([k,v])=>({value:k,freq:v,percent:(v/n)*100}));
  return {n,rows,map};
}

function groupedFrequencyNumeric(arr,bins){
  const n=arr.length; if(!n) return {n:0,table:[],width:null,bins:0,min:null,max:null};
  const b=Math.max(3,Math.min(30,Number(bins)||10));
  const min=Math.min(...arr); const max=Math.max(...arr);
  const width=((max-min)/b)||1;
  const edges=[]; for(let i=0;i<=b;i++) edges.push(min+i*width); edges[edges.length-1]=max;
  const table=[]; for(let i=0;i<b;i++) table.push({L:edges[i],U:edges[i+1],freq:0,cum_freq:0,class:"",mid:0});
  for(const x of arr){ let idx=Math.floor((x-min)/width); if(!Number.isFinite(idx)) idx=0; if(idx>=b) idx=b-1; if(idx<0) idx=0; table[idx].freq+=1; }
  let cum=0; for(let i=0;i<table.length;i++){ cum+=table[i].freq; table[i].cum_freq=cum; table[i].mid=(table[i].L+table[i].U)/2; table[i].class=`${fmt(table[i].L,3)} → ${fmt(table[i].U,3)}`; }
  return {n,bins:b,width,table,min,max};
}

function groupedStats(grouped){
  const n=grouped.n; if(!n||!grouped.table?.length) return {n:0};
  const w=grouped.width||1; const table=grouped.table;
  let sumfm=0; for(const r of table) sumfm+=r.freq*r.mid;
  const mean=sumfm/n;
  let sse=0; for(const r of table) sse+=r.freq*Math.pow(r.mid-mean,2);
  const variance=(n>1)?(sse/(n-1)):0; const std=Math.sqrt(variance);
  const target=n/2; let mi=0;
  for(let i=0;i<table.length;i++){ if(table[i].cum_freq>target){ mi=i; break; } }
  const medianClass=table[mi]; const cfPrev=mi>0?table[mi-1].cum_freq:0;
  const Lm=medianClass.L; const fm=medianClass.freq||1;
  const median=Lm+((target-cfPrev)/fm)*w;
  let modeIndex=-1;
  for(let i=1;i<table.length-1;i++){ const f0=table[i].freq; const fp=table[i-1].freq; const fn=table[i+1].freq; if(f0>fp&&f0>=fn){ if(modeIndex===-1||f0>table[modeIndex].freq) modeIndex=i; } }
  if(modeIndex===-1){ modeIndex=0; for(let i=0;i<table.length;i++) if(table[i].freq>table[modeIndex].freq) modeIndex=i; }
  const modeClass=table[modeIndex]; const L0=modeClass.L; const f0=modeClass.freq;
  const fPrev=modeIndex>0?table[modeIndex-1].freq:0; const fNext=modeIndex<table.length-1?table[modeIndex+1].freq:0;
  const d1=f0-fPrev; const d2=f0-fNext;
  const mode=L0+((d1)/((d1+d2)||1))*w;
  return {n,w,mean,sumfm,variance,std,sse,target,median,medianClass,cfPrev,Lm,fm,mode,modeClass,L0,f0,fPrev,fNext,d1,d2};
}

function positionMeasure(sorted,kind,r){
  const n=sorted.length; const rr=Number(r); if(!n) return {value:null};
  let pos,label,rankTex;
  if(kind==="quartile"){ label=`Q_{${rr}}`; pos=rr*(n+1)/4; rankTex=`\\text{الرتبة: }q_r=\\frac{r(n+1)}{4}\\quad\\Rightarrow\\quad q_{${rr}}=\\frac{${rr}\\times(${n}+1)}{4}=${fmt(pos,4)}`; }
  else { label=`P_{${rr}}`; pos=rr*(n+1)/100; rankTex=`\\text{الرتبة: }p_r=\\frac{r(n+1)}{100}\\quad\\Rightarrow\\quad p_{${rr}}=\\frac{${rr}\\times(${n}+1)}{100}=${fmt(pos,4)}`; }
  let k=Math.floor(pos); let alpha=pos-k;
  if(pos<=1){k=1;alpha=0;} if(pos>=n){k=n;alpha=0;}
  const xk=sorted[Math.max(0,k-1)]; const xk1=sorted[Math.min(n-1,k)]??xk;
  const value=xk+alpha*(xk1-xk);
  const kTex=`k=\\lfloor ${fmt(pos,4)}\\rfloor=${k}\\quad,\\quad\\alpha=${fmt(alpha,4)}`;
  const interpTex=(k>=n)?`${label}=x_{${n}}`:`${label}=x_{${k}}+\\alpha(x_{${k+1}}-x_{${k}})`;
  const subTex=`${label}=${fmt(xk,4)}+${fmt(alpha,4)}\\times\\left(${fmt(xk1,4)}-${fmt(xk,4)}\\right)=${fmt(value,4)}`;
  return {label,n,pos,k,alpha,xk,xk1,value,rankTex,kTex,interpTex,subTex};
}

function pearson(x,y){
  const n=Math.min(x.length,y.length); if(n<3) return {n};
  const mx=x.reduce((a,b)=>a+b,0)/n; const my=y.reduce((a,b)=>a+b,0)/n;
  let num=0,dx=0,dy=0;
  for(let i=0;i<n;i++){ const a=x[i]-mx,b=y[i]-my; num+=a*b; dx+=a*a; dy+=b*b; }
  const r=num/Math.sqrt(dx*dy);
  return {n,r,mx,my,num,dx,dy};
}

function linreg(x,y,mx,my){
  const n=Math.min(x.length,y.length); if(n<3) return {n};
  const xbar=mx??(x.reduce((a,b)=>a+b,0)/n); const ybar=my??(y.reduce((a,b)=>a+b,0)/n);
  let sxy=0,sxx=0,syy=0;
  for(let i=0;i<n;i++){ const dx=x[i]-xbar,dy=y[i]-ybar; sxy+=dx*dy; sxx+=dx*dx; syy+=dy*dy; }
  const slope=sxy/sxx; const intercept=ybar-slope*xbar; const r2=(sxy*sxy)/(sxx*syy);
  return {n,slope,intercept,r2,xbar,ybar,sxy,sxx};
}

/* ── Code Generation ─────────────────────────────────────── */
function getDatasetName(){ return currentDatasetItem?.name_ar || currentDatasetItem?.filename || "البيانات"; }
function getCSVPath(){ return currentDatasetItem?.csv || "data.csv"; }

function genPythonStats(xCol, doCentral, doDisp, doPos, posKind, posR, doReg, yCol){
  const ds = getCSVPath().split("/").pop() || "data.csv";
  let code = `# ═══════════════════════════════════════════════════════
# التحليل الإحصائي — ${getDatasetName()}
# المتغير: ${xCol}
# ═══════════════════════════════════════════════════════
import pandas as pd
import numpy as np

# تحميل البيانات
df = pd.read_csv("${ds}")

# استخراج المتغير
x = df["${xCol}"].dropna().astype(float)
n = len(x)
print(f"حجم العينة: {n}")
`;
  if(doCentral){ code += `
# ── مقاييس النزعة المركزية ──
mean_val = x.mean()
median_val = x.median()
mode_val = x.mode()[0]

print(f"المتوسط الحسابي: {mean_val:.4f}")
print(f"الوسيط: {median_val:.4f}")
print(f"المنوال: {mode_val:.4f}")
`; }
  if(doDisp){ code += `
# ── مقاييس التشتت ──
var_val = x.var(ddof=1)  # تباين العينة
std_val = x.std(ddof=1)  # الانحراف المعياري
range_val = x.max() - x.min()
q1 = x.quantile(0.25)
q3 = x.quantile(0.75)
iqr = q3 - q1
cv = (std_val / mean_val) * 100 if mean_val != 0 else float('nan')

print(f"التباين (s²): {var_val:.4f}")
print(f"الانحراف المعياري (s): {std_val:.4f}")
print(f"المدى: {range_val:.4f}")
print(f"الربيع الأول Q1: {q1:.4f}")
print(f"الربيع الثالث Q3: {q3:.4f}")
print(f"المدى الربيعي IQR: {iqr:.4f}")
print(f"معامل الاختلاف CV: {cv:.2f}%")
`; }
  if(doPos){
    if(posKind==="quartile"){ code += `
# ── مقاييس الموضع — الربيع Q${posR} ──
q_val = np.percentile(x, ${posR} * 25)
print(f"الربيع Q${posR}: {q_val:.4f}")
`; } else { code += `
# ── مقاييس الموضع — المئين P${posR} ──
p_val = np.percentile(x, ${posR})
print(f"المئين P${posR}: {p_val:.4f}")
`; }
  }
  if(doReg && yCol){ code += `
# ── الانحدار الخطي والارتباط ──
from scipy import stats

y = df["${yCol}"].dropna().astype(float)
# مزامنة الصفوف
valid = df[["${xCol}","${yCol}"]].dropna().astype(float)
x2, y2 = valid["${xCol}"], valid["${yCol}"]

slope, intercept, r_val, p_val, std_err = stats.linregress(x2, y2)
r2 = r_val**2

print(f"\\nمعادلة الانحدار: ŷ = {intercept:.4f} + {slope:.4f} × x")
print(f"معامل الارتباط r: {r_val:.4f}")
print(f"معامل التحديد R²: {r2:.4f}")
print(f"قيمة p: {p_val:.4e}")
`; }
  return code;
}

function genRStats(xCol, doCentral, doDisp, doPos, posKind, posR, doReg, yCol){
  const ds = getCSVPath().split("/").pop() || "data.csv";
  let code = `# ═══════════════════════════════════════════════════════
# التحليل الإحصائي — ${getDatasetName()}
# المتغير: ${xCol}
# ═══════════════════════════════════════════════════════

# تحميل البيانات
df <- read.csv("${ds}")

# استخراج المتغير
x <- as.numeric(na.omit(df$\`${xCol}\`))
n <- length(x)
cat("حجم العينة:", n, "\\n")
`;
  if(doCentral){ code += `
# ── مقاييس النزعة المركزية ──
cat("المتوسط الحسابي:", mean(x), "\\n")
cat("الوسيط:", median(x), "\\n")
mode_val <- as.numeric(names(sort(table(x), decreasing=TRUE)[1]))
cat("المنوال:", mode_val, "\\n")
`; }
  if(doDisp){ code += `
# ── مقاييس التشتت ──
cat("التباين (s²):", var(x), "\\n")
cat("الانحراف المعياري (s):", sd(x), "\\n")
cat("المدى:", diff(range(x)), "\\n")
q_vals <- quantile(x, probs=c(0.25, 0.75))
cat("الربيع الأول Q1:", q_vals[1], "\\n")
cat("الربيع الثالث Q3:", q_vals[2], "\\n")
cat("المدى الربيعي IQR:", IQR(x), "\\n")
cv <- (sd(x) / mean(x)) * 100
cat("معامل الاختلاف CV:", round(cv, 2), "%\\n")
`; }
  if(doPos){
    if(posKind==="quartile"){ code += `
# ── مقاييس الموضع — الربيع Q${posR} ──
q_val <- quantile(x, probs=${posR}/4)
cat("الربيع Q${posR}:", q_val, "\\n")
`; } else { code += `
# ── مقاييس الموضع — المئين P${posR} ──
p_val <- quantile(x, probs=${posR}/100)
cat("المئين P${posR}:", p_val, "\\n")
`; }
  }
  if(doReg && yCol){ code += `
# ── الانحدار الخطي والارتباط ──
valid <- na.omit(df[, c("${xCol}", "${yCol}")])
model <- lm(\`${yCol}\` ~ \`${xCol}\`, data=valid)
summ <- summary(model)

cat("\\nمعادلة الانحدار: ŷ =", coef(model)[1], "+", coef(model)[2], "× x\\n")
cat("معامل الارتباط r:", cor(valid$\`${xCol}\`, valid$\`${yCol}\`), "\\n")
cat("معامل التحديد R²:", summ$r.squared, "\\n")
`; }
  return code;
}

function genPythonPlot(plotType, xCol, yCol, bins, grouped){
  const ds = getCSVPath().split("/").pop() || "data.csv";
  const header = `# ═══════════════════════════════════════════════════════
# رسم ${plotType} — ${getDatasetName()}
# ═══════════════════════════════════════════════════════
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
mpl.rcParams['font.family'] = 'Arial'  # دعم العربية عبر Arabic font إذا متوفر

df = pd.read_csv("${ds}")
x = df["${xCol}"].dropna().astype(float)

fig, ax = plt.subplots(figsize=(9, 5))
`;
  let body = "";
  if(plotType==="المدرج التكراري"){
    body = `ax.hist(x, bins=${bins}, color="#3b82f6", edgecolor="#1d4ed8", linewidth=0.8, rwidth=1.0)
ax.set_xlabel("${xCol}", fontsize=13)
ax.set_ylabel("التكرار", fontsize=13)
ax.set_title("المدرج التكراري — ${xCol}", fontsize=14, fontweight='bold')
ax.grid(axis='y', alpha=0.3)
`;
  } else if(plotType==="المضلع التكراري"){
    body = `counts, edges = np.histogram(x, bins=${bins})
mids = (edges[:-1] + edges[1:]) / 2
w = mids[1] - mids[0]
plot_x = np.concatenate([[mids[0]-w], mids, [mids[-1]+w]])
plot_y = np.concatenate([[0], counts, [0]])
ax.plot(plot_x, plot_y, color="#8b5cf6", linewidth=2.5, marker='o', markersize=6)
ax.set_xlabel("مراكز الفئات", fontsize=13)
ax.set_ylabel("التكرار", fontsize=13)
ax.set_title("المضلع التكراري — ${xCol}", fontsize=14, fontweight='bold')
ax.grid(alpha=0.3)
`;
  } else if(plotType==="مضلع التكرار المتجمع الصاعد"){
    body = `counts, edges = np.histogram(x, bins=${bins})
cum_counts = np.cumsum(counts)
upper_edges = edges[1:]
plot_x = np.concatenate([[edges[0]], upper_edges])
plot_y = np.concatenate([[0], cum_counts])
ax.plot(plot_x, plot_y, color="#10b981", linewidth=2.5, marker='o', markersize=6)
ax.set_xlabel("الحدود العليا للفئات", fontsize=13)
ax.set_ylabel("التكرار المتجمع الصاعد", fontsize=13)
ax.set_title("مضلع التكرار المتجمع الصاعد — ${xCol}", fontsize=14, fontweight='bold')
ax.grid(alpha=0.3)
`;
  } else if(plotType==="المخطط الصندوقي"){
    body = `ax.boxplot(x, vert=True, patch_artist=True,
           boxprops=dict(facecolor="#fef3c7", color="#d97706"),
           medianprops=dict(color="#dc2626", linewidth=2),
           whiskerprops=dict(color="#d97706"),
           capprops=dict(color="#d97706"),
           flierprops=dict(marker='o', color='#f59e0b', alpha=0.5))
ax.set_ylabel("${xCol}", fontsize=13)
ax.set_title("المخطط الصندوقي — ${xCol}", fontsize=14, fontweight='bold')
ax.grid(axis='y', alpha=0.3)
`;
  } else if(plotType==="أعمدة"){
    body = `cat_counts = df["${xCol}"].value_counts().head(20)
ax.bar(cat_counts.index.astype(str), cat_counts.values, color="#06b6d4", edgecolor="#0891b2")
ax.set_xlabel("${xCol}", fontsize=13)
ax.set_ylabel("التكرار", fontsize=13)
ax.set_title("مخطط الأعمدة — ${xCol}", fontsize=14, fontweight='bold')
plt.xticks(rotation=45, ha='right')
ax.grid(axis='y', alpha=0.3)
`;
  } else if(plotType==="دائري"){
    body = `cat_counts = df["${xCol}"].value_counts().head(10)
colors = ["#3b82f6","#8b5cf6","#10b981","#f59e0b","#ef4444","#06b6d4","#ec4899","#6366f1","#84cc16","#f97316"]
ax.pie(cat_counts.values, labels=cat_counts.index.astype(str),
       autopct='%1.1f%%', colors=colors[:len(cat_counts)], startangle=90)
ax.set_title("المخطط الدائري — ${xCol}", fontsize=14, fontweight='bold')
`;
  } else if(plotType==="مخطط الانتشار"){
    body = `valid = df[["${xCol}","${yCol}"]].dropna().astype(float)
from scipy import stats
slope, intercept, r, p, _ = stats.linregress(valid["${xCol}"], valid["${yCol}"])
ax.scatter(valid["${xCol}"], valid["${yCol}"], alpha=0.6, color="#3b82f6",
           edgecolor="#2563eb", linewidth=0.5, s=50, label="البيانات الفعلية")
x_line = np.linspace(valid["${xCol}"].min(), valid["${xCol}"].max(), 100)
ax.plot(x_line, intercept + slope*x_line, color="#ef4444", linewidth=2,
        linestyle='--', label=f"خط الانحدار: ŷ = {intercept:.2f} + {slope:.2f}x")
ax.set_xlabel("${xCol}", fontsize=13)
ax.set_ylabel("${yCol}", fontsize=13)
ax.set_title("مخطط الانتشار — ${xCol} vs ${yCol}", fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(alpha=0.3)
`;
  }
  return header + body + `
plt.tight_layout()
plt.savefig("${plotType.replace(/\s/g,"_")}.png", dpi=150, bbox_inches='tight')
plt.show()
`;
}

function genRPlot(plotType, xCol, yCol, bins){
  const ds = getCSVPath().split("/").pop() || "data.csv";
  const header = `# ═══════════════════════════════════════════════════════
# رسم ${plotType} — ${getDatasetName()}
# ═══════════════════════════════════════════════════════
df <- read.csv("${ds}")
x <- as.numeric(na.omit(df$\`${xCol}\`))
`;
  let body = "";
  if(plotType==="المدرج التكراري"){
    body = `hist(x, breaks=${bins}, col="#3b82f6", border="#1d4ed8",
     main="المدرج التكراري — ${xCol}",
     xlab="${xCol}", ylab="التكرار")
`;
  } else if(plotType==="المضلع التكراري"){
    body = `h <- hist(x, breaks=${bins}, plot=FALSE)
mids <- h$mids
freqs <- h$counts
w <- diff(mids)[1]
plot_x <- c(mids[1]-w, mids, tail(mids,1)+w)
plot_y <- c(0, freqs, 0)
plot(plot_x, plot_y, type="l", col="#8b5cf6", lwd=2.5,
     main="المضلع التكراري — ${xCol}",
     xlab="مراكز الفئات", ylab="التكرار")
points(mids, freqs, col="#8b5cf6", pch=19, cex=0.8)
grid()
`;
  } else if(plotType==="مضلع التكرار المتجمع الصاعد"){
    body = `h <- hist(x, breaks=${bins}, plot=FALSE)
upper_edges <- h$breaks[-1]
cum_counts <- cumsum(h$counts)
plot_x <- c(h$breaks[1], upper_edges)
plot_y <- c(0, cum_counts)
plot(plot_x, plot_y, type="l", col="#10b981", lwd=2.5,
     main="مضلع التكرار المتجمع الصاعد — ${xCol}",
     xlab="الحدود العليا للفئات", ylab="التكرار المتجمع الصاعد")
points(upper_edges, cum_counts, col="#10b981", pch=19, cex=0.8)
grid()
`;
  } else if(plotType==="المخطط الصندوقي"){
    body = `boxplot(x, col="#fef3c7", border="#d97706",
        medcol="#dc2626", lwd=1.5, outline=TRUE,
        main="المخطط الصندوقي — ${xCol}",
        ylab="${xCol}")
grid(nx=NA, ny=NULL)
`;
  } else if(plotType==="أعمدة"){
    body = `tab <- sort(table(df$\`${xCol}\`), decreasing=TRUE)[1:min(20, nlevels(factor(df$\`${xCol}\`)))]
barplot(tab, col="#06b6d4", border="#0891b2",
        main="مخطط الأعمدة — ${xCol}",
        xlab="${xCol}", ylab="التكرار",
        las=2, cex.names=0.8)
`;
  } else if(plotType==="دائري"){
    body = `tab <- sort(table(df$\`${xCol}\`), decreasing=TRUE)[1:min(10, nlevels(factor(df$\`${xCol}\`)))]
colors <- c("#3b82f6","#8b5cf6","#10b981","#f59e0b","#ef4444","#06b6d4","#ec4899","#6366f1","#84cc16","#f97316")
pie(tab, labels=names(tab), col=colors[1:length(tab)],
    main="المخطط الدائري — ${xCol}")
`;
  } else if(plotType==="مخطط الانتشار"){
    body = `valid <- na.omit(df[, c("${xCol}", "${yCol}")])
valid$x2 <- as.numeric(valid$\`${xCol}\`)
valid$y2 <- as.numeric(valid$\`${yCol}\`)
model <- lm(y2 ~ x2, data=valid)
plot(valid$x2, valid$y2, col="#3b82f6", pch=19, cex=0.7, alpha=0.6,
     main="مخطط الانتشار — ${xCol} vs ${yCol}",
     xlab="${xCol}", ylab="${yCol}")
abline(model, col="#ef4444", lwd=2, lty=2)
b0 <- round(coef(model)[1], 2); b1 <- round(coef(model)[2], 2)
legend("topleft", legend=c("البيانات", paste0("ŷ = ",b0," + ",b1,"x")),
       col=c("#3b82f6","#ef4444"), pch=c(19,NA), lty=c(NA,2), lwd=2)
grid()
`;
  }
  return header + body;
}

/* ── Plots ───────────────────────────────────────────────── */
let registry=[], currentData=[], currentColumns=[], currentMeta={}, currentDatasetItem=null;
let filteredIdx=[], page=1;

function buildColumnsInfo(dataRows, meta){
  const metaCols=meta?.columns||[];
  const descMap=new Map(metaCols.map(c=>[c.name,c.description_ar||""]));
  const typeMap=new Map(metaCols.map(c=>[c.name,c.type||""]));
  const cols=Object.keys(dataRows[0]||{});
  return cols.map(name=>{
    const values=dataRows.map(r=>r[name]);
    const missing=values.filter(v=>isBlank(v)).length;
    const unique=new Set(values.filter(v=>!isBlank(v)).map(v=>String(v))).size;
    const t=typeMap.get(name)||detectType(values);
    return {name,type:t,missing,unique,description_ar:descMap.get(name)||""};
  });
}

function fillSelect(select, options, placeholder){
  if(!select) return;
  select.innerHTML="";
  select.appendChild(el("option",{value:""},placeholder));
  for(const o of options) select.appendChild(el("option",{value:o.value},o.label));
}

function updateMetaPills(){
  const nRows=currentData.length;
  const nCols=Object.keys(currentData[0]||{}).length;
  $("shapePill").textContent=`✅ ${nRows} صف × ${nCols} عمود`;
  $("typesPill").textContent="";
}

function computeFilter(){
  const q=$("tableSearch").value.trim().toLowerCase();
  filteredIdx=[];
  if(!currentData.length){ return; }
  if(!q){ filteredIdx=Array.from({length:currentData.length},(_,i)=>i); return; }
  const cols=Object.keys(currentData[0]);
  for(let i=0;i<currentData.length;i++){
    const row=currentData[i]; let hit=false;
    for(const c of cols){ const v=row[c]; if(v===null||v===undefined) continue; if(String(v).toLowerCase().includes(q)){ hit=true; break; } }
    if(hit) filteredIdx.push(i);
  }
}

function totalPages(){ const size=Number($("pageSize").value||10); return Math.max(1,Math.ceil((filteredIdx.length||0)/size)); }

function renderPage(){
  computeFilter();
  const n=filteredIdx.length; const size=Number($("pageSize").value||10);
  const pages=totalPages(); page=Math.min(Math.max(1,page),pages);
  $("prevPage").disabled=(page<=1); $("nextPage").disabled=(page>=pages);
  const start=(page-1)*size; const end=Math.min(n,start+size);
  $("pageInfo").textContent=`📊 عرض ${start+1}-${end} من ${n} صف | صفحة ${page} من ${pages}`;
  if(!currentData.length){ $("sampleTable").innerHTML="<div class='muted'>لا توجد بيانات متاحة حالياً.</div>"; return; }
  const sliceIdx=filteredIdx.slice(start,end);
  const rows=sliceIdx.map(i=>currentData[i]);
  const cols=Object.keys(currentData[0]);
  const node=makeTable(cols,rows);
  $("sampleTable").innerHTML=""; $("sampleTable").appendChild(node);
}

function setPositionUI(){
  const enabled=$("optPosition").checked;
  $("positionControls").style.opacity=enabled?"1":".5";
  $("positionControls").style.pointerEvents=enabled?"auto":"none";
}

function normalizePosR(){
  const kind=$("posType").value; const r=Number($("posR").value||1);
  if(kind==="quartile"){ $("posR").min=1; $("posR").max=3; if(r>3) $("posR").value=3; if(r<1) $("posR").value=1; }
  else { $("posR").min=1; $("posR").max=99; if(r>99) $("posR").value=99; if(r<1) $("posR").value=1; }
}

function showPlotOption(id,show){ const inp=$(id); if(!inp) return; const lbl=inp.closest("label"); if(lbl) lbl.style.display=show?"flex":"none"; }

function setPlotAvailability(){
  const xCol=$("xSelect").value; const yCol=$("ySelect").value;
  const xInfo=currentColumns.find(c=>c.name===xCol);
  const yInfo=currentColumns.find(c=>c.name===yCol);
  const allPlotIds=["plotHist","plotPoly","plotOgive","plotBox","plotBar","plotPie","plotScatter"];
  for(const id of allPlotIds){ const inp=$(id); inp.disabled=!xCol; }
  $("optCentral").disabled=!xCol; $("optDispersion").disabled=!xCol;
  $("optPosition").disabled=!xCol; $("optRegression").disabled=!xCol;
  if(!xCol){ for(const id of allPlotIds) showPlotOption(id,true); return; }
  if(xInfo&&xInfo.type==="numeric"){
    showPlotOption("plotHist",true); showPlotOption("plotPoly",true);
    showPlotOption("plotOgive",true); showPlotOption("plotBox",true);
    showPlotOption("plotBar",false); showPlotOption("plotPie",false);
    $("plotHist").disabled=false; $("plotPoly").disabled=false;
    $("plotOgive").disabled=false; $("plotBox").disabled=false;
    $("plotBar").checked=false; $("plotPie").checked=false;
    $("plotBar").disabled=true; $("plotPie").disabled=true;
    $("optCentral").disabled=false; $("optDispersion").disabled=false; $("optPosition").disabled=false;
    const yOk=yCol&&yInfo&&yInfo.type==="numeric";
    showPlotOption("plotScatter",true);
    $("optRegression").disabled=!yOk; $("plotScatter").disabled=!yOk;
    if(!yOk){ $("optRegression").checked=false; $("plotScatter").checked=false; }
  } else {
    showPlotOption("plotBar",true); showPlotOption("plotPie",true);
    showPlotOption("plotHist",false); showPlotOption("plotPoly",false);
    showPlotOption("plotOgive",false); showPlotOption("plotBox",false);
    showPlotOption("plotScatter",false);
    $("plotBar").disabled=false; $("plotPie").disabled=false;
    for(const id of ["plotHist","plotPoly","plotOgive","plotBox","plotScatter"]){ $(id).checked=false; $(id).disabled=true; }
    $("optDispersion").checked=false; $("optPosition").checked=false; $("optRegression").checked=false;
    $("optDispersion").disabled=true; $("optPosition").disabled=true; $("optRegression").disabled=true;
  }
  setPositionUI();
}

function downloadText(filename,text){ const blob=new Blob([text],{type:"text/csv;charset=utf-8"}); const url=URL.createObjectURL(blob); const a=document.createElement("a"); a.href=url; a.download=filename; document.body.appendChild(a); a.click(); a.remove(); URL.revokeObjectURL(url); }

async function downloadCurrentCSV(){
  if(currentDatasetItem&&currentDatasetItem.mode==="upload"){
    const cols=Object.keys(currentData[0]||{}); const lines=[cols.join(",")];
    for(const r of currentData){ const row=cols.map(c=>{ const v=r[c]??""; const s=String(v).replaceAll('"','""'); return `"${s}"`; }).join(","); lines.push(row); }
    downloadText(currentDatasetItem.filename||"uploaded.csv",lines.join("\n")); return;
  }
  if(!currentDatasetItem) return;
  const res=await fetch(currentDatasetItem.csv,{cache:"no-store"}); const text=await res.text();
  downloadText(currentDatasetItem.csv.split("/").pop()||"data.csv",text);
}

async function loadDatasetFromRegistry(dsId){
  const item=registry.find(x=>x.id===dsId); currentDatasetItem=item;
  currentMeta=await fetchJSON(item.meta); currentData=await fetchCSV(item.csv);
  if(!currentData.length){ currentColumns=[]; $("datasetDesc").textContent=currentMeta.description_ar||""; updateMetaPills(); filteredIdx=[]; page=1; renderPage(); return; }
  const aliases=currentMeta.aliases||{};
  if(Object.keys(aliases).length){ currentData=currentData.map(r=>{ const out={...r}; for(const[from,to]of Object.entries(aliases)){ if(from in out){ out[to]=out[from]; delete out[from]; } } return out; }); }
  currentColumns=buildColumnsInfo(currentData,currentMeta);
  $("datasetDesc").textContent=currentMeta.description_ar||"";
  const subtitle=$("headerSubtitle"); if(subtitle) subtitle.textContent=`📊 مجموعة البيانات النشطة: ${item.name_ar}`;
  const opts=currentColumns.map(c=>({value:c.name,label:c.name}));
  fillSelect($("xSelect"),opts,"اختر المتغير X"); fillSelect($("ySelect"),opts,"بدون");
  updateMetaPills(); page=1; filteredIdx=Array.from({length:currentData.length},(_,i)=>i); renderPage();
  $("resultsArea").innerHTML=""; setPlotAvailability();
}

async function loadUploadedCSV(file){ return new Promise((resolve,reject)=>{ Papa.parse(file,{header:true,dynamicTyping:false,skipEmptyLines:true,complete:(r)=>resolve(r.data),error:(e)=>reject(e)}); }); }
function buildAutoMeta(rows){ const cols=Object.keys(rows[0]||{}); return {description_ar:"تم تحميل هذه البيانات من ملف CSV عبر المتصفح.",columns:cols.map(c=>({name:c,description_ar:"",type:""}))}; }

async function useUploadedDataset(file){
  const data=await loadUploadedCSV(file);
  if(!data.length){ alert("⚠️ الملف فارغ أو غير صالح."); return; }
  currentDatasetItem={mode:"upload",filename:file.name};
  currentMeta=buildAutoMeta(data); currentData=data; currentColumns=buildColumnsInfo(currentData,currentMeta);
  $("datasetDesc").textContent=`✅ تم تحميل الملف بنجاح: ${file.name} (${data.length} صف)`;
  $("headerSubtitle").textContent=`📁 مجموعة البيانات المحملة: ${file.name}`;
  const opts=currentColumns.map(c=>({value:c.name,label:c.name}));
  fillSelect($("xSelect"),opts,"اختر المتغير X"); fillSelect($("ySelect"),opts,"بدون");
  updateMetaPills(); page=1; filteredIdx=Array.from({length:currentData.length},(_,i)=>i); renderPage();
  $("resultsArea").innerHTML=""; setPlotAvailability();
}

/* ── Plotly wrappers ─────────────────────────────────────── */
function safePlot(targetId, data, layout){
  const div=document.getElementById(targetId); if(!div) return;
  try{
    Plotly.newPlot(targetId, data, {
      font:{family:'Cairo, sans-serif',size:13},
      paper_bgcolor:'rgba(10,18,45,0)',
      plot_bgcolor:'rgba(10,18,45,0.5)',
      margin:{t:20,r:20,b:50,l:60},
      autosize:true,
      xaxis:{gridcolor:'rgba(56,189,248,.1)',zerolinecolor:'rgba(56,189,248,.2)',color:'#94a3b8'},
      yaxis:{gridcolor:'rgba(56,189,248,.1)',zerolinecolor:'rgba(56,189,248,.2)',color:'#94a3b8'},
      ...layout
    },{responsive:true,displayModeBar:false});
  } catch(e){ div.innerHTML=`<div class="muted" style="padding:20px;text-align:center;">⚠️ تعذر رسم الشكل</div>`; }
}

function plotHistogramGrouped(grouped,targetId){
  const x=grouped.table.map(r=>r.class), y=grouped.table.map(r=>r.freq);
  safePlot(targetId,[{type:"bar",x,y,marker:{color:'rgba(59,130,246,.8)',line:{color:'rgba(29,78,216,.9)',width:1}}}],{xaxis:{title:"الحدود الفعلية للفئات",titlefont:{size:13,color:'#94a3b8'}},yaxis:{title:"التكرار",titlefont:{size:13,color:'#94a3b8'}},bargap:0});
}

function plotPolygon(grouped,targetId){
  const mids=grouped.table.map(r=>r.mid), freqs=grouped.table.map(r=>r.freq), w=grouped.width||1;
  const x=[mids[0]-w,...mids,mids[mids.length-1]+w], y=[0,...freqs,0];
  safePlot(targetId,[{type:"scatter",mode:"lines+markers",x,y,line:{color:'#a78bfa',width:3},marker:{size:7,color:'#a78bfa'}}],{xaxis:{title:"مراكز الفئات",titlefont:{size:13,color:'#94a3b8'}},yaxis:{title:"التكرار",titlefont:{size:13,color:'#94a3b8'}}});
}

function plotOgive(grouped,targetId){
  const uppers=grouped.table.map(r=>r.U), cum=grouped.table.map(r=>r.cum_freq);
  const start=grouped.table[0]?.L??(uppers[0]??0);
  safePlot(targetId,[{type:"scatter",mode:"lines+markers",x:[start,...uppers],y:[0,...cum],line:{color:'#34d399',width:3},marker:{size:7,color:'#34d399'}}],{xaxis:{title:"الحدود العليا للفئات",titlefont:{size:13,color:'#94a3b8'}},yaxis:{title:"التكرار المتجمع الصاعد",titlefont:{size:13,color:'#94a3b8'}}});
}

function plotBox(arr,targetId,label){
  safePlot(targetId,[{type:"box",y:arr,boxpoints:false,name:label,marker:{color:'#fbbf24'},line:{color:'#d97706',width:2},fillcolor:'rgba(251,191,36,.2)'}],{yaxis:{title:label,titlefont:{size:13,color:'#94a3b8'}}});
}

function plotBarCategorical(ft,targetId){
  safePlot(targetId,[{type:"bar",x:ft.rows.map(r=>r.value),y:ft.rows.map(r=>r.freq),marker:{color:'rgba(6,182,212,.8)',line:{color:'rgba(8,145,178,.9)',width:1}}}],{xaxis:{title:"القيم",titlefont:{size:13,color:'#94a3b8'}},yaxis:{title:"التكرار",titlefont:{size:13,color:'#94a3b8'}}});
}

function plotPieCategorical(ft,targetId){
  safePlot(targetId,[{type:"pie",labels:ft.rows.map(r=>r.value),values:ft.rows.map(r=>r.freq),textinfo:"label+percent",marker:{colors:['#3b82f6','#8b5cf6','#10b981','#f59e0b','#ef4444','#06b6d4','#ec4899','#6366f1','#84cc16','#f97316']}}],{});
}

function plotScatterRegression(xs,ys,lr,targetId,xLabel,yLabel){
  const xMin=Math.min(...xs),xMax=Math.max(...xs);
  safePlot(targetId,[
    {type:"scatter",mode:"markers",x:xs,y:ys,name:"البيانات الفعلية",marker:{size:7,color:'rgba(59,130,246,.7)',line:{color:'rgba(37,99,235,.8)',width:1}}},
    {type:"scatter",mode:"lines",x:[xMin,xMax],y:[lr.intercept+lr.slope*xMin,lr.intercept+lr.slope*xMax],name:"خط الانحدار",line:{color:'#f87171',width:3,dash:'dash'}}
  ],{xaxis:{title:xLabel,titlefont:{size:13,color:'#94a3b8'}},yaxis:{title:yLabel,titlefont:{size:13,color:'#94a3b8'}},showlegend:true,legend:{font:{color:'#94a3b8'},bgcolor:'rgba(0,0,0,0)'}});
}

function buildFreqTableNumeric(grouped){
  const rows=grouped.table.map(r=>({"الفئة":r.class,"مركز الفئة":fmt(r.mid,4),"التكرار":r.freq,"التكرار المتجمع الصاعد":r.cum_freq}));
  return makeTable(["الفئة","مركز الفئة","التكرار","التكرار المتجمع الصاعد"],rows);
}

/* ── Main analyze ────────────────────────────────────────── */
function analyze(){
  const xCol=$("xSelect").value; const yCol=$("ySelect").value;
  const bins=Number($("binsInput").value||10);
  if(!xCol){ alert("⚠️ يرجى اختيار المتغير X أولاً."); return; }

  const xInfo=currentColumns.find(c=>c.name===xCol);
  const yInfo=yCol?currentColumns.find(c=>c.name===yCol):null;

  const doCentral=$("optCentral").checked;
  const doDisp=$("optDispersion").checked;
  const doPos=$("optPosition").checked;
  const doReg=$("optRegression").checked;
  const posKind=$("posType").value;
  const posR=Number($("posR").value||1);

  const doHist=$("plotHist").checked&&!$("plotHist").disabled;
  const doPoly=$("plotPoly").checked&&!$("plotPoly").disabled;
  const doOgive=$("plotOgive").checked&&!$("plotOgive").disabled;
  const doBox=$("plotBox").checked&&!$("plotBox").disabled;
  const doBar=$("plotBar").checked&&!$("plotBar").disabled;
  const doPie=$("plotPie").checked&&!$("plotPie").disabled;
  const doScatter=$("plotScatter").checked&&!$("plotScatter").disabled;

  $("resultsArea").innerHTML="";
  const xRaw=currentData.map(r=>r[xCol]);

  if(xInfo.type==="numeric"){
    const xArr=toNumArray(xRaw);
    const d=descriptiveNumeric(xArr);

    const items=[{label:"حجم العينة (n)",value:fmt(d.n,0)}];
    if(doCentral) items.push({label:"المتوسط الحسابي",value:fmt(d.mean)},{label:"الوسيط",value:fmt(d.median)},{label:"المنوال",value:fmt(d.mode)});
    if(doDisp) items.push({label:"الحد الأدنى",value:fmt(d.min)},{label:"الحد الأعلى",value:fmt(d.max)},{label:"المدى (Range)",value:fmt(d.range)},{label:"التباين (s²)",value:fmt(d.variance)},{label:"الانحراف المعياري (s)",value:fmt(d.std_dev)},{label:"Q1",value:fmt(d.q1)},{label:"Q3",value:fmt(d.q3)},{label:"IQR",value:fmt(d.iqr)},{label:"CV",value:d.cv?fmt(d.cv*100,2)+"%":"—"});

    const resultCard=el("div",{class:"col"});
    resultCard.appendChild(kpiBlock(items));

    const allSteps=[];

    if(doCentral){
      const top=[...d.freq.entries()].sort((a,b)=>b[1]-a[1]).slice(0,5);
      const modeExplain=top.map(([val,c])=>`${val}(${c})`).join("\\,\\,");
      let medTexLines;
      if(d.n%2===1){ const pos=(d.n+1)/2; medTexLines=[`\\text{الوسيط (n فردي): }\\tilde{x}=x_{\\frac{n+1}{2}}=x_{${pos}}=${fmt(d.median,4)}`]; }
      else { const p1=d.n/2,p2=p1+1; medTexLines=[`\\text{الوسيط (n زوجي): }\\tilde{x}=\\frac{x_{${p1}}+x_{${p2}}}{2}=\\frac{${fmt(d.sorted[p1-1],4)}+${fmt(d.sorted[p2-1],4)}}{2}=${fmt(d.median,4)}`]; }
      allSteps.push({title:"١. المتوسط الحسابي",lines:[`\\bar{x}=\\frac{\\sum x_i}{n}=\\frac{${fmt(d.sum,4)}}{${d.n}}=${fmt(d.mean,4)}`]});
      allSteps.push({title:"٢. الوسيط",lines:medTexLines});
      allSteps.push({title:"٣. المنوال",lines:[`\\text{أعلى التكرارات: }${modeExplain}`,`\\hat{x}=${fmt(d.mode,4)}\\text{ بتكرار }${d.modeCount}\\text{ مرة}`]});
    }
    if(doDisp){
      allSteps.push({title:"٤. مقاييس التشتت",lines:[`R=${fmt(d.max,4)}-${fmt(d.min,4)}=${fmt(d.range,4)}`,`s^2=\\frac{${fmt(d.sse,4)}}{${d.n-1}}=${fmt(d.variance,4)}`,`s=\\sqrt{${fmt(d.variance,4)}}=${fmt(d.std_dev,4)}`,`CV=\\frac{s}{\\bar{x}}\\times100\\%=${fmt((d.cv||0)*100,2)}\\%`]});
    }
    if(doPos){
      const pm=positionMeasure(d.sorted,posKind,posR);
      const posTitle=posKind==="quartile"?`٥. الربيع ${pm.label}`:`٥. المئين ${pm.label}`;
      allSteps.push({title:posTitle,lines:[pm.rankTex,pm.kTex,pm.interpTex,pm.subTex]});
    }

    if(allSteps.length>0) resultCard.appendChild(stepsButton(`خطوات الحساب — ${xCol}`,allSteps));

    // Python + R code for statistics
    const pyStats=genPythonStats(xCol,doCentral,doDisp,doPos,posKind,posR,doReg,yCol);
    const rStats=genRStats(xCol,doCentral,doDisp,doPos,posKind,posR,doReg,yCol);
    resultCard.appendChild(codeButtons(`الإحصاء الوصفي — ${xCol}`,pyStats,rStats));

    /* ── AI Stats Panel ── */
    const capD_s = Object.assign({},d);
    resultCard.appendChild(createStatsAIPanel(()=>AIModels.stats(xCol, capD_s, doCentral, doDisp, doPos)));
    /* ─────────────────── */

    $("resultsArea").appendChild(card(`📊 نتائج التحليل الإحصائي — ${xCol}`,resultCard));

    const grouped=groupedFrequencyNumeric(xArr,bins);

    const plots=el("div",{class:"plot-grid"});
    let plotCount=0;

    function addPlot(titleStr){
      plotCount++;
      const wrap=el("div",{class:"plot-card"});
      // Title + code buttons row
      const titleRow=el("div",{style:"display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;flex-wrap:wrap;gap:8px;"});
      titleRow.appendChild(el("div",{class:"plot-title",style:"margin:0"},titleStr));
      // Code buttons inside plot card
      const miniGroup=el("div",{style:"display:flex;gap:6px;"});
      const pyBtn=el("button",{class:"code-btn code-btn-python",style:"padding:5px 11px;font-size:.76rem;"},"🐍 Py");
      const rBtn=el("button",{class:"code-btn code-btn-r",style:"padding:5px 11px;font-size:.76rem;"},"📊 R");
      miniGroup.appendChild(pyBtn); miniGroup.appendChild(rBtn);
      titleRow.appendChild(miniGroup);
      wrap.appendChild(titleRow);
      const id=`plot_n_${Date.now()}_${plotCount}`;
      wrap.appendChild(el("div",{id,style:"height:380px;width:100%;"}));

      /* ── AI Panel ── */
      const capD=Object.assign({},d);
      const capGrouped={...grouped, table: grouped.table ? grouped.table.map(r=>({...r})) : []};
      let aiFn = null;
      if(titleStr.includes("مدرج"))             aiFn = ()=>AIModels.histogram(xCol, capD, capGrouped);
      else if(titleStr.includes("المضلع التكراري")) aiFn = ()=>AIModels.polygon(xCol, capD, capGrouped);
      else if(titleStr.includes("متجمع"))        aiFn = ()=>AIModels.ogive(xCol, capD, capGrouped);
      else if(titleStr.includes("صندوق"))        aiFn = ()=>AIModels.boxplot(xCol, capD);
      if(aiFn) wrap.appendChild(createChartAIPanel(aiFn));
      /* ───────────── */

      plots.appendChild(wrap);
      // Bind code buttons
      const py=genPythonPlot(titleStr,xCol,yCol,bins,grouped);
      const r=genRPlot(titleStr,xCol,yCol,bins);
      pyBtn.onclick=()=>openCodeModal(`كود Python — ${titleStr}`,py,r);
      rBtn.onclick=()=>openCodeModal(`كود R — ${titleStr}`,py,r);
      return id;
    }

    if(doHist){ const id=addPlot("المدرج التكراري"); setTimeout(()=>plotHistogramGrouped(grouped,id),60); }
    if(doPoly){ const id=addPlot("المضلع التكراري"); setTimeout(()=>plotPolygon(grouped,id),120); }
    if(doOgive){ const id=addPlot("مضلع التكرار المتجمع الصاعد"); setTimeout(()=>plotOgive(grouped,id),180); }
    if(doBox){ const id=addPlot("المخطط الصندوقي"); setTimeout(()=>plotBox(xArr,id,xCol),240); }

    if(plots.children.length) $("resultsArea").appendChild(card("📉 الرسوم البيانية المختارة",plots));

    if((doReg||doScatter)&&yCol&&yInfo&&yInfo.type==="numeric"){
      const pairs=[]; for(let i=0;i<currentData.length;i++){ const xv=currentData[i][xCol],yv=currentData[i][yCol]; if(isNumericValue(xv)&&isNumericValue(yv)) pairs.push([Number(xv),Number(yv)]); }
      const xs=pairs.map(p=>p[0]), ys=pairs.map(p=>p[1]);
      const pr=pearson(xs,ys); const lr=linreg(xs,ys,pr.mx,pr.my);

      if(doReg){
        const regWrap=el("div",{class:"col"});
        regWrap.appendChild(kpiBlock([{label:"n",value:fmt(pr.n,0)},{label:"Pearson r",value:fmt(pr.r)},{label:"الميل (b₁)",value:fmt(lr.slope)},{label:"المقطع (b₀)",value:fmt(lr.intercept)},{label:"R²",value:fmt(lr.r2)}]));
        regWrap.appendChild(mathBox("معادلة الانحدار الخطي البسيط",[`b_1=\\frac{S_{xy}}{S_{xx}}=\\frac{${fmt(lr.sxy,4)}}{${fmt(lr.sxx,4)}}=${fmt(lr.slope,4)}`,`b_0=${fmt(lr.ybar,4)}-${fmt(lr.slope,4)}\\times${fmt(lr.xbar,4)}=${fmt(lr.intercept,4)}`,`\\hat{y}=${fmt(lr.intercept,4)}+${fmt(lr.slope,4)}x`,`R^2=${fmt(lr.r2,4)}`]));
        const pyReg=genPythonStats(xCol,false,false,false,posKind,posR,true,yCol);
        const rReg=genRStats(xCol,false,false,false,posKind,posR,true,yCol);
        regWrap.appendChild(codeButtons(`الانحدار الخطي — ${xCol} و ${yCol}`,pyReg,rReg));
        /* ── AI Regression Panel ── */
        const capPr={...pr}; const capLr={...lr};
        regWrap.appendChild(createStatsAIPanel(()=>AIModels.scatter(xCol, yCol, capLr, capPr)));
        /* ─────────────────────── */
        $("resultsArea").appendChild(card("📈 تحليل الارتباط والانحدار الخطي",regWrap));
      }

      if(doScatter){
        const scWrap=el("div",{class:"plot-card"});
        const scTitleRow=el("div",{style:"display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;flex-wrap:wrap;gap:8px;"});
        scTitleRow.appendChild(el("div",{class:"plot-title",style:"margin:0"},`المخطط الانتشاري — ${xCol} vs ${yCol}`));
        const scMini=el("div",{style:"display:flex;gap:6px;"});
        const scPy=el("button",{class:"code-btn code-btn-python",style:"padding:5px 11px;font-size:.76rem;"},"🐍 Py");
        const scR=el("button",{class:"code-btn code-btn-r",style:"padding:5px 11px;font-size:.76rem;"},"📊 R");
        scMini.appendChild(scPy); scMini.appendChild(scR); scTitleRow.appendChild(scMini);
        scWrap.appendChild(scTitleRow);
        const scId=`plot_scatter_${Date.now()}`;
        scWrap.appendChild(el("div",{id:scId,style:"height:420px;width:100%;"}));
        /* ── AI Scatter Panel ── */
        const capPr2={...pr}; const capLr2={...lr};
        scWrap.appendChild(createChartAIPanel(()=>AIModels.scatter(xCol, yCol, capLr2, capPr2)));
        /* ─────────────────── */
        $("resultsArea").appendChild(card("📊 الرسم البياني الثنائي",scWrap));
        const pyS=genPythonPlot("مخطط الانتشار",xCol,yCol,bins,null);
        const rS=genRPlot("مخطط الانتشار",xCol,yCol,bins);
        scPy.onclick=()=>openCodeModal(`كود Python — مخطط الانتشار`,pyS,rS);
        scR.onclick=()=>openCodeModal(`كود R — مخطط الانتشار`,pyS,rS);
        setTimeout(()=>plotScatterRegression(xs,ys,lr,scId,xCol,yCol),100);
      }
    }

  } else {
    // Categorical
    const ft=frequencyTable(xRaw);
    const resultCard=el("div",{class:"col"});
    resultCard.appendChild(kpiBlock([{label:"حجم البيانات (n)",value:fmt(ft.n,0)},{label:"عدد القيم الفريدة",value:fmt(ft.rows.length,0)},{label:"المنوال",value:ft.rows[0]?ft.rows[0].value:"—"}]));
    // Code for categorical stats
    const pyCat=`import pandas as pd\ndf = pd.read_csv("${getCSVPath().split("/").pop()}")\nprint(df["${xCol}"].value_counts())\nprint("\\nالنسب المئوية:")\nprint(df["${xCol}"].value_counts(normalize=True).mul(100).round(2))`;
    const rCat=`df <- read.csv("${getCSVPath().split("/").pop()}")\ntab <- table(df$\`${xCol}\`)\nprint(sort(tab, decreasing=TRUE))\nprint(round(prop.table(tab)*100, 2))`;
    resultCard.appendChild(codeButtons(`إحصاء وصفي — ${xCol}`,pyCat,rCat));
    /* ── AI Categorical Stats Panel ── */
    const capFt={n:ft.n, rows: ft.rows.map(r=>({...r}))};
    resultCard.appendChild(createStatsAIPanel(()=>`يضم المتغير الوصفي "${xCol}" ${capFt.rows.length} فئة فريدة من أصل ${capFt.n} مشاهدة. المنوال هو "${capFt.rows[0]?.value||'—'}" بتكرار ${capFt.rows[0]?.freq||0} (${(capFt.rows[0]?.percent||0).toFixed(1)}%). ${capFt.rows.length>5?`الفئات المتعددة (${capFt.rows.length}) تعكس تنوعاً واضحاً في قيم المتغير.`:`توزيع البيانات على ${capFt.rows.length} فئات يمنح رؤية واضحة للتوزيع.`}`));
    /* ─────────────────────────────── */
    $("resultsArea").appendChild(card(`📊 نتائج التحليل — ${xCol}`,resultCard));

    const plots=el("div",{class:"plot-grid"});
    let plotCount=0;

    function addCatPlot(titleStr){
      plotCount++;
      const wrap=el("div",{class:"plot-card"});
      const titleRow=el("div",{style:"display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;flex-wrap:wrap;gap:8px;"});
      titleRow.appendChild(el("div",{class:"plot-title",style:"margin:0"},titleStr));
      const miniGroup=el("div",{style:"display:flex;gap:6px;"});
      const pyBtn=el("button",{class:"code-btn code-btn-python",style:"padding:5px 11px;font-size:.76rem;"},"🐍 Py");
      const rBtn=el("button",{class:"code-btn code-btn-r",style:"padding:5px 11px;font-size:.76rem;"},"📊 R");
      miniGroup.appendChild(pyBtn); miniGroup.appendChild(rBtn); titleRow.appendChild(miniGroup);
      wrap.appendChild(titleRow);
      const id=`plot_c_${Date.now()}_${plotCount}`;
      wrap.appendChild(el("div",{id,style:"height:380px;width:100%;"}));
      /* ── AI Categorical Chart Panel ── */
      const capFt2={n:ft.n, rows: ft.rows.map(r=>({...r}))};
      const isBar = titleStr.includes("أعمدة");
      wrap.appendChild(createChartAIPanel(()=> isBar ? AIModels.bar(xCol, capFt2) : AIModels.pie(xCol, capFt2)));
      /* ─────────────────────────────── */
      plots.appendChild(wrap);
      const ptLookup = isBar ? "أعمدة" : "دائري";
      const py=genPythonPlot(ptLookup,xCol,yCol,bins,null);
      const r=genRPlot(ptLookup,xCol,yCol,bins);
      pyBtn.onclick=()=>openCodeModal(`كود Python — ${titleStr}`,py,r);
      rBtn.onclick=()=>openCodeModal(`كود R — ${titleStr}`,py,r);
      return id;
    }

    if(doBar){ const id=addCatPlot("مخطط الأعمدة (Bar Chart)"); setTimeout(()=>plotBarCategorical(ft,id),60); }
    if(doPie){ const id=addCatPlot("المخطط الدائري (Pie Chart)"); setTimeout(()=>plotPieCategorical(ft,id),120); }
    if(plots.children.length) $("resultsArea").appendChild(card("📉 الرسوم البيانية المختارة",plots));
  }
}

function resetAll(){ $("resultsArea").innerHTML=""; }

const autoRun=debounce(()=>{ const xCol=$("xSelect").value; if(!xCol) return; analyze(); },350);

/* ── Init ────────────────────────────────────────────────── */
async function init(){
  try{
    registry=await fetchJSON("datasets/registry.json");
    const dsSel=$("datasetSelect"); if(!dsSel) return;
    dsSel.innerHTML="";
    dsSel.appendChild(el("option",{value:"__upload__"},"تحميل CSV من جهازك"));
    for(const ds of registry) dsSel.appendChild(el("option",{value:ds.id},ds.name_ar));

    dsSel.addEventListener("change",async()=>{
      $("resultsArea").innerHTML="";
      $("uploadPanel").style.display=(dsSel.value==="__upload__")?"block":"none";
      if(dsSel.value==="__upload__"){
        currentDatasetItem=null; currentData=[]; currentColumns=[]; currentMeta={};
        $("datasetDesc").textContent="اختر ملف CSV من جهازك.";
        $("xSelect").innerHTML=""; $("ySelect").innerHTML="";
        $("sampleTable").innerHTML=""; $("shapePill").textContent=""; $("typesPill").textContent="";
        setPlotAvailability(); return;
      }
      await loadDatasetFromRegistry(dsSel.value);
    });

    $("csvFileInput").addEventListener("change",async(e)=>{ const file=e.target.files?.[0]; if(!file) return; await useUploadedDataset(file); });
    $("xSelect").addEventListener("change",()=>{ setPlotAvailability(); autoRun(); });
    $("ySelect").addEventListener("change",()=>{ setPlotAvailability(); autoRun(); });

    const watchIds=["optCentral","optDispersion","optPosition","optRegression","posType","posR","plotHist","plotPoly","plotOgive","plotBox","plotBar","plotPie","plotScatter","binsInput"];
    for(const id of watchIds) $(id).addEventListener("change",()=>{ setPositionUI(); normalizePosR(); setPlotAvailability(); autoRun(); });

    $("analyzeBtn").addEventListener("click",analyze);
    $("resetBtn").addEventListener("click",resetAll);
    $("tableSearch").addEventListener("input",debounce(()=>{ page=1; renderPage(); },250));
    $("pageSize").addEventListener("change",()=>{ page=1; renderPage(); });
    $("prevPage").addEventListener("click",()=>{ page=Math.max(1,page-1); renderPage(); });
    $("nextPage").addEventListener("click",()=>{ page++; renderPage(); });
    $("downloadCsvBtn").addEventListener("click",downloadCurrentCSV);

    setPositionUI(); normalizePosR(); setPlotAvailability();
    if(registry.length){ dsSel.value=registry[0].id; $("uploadPanel").style.display="none"; await loadDatasetFromRegistry(dsSel.value); }
  } catch(error){ console.error("❌ خطأ في تحميل التطبيق:",error); }
}

init();
