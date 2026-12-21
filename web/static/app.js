'use strict';
const $ = s => document.querySelector(s);
const SVGNS = 'http://www.w3.org/2000/svg';
function make(el, attrs, kids){
  for (const [k,v] of Object.entries(attrs||{})){
    if (v==null || v===false) continue;
    if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else if (k==='text') el.textContent = v;
    else el.setAttribute(k, v===true?'':v);
  }
  for (const c of [kids].flat(3)) if (c!=null && c!==false) el.append(c.nodeType?c:document.createTextNode(c));
  return el;
}
const h = (tag, attrs, ...kids) => make(document.createElement(tag), attrs, kids);
const s = (tag, attrs, ...kids) => make(document.createElementNS(SVGNS, tag), attrs, kids);

async function api(path, params){
  const url = '/api/'+path+(params?'?'+new URLSearchParams(params):'');
  const r = await fetch(url); const d = await r.json();
  if (!r.ok) throw new Error(d.error||r.statusText);
  return d;
}
const fail = (where, e) => where.replaceChildren(h('p',{class:'err',text:'Could not load: '+e.message+'. Check the terminal running app.py.'}));

/* tooltip */
function hover(node, textFn){
  node.addEventListener('pointermove', e => {
    const t=$('#tip'); t.textContent = typeof textFn==='function'?textFn(e):textFn; t.hidden=false;
    t.style.left = Math.min(e.clientX+14, innerWidth-t.offsetWidth-8)+'px';
    t.style.top = Math.max(8, e.clientY-t.offsetHeight-12)+'px';
  });
  node.addEventListener('pointerleave', ()=>$('#tip').hidden=true);
  return node;
}

/* controls */
function seg(options, value, onchange, label){
  const box = h('div',{class:'seg',role:'group','aria-label':label});
  box.value = value;
  for (const [v,t] of options) box.append(h('button',{type:'button',text:t,'aria-pressed':String(v===value),onclick:e=>{
    box.value=v; box.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b===e.currentTarget))); onchange(v);
  }}));
  return box;
}
function select(label, options, value, onchange){
  const el = h('select',{onchange:e=>onchange(e.target.value)}, options.map(([v,t])=>h('option',{value:v,text:t})));
  el.value = value;
  const w = h('label',{},label,el); w.input = el; return w;
}
function slider(label, min, max, step, value, onchange){
  const out = h('output',{text:value});
  const el = h('input',{type:'range',min,max,step,value,oninput:e=>out.textContent=e.target.value,onchange:e=>onchange(+e.target.value)});
  const w = h('label',{},label,el,out); w.input=el; w.out=out; return w;
}
const legend = items => h('div',{class:'legend'}, items.map(([c,t])=>h('span',{},h('i',{style:'background:'+c}),t)));
const stat = (value,label) => h('div',{class:'stat'},h('b',{text:value}),h('span',{text:label}));
function table(cols, rows, opts={}){
  const isNum = i => rows.every(r => typeof r[i]==='number' || /^[\d.+\- ±\[\],]*$/.test(String(r[i]??'')));
  const num = cols.map((_,i)=> i>0 && isNum(i));
  return h('div',{class:'scroll'}, h('table',{},
    h('thead',{},h('tr',{},cols.map((c,i)=>h('th',{class:num[i]?'num':'',text:c})))),
    h('tbody',{},rows.map((r,j)=>h('tr',{class:opts.hl&&opts.hl(r,j)?'hl':''},r.map((v,i)=>h('td',{class:num[i]?'num':'',text:v??''})))))));
}
function figures(list){
  return h('div',{class:'figs'}, list.map(([path,name])=>h('button',{type:'button',onclick:()=>{
    const d=$('#zoom'); d.querySelector('img').src=`fig/${path}`; d.querySelector('img').alt=name; d.querySelector('p').textContent=name+' (click to close)'; d.showModal();
  }}, h('img',{src:`fig/${path}`,alt:name,loading:'lazy'}), h('span',{text:name}))));
}
const niceName = f => f.split('/').pop().replace('.png','').replace(/^fig_/,'').replace(/_/g,' ');

/* ticks */
function ticks(lo, hi, n=5){
  const span=hi-lo||1, raw=span/n, mag=10**Math.floor(Math.log10(raw));
  const step=[1,2,2.5,5,10].map(m=>m*mag).find(v=>v>=raw);
  const out=[]; for(let v=Math.ceil(lo/step-1e-9)*step; v<=hi+step*1e-6; v+=step) out.push(+v.toFixed(8));
  return out;
}

/* line chart: series [{name,color,dash,pts:[[x,y,sd?]]}] */
function lineChart(series, {w=640,hgt=300,xlab='',ylab='',logx=false,logy=false,ymin=null,ymax=null,refs=[],xfmt=v=>v,yfmt=v=>+v.toFixed(3),xticks=null}={}){
  const m={l:52,r:16,t:12,b:40}, iw=w-m.l-m.r, ih=hgt-m.t-m.b;
  const xs=series.flatMap(d=>d.pts.map(p=>p[0])), ys=series.flatMap(d=>d.pts.map(p=>p[1])).concat(refs.map(r=>r.y));
  const x0=Math.min(...xs), x1=Math.max(...xs);
  let y0=ymin??Math.min(...ys), y1=ymax??Math.max(...ys);
  if (!logy && ymin==null) y0=Math.min(y0, y0>0?0:y0);
  if (y1===y0) y1=y0+1;
  const fx=v=>logx?Math.log(v):v, fy=v=>logy?Math.log(Math.max(v,1e-9)):v;
  const X=v=>m.l+(fx(v)-fx(x0))/((fx(x1)-fx(x0))||1)*iw, Y=v=>m.t+ih-(fy(v)-fy(y0))/(fy(y1)-fy(y0))*ih;
  const svg=s('svg',{viewBox:`0 0 ${w} ${hgt}`,role:'img','aria-label':ylab+' against '+xlab});
  const logT=(a,b)=>[1,2,5,10,20,50,100,200,500,1000,2000,5000,10000,20000,50000,100000,200000,500000].filter(v=>v>=a&&v<=b);
  for (const v of (logy?logT(y0,y1):ticks(y0,y1))) svg.append(s('line',{x1:m.l,x2:w-m.r,y1:Y(v),y2:Y(v),stroke:'var(--line)'}), s('text',{x:m.l-8,y:Y(v)+4,'text-anchor':'end',text:yfmt(v)}));
  for (const v of (xticks||(logx?logT(x0,x1):ticks(x0,x1,6)))) svg.append(s('text',{x:X(v),y:hgt-22,'text-anchor':'middle',text:xfmt(v)}));
  svg.append(s('text',{x:m.l+iw/2,y:hgt-4,'text-anchor':'middle',text:xlab}), s('text',{transform:`translate(12 ${m.t+ih/2}) rotate(-90)`,'text-anchor':'middle',text:ylab}));
  for (const r of refs) svg.append(s('line',{x1:m.l,x2:w-m.r,y1:Y(r.y),y2:Y(r.y),stroke:'var(--ink2)','stroke-dasharray':'3 4'}), s('text',{x:w-m.r,y:Y(r.y)-5,'text-anchor':'end',text:r.label}));
  for (const d of series){
    if (d.pts[0].length>2){
      const top=d.pts.map(p=>`${X(p[0])},${Y(Math.min(y1,p[1]+p[2]))}`), bot=d.pts.map(p=>`${X(p[0])},${Y(Math.max(y0,p[1]-p[2]))}`).reverse();
      svg.append(s('polygon',{points:top.concat(bot).join(' '),fill:d.color,opacity:.12}));
    }
    svg.append(s('polyline',{points:d.pts.map(p=>`${X(p[0])},${Y(p[1])}`).join(' '),fill:'none',stroke:d.color,'stroke-width':2,'stroke-dasharray':d.dash,'stroke-linejoin':'round'}));
    if (d.pts.length<12) for (const p of d.pts) svg.append(s('circle',{cx:X(p[0]),cy:Y(p[1]),r:4,fill:d.color,stroke:'var(--card)','stroke-width':2}));
  }
  const cross=s('line',{y1:m.t,y2:m.t+ih,stroke:'var(--muted)',visibility:'hidden'});
  const hit=s('rect',{x:m.l,y:m.t,width:iw,height:ih,fill:'transparent'});
  svg.append(cross,hit);
  hover(hit, e=>{
    const box=svg.getBoundingClientRect(), px=(e.clientX-box.left)/box.width*w;
    const all=[...new Set(xs)]; const x=all.reduce((a,b)=>Math.abs(X(b)-px)<Math.abs(X(a)-px)?b:a);
    cross.setAttribute('x1',X(x)); cross.setAttribute('x2',X(x)); cross.setAttribute('visibility','visible');
    return `${xlab}: ${xfmt(x)}\n`+series.map(d=>{const p=d.pts.reduce((a,b)=>Math.abs(b[0]-x)<Math.abs(a[0]-x)?b:a); return `${d.name}: ${yfmt(p[1])}`}).join('\n');
  });
  hit.addEventListener('pointerleave',()=>cross.setAttribute('visibility','hidden'));
  return svg;
}

/* horizontal bars: rows [{name,value,err,color,note,strong}] */
function barChart(rows, {w=640,label=220,max=null,fmt=v=>v.toFixed(3),refs=[]}={}){
  const rh=28, hgt=rows.length*rh+22, iw=w-label-70;
  const top=max??Math.max(...rows.map(r=>r.value+(r.err||0)),...refs.map(r=>r.x))*1.02;
  const X=v=>label+v/top*iw;
  const svg=s('svg',{viewBox:`0 0 ${w} ${hgt}`,role:'img'});
  for (const v of ticks(0,top,4)) svg.append(s('line',{x1:X(v),x2:X(v),y1:0,y2:hgt-20,stroke:'var(--line)'}), s('text',{x:X(v),y:hgt-6,'text-anchor':'middle',text:v}));
  rows.forEach((r,i)=>{
    const y=i*rh+5, wid=Math.max(2,X(r.value)-label);
    const g=s('g',{}, s('text',{x:label-10,y:y+13,'text-anchor':'end',style:r.strong?'font-weight:700;fill:var(--ink)':'',text:r.name}),
      s('path',{d:`M${label},${y}h${wid-4}q4,0 4,4v10q0,4 -4,4h${-(wid-4)}z`,fill:r.color}),
      r.err?s('line',{x1:X(r.value-r.err),x2:X(r.value+r.err),y1:y+9,y2:y+9,stroke:'var(--ink)','stroke-width':1.5}):null,
      s('text',{x:X(r.value+(r.err||0))+7,y:y+13,style:'fill:var(--ink)',text:fmt(r.value)}),
      s('rect',{x:0,y:y-4,width:w,height:rh,fill:'transparent'}));
    hover(g, `${r.name}\n${fmt(r.value)}${r.err?' ± '+fmt(r.err):''}${r.note?'\n'+r.note:''}`); svg.append(g);
  });
  for (const r of refs) svg.append(s('line',{x1:X(r.x),x2:X(r.x),y1:0,y2:hgt-20,stroke:'var(--ink)','stroke-dasharray':'3 4'}));
  return svg;
}

/* large always-visible figures, click to enlarge */
function keyFigures(list){
  const box=figures(list); box.classList.add('big'); return box;
}
function jumps(items){
  return h('div',{class:'jumps'},items.map(([id,text])=>h('button',{type:'button',text,onclick:()=>document.getElementById(id).scrollIntoView({behavior:'smooth'})})));
}

/* theme and boot */
function theme(t){ document.documentElement.dataset.theme=t; $('#theme').textContent=t==='dark'?'Light':'Dark'; localStorage.setItem('theme',t); }
function start(init){
  theme(localStorage.getItem('theme')||'light');
  document.documentElement.style.setProperty('--accent','#10805a');
  $('#theme').onclick=()=>theme(document.documentElement.dataset.theme==='dark'?'light':'dark');
  $('#zoom').onclick=()=>$('#zoom').close();
  init().catch(e=>fail($('main'),e));
}
