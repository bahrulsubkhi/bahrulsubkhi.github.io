'use strict';
const G=Graph,$=id=>document.getElementById(id);let edges=G.fresh(),result=null,cursor=0,timer=null,source='Skenario awal',busy=false;
const start=$('start'),goal=$('goal'),algo=$('algo');
for(const s of [start,goal])for(const n of G.nodes){const o=document.createElement('option');o.value=n.id;o.textContent=n.name;s.append(o);}
start.value='P';goal.value='D';
function persist(){try{localStorage.setItem('aiquest-v1',JSON.stringify({edges,start:start.value,goal:goal.value,algorithm:algo.value,story:$('story').textContent,source}));}catch{}}
function restore(){try{const v=JSON.parse(localStorage.getItem('aiquest-v1'));if(!v||!G.node(v.start)||!G.node(v.goal)||!['BFS','DFS','A*'].includes(v.algorithm)||!Array.isArray(v.edges)||v.edges.length!==G.base.length)return;edges=G.fresh().map((e,i)=>({...e,w:Number.isInteger(v.edges[i].w)&&v.edges[i].w>=1&&v.edges[i].w<=20?v.edges[i].w:e.w,closed:v.edges[i].closed===true}));start.value=v.start;goal.value=v.goal;algo.value=v.algorithm;source=typeof v.source==='string'?v.source.slice(0,60):source;$('story').textContent=String(v.story||$('story').textContent).slice(0,360);}catch{}}
function clearRun(){clearInterval(timer);timer=null;result=null;cursor=0;$('trace').textContent='Jalankan simulasi atau gunakan langkah berikut.';$('comparison').replaceChildren();render();metrics();persist();}
function renderRoads(){const root=$('roads');root.replaceChildren();for(const e of edges){const row=document.createElement('div');row.className='road';const label=document.createElement('span');label.textContent=`${G.node(e.a).name} – ${G.node(e.b).name}`;const weight=document.createElement('input');weight.type='number';weight.min=1;weight.max=20;weight.value=e.w;weight.setAttribute('aria-label',`Biaya ${label.textContent}`);weight.addEventListener('change',()=>{e.w=Math.max(1,Math.min(20,Math.round(Number(weight.value)||1)));weight.value=e.w;clearRun();});const check=document.createElement('input');check.type='checkbox';check.checked=e.closed;check.setAttribute('aria-label',`Tutup ${label.textContent}`);check.addEventListener('change',()=>{e.closed=check.checked;clearRun();});row.append(label,weight,check);root.append(row);}}
function render(){const visited=result?result.visited.slice(0,cursor):[],finished=result&&cursor>=result.steps.length,path=finished?result.path:[];const pair=(a,b)=>path.some((id,i)=>i>0&&((path[i-1]===a&&id===b)||(path[i-1]===b&&id===a)));let svg='<svg viewBox="0 0 660 380" xmlns="http://www.w3.org/2000/svg"><defs><pattern id="grid" width="22" height="22" patternUnits="userSpaceOnUse"><path d="M22 0H0V22" fill="none" stroke="#dfe8dc" stroke-width="1"/></pattern></defs><rect width="660" height="380" fill="url(#grid)"/>';for(const e of edges){const a=G.node(e.a),b=G.node(e.b),c=e.closed?'#c44e49':pair(e.a,e.b)?'#d89a17':'#94a99b';const x=(a.x+b.x)/2,y=(a.y+b.y)/2;svg+=`<line x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}" stroke="${c}" stroke-width="${pair(e.a,e.b)?8:4}" stroke-linecap="round" ${e.closed?'stroke-dasharray="7 6"':''}/><rect x="${x-16}" y="${y-13}" width="32" height="26" rx="8" fill="white"/><text x="${x}" y="${y+5}" font-size="13" fill="${e.closed?'#ac3e37':'#294d3c'}" font-weight="700" text-anchor="middle">${e.closed?'×':e.w}</text>`;}for(const n of G.nodes){const isEnd=n.id===start.value||n.id===goal.value,fill=isEnd?'#146b4d':visited.includes(n.id)?'#3479bb':'#fff',ink=isEnd||visited.includes(n.id)?'white':'#294d3c';svg+=`<circle cx="${n.x}" cy="${n.y}" r="22" stroke="${isEnd?'#0e4b35':'#739382'}" stroke-width="3" fill="${fill}"/><text x="${n.x}" y="${n.y+6}" font-weight="800" font-size="17" text-anchor="middle" fill="${ink}">${n.id}</text><rect x="${n.x-52}" y="${n.y+29}" width="104" height="25" rx="6" fill="#f9fcf7"/><text x="${n.x}" y="${n.y+46}" font-size="14" text-anchor="middle" fill="#17372b">${n.name}</text>`;} $('map').innerHTML=svg+'</svg>';$('sourceBadge').textContent=source;}
function metrics(){const vals=$('metrics').querySelectorAll('b'),done=result&&cursor>=result.steps.length;vals[0].textContent=done?(result.found?result.cost:'Tidak ada'):'—';vals[1].textContent=done?(result.found?result.path.length-1:'—'):'—';vals[2].textContent=result?Math.min(cursor,result.visited.length):'—';}
function step(){if(!result){result=G.solve(algo.value,start.value,goal.value,edges);cursor=0;}if(cursor<result.steps.length)cursor++;const s=result.steps[cursor-1];const done=cursor>=result.steps.length;let msg=s?`Langkah ${cursor}: kunjungi ${G.node(s.id).name}. ${algo.value==='DFS'?'Stack':algo.value==='BFS'?'Queue':'Frontier'}: ${s.frontier.join(', ')||'kosong'}. `:'';if(done){msg+=result.found?`Rute: ${result.path.map(id=>G.node(id).name).join(' → ')}. Biaya ${result.cost}.`:'Tidak ada rute yang dapat dilalui.';clearInterval(timer);timer=null;} $('trace').textContent=msg;render();metrics();}
$('run').onclick=()=>{clearRun();step();if(cursor<result.steps.length)timer=setInterval(step,650);};$('next').onclick=()=>{clearInterval(timer);timer=null;step();};
$('compare').onclick=()=>{const values=['BFS','DFS','A*'].map(a=>[a,G.solve(a,start.value,goal.value,edges)]);const t=document.createElement('div');t.className='table-wrap';const rows=values.map(([a,r])=>`<tr><td>${a}</td><td>${r.found?r.path.join(' → '):'Tidak ada'}</td><td>${r.cost??'—'}</td><td>${r.visited.length}</td></tr>`).join('');t.innerHTML=`<table><thead><tr><th>Algoritma</th><th>Rute</th><th>Biaya</th><th>Kunjungan</th></tr></thead><tbody>${rows}</tbody></table>`;$('comparison').replaceChildren(t);};
for(const control of [start,goal,algo])control.onchange=clearRun;
$('reset').onclick=()=>{edges=G.fresh();start.value='P';goal.value='D';algo.value='BFS';source='Skenario awal';$('story').textContent='Warga bergotong royong mengirim bantuan dari Posko ke Dusun B. Temukan jalur yang sesuai.';renderRoads();clearRun();};
function applyScenario(v,label){edges=v.edges;start.value=v.start;goal.value=v.goal;source=label;$('story').textContent=v.story;renderRoads();clearRun();}
$('manual').onclick=()=>{if(busy)return;applyScenario(G.validScenario({story:'Warga bermusyawarah untuk mengirim bibit pohon dari Balai Desa ke Dusun C. Jalan melalui Pasar dari Posko ditutup karena kerja bakti.',start:'B',goal:'C',weights:[4,8,5,6,7,3,4,2],closed:[1]}),'Latihan manual');$('aiStatus').textContent='Latihan manual dimuat (bukan GenAI).';};
$('generate').onclick=async()=>{
 if(busy)return;
 busy=true;$('generate').disabled=true;$('manual').disabled=true;
 let timeout;
 try{
  let raw,label;
  $('aiStatus').textContent='Menghasilkan skenario baru…';
  if(window.AI_ENDPOINT){
   const url=new URL(window.AI_ENDPOINT);
   if(url.protocol!=='https:')throw Error('Endpoint harus HTTPS.');
   const response=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({nonce:crypto.randomUUID()}),signal:AbortSignal.timeout(60000)});
   if(!response.ok)throw Error('Layanan AI tidak tersedia ('+response.status+').');
   raw=(await response.json()).scenario;label='GenAI · Workers AI';
  }else{
   if(!window.puter?.ai?.chat)throw Error('Puter.js belum dimuat. Periksa internet lalu muat ulang halaman.');
   $('aiStatus').textContent='Menghubungi Puter AI. Izinkan pop-up dan masuk jika diminta.';
   const request=window.puter.ai.chat(G.prompt+' Variasi unik: '+Math.random().toString(36).slice(2),{normalize:true});
   const reply=await Promise.race([request,new Promise((_,reject)=>{timeout=setTimeout(()=>reject(Error('Waktu tunggu AI habis. Periksa pop-up atau masuk ke Puter, lalu coba lagi.')),120000);})]);
   if(reply?.success===false)throw Error(reply.error?.message||'Puter AI tidak tersedia.');
   const content=reply?.message?.content;
   raw=typeof content==='string'?content:Array.isArray(content)?content.map(part=>typeof part==='string'?part:part.text||'').join(''):typeof reply==='string'?reply:'';
   if(!raw.trim())throw Error('Respons AI kosong. Coba lagi.');
   label='GenAI · Puter AI';
  }
  const v=typeof raw==='string'?G.parseScenario(raw):G.validScenario(raw);
  applyScenario(v,label);
  $('aiStatus').textContent='Misi AI berhasil dibuat: '+v.story+' Buka simulator untuk mengerjakan misi.';
 }catch(e){
  const message=e?.message||e?.error?.message||(typeof e==='string'?e:'Periksa koneksi atau akun Puter.');
  $('aiStatus').textContent='GenAI belum berhasil: '+message+' Latihan manual tetap tersedia.';
 }finally{
  clearTimeout(timeout);busy=false;$('generate').disabled=false;$('manual').disabled=false;
 }
};
$('quiz').onsubmit=e=>{e.preventDefault();const f=new FormData(e.target),keys={q1:'A*',q2:'sisi',q3:'hitung'};const total=Object.keys(keys).filter(k=>f.get(k)===keys[k]).length;$('quizResult').textContent=`Skor ${total}/3. ${total===3?'Bagus! Ketiga konsep dipahami.':'Pelajari kembali: A* memakai g+h, BFS meminimalkan sisi, dan perubahan jalan mengharuskan perhitungan ulang.'}`;try{localStorage.setItem('aiquest-reflection',$('reflection').value);}catch{}};
$('narrate').onclick=()=>{if(!('speechSynthesis'in window)){ $('narrate').textContent='Audio tidak didukung';return;}if(speechSynthesis.speaking){speechSynthesis.cancel();return;}const u=new SpeechSynthesisUtterance('Selamat datang di AI Quest Desa Cerdas. Warga desa membutuhkan bantuanmu untuk menentukan rute distribusi. Pilih algoritma, atur jalan, dan bandingkan biaya perjalanan.');u.lang='id-ID';u.rate=.9;speechSynthesis.speak(u);};
restore();renderRoads();clearRun();try{$('reflection').value=localStorage.getItem('aiquest-reflection')||'';}catch{}
