/* Shared deterministic graph; coordinates and weights are fictional. */
(function(root){
const nodes=[{id:'P',name:'Posko',x:85,y:255},{id:'B',name:'Balai Desa',x:220,y:135},{id:'A',name:'Dusun A',x:405,y:65},{id:'M',name:'Pasar',x:365,y:255},{id:'D',name:'Dusun B',x:570,y:165},{id:'C',name:'Dusun C',x:555,y:315}];
const base=[['P','B',4],['P','M',8],['B','A',5],['B','M',2],['A','D',7],['M','D',3],['M','C',5],['D','C',2]].map(([a,b,w],i)=>({id:i,a,b,w,closed:false}));
const fresh=()=>base.map(e=>({...e}));
const node=id=>nodes.find(n=>n.id===id);
function solve(algorithm,start,goal,edges){
 if(!node(start)||!node(goal))throw Error('Titik tidak valid');
 if(!['BFS','DFS','A*','UCS'].includes(algorithm))throw Error('Algoritma tidak valid');
 const adj=id=>edges.filter(e=>!e.closed&&(e.a===id||e.b===id)).map(e=>({id:e.a===id?e.b:e.a,w:e.w})).sort((a,b)=>a.id.localeCompare(b.id));
 // Admissible and consistent heuristic after weight edits: minimum cost / Euclidean distance.
 const dist=(a,b)=>Math.hypot(node(a).x-node(b).x,node(a).y-node(b).y);
 const ratio=edges.filter(e=>!e.closed).reduce((m,e)=>Math.min(m,e.w/dist(e.a,e.b)),Infinity);
 const h=id=>algorithm==='A*'&&Number.isFinite(ratio)?ratio*dist(id,goal):0;
 const weighted=algorithm==='A*'||algorithm==='UCS';
 let frontier=[{id:start,path:[start],cost:0}],seen=new Set([start]),best={[start]:0},visited=[],steps=[];
 while(frontier.length){
  if(weighted)frontier.sort((a,b)=>(a.cost+h(a.id))-(b.cost+h(b.id))||a.id.localeCompare(b.id));
  const cur=algorithm==='DFS'?frontier.pop():frontier.shift();
  if(weighted&&cur.cost!==best[cur.id])continue;
  visited.push(cur.id);
  if(cur.id===goal){steps.push({id:cur.id,frontier:frontier.map(x=>x.id),path:cur.path,cost:cur.cost});return{found:true,path:cur.path,cost:cur.cost,visited,steps};}
  let neighbors=adj(cur.id);if(algorithm==='DFS')neighbors.reverse();
  for(const n of neighbors){const cost=cur.cost+n.w;if(weighted?cost<(best[n.id]??Infinity):!seen.has(n.id)){seen.add(n.id);best[n.id]=cost;frontier.push({id:n.id,path:[...cur.path,n.id],cost});}}
  steps.push({id:cur.id,frontier:frontier.map(x=>x.id),path:cur.path,cost:cur.cost});
 }
 return{found:false,path:[],cost:null,visited,steps};
}
function validScenario(v){
 if(!v||typeof v.story!=='string'||v.story.trim().length<12||v.story.length>360||!node(v.start)||!node(v.goal)||v.start===v.goal||!Array.isArray(v.weights)||v.weights.length!==base.length||!v.weights.every(w=>Number.isInteger(w)&&w>=1&&w<=20)||!Array.isArray(v.closed)||v.closed.length>2||!v.closed.every(i=>Number.isInteger(i)&&i>=0&&i<base.length)||new Set(v.closed).size!==v.closed.length)throw Error('Format skenario AI tidak valid. Coba kembali.');
 const edges=fresh().map((e,i)=>({...e,w:v.weights[i],closed:v.closed.includes(i)}));
 if(!solve('BFS',v.start,v.goal,edges).found)throw Error('Skenario AI tidak memiliki rute. Coba kembali.');
 return {story:v.story.trim(),start:v.start,goal:v.goal,edges};
}
function parseScenario(raw){const s=String(raw).trim().replace(/^```(?:json)?\s*/i,'').replace(/\s*```$/,'');return validScenario(JSON.parse(s));}
const prompt='Buat SATU skenario latihan algoritma pencarian rute untuk mahasiswa Informatika. Desa fiktif di Jombang, konteks gotong royong distribusi bantuan atau kerja bakti. Output HANYA JSON valid, tanpa markdown: {"story":"deskripsi misi dalam bahasa Indonesia 1-2 kalimat, maksimal 280 karakter","start":"P","goal":"D","weights":[4,8,5,2,7,3,5,2],"closed":[1]}. Node P Posko, B Balai Desa, A Dusun A, M Pasar, D Dusun B, C Dusun C. Pilih start dan goal berbeda dari daftar node. Delapan bobot bilangan bulat 1-20 sesuai urutan jalan P-B,P-M,B-A,B-M,A-D,M-D,M-C,D-C. closed berisi nol hingga dua indeks jalan 0-7. Pastikan masih ada rute. Variasikan misi, titik, bobot dan hambatan. Jangan memberikan jawaban algoritma.';
const api={nodes,base,fresh,node,solve,validScenario,parseScenario,prompt};if(typeof module!=='undefined')module.exports=api;else root.Graph=api;
})(globalThis);
