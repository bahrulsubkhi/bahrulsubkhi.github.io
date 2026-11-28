const assert=require('node:assert/strict');
const vm=require('node:vm'),fs=require('node:fs'),path=require('node:path');
const root=path.resolve(__dirname,'..');
function el(){return {value:'',textContent:'',disabled:false,children:[],append(...x){this.children.push(...x)},replaceChildren(...x){this.children=x},setAttribute(){},addEventListener(){},querySelectorAll(){return this.children}}}
const ids=new Map(),get=id=>{if(!ids.has(id))ids.set(id,el());return ids.get(id)};
get('metrics').children=[el(),el(),el()];get('algo').value='BFS';
const storage=new Map();
const ctx={document:{getElementById:get,createElement:el},localStorage:{setItem:(k,v)=>storage.set(k,v),getItem:k=>storage.get(k)||null},setTimeout,clearTimeout,setInterval,clearInterval,URL,AbortSignal,crypto:require('node:crypto').webcrypto};
ctx.window=ctx;vm.createContext(ctx);
for(const f of ['graph.js','config.js','app.js'])vm.runInContext(fs.readFileSync(path.join(root,f),'utf8'),ctx,{filename:f});
(async()=>{
 let calls=0;
 const scenario={story:'Warga bergotong royong mengirim bibit ke Dusun A.',start:'M',goal:'A',weights:[4,8,5,2,7,3,5,2],closed:[0]};
 ctx.puter={ai:{chat:async(prompt,opts)=>{calls++;assert.match(prompt,/Variasi unik/);assert.equal(opts.normalize,true);return {message:{content:JSON.stringify(scenario)}}}}};
 await get('generate').onclick();assert.equal(calls,1);assert.equal(get('sourceBadge').textContent,'GenAI · Puter AI');assert.equal(get('start').value,'M');assert.equal(get('goal').value,'A');assert.equal(JSON.parse(storage.get('aiquest-v1')).edges[0].closed,true);assert.equal(get('generate').disabled,false);
 ctx.puter.ai.chat=async()=>({message:{content:'invalid'}});await get('generate').onclick();assert.match(get('aiStatus').textContent,/GenAI belum berhasil/);assert.equal(get('start').value,'M');
 ctx.puter.ai.chat=async()=>{throw Error('Login cancelled')};await get('generate').onclick();assert.match(get('aiStatus').textContent,/Login cancelled/);assert.equal(get('manual').disabled,false);
 delete ctx.puter;await get('generate').onclick();assert.match(get('aiStatus').textContent,/Puter.js belum dimuat/);
 get('manual').onclick();assert.equal(get('sourceBadge').textContent,'Latihan manual');
 for(const f of ['index.html','ar.html'])assert.match(fs.readFileSync(path.join(root,f),'utf8'),/href="marker.html"/);
 const marker=fs.readFileSync(path.join(root,'marker.html'),'utf8');assert.match(marker,/src="marker.png"/);assert.match(marker,/window.print\(\)/);assert.match(marker,/download=/);assert.ok(fs.statSync(path.join(root,'marker.png')).size>0);
 console.log('PASS: Puter mock valid/invalid/error/missing SDK, manual fallback, marker links and controls');
})().catch(e=>{console.error(e);process.exitCode=1});