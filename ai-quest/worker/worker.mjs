// Optional Cloudflare Worker. The public frontend does not contain secrets.
const origin='https://bahrulsubkhi.github.io';
const prompt='Buat satu skenario pembelajaran pencarian rute untuk mahasiswa Informatika. Desa fiktif di Jombang; gotong royong distribusi bantuan atau kerja bakti. Keluaran HANYA JSON valid tanpa markdown: {"story":"misi bahasa Indonesia 1-2 kalimat, maksimal 280 karakter","start":"P","goal":"D","weights":[4,8,5,2,7,3,5,2],"closed":[1]}. Node P Posko, B Balai Desa, A Dusun A, M Pasar, D Dusun B, C Dusun C. start dan goal berbeda. weights delapan bilangan bulat 1-20, urutan P-B,P-M,B-A,B-M,A-D,M-D,M-C,D-C. closed nol hingga dua indeks unik 0-7. Pastikan rute masih tersedia. Variasikan misi, titik, bobot, hambatan. Jangan beri jawaban algoritma.';
export default {async fetch(request,env){
 const o=request.headers.get('Origin'),allowed=o===origin||o==='http://localhost:8000'||o==='http://127.0.0.1:8000';
 const headers={'Content-Type':'application/json','Vary':'Origin','Cache-Control':'no-store',...(allowed?{'Access-Control-Allow-Origin':o,'Access-Control-Allow-Methods':'POST, OPTIONS','Access-Control-Allow-Headers':'Content-Type'}:{})};
 const json=(body,status=200)=>new Response(JSON.stringify(body),{status,headers});
 if(!allowed)return json({error:'Origin tidak diizinkan'},403);
 if(request.method==='OPTIONS')return new Response(null,{status:204,headers});
 if(request.method!=='POST')return json({error:'Gunakan POST'},405);
 try{if(!env.RATE_LIMITER)return json({error:'Rate limit binding belum disetel'},503);const {success}=await env.RATE_LIMITER.limit({key:request.headers.get('CF-Connecting-IP')||'unknown'});if(!success)return json({error:'Terlalu banyak permintaan'},429);
 const result=await env.AI.run('@cf/meta/llama-3.1-8b-instruct',{messages:[{role:'system',content:'Anda menghasilkan JSON valid saja.'},{role:'user',content:prompt+' Variasi unik '+crypto.randomUUID()}],max_tokens:350,temperature:0.8});
 const raw=typeof result.response==='string'?result.response:JSON.stringify(result.response);if(!raw)return json({error:'Model tidak memberikan respons'},502);return json({scenario:raw});
 }catch{return json({error:'Inferensi gagal'},502);}
}};
