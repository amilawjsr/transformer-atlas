// Small, deterministic, untrained decoder-only model for teaching tensor operations.
// All arithmetic is real; weights are seeded illustrative values, not frontier weights.
export const VOCAB=['<unk>','<eos>','the','cat','sat','on','a','mat','network','is','fast','AI','learns','from','data','I','like','to','read','books','and','build','systems','good','morning','world','hello','what','why','?','.','!','one','two','three','token','model','predicts','next','word','dog','runs','in','park','can','reason','about','numbers','compute','answer','blue','sky','looks','bright'];
export const D=4, H=2, DH=2, F=8, LAYERS=3;
export const tokenize=(s)=> (s.match(/[\p{L}\p{N}]+|[^\s\p{L}\p{N}]/gu)||['<unk>']).slice(0,12).map(t=>({text:t,id:Math.max(0,VOCAB.findIndex(v=>v.toLowerCase()===t.toLowerCase()))}));
export function softmax(a,temp=1){const z=a.map(x=>x/temp),m=Math.max(...z),e=z.map(x=>Math.exp(x-m)),s=e.reduce((a,b)=>a+b,0);return e.map(x=>x/s)}
export const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
export const add=(a,b)=>a.map((v,i)=>v+b[i]);
export const rmsNorm=x=>{let v=Math.sqrt(x.reduce((s,t)=>s+t*t,0)/x.length+1e-6);return x.map(a=>a/v)};
export function mm(x,W){return W[0].map((_,j)=>x.reduce((s,v,i)=>s+v*W[i][j],0))}
export function rope(x,pos){let r=[];for(let i=0;i<x.length;i+=2){const a=pos/Math.pow(10000,i/x.length),c=Math.cos(a),s=Math.sin(a);r.push(x[i]*c-x[i+1]*s,x[i]*s+x[i+1]*c)}return r}
const rand=(seed)=>()=>{seed=(seed*1664525+1013904223)>>>0;return seed/4294967296};
const rng=rand(42017);
const matrix=(m,n,scale=.85)=>Array.from({length:m},()=>Array.from({length:n},()=> (rng()*2-1)*scale));
const E=matrix(VOCAB.length,D), OUT=matrix(D,VOCAB.length);
const W=Array.from({length:LAYERS},()=>({q:matrix(D,D),k:matrix(D,D),v:matrix(D,D),o:matrix(D,D),g:matrix(D,F),u:matrix(D,F),d:matrix(F,D)}));
const split=v=>Array.from({length:H},(_,h)=>v.slice(h*DH,(h+1)*DH));
const silu=x=>x/(1+Math.exp(-x));
export function forward(tokens){let x=tokens.map(t=>E[t.id]);const embed=x.map(v=>v.slice()),layers=[];
for(const w of W){
 const input=x.map(v=>v.slice()),norm=input.map(rmsNorm);
 const q0=norm.map(v=>split(mm(v,w.q))),k0=norm.map(v=>split(mm(v,w.k))),v=norm.map(a=>split(mm(a,w.v)));
 const q=q0.map((a,i)=>a.map(b=>rope(b,i))),k=k0.map((a,i)=>a.map(b=>rope(b,i)));
 const scores=Array.from({length:H},(_,h)=>q.map((a,i)=>k.map((b,j)=>j<=i?dot(a[h],b[h])/Math.sqrt(DH):-Infinity)));
 const att=scores.map(m=>m.map(a=>softmax(a)));
 const heads=x.map((_,i)=>Array.from({length:H},(_,h)=>Array.from({length:DH},(_,d)=>att[h][i].reduce((s,p,j)=>s+p*v[j][h][d],0))));
 const concat=heads.map(a=>a.flat()), projected=concat.map(a=>mm(a,w.o)),res1=input.map((a,i)=>add(a,projected[i]));
 const norm2=res1.map(rmsNorm),gate=norm2.map(a=>mm(a,w.g)),up=norm2.map(a=>mm(a,w.u)),hidden=gate.map((a,i)=>a.map((z,j)=>silu(z)*up[i][j])),ff=hidden.map(a=>mm(a,w.d));
 x=res1.map((a,i)=>add(a,ff[i]));layers.push({input,norm,q0,k0,q,k,v,scores,att,heads,concat,projected,res1,norm2,gate,up,hidden,ff,output:x});
}
const final=x.map(rmsNorm),logits=final.map(a=>mm(a,OUT));return {embed,layers,final,logits};
}
export function distribution(logits,temp=1,k=VOCAB.length){const ranked=logits.map((v,id)=>({id,v})).sort((a,b)=>b.v-a.v).slice(0,k),p=softmax(ranked.map(a=>a.v),temp);return ranked.map((a,i)=>({...a,p:p[i],token:VOCAB[a.id]}))}
export function sample(dist,r=Math.random()){let s=0;return dist.find(a=>(s+=a.p)>=r)||dist.at(-1)}
export const kvBytes=(tokens,layers,kvheads,headDim,bytes)=>2*tokens*layers*kvheads*headDim*bytes;
