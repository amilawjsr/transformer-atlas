import assert from 'node:assert/strict';
import {tokenize,forward,distribution,softmax,kvBytes,VOCAB,LAYERS,D,H,rope} from '../model.mjs';
const t=tokenize('the cat sat on a mat'),r=forward(t);
assert.equal(r.layers.length,LAYERS);assert.equal(r.embed.length,6);assert.equal(r.embed[0].length,D);
for(const l of r.layers)for(let h=0;h<H;h++)for(let i=0;i<t.length;i++){
 const a=l.att[h][i];assert.ok(Math.abs(a.reduce((s,p)=>s+p,0)-1)<1e-12);for(let j=i+1;j<t.length;j++)assert.equal(a[j],0);
}
const changed=forward(tokenize('the cat sat on a dog'));
for(let l=0;l<LAYERS;l++)assert.deepEqual(r.layers[l].output.slice(0,5),changed.layers[l].output.slice(0,5));
for(const l of r.layers) for(let i=0;i<t.length;i++) for(let d=0;d<D;d++){assert.equal(l.res1[i][d],l.input[i][d]+l.projected[i][d]);assert.equal(l.output[i][d],l.res1[i][d]+l.ff[i][d]);}
const dist=distribution(r.logits.at(-1),0.5,6);assert.equal(dist.length,6);assert.ok(Math.abs(dist.reduce((s,p)=>s+p.p,0)-1)<1e-12);
assert.equal(kvBytes(2048,32,8,128,2),268435456);assert.ok(Math.abs(Math.hypot(...rope([3,4],8))-5)<1e-10);
assert.equal(tokenize('unknownpiece')[0].id,0);assert.equal(r.logits[0].length,VOCAB.length);
assert.ok(softmax([1,-Infinity])[1]===0);console.log('PASS: causal masking, probability normalization, future-token invariance, residuals, RoPE norm, vocabulary and KV memory.');
