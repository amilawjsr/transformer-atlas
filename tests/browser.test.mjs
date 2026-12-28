import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {mkdtemp,rm,readFile,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join,resolve,extname} from 'node:path';
import {createServer} from 'node:http';
const chrome='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const profile=await mkdtemp(join(tmpdir(),'atlas-chrome-'));
const types={'.html':'text/html','.mjs':'text/javascript','.css':'text/css'};
const server=createServer(async(req,res)=>{try{let p=req.url==='/'?'index.html':req.url.slice(1);if(p.includes('..'))throw Error();res.setHeader('Content-Type',types[extname(p)]||'text/plain');res.end(await readFile(resolve(p)))}catch{res.statusCode=404;res.end('not found')}});
await new Promise(r=>server.listen(0,'127.0.0.1',r));
const base='http://127.0.0.1:'+server.address().port;
const child=spawn(chrome,['--headless=new','--disable-gpu','--remote-debugging-port=0','--user-data-dir='+profile,'--no-first-run','--disable-background-networking','about:blank'],{stdio:'ignore'});
let ws;
try{
 let port;for(let i=0;i<80;i++){try{port=(await readFile(join(profile,'DevToolsActivePort'),'utf8')).split('\n')[0];break}catch{await new Promise(r=>setTimeout(r,100))}}
 assert.ok(port,'Chrome started');
 const tab=(await (await fetch('http://127.0.0.1:'+port+'/json/list')).json()).find(x=>x.type==='page');ws=new WebSocket(tab.webSocketDebuggerUrl);
 await new Promise((resolve,reject)=>{ws.onopen=resolve;ws.onerror=reject});
 let seq=0;const pending=new Map(),errs=[];ws.onmessage=e=>{let a=JSON.parse(e.data);if(a.id){const p=pending.get(a.id);if(p){pending.delete(a.id);a.error?p.reject(Error(JSON.stringify(a.error))):p.resolve(a.result)}}else if(a.method==='Runtime.exceptionThrown')errs.push(a.params.exceptionDetails.text)};
 const call=(method,params={})=>new Promise((resolve,reject)=>{let id=++seq;pending.set(id,{resolve,reject});ws.send(JSON.stringify({id,method,params}))});
 const ev=async expression=>{let r=await call('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});if(r.exceptionDetails)throw Error(JSON.stringify(r.exceptionDetails));return r.result?.value};
 await call('Page.enable');await call('Runtime.enable');await call('Emulation.setDeviceMetricsOverride',{width:1440,height:1000,deviceScaleFactor:1,mobile:false});await call('Page.navigate',{url:base});
 for(let i=0;i<100;i++){if(await ev('document.querySelectorAll(".chapter").length===20'))break;await new Promise(r=>setTimeout(r,80))}
 assert.equal(await ev('document.querySelectorAll(".chapter").length'),20);
 await call('Page.captureScreenshot',{format:'png'}).then(x=>writeFile('/tmp/transformer-atlas-desktop.png',Buffer.from(x.data,'base64')));
 for(let i=0;i<20;i++){await ev('document.querySelector(\'[data-step="'+i+'"]\').click()');assert.ok(await ev('document.querySelector("#visual").innerText.length>20'),'chapter '+i)}
 await ev('document.querySelector(\'[data-step="6"]\').click()');assert.equal(await ev('document.querySelectorAll(".matrixBox").length'),2);
 await ev('document.querySelector("#prompt").value="hello world";document.querySelector("#apply").click()');assert.equal(await ev('document.querySelectorAll(".token").length'),2);
 await ev('document.querySelector("#layer").value="2";document.querySelector("#layer").dispatchEvent(new Event("change"));document.querySelector("#head").value="1";document.querySelector("#head").dispatchEvent(new Event("change"))');
 await ev('document.querySelector(\'[data-step="12"]\').click();document.querySelector("[data-pick]").click()');assert.equal(await ev('document.querySelectorAll(".token").length'),3);
 await ev('document.querySelector(\'[data-step="14"]\').click();document.querySelector("#kvT").value="4096";document.querySelector("#kvT").dispatchEvent(new Event("change"))');assert.ok(await ev('document.querySelector("#visual").innerText.includes("4096")'));
 await ev('document.querySelector("#sourceBtn").click()');assert.ok(await ev('document.querySelector("#sources").open'));await ev('document.querySelector("#closeSources").click()');
 await call('Emulation.setDeviceMetricsOverride',{width:390,height:844,deviceScaleFactor:1,mobile:true});await ev('document.querySelector(\'[data-step="0"]\').click();window.scrollTo(0,0)');
 assert.ok(await ev('document.documentElement.scrollWidth <= window.innerWidth + 2'),'mobile horizontal overflow');
 await call('Page.captureScreenshot',{format:'png'}).then(x=>writeFile('/tmp/transformer-atlas-mobile.png',Buffer.from(x.data,'base64')));
 assert.deepEqual(errs,[]);console.log('PASS: all 20 chapters, prompt, layer/head selection, generation, cache slider, source dialog, desktop/mobile layout, no JS exceptions.');
}finally{ws?.close();child.kill('SIGTERM');server.close();await new Promise(r=>setTimeout(r,250));await rm(profile,{recursive:true,force:true}).catch(()=>{})}
