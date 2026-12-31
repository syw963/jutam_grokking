// HTML 캔버스를 프레임마다 그려 MP4로 만든다. 사용: node render.mjs <html> <출력 mp4|jpg> [초] [run 번호] [u 하나만]
import {spawn} from 'node:child_process';import {mkdtempSync,writeFileSync,rmSync} from 'node:fs';import {tmpdir} from 'node:os';import {pathToFileURL} from 'node:url';
const [,,html,out,sec='26',run='0',only]=process.argv,FPS=30,HOLD=3,prof=mkdtempSync(tmpdir()+'/cr-');
const ch=spawn('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',['--headless=new','--remote-debugging-port=0','--user-data-dir='+prof,'--no-first-run','about:blank']);
const ws=await new Promise(r=>ch.stderr.on('data',d=>{const m=/ws:\/\/\S+/.exec(d);m&&r(m[0])}));
const port=new URL(ws).port,url=pathToFileURL(html).href+'#still';
const tab=await(await fetch(`http://127.0.0.1:${port}/json/new?${encodeURIComponent(url)}`,{method:'PUT'})).json();
const s=new WebSocket(tab.webSocketDebuggerUrl);await new Promise(r=>s.onopen=r);let id=0;const w={};s.onmessage=e=>{const m=JSON.parse(e.data);w[m.id]?.(m.result)};
const ev=x=>new Promise(r=>{w[++id]=r;s.send(JSON.stringify({id,method:'Runtime.evaluate',params:{expression:x,awaitPromise:true}}))});
while((await ev("typeof window.pick")).result.value!=='function')await new Promise(r=>setTimeout(r,200));
await ev(`pick(${run})`);const shot=async u=>Buffer.from((await ev(`draw(${u});document.getElementById('cv').toDataURL('image/jpeg',.95).slice(23)`)).result.value,'base64');
if(only!==undefined)writeFileSync(out,await shot(only));
else{const ff=spawn('ffmpeg',['-y','-loglevel','error','-f','image2pipe','-framerate',FPS,'-c:v','mjpeg','-i','-','-c:v','libx264','-crf','17','-preset','medium','-pix_fmt','yuv420p','-movflags','+faststart',out],{stdio:['pipe','inherit','inherit']});
 const n=sec*FPS;let b;for(let i=0;i<=n;i++){b=await shot(i/n);if(!ff.stdin.write(b))await new Promise(r=>ff.stdin.once('drain',r))}
 for(let i=0;i<HOLD*FPS;i++)if(!ff.stdin.write(b))await new Promise(r=>ff.stdin.once('drain',r));
 ff.stdin.end();await new Promise(r=>ff.on('close',r))}
ch.kill();await new Promise(r=>setTimeout(r,500));rmSync(prof,{recursive:true,force:true});process.exit(0);
