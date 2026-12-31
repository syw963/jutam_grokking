// 일반화의 순간: 외운 뒤 한참 지나 처음 보는 문제를 맞히는 순간. 데이터는 예제 768개로 학습한 실제 기록(_work/build_board.py)
// → 외우는 데까지 재생하고 멈춤, → 나머지 재생, → 다음 슬라이드. 재생 중에 누르면 그 구간 끝으로 간다
(()=>{const D=window.GROK_DATA,$=i=>document.getElementById(i),fmt=v=>Math.round(v).toLocaleString('ko-KR');
const END=D.step.at(-1),STOP=[0,D.fit+25,END],W=930,X0=90,X1=905,Y0=40,Y1=470,X=s=>X0+(X1-X0)*s/END,Y=v=>Y1-(Y1-Y0)*v;
// 재생 시간표: [초, step]. 변화가 없는 구간은 빨리, 정답이 바뀌는 구간은 천천히 지나간다
const T=[[[0,0],[2.5,STOP[1]]],[[0,STOP[1]],[4.5,D.gen-2600],[9.5,D.gen+400],[10.7,END]]];
const path=A=>'M'+D.step.map((s,i)=>X(s).toFixed(1)+' '+Y(A[i]).toFixed(1)).join('L');
$('board').innerHTML='<i></i>'.repeat(240);const cells=[...$('board').children];
$('gsvg').innerHTML=`<clipPath id="gc"><rect id="gr" x="0" y="0" height="560" width="0"/></clipPath>`
 +[0,.5,1].map(v=>`<path d="M${X0} ${Y(v)}H${X1}" stroke="#d8d8dc" stroke-width="2"/><text x="${X0-14}" y="${Y(v)+10}" text-anchor="end">${v*100}%</text>`).join('')
 +[0,10000,20000].map(v=>`<text x="${X(v)}" y="${Y1+42}" text-anchor="middle">${fmt(v)}</text>`).join('')+`<text x="${X1}" y="${Y1+84}" text-anchor="end">학습 횟수 (step)</text>`
 +`<g clip-path="url(#gc)" fill="none" stroke-linejoin="round"><path d="${path(D.train)}" stroke="var(--train)" stroke-width="7"/><path d="${path(D.test)}" stroke="var(--test)" stroke-width="7"/></g>`
 +`<g id="gd"><path d="M${X(D.fit)} 375H${X(D.gen)}" stroke="var(--ink)" stroke-width="3"/><path d="M${X(D.fit)} 363v24M${X(D.gen)} 363v24" stroke="var(--ink)" stroke-width="3"/><text class="b" x="${(X(D.fit)+X(D.gen))/2}" y="350" text-anchor="middle">외운 뒤 ${fmt(D.gen-D.fit)} step</text></g>`;
let k=0,s=0,t=0,play=false,on=false,last=0;
function draw(){let i=D.step.findIndex(v=>v>s);i=i<0?D.step.length-1:Math.max(0,i-1);
 $('gr').setAttribute('width',s?X(s)+3:0);$('gd').style.opacity=+(s>=D.gen);$('gtr').textContent=Math.floor(D.train[i]*100)+'%';$('gte').textContent=Math.floor(D.test[i]*100)+'%';$('gst').textContent=fmt(s);
 const b=D.ok[D.idx[i]];cells.forEach((e,j)=>e.classList.toggle('ok',(parseInt(b[j>>2],16)>>(3-j%4)&1)===1))}
function frame(n){if(!on)return;const dt=Math.min(.05,(n-last)/1000);last=n;
 if(play){t+=dt;const q=T[k-1],j=q.findIndex(e=>e[0]>t);if(j<0){s=STOP[k];play=false}else{const[a,b]=[q[j-1],q[j]];s=a[1]+(b[1]-a[1])*(t-a[0])/(b[0]-a[0])}draw()}
 requestAnimationFrame(frame)}
const hold=i=>{k=i;s=STOP[i];play=false;draw()};
window.GROK={
 enter(end){hold(end?2:0);if(!on){on=true;last=performance.now();requestAnimationFrame(frame)}},
 leave(){on=false},
 next(){if(play){hold(k);return true}if(k===2)return false;k++;t=0;play=true;return true},
 prev(){if(!k)return false;hold(k-1);return true}};
})();
