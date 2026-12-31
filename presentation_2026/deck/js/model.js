// 직접 만들어 학습시킨 모델: 부품이 차례로 조립되고, 예제 하나를 넣어 처음 답을 보고, 학습하며 답이 맞아 가는 장면
// 답·정답률·연결(attention) 굵기는 모두 실제 기록이고 약한 연결(0.12 미만)은 보기 쉽게 학습 중에 서서히 지운다(js/model-data.js, _work/train_first.py). 움직이는 점은 계산과 수정의 방향만 나타낸다
(()=>{const D=window.MODEL_DATA,cv=document.getElementById('mdl'),c=cv.getContext('2d'),cap=document.getElementById('mcap'),F='"IBM Plex Sans KR","Apple SD Gothic Neo","Noto Sans KR","Malgun Gothic",sans-serif';
const INK='#1d1d1f',MUT='#6e6e73',BLUE='#0066cc',OR='#c2410c',OK='#2a9348',END=240,fmt=v=>v.toLocaleString('ko-KR'),cl=(x,a=0,b=1)=>Math.max(a,Math.min(b,x)),ez=u=>u*u*(3-2*u);
const XI=70,L=[[140,430,500],[590,890,960]],XP=1110,XA=1270,XS=1420,Y=i=>108+i*60+(i>4?22:0); // 층마다 [연결 시작, 연결 끝, MLP]
const DUR=[4.2,2,10],P=fmt(D.params),TXT=[`값 ${P}개로 이루어진 작은 Transformer를 직접 만들었다`,'학습 전에는 아무 답이나 낸다',`틀린 만큼 값 ${P}개를 조금씩 고치기를 반복`,`${END}번 고치자 학습 예제 768개를 모두 맞혔다`];
let k=0,t=0,play=false,on=false,last=0,clock=0,said='';
const say=s=>{if(s!==said){said=s;cap.textContent=s}};
function tx(s,x,y,z,col=INK,w=400,al='center'){c.font=`${w} ${z}px ${F}`;c.fillStyle=col;c.textAlign=al;c.fillText(s,x,y)}
function box(x,y,w,h,r,f,st){c.beginPath();c.roundRect(x-w/2,y-h/2,w,h,r);c.fillStyle=f;c.fill();if(st){c.strokeStyle=st;c.lineWidth=2;c.stroke()}}
function draw(){
 const u=cl(t/DUR[k]),a=k?1:u,vis=i=>ez(cl((a-i*.13)/.2)),v=k<2?0:u;
 // 처음 60 step은 오차가 거의 그대로라 빨리 지나간다
 const s=Math.round(v<.2?v/.2*60:60+(v-.2)/.8*(END-60)),pred=D.pred[s],A=D.att[Math.round(s/5)];
 c.setTransform(2,0,0,2,0,0);c.clearRect(0,0,1740,800);
 c.globalAlpha=vis(0);tx('예제 하나',XI,50,30,MUT,600);
 for(let i=0;i<5;i++){box(XI,Y(i),96,52,12,'#fff');tx(D.x[i],XI,Y(i)+13,36,INK,700);box(XI,Y(i+5),96,52,12,'#e8e8ed');tx('답 '+(i+1),XI,Y(i+5)+10,28,MUT,600)}
 L.forEach(([x0,x1,xm],l)=>{const g=vis(1+l*2),m=vis(2+l*2);
  c.globalAlpha=g;box((x0+xm+40)/2,(Y(0)+Y(9))/2,xm+40-x0+20,636,24,'rgba(255,255,255,.55)');tx(`${l+1}층: 다른 칸 보기`,(x0+x1)/2,50,30,MUT,600);
  for(let i=0;i<10;i++)for(let j=0;j<10;j++){const w=A[l][i][j]/100;const weak=w<.12?1-cl(v*1.6):1;if(w<.02||!weak)continue;c.globalAlpha=weak*g*cl((w-.06)*3.2,.04,.95);c.strokeStyle=BLUE;c.lineWidth=1.5+9*w;c.beginPath();c.moveTo(x0,Y(j));c.lineTo(x0+(x1-x0)*g,Y(i));c.stroke()}
  c.globalAlpha=g;for(let i=0;i<10;i++){c.fillStyle=BLUE;c.beginPath();c.arc(x1,Y(i),8,0,7);c.fill()}
  c.globalAlpha=m;tx('계산',xm,50,30,MUT,600);for(let i=0;i<10;i++){c.strokeStyle='#b9cfe8';c.lineWidth=3;c.beginPath();c.moveTo(x1+8,Y(i));c.lineTo(xm-24,Y(i));c.stroke();box(xm,Y(i),48,44,10,'#bcd4f0')}});
 const o=vis(5);c.globalAlpha=o;tx('모델의 답',XP,Y(5)-52,30,MUT,600);tx('정답',XA,Y(5)-52,30,MUT,600);
 const shown=k?(k>1?1:cl((u-.55)/.2)):0;
 for(let i=0;i<5;i++){const y=Y(i+5),ok=pred[i]===D.y[i];c.globalAlpha=o;c.strokeStyle='#b9cfe8';c.lineWidth=3;c.beginPath();c.moveTo(1010,y);c.lineTo(XP-60,y);c.stroke();
  box(XP,y,104,54,12,'#fff','#d8d8dc');c.globalAlpha=o*shown;if(ok)box(XP,y,104,54,12,OK);tx(pred[i],XP,y+13,38,ok?'#fff':MUT,700);
  c.globalAlpha=o;box(XA,y,104,54,12,'#e8e8ed');tx(D.y[i],XA,y+13,38,INK,700)}
 // 계산은 왼쪽에서 오른쪽(파랑), 고치기는 오른쪽에서 왼쪽(주황)
 if(k&&play){const q=k===1?cl(u/.55):(clock*1.1)%1,back=k===2&&Math.floor(clock*1.1)%2,X=back?1050-q*930:120+q*930;c.globalAlpha=.9*Math.sin(Math.PI*cl(q,.02,.98));c.fillStyle=back?OR:BLUE;
  for(let i=0;i<10;i++){if(X>1000&&i<5)continue;c.beginPath();c.arc(X,Y(i),9,0,7);c.fill()}}
 const n=k?1:0;c.globalAlpha=n;[['고친 횟수',fmt(s),INK],['학습 예제 정답률',Math.floor(D.acc[s]*100)+'%',OR]].forEach(([h,b,col],i)=>{tx(h,XS,270+i*240,34,MUT,400,'left');tx(b,XS,356+i*240,84,col,700,'left')});
 c.globalAlpha=1;say(TXT[k===2&&u>=1?3:k])}
function frame(n){if(!on)return;const dt=Math.min(.05,(n-last)/1000);last=n;if(play){clock+=dt;t+=dt;if(t>=DUR[k]){t=DUR[k];play=false}draw()}requestAnimationFrame(frame)}
const hold=i=>{k=i;t=DUR[i];play=false;draw()},go=i=>{k=i;t=0;clock=0;play=true};
window.MODEL={
 enter(end){end?hold(2):go(0);draw();if(!on){on=true;last=performance.now();requestAnimationFrame(frame)}},
 leave(){on=false},
 next(){if(play){hold(k);return true}if(k===2)return false;go(k+1);return true},
 prev(){if(!k)return false;hold(k-1);return true}};
})();
