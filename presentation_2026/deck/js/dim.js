// 실험 장면(DIM): 조건을 하나씩 바꾸며 늘어나는 실험. 바로 다음인 법칙 장면(LAW): 그 실험에서 법칙의 점 9개가 모인다.
// p가 0~7이면 DIM, 7~8이면 LAW. 두 장면은 끊기지 않고 이어진다
(()=>{const D=window.DIM_DATA;
const CX={dim:document.getElementById('dim').getContext('2d'),law:document.getElementById('law').getContext('2d')};let c=CX.dim;const F='"IBM Plex Sans KR","Apple SD Gothic Neo","Noto Sans KR","Malgun Gothic",sans-serif';
const INK='#f1f4f8',MUT='#97a2b0',DIM='#566070';
const LV=['실험 한 번','시작값(seed) 바꾸기','예제 수 바꾸기','규칙 바꾸기','숫자 범위 바꾸기','규제 세기 바꾸기','모델 바꾸기','일부러 오답 넣기'];
const BASE=D.base,SIZE=D.size,PITCH=[1.18,1.18,1.18,14.6,14.6,18,156],AX=[0,1,2,0,2,1,0]; // 변인마다 어느 방향으로 늘어나는지
const cl=(x,a=0,b=1)=>Math.max(a,Math.min(b,x)),ez=u=>u<.5?4*u*u*u:1-(-2*u+2)**3/2,fmt=v=>Math.round(v).toLocaleString('ko-KR');
const mix=(a,b,t)=>a.map((v,i)=>v+(b[i]-v)*t),BL=[60,150,245],OR=[236,108,42];
const shade=(k,s)=>`rgb(${k.map(v=>Math.round(cl(v*s,0,255))).join()})`;
for(const q of D.cells){const k=q[8]>=.5?BL:OR;q.col=[shade(k,1.28),shade(k,.94),shade(k,.6)]}
function txt(s,x,y,z,col=INK,w=400,al='left'){c.font=`${w} ${z}px ${F}`;c.fillStyle=col;c.textAlign=al;c.fillText(s,x,y);return c.measureText(s).width}
let ck=0,fq=0,f1=0,f2=0; // LAW의 단계(ck): 0 법칙, 1 표가 4배일 때의 답, 2 법칙이 예측한 값, 3 실제 값. fq는 1단계, f1·f2는 2·3단계가 나타난 정도
let p=0,stop=7,play=true,last=0,clock=0,on=false;
const LX=C=>420+1080*Math.log(C/200)/Math.log(35),LY=v=>880-600*Math.log(v/150)/Math.log(20);
function draw(){
 const t=[...Array(7).keys()].map(k=>ez(cl((p-k)/.62))),L=cl(p-7),fade=1-cl(L/.3),r3=ez(cl((p-2)/.8));
 c.globalAlpha=1;c.fillStyle='#07090d';c.fillRect(0,0,1920,1080);
 const yaw=-.62*r3-.10*Math.sin(clock*.22)*r3,pit=.44*r3,cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pit),sp=Math.sin(pit);
 const rot=(x,y,z)=>{const a=x*cy+z*sy,b=-x*sy+z*cy;return[a,y*cp-b*sp,y*sp+b*cp]};
 const pos=q=>{const v=[0,0,0];for(let k=0;k<7;k++)v[AX[k]]+=(q[k]-BASE[k])*PITCH[k]*t[k];return[v[0],-v[1],v[2]]};
 // 실제로 실험한 상자들이 차지하는 범위를 화면에 맞춘다
 let x0=1e9,x1=-1e9,y0=1e9,y1=-1e9;for(const B of D.blocks)for(let i=0;i<8;i++){const v=pos([i&1?SIZE[0]-1:0,i&2?SIZE[1]-1:0,i&4?SIZE[2]-1:0,...B]),q=rot(v[0]+(i&1?.5:-.5),v[1]-(i&2?.5:-.5),v[2]+(i&4?.5:-.5));x0=Math.min(x0,q[0]);x1=Math.max(x1,q[0]);y0=Math.min(y0,q[1]);y1=Math.max(y1,q[1])}
 const S=Math.min(150,1720/(x1-x0),690/(y1-y0)),ox=960-S*(x0+x1)/2,oy=555-S*(y0+y1)/2,P=(x,y,z)=>{const q=rot(x,y,z);return[ox+S*q[0],oy+S*q[1],q[2]]};
 // 빈 상자(실험하지 않은 조합 포함)
 if(t[3]>0&&fade>0){const seen=new Set(D.blocks.map(String));
  for(const on of[0,1]){c.beginPath();
   for(let n=0;n<SIZE[3];n++)for(let w=0;w<SIZE[4];w++)for(let m=0;m<SIZE[5];m++)for(let o=0;o<SIZE[6];o++){
    if((n!=BASE[3]&&!t[3])||(w!=BASE[4]&&!t[4])||(m!=BASE[5]&&!t[5])||(o&&!t[6])||+seen.has([n,w,m,o].join())!==on)continue;
    const a=pos([0,0,0,n,w,m,o]),b=pos([SIZE[0]-1,SIZE[1]-1,SIZE[2]-1,n,w,m,o]),X=[a[0]-.6,b[0]+.6],Y=[a[1]+.6,b[1]-.6],Z=[a[2]-.6,b[2]+.6],q=[];
    for(let i=0;i<8;i++)q.push(P(X[i&1],Y[i>>1&1],Z[i>>2]));
    for(const[i,j]of[[0,1],[2,3],[4,5],[6,7],[0,2],[1,3],[4,6],[5,7],[0,4],[1,5],[2,6],[3,7]]){c.moveTo(q[i][0],q[i][1]);c.lineTo(q[j][0],q[j][1])}}
   c.globalAlpha=fade*t[3];c.strokeStyle=on?'rgba(150,185,230,.42)':'rgba(120,145,185,.13)';c.lineWidth=1;c.stroke()}}
 // 네모
 if(fade>0){const V=[],h=.5;for(const q of D.cells){const l=q[9],a=l?t[l-1]:1;if(a<=.001)continue;const v=pos(q);V.push([P(...v),q,cl(a*3)])}
  V.sort((a,b)=>b[0][2]-a[0][2]);
  const ax=[S*h*cy,S*h*sy*sp],ay=[0,S*h*cp],az=[S*h*sy,-S*h*cy*sp]; // 세 방향 반변의 화면 벡터
  const quad=(x,y,u,v)=>{c.beginPath();c.moveTo(x-u[0]-v[0],y-u[1]-v[1]);c.lineTo(x+u[0]-v[0],y+u[1]-v[1]);c.lineTo(x+u[0]+v[0],y+u[1]+v[1]);c.lineTo(x-u[0]+v[0],y-u[1]+v[1]);c.fill()};
  for(const[[x,y],q,a]of V){c.globalAlpha=a*fade;
   if(r3>.01){c.fillStyle=q.col[0];quad(x-ay[0],y-ay[1],ax,az);const g=sy<0?-1:1;c.fillStyle=q.col[2];quad(x+g*ax[0],y+g*ax[1],az,ay)}
   c.fillStyle=q.col[1];quad(x-az[0],y-az[1],ax,ay)}
  if('filter' in c){c.save();c.globalAlpha=.55*fade;c.globalCompositeOperation='lighter';c.filter=`blur(${p>3?9:16}px)`;c.drawImage(c.canvas,0,0);c.restore()} // 사파리는 canvas 흐림을 지원하지 않아 빛 번짐을 뺀다
 }
 if(L>0){const u=ez(cl((L-.12)/.45)),ln=ez(cl((L-.6)/.25)),g=cl((L-.45)/.15);
  c.globalAlpha=g;c.strokeStyle='#1d2430';c.lineWidth=2;for(const v of[200,500,1000,2000]){c.beginPath();c.moveTo(420,LY(v));c.lineTo(1500,LY(v));c.stroke();txt(fmt(v),400,LY(v)+10,28,MUT,400,'right')}
  for(const v of[300,1000,3000,6000])txt(fmt(v)+(v==6000?'칸':''),LX(v),925,28,MUT,400,'center');
  txt('덧셈표의 칸 수 (로그 눈금)',960,975,28,MUT,400,'center');c.save();c.translate(290,580);c.rotate(-Math.PI/2);txt('필요한 예제 수 (로그 눈금)',0,0,28,MUT,400,'center');c.restore();
  if(ln>0){const C=200*35**ln;c.globalAlpha=1;c.strokeStyle='#f1f4f8';c.lineWidth=4;c.beginPath();c.moveTo(LX(200),LY(2.82*200**.763));c.lineTo(LX(C),LY(2.82*C**.763));c.stroke()}
  D.law.forEach((q,i)=>{if(L>=1&&i&&D.law[i-1][7]===q[7])return;const s=P(...pos(q)),[C,b]=D.points[q[7]],e=ez(cl((L-.1-.12*((i*37%97)/97))/.42)),x=s[0]+(LX(C)-s[0])*e,y=s[1]+(LY(b)-s[1])*e-120*Math.sin(Math.PI*e),z=5+(13-5)*e;c.globalAlpha=(e<1?cl(L/.08)*.9:1)*(1-.72*f1);c.fillStyle=q[8]&&e<1?'#3c96f5':e<1?'#ec6c2a':'#3c96f5';c.beginPath();c.arc(x,y,z,0,7);c.fill()})}
 // 글자
 c.globalAlpha=1;const k=Math.min(7,Math.floor(p+.88)),kk=p<=.02?0:k;
 if(L<=0||fade>0){c.globalAlpha=fade;txt(LV[kk],70,118,68,INK,800);
  const cnt=D.count,f=Math.floor(Math.min(p,7)),v=f>=7?cnt[7]:cnt[f]+(cnt[f+1]-cnt[f])*t[f];txt('실험 '+fmt(v)+'번',1850,118,76,INK,800,'right');
  let x=70;D.chips.forEach(([n,cnt],i)=>{const a=t[i];if(a<=0)return;const m=n==='오답'?'있음·없음':fmt(cnt[Math.max(kk,i+1)]);c.globalAlpha=a*fade;c.font=`600 28px ${F}`;const W=c.measureText(n).width,w2=(c.font=`800 28px ${F}`,c.measureText(m).width);c.fillStyle='#141a23';c.beginPath();c.roundRect(x,955,W+w2+46,54,27);c.fill();txt(n,x+18,992,28,MUT,600);txt(m,x+28+W,992,28,INK,800);x+=W+w2+60});
  c.globalAlpha=fade;for(const[X,k2,s]of[[70,'#3c96f5','일반화 (여러 번이면 절반 이상)'],[540,'#ec6c2a','일반화 못 함']]){c.fillStyle=k2;c.fillRect(X,1034,20,20);txt(s,X+32,1054,28,MUT)}
  if(p>2.9)txt('빛나는 칸이 실제로 실험한 조건. 모든 조합을 실험한 것은 아님',1850,1054,28,MUT,400,'right')}
 if(L>.55){c.globalAlpha=cl((L-.55)/.2)*(1-Math.max(fq,f1));txt('이 가운데 실험 '+fmt(D.law.length)+'번으로 찾은 법칙',960,112,58,INK,800,'center');const q='필요한 예제 수 ≈ 2.82 × (칸 수)';c.font=`500 38px ${F}`;const w=c.measureText(q).width,x=960-(w+62)/2;txt(q,x,176,38,MUT,500);txt('0.763',x+w+3,160,26,MUT,500)}
 // 8번 장의 질문에 대한 답: 칸 수가 4배일 때 법칙의 값은 4^0.763 ≈ 2.9배
 if(fq>0){const a=500,b=2000,xa=LX(a),xb=LX(b),ya=LY(2.82*a**.763),yb=LY(2.82*b**.763);c.globalAlpha=fq;
  txt('덧셈표가 4배 커지면, 예제는 약 2.9배',960,112,58,INK,800,'center');txt('4배보다 적게 필요하다 (법칙으로 계산한 값)',960,176,38,MUT,500,'center');
  c.strokeStyle='#ffb020';c.lineWidth=5;c.beginPath();c.moveTo(xa,ya);c.lineTo(xb,ya);c.lineTo(xb,yb);c.stroke();
  txt('칸 수 4배',(xa+xb)/2,ya+54,42,'#ffb020',700,'center');txt('예제 약 2.9배',xb+24,(ya+yb)/2+14,42,'#ffb020',700)}
 // 법칙에 쓰지 않은 표(숫자 1~41, 861칸)로 확인. 실제 값은 E32 기본 모델, 6번씩 반복(490개 1/6, 665개 6/6의 로그 보간)
 if(f1>0){const x=LX(861),yl=LY(489),ya=LY(554);
  c.globalAlpha=f1;txt('법칙을 구할 때 쓰지 않은 표로 확인',960,112,58,INK,800,'center');txt('숫자 1~41, 덧셈표 861칸',960,176,38,MUT,500,'center');
  c.strokeStyle='#8fa0b5';c.lineWidth=3;c.setLineDash([10,9]);c.beginPath();c.moveTo(x,LY(150));c.lineTo(x,yl+16);c.stroke();c.setLineDash([]);
  const ring=(X,Y)=>{c.fillStyle='#07090d';c.strokeStyle=INK;c.lineWidth=5;c.beginPath();c.arc(X,Y,14,0,7);c.fill();c.stroke()},dot=(X,Y)=>{c.fillStyle='#ffb020';c.beginPath();c.arc(X,Y,14,0,7);c.fill()};
  ring(x,yl);ring(1010,715);txt('법칙의 예측',1045,730,42,MUT,500);txt('약 489개',1290,730,48,INK,800);
  if(f2>0){c.globalAlpha=f2;dot(x,ya);dot(1010,783);txt('실제 결과',1045,798,42,MUT,500);txt('약 554개',1290,798,48,'#ffb020',800)}}
 c.globalAlpha=1}
function frame(n){if(!on)return;const dt=Math.min(.05,(n-last)/1000);last=n;clock+=dt;if(play&&p<stop)p=Math.min(stop,p+dt/(p>=7?3.8:1.5));fq+=cl((ck===1)-fq,-dt/.4,dt/.4);f1+=cl((ck>1)-f1,-dt/.4,dt/.4);f2+=cl((ck>2)-f2,-dt/.4,dt/.4);draw();requestAnimationFrame(frame)}
function start(ctx,from,to){c=ctx;p=from;stop=to;play=true;if(!on){on=true;last=performance.now();requestAnimationFrame(frame)}}
// 발표 화면에서 쓰는 네 가지 동작. next/prev는 더 갈 곳이 없으면 false를 돌려줘 슬라이드가 넘어간다. enter(true)는 뒤 장면에서 되돌아온 경우라 끝 상태로 연다
window.DIM={
 enter(end){ck=fq=f1=f2=0;start(CX.dim,end?7:0,7)},
 leave(){on=false},
 next(){if(p>=7)return false;p=Math.min(7,Math.floor(p+1e-6)+1);play=false;return true},
 prev(){if(p<=.02)return false;p=Math.max(0,Math.ceil(p-1e-6)-1);play=false;return true}};
window.LAW={
 enter(end){ck=end?3:0;fq=0;f1=f2=end?1:0;start(CX.law,end?8:7,8)},
 leave(){on=false},
 next(){if(p<8){p=8;return true}if(ck===3)return false;ck++;return true},
 prev(){if(!ck)return false;ck--;return true}};
})();
