// 간단한 장면의 내용을 채운다
(()=>{
  const x=[3,17,8,42,25],fill=(id,a)=>document.getElementById(id).innerHTML=a.map(v=>`<i>${v}</i>`).join('');
  fill('in',x);fill('out',x.map((v,i)=>(v+x[(i+1)%5])%50+1));
  // 규칙을 한 칸씩 풀어 보여 준다. [입력에서 강조할 칸, 출력에서 강조할 칸, 설명]
  const R=[[[],[],'어떤 규칙일까?'],[[0,1],[0],'3 + 17 = 20, 1을 더해 21'],[[3,4],[3],'42 + 25 = 67, 50을 빼고 1을 더해 18'],[[],[],'이웃한 두 수를 더하고 1을 더한다<small>합이 50 이상이면 50을 뺀다. 마지막 칸은 첫 수와 더한다. &nbsp;(a + b) mod 50 + 1</small>']];let r=0;
  const rule=k=>{r=k;['in','out'].forEach((id,j)=>[...document.getElementById(id).children].forEach((e,i)=>e.classList.toggle('hot',R[k][j].includes(i))));document.getElementById('rule').innerHTML=R[k][2]};
  window.RULE={enter(end){rule(end?3:0)},leave(){},next(){if(r===3)return false;rule(r+1);return true},prev(){if(!r)return false;rule(r-1);return true}};
  // 덧셈표: 그림은 줄여 그리고 칸 수는 실제 값 n(n+1)/2
  document.getElementById('tables').innerHTML=[[23,7,34],[50,12,30],[101,20,24]].map(([n,r,s])=>{
    let q='';for(let i=0;i<r;i++)for(let j=i;j<r;j++)q+=`<rect x="${j*s+1}" y="${i*s+1}" width="${s-2}" height="${s-2}" fill="#bcd4f0"/>`;
    return `<div><svg width="${r*s}" height="${r*s}" aria-hidden="true">${q}</svg><b>숫자 1~${n}</b><span>${(n*(n+1)/2).toLocaleString('ko-KR')}칸</span></div>`}).join('');
  // 예제 수와 경계: 숫자 50개, 이웃 덧셈, 조건마다 10번 (연구 기록 E12). 가로 위치는 실제 예제 수 비율
  const X=n=>121+(n-500)*3.5,B=610;
  document.getElementById('edge').innerHTML=`<path d="M160 ${B}H1580" stroke="#d8d8dc" stroke-width="3"/><text x="870" y="${B+106}">학습 예제 수 (개)</text>`
    +[[561,0],[663,8],[765,10],[867,10]].map(([n,g],k)=>`<g ${k?'data-step':''}>`+[...Array(10)].map((_,i)=>`<rect x="${X(n)-75}" y="${B-54-i*48}" width="150" height="41" rx="8" fill="${i<g?'#0066cc':'#dcdce1'}"/>`).join('')+`<text class="r" x="${X(n)}" y="${B-508}">${g}/10</text><text class="n" x="${X(n)}" y="${B+54}">${n}</text></g>`).join('')
    +`<g data-step><path d="M${X(623)} 56V${B}" stroke="#c2410c" stroke-width="5" stroke-dasharray="14 10"/><text class="l" x="${X(623)}" y="40">경계(절반이 일반화) 약 623개</text></g>`;
  // 마지막 장: 덧셈표 모양 장식
  let e='';for(let i=0;i<16;i++)for(let j=i;j<16;j++)e+=`<rect x="${j*40+2}" y="${i*40+2}" width="36" height="36" rx="6" fill="#2997ff" opacity="${(.12+.6*(j-i)/15).toFixed(2)}"/>`;
  document.getElementById('endt').innerHTML=e;
})();
