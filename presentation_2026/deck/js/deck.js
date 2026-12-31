// 슬라이드 넘기기. →·스페이스·PageDown 다음, ←·PageUp 이전, Shift+화살표 장면 건너뛰기, Home/End 처음/끝, 1~4 질문 대비용 예비 장(0은 감사합니다 장으로), R 장면 다시, F 전체 화면
(()=>{
  const S=[...document.querySelectorAll('#stage>section')],N=S.filter(e=>!('backup' in e.dataset)).length,stage=document.getElementById('stage'),bar=document.getElementById('bar'),PARTS=['문제','일반화','법칙','외운 오답','정리'];
  let cur=-1,step=0;
  // data-last는 문서 순서와 상관없이 마지막에 나온다
  const steps=i=>[...S[i].querySelectorAll('[data-step]')].sort((a,b)=>('last' in a.dataset)-('last' in b.dataset)),scene=i=>window[S[i].dataset.scene];
  // 폰·태블릿(터치가 기본인 기기)을 세로로 들면 화면을 위에 붙이고 아래에 조작 버튼(#pad)을 둔다
  const $=i=>document.getElementById(i),coarse=matchMedia('(pointer:coarse)');
  function fit(){
    const W=document.body.clientWidth,H=document.body.clientHeight,pad=coarse.matches&&H>W,k=Math.min(W/1920,H/1080);
    document.body.classList.toggle('pad',pad);document.documentElement.style.setProperty('--sh',1080*k+'px');
    stage.style.transform=`translate(-50%,-50%) scale(${k})`;
  }
  const show=()=>steps(cur).forEach((e,k)=>e.classList.toggle('show',k<step));
  function to(i,end){
    i=Math.max(0,Math.min(S.length-1,i));if(i===cur)return;
    if(cur>=0)scene(cur)?.leave();
    cur=i;step=end?steps(i).length:0;
    S.forEach((e,k)=>e.classList.toggle('on',k===i));
    document.body.classList.toggle('dark',S[i].classList.contains('dark'));
    document.body.classList.toggle('cover-on',S[i].classList.contains('cover'));
    const n=+S[i].dataset.part||0,g=S.filter(e=>+e.dataset.part===n);
    if(n)bar.innerHTML=PARTS.map((p,k)=>`<div class="${k+1===n?'now':''}"><u><i style="width:${k+1<n?100:k+1>n?0:(g.indexOf(S[i])+1)/g.length*100}%"></i></u>${p}</div>`).join('')+`<span>${i+1} / ${N}</span>`;else if(i>=N)bar.innerHTML=`<span>예비 ${i-N+1}</span>`;
    $('pt').textContent=S[i].dataset.title||S[i].querySelector('h2').textContent;$('pn').textContent=i<N?`${i+1} / ${N}`:`예비 ${i-N+1}`;[...$('pj').children,...$('pq').children].forEach((e,k)=>e.setAttribute('aria-current',k===i));
    history.replaceState(null,'','#'+(i+1));show();scene(i)?.enter(end);
  }
  function next(){if(scene(cur)?.next())return;if(step<steps(cur).length){step++;show()}else skip()}
  function prev(){if(scene(cur)?.prev())return;if(step>0){step--;show()}else to(cur-1,true)}
  const skip=()=>{if(cur!==N-1)to(cur+1)}; // 감사합니다 장에서 더 눌러도 예비 장으로 넘어가지 않는다
  const again=()=>{step=0;show();scene(cur)?.enter()};
  $('pp').onclick=prev;$('pf').onclick=next;$('pr').onclick=again;
  S.forEach((_,i)=>{const b=document.createElement('button');b.textContent=i<N?i+1:`Q${i-N+1}`;b.onclick=()=>to(i);$(i<N?'pj':'pq').append(b)});
  // 화면을 직접 터치: 오른쪽은 다음, 왼쪽 1/3은 이전. 옆으로 밀어도 넘어간다
  let tx=0,ty=0;
  stage.addEventListener('pointerdown',e=>{tx=e.clientX;ty=e.clientY});
  stage.addEventListener('pointerup',e=>{
    if(e.pointerType!=='touch'||e.target.closest('button'))return;
    const dx=e.clientX-tx,dy=e.clientY-ty;
    if(Math.abs(dx)>40&&Math.abs(dx)>Math.abs(dy))dx<0?next():prev();
    else if(Math.hypot(dx,dy)<12)e.clientX<document.body.clientWidth/3?prev():next();
  });
  addEventListener('keydown',e=>{
    if(e.ctrlKey||e.metaKey||e.altKey)return;
    const k=e.key;
    if(k==='ArrowRight'||k==='PageDown'||k===' ')e.shiftKey?skip():next();
    else if(k==='ArrowLeft'||k==='PageUp')e.shiftKey?to(cur-1):prev();
    else if(k==='Home')to(0);else if(k==='End'||k==='0')to(N-1);else if(k>='1'&&k<='9'&&S[N-1+ +k])to(N-1+ +k);
    else if(e.code==='KeyR')again();
    else if(e.code==='KeyF')document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen?.();
    else return;
    e.preventDefault();
  });
  addEventListener('resize',fit);coarse.addEventListener('change',fit);addEventListener('hashchange',()=>to((parseInt(location.hash.slice(1))||1)-1));
  fit();to((parseInt(location.hash.slice(1))||1)-1);
})();
