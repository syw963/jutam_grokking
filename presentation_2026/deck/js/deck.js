// 슬라이드 넘기기. →·스페이스·PageDown 다음, ←·PageUp 이전, Shift+화살표 장면 건너뛰기, Home/End 처음/끝, R 장면 다시, F 전체 화면
(()=>{
  const S=[...document.querySelectorAll('#stage>section')],stage=document.getElementById('stage'),bar=document.getElementById('bar'),PARTS=['문제','일반화','법칙','외운 오답','정리'];
  let cur=-1,step=0;
  const steps=i=>[...S[i].querySelectorAll('[data-step]')],scene=i=>window[S[i].dataset.scene];
  const fit=()=>stage.style.transform=`translate(-50%,-50%) scale(${Math.min(innerWidth/1920,innerHeight/1080)})`;
  const show=()=>steps(cur).forEach((e,k)=>e.classList.toggle('show',k<step));
  function to(i,end){
    i=Math.max(0,Math.min(S.length-1,i));if(i===cur)return;
    if(cur>=0)scene(cur)?.leave();
    cur=i;step=end?steps(i).length:0;
    S.forEach((e,k)=>e.classList.toggle('on',k===i));
    document.body.classList.toggle('dark',S[i].classList.contains('dark'));
    document.body.classList.toggle('cover-on',S[i].classList.contains('cover'));
    const n=+S[i].dataset.part||0,g=S.filter(e=>+e.dataset.part===n);
    if(n)bar.innerHTML=PARTS.map((p,k)=>`<div class="${k+1===n?'now':''}"><u><i style="width:${k+1<n?100:k+1>n?0:(g.indexOf(S[i])+1)/g.length*100}%"></i></u>${p}</div>`).join('')+`<span>${i+1} / ${S.length}</span>`;
    history.replaceState(null,'','#'+(i+1));show();scene(i)?.enter(end);
  }
  function next(){if(scene(cur)?.next())return;if(step<steps(cur).length){step++;show()}else to(cur+1)}
  function prev(){if(scene(cur)?.prev())return;if(step>0){step--;show()}else to(cur-1,true)}
  addEventListener('keydown',e=>{
    if(e.ctrlKey||e.metaKey||e.altKey)return;
    const k=e.key;
    if(k==='ArrowRight'||k==='PageDown'||k===' ')e.shiftKey?to(cur+1):next();
    else if(k==='ArrowLeft'||k==='PageUp')e.shiftKey?to(cur-1):prev();
    else if(k==='Home')to(0);else if(k==='End')to(S.length-1);
    else if(e.code==='KeyR'){step=0;show();scene(cur)?.enter()}
    else if(e.code==='KeyF')document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen?.();
    else return;
    e.preventDefault();
  });
  addEventListener('resize',fit);addEventListener('hashchange',()=>to((parseInt(location.hash.slice(1))||1)-1));
  fit();to((parseInt(location.hash.slice(1))||1)-1);
})();
