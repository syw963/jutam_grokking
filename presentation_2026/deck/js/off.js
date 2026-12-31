// 외운 오답 끄기: 2층 attention을 끄면(출력을 학습 예제 평균으로 바꾸면) 외운 오답이 원래 정답으로 돌아온다. → 또는 스위치 클릭
// 실제 기록: 예제 2,048개 중 205개에 오답을 한 칸씩 섞은 모델 하나(E39, weight decay 3, seed 0, 5만 step). _work/ablate_e39.json
(()=>{const $=i=>document.getElementById(i),V=[['100%','0%','99.8%'],['0%','100%','100%']];
$('wrong').innerHTML='<i></i>'.repeat(205);const cells=[...$('wrong').children];let off=false,T=[];
function set(o,quick){off=o;T.forEach(clearTimeout);T=[];$('sw').setAttribute('aria-pressed',!o);$('sw').lastElementChild.textContent=o?'끔':'켬';
 const end=()=>{V[+o].forEach((v,i)=>$('o'+i).textContent=v);$('ans').textContent=o?40:29;$('ans').classList.toggle('ok',o)};
 cells.forEach((e,i)=>{const f=()=>e.classList.toggle('ok',o);quick?f():T.push(setTimeout(f,300+(i%15+(i/15|0))*45))});quick?end():T.push(setTimeout(end,900))}
$('sw').onclick=e=>{set(!off);e.currentTarget.blur()};
window.OFF={enter(end){set(!!end,true)},leave(){T.forEach(clearTimeout)},next(){if(off)return false;set(true);return true},prev(){if(!off)return false;set(false);return true}};
})();
