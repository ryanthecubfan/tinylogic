'use strict';
(() => {
  const $=id=>document.getElementById(id);let data,step=0,timer=null;
  function stop(){clearInterval(timer);timer=null;$('play').textContent='Play';}
  function render(){
    const n=data.program.length;$('position').max=n;$('position').value=step;
    $('moment').textContent=step?`After character ${step}: ${data.program[step-1]}`:'Before reading the expression';
    [...$('tokens').children].forEach((b,i)=>b.setAttribute('aria-pressed',String(i+1===step)));
    const canvas=$('memories'),ctx=canvas.getContext('2d'),rect=canvas.getBoundingClientRect();
    const width=Math.max(320,rect.width),height=420,dpr=Math.min(devicePixelRatio||1,2);canvas.width=width*dpr;canvas.height=height*dpr;canvas.style.height=height+'px';ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,width,height);
    const labels=['Normal','Remove at 6: (','Remove at 7: !','Remove at both'];
    const descriptions=[];
    data.branches.forEach((b,row)=>{
      const s=step?b.forward.steps[step-1]:null,values=s?s.memory_after:Array(55).fill(0),normal=step?data.branches[0].forward.steps[step-1].memory_after:Array(55).fill(0),y=20+row*100;
      const distance=Math.sqrt(values.reduce((a,v,i)=>a+(v-normal[i])**2,0));
      ctx.fillStyle='#e5efeb';ctx.font='14px system-ui';ctx.fillText(labels[row],10,y);
      ctx.fillStyle='#9fb4ae';ctx.font='12px system-ui';const final=step===n?` · answer ${b.forward.probabilities[0]>=.5?1:0}`:'';ctx.fillText(`Memory distance ${distance.toFixed(4)}${final}`,10,y+21);
      const gap=(width-24)/55;values.forEach((v,i)=>{ctx.fillStyle=v>=0?`rgba(102,216,188,${.15+.85*Math.abs(v)})`:`rgba(243,149,134,${.15+.85*Math.abs(v)})`;ctx.fillRect(12+i*gap,y+37,Math.max(2,gap-2),25);});
      descriptions.push(`${labels[row]}: final P(1) ${b.forward.probabilities[0].toPrecision(7)}`);
    });
    $('details').textContent=step===n?descriptions.join(' · '):'Final answers appear when the last character is reached.';
  }
  $('play').onclick=()=>{if(timer){stop();return;}if(step===data.program.length)step=0;$('play').textContent='Pause';timer=setInterval(()=>{step++;render();if(step===data.program.length)stop();},650);};
  $('back').onclick=()=>{stop();step=Math.max(0,step-1);render();};$('next').onclick=()=>{stop();step=Math.min(data.program.length,step+1);render();};$('position').oninput=()=>{stop();step=Number($('position').value);render();};
  fetch('/api/download?trial=trial-20260905-204733.868335000&file=pair-replay.json').then(r=>{if(!r.ok)throw Error('Saved replay unavailable');return r.json();}).then(r=>{data=r;$('expression').textContent=r.program+' → '+r.target;$('provenance').textContent='Checkpoint SHA256: '+r.checkpoint_sha256;$('tokens').replaceChildren(...[...r.program].map((c,i)=>{const b=document.createElement('button');b.textContent=`${i+1} ${c}`;b.onclick=()=>{stop();step=i+1;render();};return b;}));new ResizeObserver(render).observe($('memories'));render();}).catch(e=>{$('expression').textContent=e.message;});
})();
