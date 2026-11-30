'use strict';
(() => {
  let focused=0;
  function scope(value){$('componentScope').value=value;if(value.startsWith('expert_'))focused=Number(value.at(-1));window.renderMoE();}
  function current(){const p=phase();return {p,index:p.index>=0?p.index:Math.max(0,trace.forward.steps.length-1)};}
  function filter(){const value=$('componentScope').value;[...$('weightGrids').children].forEach(el=>el.hidden=value!=='all'&&!el.dataset.block.startsWith(value+'_'));}
  window.renderMoE=()=>{
    const moe=!!trace?.forward.steps[0]?.routing;$('moePanel').hidden=!moe;
    if(!moe){[...$('weightGrids').children].forEach(el=>el.hidden=false);return;}
    const architecture=$('outputs').parentElement.querySelector('details');
    if(architecture)architecture.innerHTML='<summary>Architecture & arithmetic</summary><p>8 input symbols + 55 shared memory values feed four experts and the router. Each expert proposes 55 values. Softmax routing mixes those proposals into the next shared memory.</p><code>h_next = Σ route[e] × tanh(W[e]x + U[e]h + b[e])</code><p>4 × 3,520 expert parameters + 256 router parameters + 56 output parameters = 14,392. All experts run at every character; this is a dense soft mixture, not sparse compute.</p>';
    filter();const {p,index}=current(),s=trace.forward.steps[index],initial=p.type==='initial',b=p.type==='backward'?trace.backward.steps_reverse_order[p.backward]:null;
    $('routeMoment').textContent=initial?'Before the first character':`Character ${index+1}: ${s.symbol} · ${p.name}`;
    $('expertCards').innerHTML=s.routing.map((r,e)=>`<button class="expert-card ${focused===e?'selected':''}" data-expert="${e}" aria-pressed="${focused===e}"><b>Expert ${e}</b><small>3,520 parameters</small><strong>${initial?'—':percent(r)}</strong><span class="bar"><span></span></span><small>${b?`Gradient into proposal[${selectedCell}]: ${signed(b.memory_gradient[selectedCell]*r)}`:'Router mixture weight'}</small></button>`).join('');
    [...$('expertCards').children].forEach((el,e)=>{el.querySelector('.bar span').style.width=`${initial?0:100*s.routing[e]}%`;el.onclick=()=>scope('expert_'+e);});
    if(initial){$('routerMath').textContent='Step into a character to inspect routing and expert arithmetic.';}
    else {
      const cell=selectedCell,w=trace.weights_before,e=focused,base=e*3520;
      const input=w[base+cell*8+s.token],bias=w[base+3465+cell];
      const terms=s.memory_before.map((v,j)=>({j,w:w[base+440+cell*55+j],v}));
      const sum=terms.reduce((a,t)=>a+t.w*t.v,0);
      const routerRows=s.routing.map((r,k)=>`<tr><td>E${k}</td><td>${signed(s.router_logits[k])}</td><td>${percent(r)}</td><td>${b?signed(b.router_logit_gradient[k]):'—'}</td></tr>`).join('');
      const routerParts=s.routing.map((r,k)=>{const inp=w[14080+k*8+s.token],bias=w[14332+k],terms=s.memory_before.map((v,j)=>({j,w:w[14112+k*55+j],v}));return `E${k}: input ${signed(inp)} + bias ${signed(bias)} + recurrent sum ${signed(terms.reduce((a,t)=>a+t.w*t.v,0))} = logit ${signed(s.router_logits[k])}\n`+terms.map(t=>`  h[${t.j}] ${signed(t.v)} × U ${signed(t.w)} = ${signed(t.v*t.w)}`).join('\n');}).join('\n\n');
      $('routerMath').innerHTML=`<b>Router: softmax of four logits</b><table><thead><tr><th>Expert</th><th>Logit</th><th>Mixture</th><th>Loss gradient / logit</th></tr></thead><tbody>${routerRows}</tbody></table><details><summary>Show router input, bias, and recurrent terms</summary><pre>${esc(routerParts)}</pre></details><hr><b>Expert ${e}, memory cell ${cell}</b><br>Input ${signed(input)} + recurrent sum ${signed(sum)} + bias ${signed(bias)} = ${signed(s.expert_preactivations[e][cell])}<br>tanh → proposal ${signed(s.expert_proposals[e][cell])}; weighted contribution ${signed(s.routing[e]*s.expert_proposals[e][cell])}${b?`<br>Loss gradient / expert preactivation: ${signed(b.expert_preactivation_gradient[e][cell])}`:''}<details><summary>Inspect this expert’s 55 recurrent terms</summary><pre>${esc(terms.map(t=>`h[${t.j}] ${signed(t.v)} × U ${signed(t.w)} = ${signed(t.v*t.w)}`).join('\n'))}</pre></details>`;
      const scope=$('componentScope').value,parts=$('routerMath').innerHTML.split('<hr>');
      if(scope==='router')$('routerMath').innerHTML=parts[0];
      else if(scope.startsWith('expert_'))$('routerMath').innerHTML=parts[1];
      else if(scope==='output')$('routerMath').innerHTML=`<b>Final output</b><br>55 final memory values × 55 output weights + bias → sigmoid probability. Step to Output & loss to see the prediction. Parameter matrices below show only this output layer.`;
    }
    $('routeTimeline').innerHTML=trace.forward.steps.map((s,i)=>`<button class="route-row ${i===index&&!initial?'selected':''}" data-index="${i}"><b>${i+1} · ${esc(s.symbol)}</b>${s.routing.map((r,e)=>`<span>E${e} ${percent(r)}</span>`).join('')}</button>`).join('');
    [...$('routeTimeline').children].forEach(el=>{const i=Number(el.dataset.index);[...el.querySelectorAll('span')].forEach((s,e)=>s.style.background=color(trace.forward.steps[i].routing[e],1));el.onclick=()=>{stopPlayback();frame=i+1;renderReplay();};});
    $('runIntervention').disabled=initial&&$('interventionWhere').value==='current';
  };
  $('componentScope').onchange=()=>scope($('componentScope').value);
  $('routerNode').onclick=()=>scope('router');
  $('interventionWhere').onchange=()=>window.renderMoE();
  $('clearIntervention').onclick=()=>{$('interventionResult').hidden=true;};
  $('runIntervention').onclick=handle(async()=>{
    const {index}=current(),at=$('interventionWhere').value==='all'?-1:index,v={mode:$('interventionMode').value,expert:Number($('interventionExpert').value),at};
    const selection=checkpointSelection||{},savedFrame=frame;
    const result=await api('intervene',{program:$('program').value,trial:selection.trial||'',file:selection.file||'',intervention:v});
    loadTrace(result.baseline);frame=Math.min(savedFrame,maxFrame());renderReplay();
    const normal=result.baseline.forward.probabilities[0],changed=result.forward.probabilities[0];
    $('interventionResult').hidden=false;
    $('interventionResult').innerHTML=`<b>${esc(v.mode)} ${v.mode==='uniform'?'mixture':'expert '+v.expert} · ${at<0?'every character':'character '+(at+1)}</b><br>Same checkpoint at update ${result.baseline.training_step.toLocaleString()}; no real weights changed.<br>Normal: bit ${normal>=.5?1:0}, P(1) ${percent(normal)}, loss ${num(result.baseline.loss_before)}<br>Intervened: bit ${changed>=.5?1:0}, P(1) ${percent(changed)}, loss ${num(result.loss)}<br>Probability change: ${signed(result.probability_delta)}<details><summary>Compare routing at each character</summary><pre>${esc(result.forward.steps.map((s,i)=>`${i+1} ${s.symbol}: [${result.baseline.forward.steps[i].routing.map(r=>num(r)).join(', ')}] → [${s.routing.map(r=>num(r)).join(', ')}]`).join('\n'))}</pre></details><p class="caption">A changed answer shows sensitivity to this intervention, not that an expert has a particular semantic role.</p>`;
  });
})();
