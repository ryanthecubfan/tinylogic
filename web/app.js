'use strict';
const $ = id => document.getElementById(id);
const esc = x => String(x).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const num = x => Number(x)!==0&&Math.abs(Number(x))<0.0001?Number(x).toExponential(3):Number(x).toFixed(5);
const signed = x => (x >= 0 ? '+' : '') + num(x);
const clock = x => `${Math.floor(x / 60)}:${String(Math.floor(x % 60)).padStart(2, '0')}`;
const percent = x => `${(x * 100).toFixed(1)}%`;
const blockNames = ['Input → memory', 'Memory → memory', 'Memory bias', 'Memory → output', 'Output bias'];
const legacyBlocks=[{name:'input_to_memory',offset:0,rows:55,columns:9},{name:'memory_to_memory',offset:495,rows:55,columns:55},{name:'memory_bias',offset:3520,rows:55,columns:1},{name:'memory_to_output',offset:3575,rows:8,columns:55},{name:'output_bias',offset:4015,rows:8,columns:1}];
function blockLabel(b){return b.name.replaceAll('_',' ').replace(/\b\w/g,c=>c.toUpperCase());}
function checkpointBlocks(c){return c.parameter_blocks||(c.weights.length===4023?legacyBlocks:state.blocks);}
let trace, frame = 0, selectedCell = 0, playback, breakpoints = new Set(), state;
let historyTrialID = '', snapshotIndex = 0, historyTimer, historyCurrent, historyInitial, historyPrevious;
let checkpointSelection = null, historyRequest = 0, noticeTimer;
const checkpointCache = new Map();

async function api(path, data) {
  const options = data === undefined ? {} : {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(data)};
  const response = await fetch('/api/' + path, options);
  const text = await response.text();
  let result; try { result = JSON.parse(text); } catch { throw new Error(text || `HTTP ${response.status}`); }
  if (!response.ok || result.error) throw new Error(result.error || `HTTP ${response.status}`);
  return result;
}
function notice(message, error = false) {
  $('notice').hidden = false; $('notice').textContent = message; $('notice').classList.toggle('error', error);
  clearTimeout(noticeTimer); if (!error) noticeTimer = setTimeout(() => $('notice').hidden = true, 7000);
}
function handle(fn) { return async e => { try { await fn(e); } catch (err) { notice(err.message, true); } }; }
function tab(name) {
  document.querySelectorAll('.view').forEach(el => el.hidden = el.id !== name);
  document.querySelectorAll('.tab').forEach(el => el.classList.toggle('active', el.dataset.tab === name));
  if (name === 'training' && state) drawLoss();
  if (name === 'history') renderHistory();
  if (name === 'space' && window.updateScan) window.updateScan();
  if (name !== 'replay') stopPlayback();
}
document.querySelectorAll('.tab').forEach(el => el.addEventListener('click', () => tab(el.dataset.tab)));
$('helpToggle').onclick = () => $('help').hidden = !$('help').hidden;

function color(v, scale = 1) {
  const t = Math.min(1, Math.abs(v) / scale), low = [27,37,40], high = v < 0 ? [243,149,134] : [102,216,188];
  return `rgb(${low.map((x,i) => Math.round(x + (high[i]-x)*t)).join(',')})`;
}
function phase() {
  const n = trace.forward.steps.length;
  if (!frame) return {name:'Ready to read', type:'initial', index:-1};
  if (frame <= n) return {name:'Read forward', type:'forward', index:frame-1};
  if (frame === n+1) return {name:'Output & loss', type:'output', index:-1};
  if (frame === n+2) return {name:'Output gradient', type:'output-gradient', index:-1};
  if (frame <= 2*n+2) return {name:'Backpropagate', type:'backward', index:n-1-(frame-(n+3)), backward:frame-(n+3)};
  if (frame === 2*n+3) return {name:'Before update', type:'before-update', index:-1};
  return {name:'Weights updated', type:'updated', index:-1};
}
function maxFrame() { return 2*trace.forward.steps.length+4; }
function stopPlayback() { clearInterval(playback); playback = null; $('play').textContent = '▶ Play'; }
function move(delta) { stopPlayback(); frame = Math.max(0, Math.min(maxFrame(), frame+delta)); renderReplay(); }
function tick() {
  if (frame >= maxFrame()) { stopPlayback(); return; }
  frame++; renderReplay();
  const p = phase(), c = p.index >= 0 ? trace.program[p.index] : '';
  if ((p.index>=0 && (breakpoints.has(p.index) || ($('breakParen').checked && c===')') || ($('breakOut').checked && c==='>'))) || (p.type==='before-update' && $('breakUpdate').checked)) stopPlayback();
}
function play() {
  if (playback) { stopPlayback(); return; }
  if (frame === maxFrame()) frame = 0;
  $('play').textContent = 'Ⅱ Pause'; playback = setInterval(tick, Number($('speed').value));
}
$('play').onclick = play; $('step').onclick = () => move(1); $('back').onclick = () => move(-1);
$('rewind').onclick = () => { stopPlayback(); frame=0; renderReplay(); };
$('scrubber').oninput = () => { stopPlayback(); frame=Number($('scrubber').value); renderReplay(); };
$('speed').onchange = () => { if(playback){stopPlayback();play();} };
document.addEventListener('keydown', e => {
  if (/INPUT|SELECT|TEXTAREA|BUTTON/.test(e.target.tagName) || $('replay').hidden || !trace) return;
  if (e.code==='Space') {e.preventDefault();play();}
  if (e.code==='ArrowRight') {e.preventDefault();move(1);}
  if (e.code==='ArrowLeft') {e.preventDefault();move(-1);}
});
function loadTrace(tr) {
  stopPlayback(); trace=tr; frame=0; breakpoints.clear(); $('program').value=tr.program;
  lastWeightIndex=Math.min(lastWeightIndex,tr.parameter_count-1);$('modelTag').textContent=`${tr.parameter_count.toLocaleString()} parameters · 55 memory cells · ${tr.parameter_count===14392?'4-expert MoE':'RNN'}`;
  if($('interventionResult'))$('interventionResult').hidden=true;
  if(tr.parameter_count!==14392){const details=$('outputs').parentElement.querySelector('details');if(details)details.innerHTML='<summary>Architecture & arithmetic</summary><p>One-hot input (9) → memory (55) → eight available output heads. Only masked-in outputs contribute to loss.</p><code>h = tanh(Wx + Uh_previous + b)</code><p>4,023 parameter slots. Single-output RNN trials leave seven output heads and the separator input column unused.</p>';}
  $('scrubber').max=maxFrame();
  $('programStrip').innerHTML='';
  [...tr.program].forEach((c,i) => {const button=document.createElement('button');button.className='char';button.textContent=c;button.title=`Character ${i+1}: ${c}. Click to toggle breakpoint.`;button.setAttribute('aria-pressed','false');button.onclick=()=>{breakpoints.has(i)?breakpoints.delete(i):breakpoints.add(i);button.classList.toggle('breakpoint',breakpoints.has(i));button.setAttribute('aria-pressed',String(breakpoints.has(i)));};$('programStrip').append(button);});
  $('memory').innerHTML='';
  for(let i=0;i<55;i++){const b=document.createElement('button');b.className='memory-cell';b.textContent=i;b.onclick=()=>{selectedCell=i;renderMemory();if(window.renderMoE)window.renderMoE();};$('memory').append(b);}
  $('traceSource').textContent=(tr.source || 'Saved example · random initialization · isolated SGD preview')+` · checkpoint step ${tr.training_step || 0}`;
  makeGrids('weightGrids',tr.parameter_blocks, index=>inspectWeight(index));
  renderReplay();
}
function renderReplay() {
  if(!trace)return;
  const p=phase();$('phaseBadge').textContent=p.name;$('scrubber').value=frame;
  [...$('programStrip').children].forEach((b,i)=>{b.classList.toggle('current',i===p.index);b.classList.toggle('backward',i===p.index&&p.type==='backward');});
  const descriptions={
    initial:'Memory starts at zero. The same weights will process every character.',
    forward:`Read character ${p.index+1}: “${trace.program[p.index] || ''}”. Update 55 memory values; the weights stay fixed.`,
    output:`Read the final memory through ${trace.forward.probabilities.length} output head(s). Only used outputs contribute to the loss.`,
    'output-gradient':'Calculate the output-layer gradient, then send the error signal back into the final memory.',
    backward:`Trace the error through character ${p.index+1}: “${trace.program[p.index] || ''}”. Add this step’s contribution to the shared weight gradients.`,
    'before-update':`All backward contributions are collected. ${trace.optimizer==='adam'?'Adam uses its stored moments and the clipped gradient':'SGD uses the gradient'} to calculate one update.`,
    updated:'Apply one update. The after-update loss is measured by reading the same program again from zero memory. This isolated preview does not change the training model.'
  };
  $('stepDescription').textContent=descriptions[p.type];
  $('back').disabled=frame===0;$('step').disabled=frame===maxFrame();
  renderMemory();renderOutputs();renderWeights();
  if(window.renderMoE)window.renderMoE();
  if(window.updateScan&&$('scanSource').value==='replay'&&!$('space').hidden)window.updateScan();
}
function memoryValues() {
  const p=phase();if(p.type==='initial')return Array(55).fill(0);
  if(p.type==='backward')return trace.backward.steps_reverse_order[p.backward].memory_gradient;
  const idx=p.index>=0?p.index:trace.forward.steps.length-1;
  return trace.forward.steps[idx].memory_after;
}
function renderMemory() {
  const p=phase(),v=memoryValues(),scale=p.type==='backward'?0.1:1;
  const s=p.index>=0?trace.forward.steps[p.index]:trace.forward.steps.at(-1);
  [...$('memory').children].forEach((b,i)=>{b.style.background=color(v[i],scale);b.classList.toggle('selected',i===selectedCell);b.classList.toggle('changed',p.type==='forward'&&Math.abs(s.memory_after[i]-s.memory_before[i])>.35);b.title=`Memory ${i}: ${signed(v[i])}${p.type==='backward'?' (loss gradient)':''}`;b.setAttribute('aria-label',b.title);});
  const i=selectedCell;
  if(p.type==='initial'){$('cellDetail').innerHTML=`<b>Memory cell ${i}</b><br>Before the first character: 0.00000. Click Step to see its first calculation.`;return;}
  if(s.routing){
    if(p.type==='backward'){const b=trace.backward.steps_reverse_order[p.backward];$('cellDetail').innerHTML=`<b>Shared memory ${i} · backward</b><br>Incoming loss gradient: ${signed(b.memory_gradient[i])}<br>Expert preactivation gradients: ${b.expert_preactivation_gradient.map((v,e)=>`E${e}: ${signed(v[i])}`).join(' · ')}<br>Gradient to previous memory: ${signed(b.previous_memory_gradient[i])}<br>The return signal includes both expert and router recurrent paths.`;}
    else $('cellDetail').innerHTML=`<b>Shared memory ${i} · weighted mixture</b><br>${s.routing.map((r,e)=>`E${e}: ${num(r)} × ${signed(s.expert_proposals[e][i])} = ${signed(r*s.expert_proposals[e][i])}`).join('<br>')}<br>Sum = <b>${signed(s.memory_after[i])}</b>. Each expert applies tanh before mixing.`;
    return;
  }
  if(p.type==='backward'){
    const b=trace.backward.steps_reverse_order[p.backward];
    $('cellDetail').innerHTML=`<b>Memory cell ${i} · backward</b><br>Incoming loss gradient: ${signed(b.memory_gradient[i])}<br>tanh derivative: 1 − ${num(s.memory_after[i])}²<br>Preactivation gradient: ${signed(b.preactivation_gradient[i])}<br>Gradient sent to previous memory[${i}]: ${signed(b.previous_memory_gradient[i])}<br><span class="term">Colors show memory gradients in this phase; scale ±0.1.</span>`;return;
  }
  const w=trace.weights_before,input=w[i*9+s.token],bias=w[3520+i];
  const terms=s.memory_before.map((h,j)=>({j,h,w:w[495+i*55+j],product:h*w[495+i*55+j]}));
  const sum=terms.reduce((a,t)=>a+t.product,0);
  const rows=terms.map(t=>`U[${i},${t.j}] ${signed(t.w)} × h[${t.j}] ${signed(t.h)} = ${signed(t.product)}`).join('\n');
  $('cellDetail').innerHTML=`<b>Memory cell ${i}${p.type==='updated'?' · recorded before the update':''}</b><br>Input weight for “${esc(s.symbol)}”: ${signed(input)}<br>Previous memory × recurrent weights, summed: ${signed(sum)}<br>Bias: ${signed(bias)}<br>tanh(${signed(input+sum+bias)}) = <b>${signed(s.memory_after[i])}</b><details><summary>Inspect all 55 recurrent terms</summary><pre>${rows}</pre></details>`;
}
function renderOutputs() {
  $('outputs').previousElementSibling.textContent=trace.forward.probabilities.length===1?'One output bit':'Eight possible output bits';
  const ready=frame>trace.forward.steps.length,p=phase();
  const probs=p.type==='updated'?trace.probabilities_after:trace.forward.probabilities;
  $('outputs').innerHTML=probs.map((v,k)=>{const used=trace.output_mask[k],prediction=v>=.5?1:0;return `<div class="output ${used?'':'masked'} ${ready&&used&&prediction!==trace.targets[k]?'wrong':''}"><small>OUTPUT ${k}</small><br><span class="bit">${ready&&used?prediction:'—'}</span><small>${used?`target ${trace.targets[k]}`:'unused'}</small><div class="bar"><span></span></div><small>${ready&&used?`P(1) ${percent(v)}`:used?'waiting for END':'masked'}</small></div>`;}).join('');
  [...$('outputs').querySelectorAll('.bar span')].forEach((el,k)=>el.style.width=`${ready&&trace.output_mask[k]?probs[k]*100:0}%`);
  $('lossBefore').textContent=ready?num(trace.loss_before):'—';$('lossAfter').textContent=p.type==='updated'?num(trace.loss_after):'—';
}
function availableGradients() {
  const p=phase(),local=Array(trace.parameter_count).fill(0),sum=Array(trace.parameter_count).fill(0);
  if(frame>=trace.forward.steps.length+2){trace.backward.output_weight_gradient_contribution.forEach((v,i)=>sum[i]=v);}
  if(p.type==='output-gradient')return {local:trace.backward.output_weight_gradient_contribution,sum};
  if(p.type==='backward'||p.type==='before-update'||p.type==='updated'){
    const count=p.type==='backward'?p.backward+1:trace.backward.steps_reverse_order.length;
    for(let j=0;j<count;j++){trace.backward.steps_reverse_order[j].weight_gradient_contribution.forEach((v,i)=>sum[i]+=v);}
    return {local:p.type==='backward'?trace.backward.steps_reverse_order[p.backward].weight_gradient_contribution:sum,sum};
  }
  return {local,sum};
}
let displayedWeights=[],weightScale=1,lastWeightIndex=0;
function renderWeights(){
  const mode=$('weightMode').value,p=phase(),g=availableGradients();
  displayedWeights=mode==='weights'?(p.type==='updated'?trace.weights_after:trace.weights_before):mode==='gradient'?g.local:mode==='accumulated'?g.sum:(p.type==='updated'||p.type==='before-update'?trace.weight_delta:Array(trace.parameter_count).fill(0));
  weightScale=mode==='weights'?1:mode==='update'?Math.max(trace.learning_rate,0.00001):0.1;
  drawGrids('weightGrids',displayedWeights,trace.parameter_blocks,weightScale);
  $('weightLegend').textContent=`${mode==='weights'?'Weight values':mode==='update'?'Optimizer deltas':'Loss gradients'} · fixed color scale ±${weightScale}. Teal is positive; coral is negative. ${mode==='gradient'?'Only the current backward step’s contribution is shown.':mode==='accumulated'?'Contributions are summed through the current backward step.':''} Values outside the color range saturate; click for exact numbers.`;
  inspectWeight(lastWeightIndex);
}
$('weightMode').onchange=renderWeights;
function makeGrids(id,blocks,onSelect){
  const root=$(id);root.innerHTML='';
  blocks.forEach((b,i)=>{const el=document.createElement('div');el.dataset.block=b.name;el.innerHTML=`<p class="matrix-title">${esc(blockLabel(b))}</p><p class="matrix-sub">${b.rows} × ${b.columns} · ${b.rows*b.columns} values</p><canvas class="matrix-canvas" tabindex="0" role="img" aria-label="${esc(blockLabel(b))} matrix"></canvas>`;const canvas=el.querySelector('canvas');canvas.width=b.columns*8;canvas.height=b.rows*8;canvas.style.aspectRatio=`${b.columns}/${b.rows}`;canvas.style.width=`${b.columns===1?12:b.columns*6}px`;canvas.style.maxWidth='100%';canvas.onclick=e=>{const r=canvas.getBoundingClientRect();const col=Math.min(b.columns-1,Math.floor((e.clientX-r.left)/r.width*b.columns)),row=Math.min(b.rows-1,Math.floor((e.clientY-r.top)/r.height*b.rows));canvas.dataset.selected=String(row*b.columns+col);onSelect(b.offset+row*b.columns+col);};canvas.onkeydown=e=>{let s=Number(canvas.dataset.selected||0);if(e.key==='ArrowRight')s++;else if(e.key==='ArrowLeft')s--;else if(e.key==='ArrowDown')s+=b.columns;else if(e.key==='ArrowUp')s-=b.columns;else if(e.key!=='Enter')return;e.preventDefault();s=Math.max(0,Math.min(b.rows*b.columns-1,s));canvas.dataset.selected=String(s);onSelect(b.offset+s);};root.append(el);});
}
function drawGrids(id,values,blocks,scale){
  [...$(id).querySelectorAll('canvas')].forEach((canvas,i)=>{const b=blocks[i],ctx=canvas.getContext('2d');ctx.fillStyle='#1b2528';ctx.fillRect(0,0,canvas.width,canvas.height);for(let r=0;r<b.rows;r++)for(let c=0;c<b.columns;c++){ctx.fillStyle=color(values[b.offset+r*b.columns+c]||0,scale);ctx.fillRect(c*8,r*8,7,7);}});
}
function inspectWeight(index){
  if(!trace)return;lastWeightIndex=index;const b=trace.parameter_blocks.find(b=>index>=b.offset&&index<b.offset+b.rows*b.columns),i=trace.parameter_blocks.indexOf(b),row=Math.floor((index-b.offset)/b.columns),col=(index-b.offset)%b.columns;
  const g=availableGradients(),updated=['before-update','updated'].includes(phase().type);
  $('weightDetail').innerHTML=`<b>Parameter ${index} · ${esc(blockLabel(b))} [${row}, ${col}]</b><br>Weight before: ${signed(trace.weights_before[index])} · current contribution: ${signed(g.local[index])} · accumulated gradient: ${signed(g.sum[index])}<br>Update: ${updated?signed(trace.weight_delta[index]):'waiting for backward pass'} · weight after: ${updated?signed(trace.weights_after[index]):'not updated yet'}<br><span class="term">Shown value: ${signed(displayedWeights[index]||0)}${b.name.includes('input')?` · input symbol “${esc(trace.alphabet[col])}”`:''}</span>`;
}
$('programForm').onsubmit=handle(async e=>{e.preventDefault();const selection=checkpointSelection||{};const tr=await api('trace',{program:$('program').value,trial:selection.trial||'',file:selection.file||''});loadTrace(tr);});
$('demo').onclick=handle(async()=>{checkpointSelection=null;loadTrace(await api('demo'));});
function downloadJSON(data,name){const a=document.createElement('a'),u=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));a.href=u;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(u),1000);}
$('exportTrace').onclick=()=>downloadJSON(trace,`godelquark-trace-step-${trace.training_step||0}.json`);

function activeHistoryTrial(){return state?.trials.find(t=>t.id===historyTrialID);}
async function checkpoint(id,file){const key=id+'/'+file;if(!checkpointCache.has(key))checkpointCache.set(key,await api(`checkpoint?trial=${encodeURIComponent(id)}&file=${encodeURIComponent(file)}`));return checkpointCache.get(key);}
async function renderHistory(){
  const tr=activeHistoryTrial();if(!tr||!tr.snapshots.length){$('historyEmpty').hidden=false;$('historyGrids').innerHTML='';$('snapshotCount').textContent='No snapshots yet';return;}
  const request=++historyRequest;snapshotIndex=Math.max(0,Math.min(snapshotIndex,tr.snapshots.length-1));const s=tr.snapshots[snapshotIndex];
  $('historySlider').max=tr.snapshots.length-1;$('historySlider').value=snapshotIndex;$('snapshotCount').textContent=`${tr.snapshots.filter(s=>s.minute>=0).length} minute snapshots`;$('historyEnd').textContent=`${clock(tr.snapshots.at(-1).seconds)} available · ${tr.config.max_seconds/60} min limit`;
  try{
    const results=await Promise.all([checkpoint(tr.id,s.file),checkpoint(tr.id,tr.snapshots[0].file),checkpoint(tr.id,tr.snapshots[Math.max(0,snapshotIndex-1)].file)]);
    if(request!==historyRequest)return;
    [historyCurrent,historyInitial,historyPrevious]=results;
    $('historyEmpty').hidden=true;$('snapshotTime').textContent=s.minute>=0?`Minute ${s.minute}`:clock(s.seconds);$('snapshotMeta').textContent=`${s.label} · ${s.step.toLocaleString()} updates · ${s.seconds.toFixed(2)} active seconds`;
    const blocks=checkpointBlocks(historyCurrent);
    if(!$('historyGrids').children.length||$('historyGrids').children.length!==blocks.length)makeGrids('historyGrids',blocks,inspectHistoryWeight);
    const mode=$('historyMode').value,base=mode==='difference'?historyInitial.weights:historyPrevious.weights;
    const values=historyCurrent.weights.map((v,i)=>mode==='weights'?v:v-base[i]);
    drawGrids('historyGrids',values,blocks,mode==='weights'?2:1);
    $('historyLegend').textContent=`Fixed color scale: ±${mode==='weights'?2:1} across all snapshots. Teal is positive; coral is negative. ${mode==='weights'?'These are actual saved weights.':'Differences use actual saved checkpoints.'} Click for exact values.`;
    if(window.updateScan&&!$('space').hidden)window.updateScan();
  }catch(err){notice(err.message,true);}
}
function inspectHistoryWeight(i){
  if(!historyCurrent)return;const block=checkpointBlocks(historyCurrent).find(b=>i>=b.offset&&i<b.offset+b.rows*b.columns),row=Math.floor((i-block.offset)/block.columns),col=(i-block.offset)%block.columns;
  $('historyDetail').innerHTML=`<b>Parameter ${i} · ${esc(blockLabel(block))} [${row}, ${col}]</b><br>Minute 0: ${signed(historyInitial.weights[i])} → selected snapshot: ${signed(historyCurrent.weights[i])}<br>Change since initialization: ${signed(historyCurrent.weights[i]-historyInitial.weights[i])} · since previous snapshot: ${signed(historyCurrent.weights[i]-historyPrevious.weights[i])}`;
}
$('historyTrial').onchange=()=>{historyTrialID=$('historyTrial').value;snapshotIndex=0;$('historyGrids').innerHTML='';renderHistory();};
$('historySlider').oninput=()=>{clearInterval(historyTimer);historyTimer=null;$('historyPlay').textContent='▶ Animate snapshots';snapshotIndex=Number($('historySlider').value);renderHistory();};
$('historyMode').onchange=renderHistory;
$('historyPlay').onclick=()=>{if(historyTimer){clearInterval(historyTimer);historyTimer=null;$('historyPlay').textContent='▶ Animate snapshots';return;}const tr=activeHistoryTrial();if(!tr||tr.snapshots.length<2){notice('Two snapshots are needed. The first minute checkpoint will appear after 60 active seconds.');return;}$('historyPlay').textContent='Ⅱ Pause animation';historyTimer=setInterval(()=>{const t=activeHistoryTrial();snapshotIndex=(snapshotIndex+1)%t.snapshots.length;renderHistory();},1000);};
let comparedIndex=0;
$('compareInitial').onclick=()=>{if(snapshotIndex!==0){comparedIndex=snapshotIndex;snapshotIndex=0;}else snapshotIndex=comparedIndex;renderHistory();};
$('inspectSnapshot').onclick=handle(async()=>{const tr=activeHistoryTrial();if(!tr)throw new Error('Start a trial first.');const file=tr.snapshots[snapshotIndex].file;checkpointSelection={trial:tr.id,file};loadTrace(await api('trace',{program:$('program').value,...checkpointSelection}));tab('replay');});
function downloadLink(id,file){return `/api/download?trial=${encodeURIComponent(id)}&file=${encodeURIComponent(file)}`;}
$('downloadSnapshot').onclick=()=>{const tr=activeHistoryTrial();if(tr)location.href=downloadLink(tr.id,tr.snapshots[snapshotIndex].file);};
$('resumeSnapshot').onclick=handle(async()=>{const tr=activeHistoryTrial();if(!tr)throw new Error('No checkpoint selected.');await api('load',{trial:tr.id,file:tr.snapshots[snapshotIndex].file});notice('Checkpoint loaded and paused. Click Resume when ready.');await refresh();tab('training');});

$('trainForm').onsubmit=handle(async e=>{e.preventDefault();await api('start',{architecture:$('architecture').value,seed:Number($('seed').value),rate:Number($('rate').value),optimizer:$('optimizer').value,mode:$('curriculum').value,max_seconds:Number($('minutes').value)*60,max_steps:Number($('maxSteps').value)});checkpointSelection=null;await refresh();notice('Training started on this MacBook. Minute 0 is already saved.');});
for(const [id,path,message]of [['pauseTrain','pause','Training paused; checkpoint saved.'],['resumeTrain','resume','Training resumed.'],['saveTrain','save','Checkpoint saved, including optimizer state.'],['stopTrain','stop','Trial stopped; final checkpoint saved.']]){$(id).onclick=handle(async()=>{await api(path,{});await refresh();notice(message);});}
$('evaluate').onclick=handle(async()=>{await api('evaluate',{});await refresh();notice('Withheld evaluation recorded in the trial log.');});
function drawLoss(){
  const canvas=$('lossChart'),ctx=canvas.getContext('2d'),history=state?.trial?.history||[],w=canvas.width,h=canvas.height;ctx.clearRect(0,0,w,h);ctx.font='12px system-ui';ctx.fillStyle='#98aba8';
  ctx.fillText('Development loss',10,18);ctx.fillText('Training updates →',w-120,h-5);
  if(history.length<2){ctx.fillText('The curve appears as training progresses.',20,h/2);return;}
  const min=0,max=Math.max(.8,...history.map(p=>p.loss)),last=history.at(-1).step;
  for(let i=0;i<4;i++){const y=35+i*(h-65)/3;ctx.strokeStyle='#314144';ctx.beginPath();ctx.moveTo(40,y);ctx.lineTo(w-15,y);ctx.stroke();ctx.fillStyle='#98aba8';ctx.fillText((max*(1-i/3)).toFixed(2),0,y+4);}
  ctx.strokeStyle='#66d8bc';ctx.lineWidth=2;ctx.beginPath();history.forEach((p,i)=>{const x=40+p.step/last*(w-55),y=35+(1-(p.loss-min)/(max-min))*(h-65);i?ctx.lineTo(x,y):ctx.moveTo(x,y);});ctx.stroke();
}
function renderScores(){
  const tr=state.trial;if(!tr?.scores?.length){$('scores').textContent='No withheld evaluation has been run. Pause the model to assess it.';return;}
  $('scores').innerHTML=`<p class="caption">Evaluated at update ${tr.evaluated_step.toLocaleString()}${tr.evaluated_step!==tr.step?' · older than the current model':''}</p><table><thead><tr><th>Test group</th><th>Programs</th><th>All bits correct</th><th>Per-bit accuracy</th><th>Always-zero baseline</th></tr></thead><tbody>${tr.scores.map(s=>`<tr><td>${esc(s.group.replaceAll('_',' '))}</td><td>${s.count}</td><td>${percent(s.exact_accuracy)}</td><td>${percent(s.bit_accuracy)}</td><td>${percent(s.all_zero_exact_accuracy)}</td></tr>`).join('')}</tbody></table><details><summary>Inspect failing examples</summary>${tr.scores.map(s=>s.failures.map(f=>`<p class="failures">${esc(f.program)} · expected [${f.target}] · predicted [${f.prediction}]</p>`).join('')).join('')}</details>`;
}
let refreshing=false;
async function refresh(){
  if(refreshing)return;refreshing=true;
  try{
    state=await api('state');const tr=state.trial;
    $('trialStatus').textContent=tr?tr.status[0].toUpperCase()+tr.status.slice(1):'Ready when you are';$('trainingTime').textContent=clock(tr?.seconds||0);$('trainingSteps').textContent=(tr?.step||0).toLocaleString();$('budget').textContent=clock(Math.max(0,state.budget_seconds-state.used_seconds));$('trialProgram').textContent=tr?.last_program||'No program processed yet.';
    $('pauseTrain').disabled=tr?.status!=='running';$('resumeTrain').disabled=tr?.status!=='paused';$('saveTrain').disabled=!tr;$('stopTrain').disabled=!tr||!['running','paused'].includes(tr.status);$('evaluate').disabled=!tr||tr.status==='running';$('trainForm').querySelector('button').disabled=!!tr&&['running','paused'].includes(tr.status);
    if(tr?.history?.length){const last=tr.history.at(-1);$('devScore').textContent=`Known-structure development: ${percent(last.development_accuracy)} exact accuracy · loss ${num(last.loss)} at step ${last.step.toLocaleString()}. Not a generalization score.`;}
    if(tr?.error)notice(tr.error,true);
    if(!$('training').hidden)drawLoss();renderScores();
    $('trials').innerHTML=state.trials.length?state.trials.map(t=>`<div class="trial-item"><div><strong>${esc(t.id)}</strong><small>${esc(t.status)} · seed ${t.config.seed} · ${esc(t.config.optimizer)} ${t.config.rate} · ${esc(t.config.mode)} · ${clock(t.seconds)} · ${t.step.toLocaleString()} updates</small><small>${esc(t.host)}</small></div><div><a href="${downloadLink(t.id,'summary.json')}">Summary</a><a href="${downloadLink(t.id,'events.jsonl')}">Trial log</a></div></div>`).join(''):'No trials yet.';
    if(!historyTrialID&&state.trials.length)historyTrialID=state.trials[0].id;
    const select=$('historyTrial'),oldOptions=[...select.options].map(o=>o.value).join(',');
    if(oldOptions!==state.trials.map(t=>t.id).join(',')){select.innerHTML=state.trials.map(t=>`<option value="${esc(t.id)}">${esc(t.id)} · ${esc(t.status)}</option>`).join('')||'<option value="">Start a trial to collect snapshots</option>';select.value=historyTrialID;}
    [...select.options].forEach(o=>{const t=state.trials.find(t=>t.id===o.value);if(t)o.textContent=`${t.id} · ${t.status}`;});
    if(!$('history').hidden)renderHistory();
    if(!$('space').hidden&&$('scanSource').value==='history')renderHistory();
  }catch(err){notice(`Connection: ${err.message}`,true);}finally{refreshing=false;}
}
$('curriculum').insertAdjacentHTML('beforeend','<option value="single">One output · parentheses retained · no &gt;</option>');
$('trainForm').insertAdjacentHTML('afterbegin','<label>Architecture<select id="architecture"><option value="rnn">Original RNN · 4,023 slots</option><option value="moe">GödelQuark MoE · 14,392 parameters</option></select></label>');
$('architecture').onchange=()=>{if($('architecture').value==='moe'){$('curriculum').value='single';$('rate').value='0.0001';$('minutes').value='3';$('maxSteps').value='500000';}};
const trainingCaption=$('trainForm').nextElementSibling;
trainingCaption.textContent='Training is local on this MacBook. Remaining combined allowance is shown in the status panel. Single-output mode uses inputs like ((1&0)|1). and trains only the first head; seven heads and the > input column remain unused.';
handle(async()=>{
  loadTrace(await api('demo'));await refresh();
  const q=new URLSearchParams(location.search);
  if(q.has('trial')&&q.has('checkpoint')&&q.has('program')){
    checkpointSelection={trial:q.get('trial'),file:q.get('checkpoint')};
    loadTrace(await api('trace',{program:q.get('program'),...checkpointSelection}));frame=trace.forward.steps.length+1;renderReplay();
    if(q.has('intervention')){
      const mode=q.get('intervention'),expert=Number(q.get('expert')),at=Number(q.get('at'));
      if(!['disable','force','uniform'].includes(mode)||!Number.isInteger(expert)||expert<0||expert>3||!Number.isInteger(at)||at< -1||at>=trace.program.length)throw new Error('Invalid replay intervention');
      $('interventionMode').value=mode;$('interventionExpert').value=String(expert);$('interventionWhere').value=at<0?'all':'current';if(at>=0){frame=at+1;renderReplay();}
      await $('runIntervention').onclick();
    }
  }else if(state.trial?.config.mode==='single'){loadTrace(await api('trace',{program:'((1&0)|1).'}));}
  setInterval(refresh,2000);
})();
