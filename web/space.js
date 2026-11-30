'use strict';
// A deterministic perspective projection. Positions never depend on weight values.
(() => {
  const canvas=$('scanCanvas'),ctx=canvas.getContext('2d');
  let yaw=.55,pitch=-.28,zoom=1,points=[],values=[],scale=2,selected=0,drag=null,moved=false,timer=null,raf=0;
  let rows=[],blocks=[],sourceLabel='';
  function schedule(){if(!raf)raf=requestAnimationFrame(()=>{raf=0;draw();});}
  function blockOf(i){return blocks.findIndex(b=>i>=b.offset&&i<b.offset+b.rows*b.columns);}
  function position(i){
    const side=Math.ceil(Math.cbrt(values.length)),mid=(side-1)/2;
    if($('scanLayout').value==='cube')return [(i%side-mid)*20/side,(Math.floor(i/side)%side-mid)*20/side,(Math.floor(i/(side*side))-mid)*20/side];
    const bi=blockOf(i),b=blocks[bi],j=i-b.offset;
    return [(j%b.columns-(b.columns-1)/2)*.36,(Math.floor(j/b.columns)-(b.rows-1)/2)*.36,(bi-(blocks.length-1)/2)*Math.min(4.6,24/blocks.length)];
  }
  function project(v,w,h){
    const x=v[0]*Math.cos(yaw)+v[2]*Math.sin(yaw),z=-v[0]*Math.sin(yaw)+v[2]*Math.cos(yaw),y=v[1]*Math.cos(pitch)-z*Math.sin(pitch),zz=v[1]*Math.sin(pitch)+z*Math.cos(pitch);
    const k=Math.min(w,h)*1.8*zoom/(zz+65);return {x:w/2+x*k,y:h/2+y*k,z:zz,k};
  }
  function draw(){
    if($('space').hidden)return;
    const rect=canvas.getBoundingClientRect(),dpr=Math.min(devicePixelRatio||1,2),w=rect.width,h=rect.height;
    if(!w||!h)return;if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);}
    ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);ctx.fillStyle='#101719';ctx.fillRect(0,0,w,h);
    const bg=ctx.createRadialGradient(w/2,h/2,10,w/2,h/2,w*.6);bg.addColorStop(0,'#213432');bg.addColorStop(1,'#101719');ctx.fillStyle=bg;ctx.fillRect(0,0,w,h);
    // Wireframe gives orientation without suggesting a biological structure.
    ctx.strokeStyle='#36534c';ctx.lineWidth=.8;
    const corners=[];for(let a=0;a<8;a++)corners.push(project([(a&1?1:-1)*10,(a&2?1:-1)*10,(a&4?1:-1)*10],w,h));
    for(let a=0;a<8;a++)for(const bit of [1,2,4]){const b=a^bit;if(b>a){ctx.beginPath();ctx.moveTo(corners[a].x,corners[a].y);ctx.lineTo(corners[b].x,corners[b].y);ctx.stroke();}}
    points=[];const filter=$('scanBlock').value,slice=Number($('scanSlice').value);
    const side=Math.ceil(Math.cbrt(values.length));
    for(let i=0;i<values.length;i++){
      if(filter.startsWith('group:')&&!blocks[blockOf(i)].name.startsWith(filter.slice(6)+'_'))continue;
      if(filter!=='all'&&!filter.startsWith('group:')&&blockOf(i)!==Number(filter))continue;
      if(Math.floor(i/(side*side))>slice)continue;
      points.push({i,v:values[i],...project(position(i),w,h)});
    }
    points.sort((a,b)=>b.z-a.z);
    for(const p of points){
      const intensity=Math.min(1,Math.abs(p.v)/scale),radius=Math.max(1.1,p.k*.095)*(p.i===selected?1.55:1);
      ctx.globalAlpha=.45+.55*intensity;ctx.fillStyle=color(p.v,scale);
      if(intensity>.2){ctx.shadowColor=p.v<0?'#f39586':'#66d8bc';ctx.shadowBlur=3+7*intensity;}else ctx.shadowBlur=0;
      ctx.beginPath();ctx.arc(p.x,p.y,radius,0,Math.PI*2);ctx.fill();
    }
    ctx.globalAlpha=1;ctx.shadowBlur=0;
    const p=points.find(p=>p.i===selected);
    if(p){ctx.strokeStyle='#e7cb84';ctx.lineWidth=1.5;ctx.beginPath();ctx.arc(p.x,p.y,7,0,Math.PI*2);ctx.stroke();ctx.fillStyle='#e7cb84';ctx.font='12px ui-monospace';ctx.fillText(`#${selected}`,p.x+11,p.y-9);}
    ctx.fillStyle='#8ca7a1';ctx.font='11px ui-monospace';ctx.fillText(`${points.length.toLocaleString()} visible / ${values.length.toLocaleString()} parameters`,18,h-17);
  }
  function inspect(){
    if(!blocks.length||!values.length)return;const bi=blockOf(selected),b=blocks[bi],index=selected-b.offset,row=Math.floor(index/b.columns),col=index%b.columns;
    const alphabet=$('scanSource').value==='history'?(historyCurrent.alphabet||'01&|!()>.'):trace.alphabet;
    $('scanDetail').innerHTML=`<b>Parameter ${selected} · ${esc(blockLabel(b))} [${row}, ${col}]</b><br>${esc(sourceLabel)}: <b>${signed(values[selected]||0)}</b>${$('scanSource').value==='history'&&historyInitial?`<br>Initial weight: ${signed(historyInitial.weights[selected])} · snapshot weight: ${signed(historyCurrent.weights[selected])}`:''}<br>${b.name.includes('input')?`Input symbol “${esc(alphabet[col])}” → destination ${row}.`:b.name.includes('recurrent')||b.name==='memory_to_memory'?`Previous memory ${col} → destination ${row}; reused at each character.`:b.columns===1?`Additive bias ${row}.`:`Memory ${col} → output ${row}.`}`;
  }
  function update(){
    if(!trace)return;
    const source=$('scanSource').value,field=$('scanField').value;
    blocks=source==='history'&&historyCurrent?checkpointBlocks(historyCurrent):trace.parameter_blocks;
    if(source==='history'){
      if(!historyCurrent){$('scanMoment').textContent='Waiting for a saved snapshot';if(activeHistoryTrial())renderHistory();return;}
      const tr=activeHistoryTrial(),s=tr?.snapshots[snapshotIndex];if(!s)return;
      values=historyCurrent.weights.map((v,i)=>field==='weights'?v:v-(field==='previous'?historyPrevious:historyInitial).weights[i]);scale=field==='weights'?2:1;sourceLabel=field==='weights'?'Weight':field==='previous'?'Change from previous snapshot':'Change from minute 0';
      $('scanSlider').max=tr.snapshots.length-1;$('scanSlider').value=snapshotIndex;$('scanStart').textContent='Minute 0';$('scanEnd').textContent=`${clock(tr.snapshots.at(-1).seconds)} available`;$('scanBadge').textContent=s.minute>=0?`Minute ${s.minute}`:clock(s.seconds);$('scanMoment').textContent=`${s.label} · ${s.step.toLocaleString()} updates`;
    }else{
      const p=phase(),g=availableGradients();scale=field==='weights'?1:field==='update'?Math.max(trace.learning_rate,0.00001):.1;
      values=field==='weights'?(p.type==='updated'?trace.weights_after:trace.weights_before):field==='gradient'?g.local:field==='accumulated'?g.sum:(['before-update','updated'].includes(p.type)?trace.weight_delta:Array(trace.parameter_count).fill(0));sourceLabel=field==='weights'?'Weight':field==='update'?'Optimizer update':field==='gradient'?'Current gradient contribution':'Accumulated gradient';
      $('scanSlider').max=maxFrame();$('scanSlider').value=frame;$('scanStart').textContent='Forward → gradients → update';$('scanEnd').textContent=`Step ${frame} / ${maxFrame()}`;$('scanBadge').textContent=p.name;$('scanMoment').textContent=p.index>=0?`Character ${p.index+1}: ${trace.program[p.index]} · ${p.name}`:p.name;
    }
    selected=Math.min(selected,values.length-1);$('scanParameter').max=values.length-1;$('scanParameter').value=selected;
    const side=Math.ceil(Math.cbrt(values.length));if(Number($('scanSlice').max)!==side-1){$('scanSlice').max=side-1;$('scanSlice').value=side-1;}
    $('scanLayout').options[0].textContent=`${side} × ${side} × ${side} cube`;$('scanLayout').options[1].textContent=`${blocks.length} matrix planes`;
    const signature=blocks.map(b=>b.name).join(',');if($('scanBlock').dataset.layout!==signature){$('scanBlock').dataset.layout=signature;$('scanBlock').innerHTML='<option value="all">All parameters</option>'+(values.length===14392?['router','expert_0','expert_1','expert_2','expert_3','output'].map(g=>`<option value="group:${g}">${g.replaceAll('_',' ')} · whole component</option>`).join(''):'')+blocks.map((b,i)=>`<option value="${i}">${esc(blockLabel(b))}</option>`).join('');}
    $('space').querySelector('.eyebrow').textContent=`${values.length.toLocaleString()} PARAMETERS IN SPACE`;
    canvas.setAttribute('aria-label',`Interactive 3D view of ${values.length} parameters; filter a router, expert, or matrix block.`);
    $('scanScale').textContent=`Fixed color range ±${scale}`;inspect();schedule();
  }
  window.updateScan=update;
  function stop(){clearInterval(timer);timer=null;$('scanPlay').textContent='▶ Animate';}
  function step(direction){
    if($('scanSource').value==='history'){const tr=activeHistoryTrial();if(!tr)return;snapshotIndex=Math.max(0,Math.min(tr.snapshots.length-1,snapshotIndex+direction));renderHistory();}
    else{frame=Math.max(0,Math.min(maxFrame(),frame+direction));renderReplay();update();}
  }
  $('scanSource').onchange=()=>{stop();const history=$('scanSource').value==='history';$('scanField').innerHTML=history?'<option value="weights">Weight values</option><option value="difference">Change since minute 0</option><option value="previous">Change since previous snapshot</option>':'<option value="weights">Weight values</option><option value="gradient">Gradient at this backward step</option><option value="accumulated">Accumulated gradient</option><option value="update">Optimizer update</option>';if(history)renderHistory();else update();};
  $('scanField').onchange=update;$('scanLayout').onchange=schedule;$('scanBlock').onchange=schedule;$('scanSlice').oninput=schedule;
  $('scanBack').onclick=()=>{stop();step(-1);};$('scanNext').onclick=()=>{stop();step(1);};
  $('scanSlider').oninput=()=>{stop();if($('scanSource').value==='history'){snapshotIndex=Number($('scanSlider').value);renderHistory();}else{frame=Number($('scanSlider').value);renderReplay();update();}};
  $('scanPlay').onclick=()=>{
    if(timer){stop();return;}const history=$('scanSource').value==='history';if(history&&(!activeHistoryTrial()||activeHistoryTrial().snapshots.length<2)){notice('Wait for the first minute snapshot, or switch to Expression replay.');return;}
    if(history&&snapshotIndex===activeHistoryTrial().snapshots.length-1)snapshotIndex=0;if(!history&&frame===maxFrame())frame=0;
    $('scanPlay').textContent='Ⅱ Pause';timer=setInterval(()=>{if($('space').hidden){stop();return;}if(history){if(snapshotIndex>=activeHistoryTrial().snapshots.length-1){stop();return;}step(1);}else{if(frame>=maxFrame()){stop();return;}step(1);const p=phase(),c=p.index>=0?trace.program[p.index]:'';if(p.type==='before-update'&&$('breakUpdate').checked||p.index>=0&&(breakpoints.has(p.index)||$('breakParen').checked&&c===')'||$('breakOut').checked&&c==='>'))stop();}},history?1000:Number($('speed').value));
  };
  $('scanParameter').oninput=()=>{selected=Math.max(0,Math.min(values.length-1,Number($('scanParameter').value)||0));inspect();schedule();};
  $('resetCamera').onclick=()=>{yaw=.55;pitch=-.28;zoom=1;schedule();};
  canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag={x:e.clientX,y:e.clientY};moved=false;};
  canvas.onpointermove=e=>{if(!drag)return;const dx=e.clientX-drag.x,dy=e.clientY-drag.y;if(Math.abs(dx)+Math.abs(dy)>2)moved=true;yaw+=dx*.006;pitch=Math.max(-1.5,Math.min(1.5,pitch+dy*.006));drag={x:e.clientX,y:e.clientY};schedule();};
  canvas.onpointerup=e=>{drag=null;if(moved)return;const r=canvas.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top;const near=points.filter(p=>Math.hypot(p.x-x,p.y-y)<9).sort((a,b)=>a.z-b.z);if(near.length){selected=near[0].i;$('scanParameter').value=selected;inspect();schedule();}};
  canvas.onwheel=e=>{e.preventDefault();zoom=Math.max(.5,Math.min(2.8,zoom*Math.exp(-e.deltaY*.001)));schedule();};
  canvas.onkeydown=e=>{if(e.key==='ArrowLeft')yaw-=.1;else if(e.key==='ArrowRight')yaw+=.1;else if(e.key==='ArrowUp')pitch-=.1;else if(e.key==='ArrowDown')pitch+=.1;else if(e.key==='Home'){yaw=.55;pitch=-.28;zoom=1;}else return;e.preventDefault();schedule();};
  new ResizeObserver(schedule).observe(canvas);
})();
