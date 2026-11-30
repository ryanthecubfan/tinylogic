'use strict';
(() => {
  const $=id=>document.getElementById(id),esc=x=>String(x).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])),pct=x=>(x*100).toFixed(1)+'%';
  let report,page=0;
  const number=x=>Math.abs(x)>0&&Math.abs(x)<.0001?x.toExponential(3):x.toFixed(4);
  function metric(c){const kind=$('breakdown').value;return kind==='overall'?c.overall:c[kind][$('subset').value];}
  function matches(row){const kind=$('breakdown').value,v=$('subset').value;return kind==='overall'||kind==='groups'&&row.group===v||kind==='operators'&&row.operators.includes(v)||kind==='depths'&&String(row.depth)===v;}
  function renderSummary(){
    $('checkupSummary').innerHTML='<table><thead><tr><th>Condition</th><th>Correct</th><th>Accuracy</th><th>Harmed</th><th>Helped</th><th>Mean loss</th><th>Mean |Δ P(1)|</th></tr></thead><tbody>'+report.conditions.map(c=>{const m=metric(c);return `<tr><td>${esc(c.label)}</td><td>${m.correct}/${m.count}</td><td>${pct(m.accuracy)}</td><td>${m.harmed}</td><td>${m.helped}</td><td>${number(m.mean_loss)}</td><td>${number(m.mean_abs_probability_change)}</td></tr>`;}).join('')+'</tbody></table>';
    renderCases();
  }
  function safeLink(link){const u=new URL(link,location.origin);if(u.origin!==location.origin||u.pathname!=='/')throw new Error('Unexpected replay link');return u.pathname+u.search;}
  function renderCases(){
    const ci=Number($('condition').value),filter=$('caseFilter').value;
    const cases=report.cases.filter(r=>{if(!matches(r))return false;const b=r.predictions[0],p=r.predictions[ci];return filter==='all'||filter==='harmed'&&b.correct&&!p.correct||filter==='helped'&&!b.correct&&p.correct||filter==='changed'&&b.bit!==p.bit;});
    page=Math.min(page,Math.max(0,Math.ceil(cases.length/30)-1));const start=page*30;
    $('caseCount').textContent=`${cases.length} cases match; showing ${cases.length?start+1:0}–${Math.min(start+30,cases.length)}. Links use the exact recorded checkpoint.`;
    $('previousCases').disabled=page===0;$('nextCases').disabled=start+30>=cases.length;
    $('caseTable').innerHTML='<table><thead><tr><th>Expression</th><th>Target</th><th>Normal bit / P(1)</th><th>Changed bit / P(1)</th><th>Depth</th><th>Inspect</th></tr></thead><tbody>'+cases.slice(start,start+30).map(r=>{const b=r.predictions[0],p=r.predictions[ci];return `<tr><td><code>${esc(r.program)}</code><br><small>${esc(r.group)}</small></td><td>${r.target}</td><td>${b.bit} / ${pct(b.probability)}</td><td>${p.bit} / ${pct(p.probability)}</td><td>${r.depth}</td><td><a href="${esc(safeLink(p.debugger_url))}" target="_blank" rel="noopener">Replay comparison ↗</a></td></tr>`;}).join('')+'</tbody></table>';
  }
  function changeBreakdown(){const kind=$('breakdown').value,keys=kind==='overall'?['all']:Object.keys(report.conditions[0][kind]).sort((a,b)=>kind==='depths'?Number(a)-Number(b):a.localeCompare(b));$('subset').innerHTML=keys.map(k=>`<option value="${esc(k)}">${esc(kind==='overall'?'All examples':kind==='depths'?'Depth '+k:k)}</option>`).join('');$('subset').disabled=kind==='overall';page=0;renderSummary();}
  async function init(){
    const trial=new URLSearchParams(location.search).get('trial');if(!trial)throw new Error('Open this report with a trial ID.');
    const url='/api/download?trial='+encodeURIComponent(trial)+'&file=expert-checkup.json',response=await fetch(url);if(!response.ok)throw new Error('No saved expert checkup was found for this trial.');report=await response.json();
    if(report.schema!=='godelquark.expert-checkup.v1'||report.conditions.length!==6)throw new Error('Unsupported report format');
    $('rawReport').href=url;$('checkupNotice').textContent='Completed report · no training or live weight changes';$('checkupMeta').textContent=`${report.trial_id} · update ${report.step.toLocaleString()} · ${report.cases.length} examples · ${report.checkpoint}`;$('checkupCaution').textContent=report.note;
    $('condition').innerHTML=report.conditions.map((c,i)=>`<option value="${i}">${esc(c.label)}</option>`).join('');$('condition').value='1';
    $('breakdown').onchange=changeBreakdown;$('subset').onchange=()=>{page=0;renderSummary();};$('condition').onchange=$('caseFilter').onchange=()=>{page=0;renderCases();};$('previousCases').onclick=()=>{page--;renderCases();};$('nextCases').onclick=()=>{page++;renderCases();};
    $('routingTable').innerHTML='<table><thead><tr><th>Character</th><th>Occurrences</th><th>Expert 0</th><th>Expert 1</th><th>Expert 2</th><th>Expert 3</th></tr></thead><tbody>'+Object.entries(report.routing_by_symbol).sort(([a],[b])=>a.localeCompare(b)).map(([s,v])=>`<tr><td><code>${esc(s)}</code></td><td>${report.symbol_counts[s]}</td>${v.map(x=>`<td>${pct(x)}</td>`).join('')}</tr>`).join('')+`<tr><td>All characters</td><td>${Object.values(report.symbol_counts).reduce((a,b)=>a+b,0)}</td>${report.mean_routing.map(x=>`<td>${pct(x)}</td>`).join('')}</tr></tbody></table>`;
    changeBreakdown();
  }
  init().catch(err=>{$('checkupNotice').textContent=err.message;});
})();
