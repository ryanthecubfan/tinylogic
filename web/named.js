'use strict';
window.NamedInputUI = (() => {
  const $ = id => document.getElementById(id);
  let bits = [], change, payload, generation = 0;
  const ns = 'http://www.w3.org/2000/svg';
  function el(tag, attrs = {}, text) {
    const node = document.createElementNS(ns, tag);
    Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, value));
    if (text !== undefined) node.textContent = text;
    return node;
  }
  function drawButtons() {
    $('registerBits').replaceChildren(...bits.map((bit, i) => {
      const button = document.createElement('button'), name = String.fromCharCode(65 + i);
      button.type = 'button'; button.textContent = `${name} = ${bit}`;
      button.setAttribute('aria-label', `Input ${name}, value ${bit}`);
      button.setAttribute('aria-pressed', String(Boolean(bit)));
      button.onclick = () => { bits[i] = 1 - bits[i]; drawButtons(); change(); };
      return button;
    }));
  }
  function invalidate() { generation++; $('tableStatus').textContent = ''; $('truthRows').replaceChildren(); }
  function prepare(width) {
    if (bits.length !== width) { bits = Array(width).fill(0); if (width) bits[0] = 1; }
    $('registerPanel').hidden = !width; $('wiringPanel').hidden = !width;
    $('truthTable').disabled = !width; drawButtons(); invalidate();
  }
  function render(inspection, step) {
    if (!inspection.register_width) return;
    const circuit = inspection.circuit;
    if (!circuit) { $('wiring').textContent = inspection.circuit_error || 'No wiring diagram for this expression.'; return; }
    if (circuit.nodes.length > 120) { $('wiring').textContent = 'This circuit is too large for the compact diagram. Model execution and stepping remain available.'; return; }
    const positions = new Map(), depths = new Map(), levels = new Map();
    circuit.nodes.forEach(node => {
      const depth = node.inputs?.length ? 1 + Math.max(...node.inputs.map(id => depths.get(id))) : 0;
      depths.set(node.id, depth); if (!levels.has(depth)) levels.set(depth, []); levels.get(depth).push(node);
    });
    const maxDepth = Math.max(...depths.values()), height = Math.max(260, 65 * Math.max(...[...levels.values()].map(a => a.length)));
    const width = Math.max(650, (maxDepth + 1) * 145 + 80);
    levels.forEach((nodes, depth) => nodes.forEach((node, i) => positions.set(node.id, { x: 55 + depth * (width - 110) / Math.max(1, maxDepth), y: (i + 1) * height / (nodes.length + 1) })));
    const svg = el('svg', { viewBox: `0 0 ${width} ${height}`, role: 'img', 'aria-label': 'Circuit wiring: each named input is shared by all gates that reference it.' });
    circuit.nodes.forEach(node => (node.inputs || []).forEach((source, inputIndex) => {
      const from = positions.get(source), to = positions.get(node.id), active = source === `input-${step?.symbol}`;
      const inputY = to.y + (inputIndex - (node.inputs.length - 1) / 2) * 16;
      svg.append(el('path', { d: `M ${from.x + 26} ${from.y} C ${(from.x + to.x) / 2} ${from.y}, ${(from.x + to.x) / 2} ${inputY}, ${to.x - 26} ${inputY}`, class: active ? 'wire active' : 'wire', 'data-source': source }));
    }));
    circuit.nodes.forEach(node => {
      const p = positions.get(node.id), active = node.kind === 'input' && node.label === step?.symbol;
      const group = el('g', { class: `circuit-node ${active ? 'active' : ''}`, 'data-node': node.id });
      group.append(el('rect', { x: p.x - 26, y: p.y - 19, width: 52, height: 38, rx: node.kind === 'input' ? 19 : 7 }));
      const label = node.kind === 'input' ? `${node.label}:${inspection.register[node.label.charCodeAt(0) - 65]}` : node.label;
      group.append(el('text', { x: p.x, y: p.y + 5, 'text-anchor': 'middle' }, label));
      if (node.id === circuit.root) group.append(el('text', { x: p.x, y: p.y + 39, 'text-anchor': 'middle', class: 'output-label' }, 'output'));
      svg.append(group);
    });
    $('wiring').replaceChildren(svg);
  }
  async function table() {
    await change();
    const id = ++generation; $('tableStatus').textContent = 'Running the selected model for every assignment…'; $('truthRows').replaceChildren();
    try {
      const response = await fetch('/api/named-table', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ ...payload(), all_register_bits: $('allRegisterBits').checked }) });
      const result = await response.json(); if (!response.ok) throw Error(result.error || 'Truth table failed'); if (id !== generation) return;
      $('tableStatus').textContent = `${result.correct}/${result.count} correct. Model outputs compared with a separate exact checker. Unvaried inputs retain their register values. Click a row to replay it.`;
      const table = document.createElement('table'), head = document.createElement('thead'), body = document.createElement('tbody'), hr = document.createElement('tr');
      [...result.varied_inputs.map(i => String.fromCharCode(65 + i)), 'Model', 'Expected', 'Check'].forEach(label => { const th = document.createElement('th'); th.textContent = label; hr.append(th); }); head.append(hr);
      result.rows.forEach(row => {
        const tr = document.createElement('tr'); tr.tabIndex = 0; tr.setAttribute('aria-label', `Replay register ${row.register.join('')}`);
        [...result.varied_inputs.map(i => row.register[i]), row.error ? 'ERROR' : row.rejected ? 'REJECT' : row.output, row.expected, row.correct ? 'PASS' : 'FAIL'].forEach(value => { const td = document.createElement('td'); td.textContent = value; tr.append(td); });
        const replay = () => { bits = [...row.register]; drawButtons(); change(); };
        tr.onclick = replay; tr.onkeydown = event => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); replay(); } }; body.append(tr);
      });
      table.append(head, body); $('truthRows').replaceChildren(table);
    } catch (error) { if (id === generation) $('tableStatus').textContent = error.message; }
  }
  function setup(onChange, getPayload) {
    change = onChange; payload = getPayload;
    $('truthTable').onclick = table;
    $('xorExample').onclick = () => { $('program').value = '((A|B)&(!(A&B))).'; change(); };
    $('allRegisterBits').onchange = invalidate;
    $('program').addEventListener('input', invalidate);
  }
  return { setup, prepare, render, invalidate, register: () => [...bits] };
})();
