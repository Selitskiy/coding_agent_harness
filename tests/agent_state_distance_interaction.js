/* DOM/Plotly contract checks; the source and payload come from generated HTML. */
function checkDistanceInteraction(clickScript, payload) {
  let handler;
  const updates = new Map();
  function node(text = '') {
    return {textContent: text, children: [], append(...items) { this.children.push(...items); },
      replaceChildren(...items) { this.children = items; }};
  }
  const details = node();
  const graph = {on(name, callback) { if (name === 'plotly_click') handler = callback; }};
  let heatClick;
  const heat = {on(name, callback) { if (name === 'plotly_click') heatClick = callback; }};
  const controls = {'trajectory-plot':graph, 'point-details':details, recurrence:heat,
    'trajectory-data':node(JSON.stringify(payload)), matches:node(), 'reset-recurrence':node(),
    speed:{value:payload.diagnostics?.speed}, age:{value:payload.diagnostics?.unit},
    radius:{value:0.1}, window:{value:256,checkValidity:()=>true}};
  const document = {
    getElementById(id) { return controls[id]; },
    querySelectorAll() { return []; },
    createElement() { return node(); },
    createTextNode(text) { return node(text); }
  };
  const Plotly = {
    restyle(target, update, traces) {
      if (target === graph) updates.set(traces[0], update);
      else Object.assign(target.data[traces[0]], {x:update.x[0], y:update.y[0]});
    },
    newPlot(target, traces) {target.data = traces;},
    relayout() {}
  };
  new Function('document', 'Plotly', 'atob', clickScript)(document, Plotly, v => Buffer.from(v,'base64').toString('latin1'));
  const assert = (condition, message) => { if (!condition) throw new Error(message); };
  const equal = (a, b, message) => assert(JSON.stringify(a) === JSON.stringify(b), message);
  const highlight = n => updates.get(payload.highlights[n]);
  const click = point => handler({points: [point]});
  const find = (ri, index) => payload.runs[ri].points.find(p => p.observation === index) || payload.runs[ri].extra_points[index];
  const content = value => value.textContent + value.children.map(content).join('');
  const d = payload.distance;
  assert(typeof handler === 'function', 'click handler registered');
  if (d.alignment === 'final') {
    const omitted = d.records.find(r => !payload.runs[0].points.some(p => p.observation === r.observation));
    assert(omitted, 'fixture has observations omitted from PCA display');
    const point = find(0, omitted.observation);
    click({customdata: ['distance', omitted.observation]});
    equal(highlight(0).x[0], [point.coordinates[0]], 'distance click highlights one 2D location');
    equal(highlight(1).z[0], [point.coordinates[2]], 'distance click highlights one 3D location');
    equal(highlight(2).x[0], [point.timeline_x], 'prediction error uses the same time axis');
    equal(highlight(3).y[0], [omitted.distance], 'selected value uses the full curve');
    assert(content(details).includes('Distance to final exported state'), 'distance value identified');
    assert(content(details).includes('Line: ' + point.line), 'source line identified');
    click({customdata: [0, 0]});
    equal(highlight(2).x[0], [], 'the initial observation has no prediction error');
    equal(highlight(3).x[0], [0], 'clicking the initial point selects the start of the curve');
    click({customdata: [0, payload.runs[0].points.length - 1]});
    equal(highlight(3).x[0], [1], 'sampled end point selects full-resolution progress 1');
    equal(highlight(3).y[0], [0], 'the final distance is zero');
    const k = omitted.observation;
    heatClick({points:[{x:0,y:k}]});
    equal(highlight(0).x[0], [point.coordinates[0],find(0,0).coordinates[0]], 'recurrence click highlights both states');
    equal(highlight(3).x[0], [omitted.position,0], 'both states selected on the timeline');
    equal(heat.data[2].x, [0], 'selected recurrence column');
    equal(heat.data[2].y, [k], 'selected recurrence row');
    assert(content(details).includes('Self-distance'), 'pair distance shown');
    controls.window.value = 3;
    controls.window.oninput();
    assert(controls.matches.textContent.includes('2–3 observations'), 'interactive lookback');
    controls['reset-recurrence'].onclick();
    equal(controls.window.value, d.options.recurrence_window, 'lookback restored');
  } else if (d.alignment === 'dtw') {
    const lookup = new Map();
    d.records.forEach((r, k) => { if (!lookup.has(r.a_lower)) lookup.set(r.a_lower, []); lookup.get(r.a_lower).push(k); });
    const selected = payload.runs[0].points.find(p => (lookup.get(p.observation) || []).length > 1);
    if (selected) {
      const pi = payload.runs[0].points.indexOf(selected), positions = lookup.get(selected.observation);
      click({customdata: [0, pi]});
      equal(highlight(3).x[0], positions.map(k => d.records[k].position), 'all distances for selected A state');
      equal(highlight(4).x[0], positions.map(k => d.records[k].b_lower), 'all heatmap B matches');
      equal(highlight(4).y[0], positions.map(() => selected.observation), 'repeated A index retained');
      assert(highlight(0).x[0].length === positions.length + 1, 'selected state plus all partners highlighted');
    }
    const selectedB = payload.runs[1].points.find(p => d.records.filter(r => r.b_lower === p.observation).length > 1);
    if (selectedB) {
      const positions = d.records.flatMap((r, k) => r.b_lower === selectedB.observation ? [k] : []);
      click({customdata: [1, payload.runs[1].points.indexOf(selectedB)]});
      equal(highlight(4).y[0], positions.map(k => d.records[k].a_lower), 'reverse many-to-one lookup');
      equal(highlight(4).x[0], positions.map(() => selectedB.observation), 'repeated B index retained');
    }
    const k = Math.min(2, d.records.length - 1), record = d.records[k];
    click({customdata: ['distance', k]});
    equal(highlight(3).x[0], [record.position], 'distance click selects exactly one pair');
    equal(highlight(0).x[0], [find(0, record.a_lower).coordinates[0], find(1, record.b_lower).coordinates[0]], 'pair locations match sources');
    const excluded = payload.runs[0].points.find(p => !lookup.has(p.observation));
    if (excluded) {
      click({customdata: [0, payload.runs[0].points.indexOf(excluded)]});
      equal(highlight(3).x[0], [], 'unsampled state has no curve correspondence');
      assert(content(details).includes('not sampled for DTW'), 'unsampled state labelled');
    }
    const i = d.heatmap.a_indices[0], j = d.heatmap.b_indices[d.heatmap.b_indices.length - 1];
    if (!d.records.some(r => r.a_lower === i && r.b_lower === j)) {
      click({data: {meta: 'distance_heatmap'}, x: j, y: i, z: 1});
      equal(highlight(3).x[0], [], 'off-path cell does not invent DTW match');
      equal(highlight(4).x[0], [j], 'off-path cell highlighted');
      assert(content(details).includes('outside the chosen DTW path'), 'off-path cell labelled');
    }
  } else if (d.alignment === 'progress') {
    const k = d.records.findIndex(r => r.a_lower !== r.a_upper || r.b_lower !== r.b_upper);
    assert(k >= 0, 'fixture has an interpolated location');
    click({customdata: ['distance', k]});
    const r = d.records[k];
    const expected = ['a', 'b'].map((side, ri) => {
      const lower = find(ri, r[side + '_lower']).coordinates[0], upper = find(ri, r[side + '_upper']).coordinates[0];
      return lower * (1 - r[side + '_weight']) + upper * r[side + '_weight'];
    });
    equal(highlight(0).x[0], expected, 'interpolated PCA markers');
    assert(content(details).includes('Interpolated location'), 'interpolation identified');
  } else {
    click({customdata: [0, 0]});
    equal(highlight(3).x[0], [0], 'index selection linked');
  }
  return {alignment: d.alignment, passed: true};
}
if (typeof module !== 'undefined') module.exports = checkDistanceInteraction;
