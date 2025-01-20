// ScaRF-SLAM v2 interactive: all state in the browser, data embedded in DAT / FIG (see scarf_v2_html.py)
const $ = (id) => document.getElementById(id);
const gd = $('scene'), TS = DAT.ts, CAM = DAT.cam, G = DAT.groups, NS = 29;
let f = 0, run = 'gt_main', morph = 1.0, playing = false, timer = null, pending = false;
const COLS = {gt_main:'#56B4E9', gt_no_submap_scale:'#009E73', gt_no_scale_opt:'#E69F00', 'pert_0.1m_1deg':'#F0E442', 'pert_0.3m_3deg':'#D55E00', kiss:'#CC79A7'};
const kfOf = (i) => Math.min(145, Math.floor(TS[i] / 0.4 + 1e-6));
const subDone = (i) => { const k = kfOf(i); const out = []; for (let j = 0; j < NS; j++) out.push(k >= 5 * j + 5 - 1 ? 1 : 0); return out; };
const dkr = {paper_bgcolor:'#141824', plot_bgcolor:'#141824', font:{color:'#d8dce6', size:10}, margin:{l:42, r:8, t:22, b:30}, showlegend:false};
Plotly.newPlot(gd, FIG.data, FIG.layout, {responsive:true, displaylogo:false});
// ---- 2D plots
const vline = (x) => ({type:'line', x0:x, x1:x, y0:0, y1:1, yref:'paper', line:{color:'#ffffff', width:1.5, dash:'dot'}});
Plotly.newPlot('p_abs', [{x:DAT.kt, y:DAT.kabs, mode:'lines+markers', marker:{size:4, color:'#56B4E9'}, line:{color:'#56B4E9', width:1.5}, customdata:DAT.kframe.map((fr, i) => [fr, DAT.krmse[i], DAT.kfs[i], DAT.kd125[i]]),
  hovertemplate:'t %{x:.1f} s, frame %{customdata[0]}<br>AbsRel %{y:.3f}<br>RMSE %{customdata[1]:.2f} m<br>frame scale %{customdata[2]:.3f}, delta&lt;1.25 %{customdata[3]:.3f}<extra></extra>'}],
  Object.assign({}, dkr, {title:{text:'depth AbsRel per keyframe (DA3 x frame scale vs PROVIDED)', font:{size:11}}, xaxis:{title:'time (s)', gridcolor:'#262d40'}, yaxis:{gridcolor:'#262d40'}, shapes:[vline(0)]}), {displaylogo:false, responsive:true});
const sx = Array.from({length:NS}, (_, j) => j);
Plotly.newPlot('p_scale', [{x:sx, y:DAT.scales, mode:'markers', name:'applied', marker:{size:7, color:'#56B4E9'}, customdata:DAT.mb.map((b, j) => [b, DAT.ma[j]]), hovertemplate:'submap %{x}<br>applied %{y:.3f}<br>median error %{customdata[0]:.1f} -> %{customdata[1]:.1f} cm<extra>applied</extra>'},
  {x:sx, y:DAT.oracle, mode:'markers', name:'oracle', marker:{size:7, color:'#E69F00', symbol:'circle-open', line:{width:2}}, hovertemplate:'submap %{x}<br>oracle (uses the reference) %{y:.3f}<extra>oracle</extra>'}],
  Object.assign({}, dkr, {showlegend:true, legend:{orientation:'h', y:1.18}, title:{text:'scale per submap: applied vs oracle (Spearman 0.54)', font:{size:11}}, xaxis:{title:'submap', gridcolor:'#262d40'}, yaxis:{gridcolor:'#262d40'}, shapes:[vline(0)]}), {displaylogo:false, responsive:true});
Plotly.newPlot('p_f1', [{x:DAT.runs.map(r => r.label), y:DAT.runs.map(r => r.f1v), type:'bar', marker:{color:DAT.runs.map(r => r.color), line:{color:DAT.runs.map(() => '#141824'), width:0}},
  customdata:DAT.runs.map(r => [r.p5, r.r5, r.ate, r.absrel]), hovertemplate:'%{x}<br>F1@5cm viewed %{y:.3f}<br>precision@5 %{customdata[0]:.3f}, recall@5 viewed %{customdata[1]:.3f}<br>ATE Sim(3) %{customdata[2]:.3f} m, depth AbsRel %{customdata[3]:.3f}<extra></extra>'}],
  Object.assign({}, dkr, {title:{text:'F1@5 cm (viewed region) by run - single run each, no seeds', font:{size:11}}, margin:{l:42, r:8, t:22, b:70}, xaxis:{tickangle:-30, tickfont:{size:8}}, yaxis:{range:[0, 0.7], gridcolor:'#262d40'}}), {displaylogo:false, responsive:true});
function prPlot() { const c = DAT.fc[run];
  Plotly.react('p_pr', [{x:c.thr, y:c.p, mode:'lines', name:'precision (accuracy)', line:{color:'#56B4E9'}}, {x:c.thr, y:c.rv, mode:'lines', name:'recall (viewed)', line:{color:'#E69F00'}}],
    Object.assign({}, dkr, {showlegend:true, legend:{orientation:'h', y:1.2}, title:{text:'precision / recall vs threshold: ' + DAT.runs.find(r => r.run === run).label, font:{size:11}}, xaxis:{title:'threshold (cm)', range:[0, 30], gridcolor:'#262d40'}, yaxis:{range:[0, 1], gridcolor:'#262d40'}, shapes:[{type:'line', x0:5, x1:5, y0:0, y1:1, line:{color:'#888', dash:'dot'}}]}), {displaylogo:false, responsive:true}); }
function frustum(i) { const c = CAM[i], p = [c[0], c[1], c[2]], fw = [c[3], c[4], c[5]], rt = [c[6], c[7], c[8]], dn = [c[9], c[10], c[11]], s = 0.8;
  const q = (a, b) => [0, 1, 2].map(k => p[k] + s * (a * rt[k] + b * dn[k] + 1.2 * fw[k] / 0.8 * 0.8)); const k1 = q(-.8, -.8), k2 = q(.8, -.8), k3 = q(.8, .8), k4 = q(-.8, .8); const seq = [p, k1, k2, k3, k4, k1, null, p, k2, null, p, k3, null, p, k4];
  return [0, 1, 2].map(a => seq.map(v => v === null ? null : v[a])); }
function update() { pending = false; const kf = kfOf(f), done = subDone(f), t = TS[f]; $('tl').textContent = t.toFixed(1) + ' s'; $('tsl').value = f;
  const gx = [], gy = [], gz = []; for (let i = 0; i <= f; i += 1) { gx.push(CAM[i][0]); gy.push(CAM[i][1]); gz.push(CAM[i][2]); }
  Plotly.restyle(gd, {x:[gx], y:[gy], z:[gz], customdata:[TS.slice(0, f + 1)]}, [G.gt[1]]); const fr = frustum(f); Plotly.restyle(gd, {x:[fr[0]], y:[fr[1]], z:[fr[2]]}, [G.cam[0]]);
  const showSub = $('l_sub').checked, rev = $('l_rev').checked; Plotly.restyle(gd, {visible:done.map(d => showSub && (!rev || d === 1))}, Array.from({length:NS}, (_, j) => DAT.sub_idx0 + j));
  Plotly.restyle(gd, {visible:[$('l_gt').checked]}, [G.gt[0]]); Plotly.restyle(gd, {visible:[$('l_gt').checked]}, [G.gt[1]]); Plotly.restyle(gd, {visible:[$('l_gt').checked]}, G.cam);
  Plotly.restyle(gd, {visible:[$('l_links').checked]}, G.links); Plotly.restyle(gd, {visible:[$('l_heat').checked]}, G.heat);
  for (const r of Object.keys(DAT.run_idx)) { Plotly.restyle(gd, {visible:[$('l_rec').checked && r === run]}, [DAT.run_idx[r][0]]); Plotly.restyle(gd, {visible:[$('l_est').checked && r === run]}, [DAT.run_idx[r][1]]); }
  const pr = DAT.pair[kf], on = $('l_pair').checked; const sp = (a) => { const o = [[], [], []]; for (let i = 0; i < a.length; i += 3) { o[0].push(a[i] / 100); o[1].push(a[i + 1] / 100); o[2].push(a[i + 2] / 100); } return o; };
  const g = sp(pr.pg), p = sp(pr.pp); Plotly.restyle(gd, {x:[g[0]], y:[g[1]], z:[g[2]], visible:[on]}, [G.pair[0]]); Plotly.restyle(gd, {x:[p[0]], y:[p[1]], z:[p[2]], 'marker.color':[pr.rel], customdata:[pr.rel], visible:[on]}, [G.pair[1]]);
  const js = Math.min(28, Math.floor(kf / 5)); Plotly.relayout('p_abs', {'shapes[0].x0':t, 'shapes[0].x1':t}); Plotly.relayout('p_scale', {'shapes[0].x0':js, 'shapes[0].x1':js});
  const R = DAT.runs.find(r => r.run === run); $('hud').textContent = `t ${t.toFixed(1)} s | keyframe ${kf + 1}/146 | submaps complete ${done.reduce((a, b) => a + b, 0)}/29 | AbsRel this keyframe ${DAT.kabs[kf].toFixed(3)} | pose source: ${R.label} (ATE ${R.ate.toFixed(3)} m, F1@5 viewed ${R.f1v.toFixed(3)})`; }
function applyMorph() { const xs = [], ys = [], zs = []; for (let j = 0; j < NS; j++) { const s = 1 + (DAT.scales[j] - 1) * morph, a = DAT.anc[j], P = DAT.subs[j], x = [], y = [], z = []; for (let i = 0; i < P.length; i++) { x.push(a[0] + (P[i][0] - a[0]) * s); y.push(a[1] + (P[i][1] - a[1]) * s); z.push(a[2] + (P[i][2] - a[2]) * s); } xs.push(x); ys.push(y); zs.push(z); }
  Plotly.restyle(gd, {x:xs, y:ys, z:zs}, Array.from({length:NS}, (_, j) => DAT.sub_idx0 + j)); }
function sched() { if (!pending) { pending = true; requestAnimationFrame(update); } }
$('tsl').addEventListener('input', (e) => { f = +e.target.value; sched(); });
$('msl').addEventListener('input', (e) => { morph = +e.target.value / 100; applyMorph(); });
for (const id of ['l_gt', 'l_sub', 'l_rev', 'l_links', 'l_heat', 'l_rec', 'l_est', 'l_pair']) $(id).addEventListener('change', sched);
const sel = $('runsel'); for (const r of DAT.runs) { const o = document.createElement('option'); o.value = r.run; o.textContent = r.label; sel.appendChild(o); }
sel.addEventListener('change', (e) => { run = e.target.value; prPlot(); sched(); });
$('play').addEventListener('click', () => { playing = !playing; $('play').textContent = playing ? 'pause' : 'play'; if (playing) timer = setInterval(() => { f = (f + 2) % TS.length; sched(); }, 100); else clearInterval(timer); });
applyMorph(); prPlot(); update();
