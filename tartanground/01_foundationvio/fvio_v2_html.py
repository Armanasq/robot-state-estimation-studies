"""FoundationVIO v2 interactive HTML: one self-contained offline file (plotly.js embedded, data inlined). python fvio_v2_html.py -> deliverables/v2/interactive.html
Downsampling (stated in the page): reference scan 28k of 955k points; reconstruction clouds <= 30k points each (12 cm voxel display subsample, random thinning); before/after batch clouds 5k of ~61k points each; poses at their native 5 Hz (estimate) / 5 Hz (GT, every 2nd 10 Hz sample)."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fvio_v2_engine as E
from fvio_v2_engine import Data, D
import plotly
rng = np.random.default_rng(0)
d = Data(); r2 = lambda a, n=2: np.round(np.asarray(a, float), n).tolist()
def hexc(c): return ["#%02x%02x%02x" % tuple(int(v * 255) for v in x) for x in np.clip(c, 0, 1)]
out = {}
tg = d.gt.ts[::2]; out["gt"] = dict(t=r2(tg), p=r2(d.gt.p[::2]))
out["runs"] = {n: dict(t=r2(t.ts), p=r2(t.p), err=r2(t.err), rot=r2(t.rot, 1), label=E.RUNLAB[n], color=E.RUNCOL[n], ate=round(float(t.m["ate_se3_rmse"]), 2), scale=round(float(t.m["scale_sim3"]), 2), path_ratio=round(float(t.m["path_ratio"]), 2)) for n, t in d.runs.items()}
ref = np.load(E.CACHE / "ref.npz"); i = rng.choice(len(ref["X"]), 28000, replace=False); out["ref"] = dict(p=r2(ref["X"][i]), c=hexc(ref["C"][i] ** 1.0 * 0.85))
heat = np.load(E.CACHE / "ref_heat_slam.npy")[i]; out["ref"]["heat"] = r2(heat)
out["clouds"] = {}
for run in ("slam", "noimu_slam"):
    z = np.load(E.CACHE / f"cloud_{run}.npz"); j = rng.choice(len(z["X"]), min(30000, len(z["X"])), replace=False); j = j[np.argsort(z["K"][j], kind="stable")]
    out["clouds"][run] = dict(p=r2(z["X"][j]), c=hexc(z["C"][j]), dist=r2(z["dist"][j]), k=z["K"][j].astype(int).tolist())
B = np.load(E.CACHE / "batches.npy", allow_pickle=True).item(); out["batches"] = {}
for key, z in B.items():
    j = rng.choice(len(z["before"]), 5000, replace=False); out["batches"][key] = dict(before=r2(z["before"][j]), after=r2(z["after"][j]), c=hexc(z["C"][j]), db=r2(z["db"][j]), da=r2(z["da"][j]), S=round(z["S_model_per_m"], 3), cb=r2(z["before"].mean(0)), ca=r2(z["after"].mean(0)), k0=int(z["k0"]))
g = d.graph; tm = 0.5 * (g.t_start.values + g.t_end.values); out["graph"] = dict(t_end=r2(g.t_end.values), t_mid=r2(tm), pos=r2(d.gt.pos(tm) + [0, 0, 4.7]), n_imu=g.n_imu_factors.tolist(), n_vis=g.n_visual_factors.tolist(), n_ss=g.n_scale_scale_factors.tolist(), lc=[dict(tq=float(r.t_query), tm=float(r.t_match), bq=int(np.searchsorted(g.t_end.values, r.t_query)), bm=int(np.searchsorted(g.t_end.values, r.t_match)), q=int(r.query_img), m=int(r.match_img)) for r in d.lc.itertuples()])
out["scale"] = {run: dict(t=r2(0.5 * (b.t_start + b.t_end)), ratio=r2(b.scale_ratio), fused=r2(b.fused_m), gt=r2(b.gt_m)) for run, b in d.bt.groupby("run") if run in ("slam", "noimu_slam")}
t100 = np.arange(len(d.imu["gyro"])) / 100.0; sl = slice(None, None, 5); out["imu"] = dict(t=r2(t100[sl]), gz=r2(np.abs(d.imu["gyro"][sl, 2])), a=r2(np.linalg.norm(d.imu["acc_nograv_body"], axis=1)[sl], 1))
met = d.met; out["metrics"] = {n: {k: (round(float(v), 3) if isinstance(v, (int, float, np.floating)) else v) for k, v in row.items() if k in ("ate_se3_rmse", "ate_se3_max", "rot_err_mean", "scale_sim3", "path_ratio", "rpe_trans_rmse_1s", "recon_median_m", "recon_prec_10cm")} for n, row in met.iterrows()}
js = plotly.offline.get_plotlyjs(); data = json.dumps(out, separators=(",", ":"))
HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>FoundationVIO interactive</title>
<style>
:root{--bg:#0d1119;--panel:#151b27;--ink:#e8ecf4;--mut:#9aa3b2;--line:#2a3345;--acc:#56B4E9}
@media (prefers-color-scheme: light){:root{--bg:#f4f6fa;--panel:#ffffff;--ink:#111826;--mut:#566074;--line:#d5dbe6;--acc:#0072B2}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:13px/1.45 "DejaVu Sans",system-ui,sans-serif}
#app{display:grid;grid-template-columns:minmax(0,1fr) 380px;gap:12px;padding:12px;min-height:100vh}
@media(max-width:1100px){#app{grid-template-columns:1fr}}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:10px 12px}
h1{font-size:17px;margin:2px 0 8px}h2{font-size:13px;margin:0 0 6px;color:var(--mut);text-transform:uppercase;letter-spacing:.06em}
#scene{height:62vh;min-height:420px}.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center}.row label{display:flex;gap:4px;align-items:center;cursor:pointer}
input[type=range]{flex:1;min-width:200px}select,button{background:var(--bg);color:var(--ink);border:1px solid var(--line);border-radius:8px;padding:3px 8px}
.plots{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;margin-top:8px}.plots div{height:190px}
table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid var(--line);padding:3px 4px;text-align:left;vertical-align:top;font-size:12px}
.tag{display:inline-block;padding:0 6px;border-radius:9px;border:1px solid;font-size:11px;font-weight:700}
.PROVIDED{color:#1f9d6b}.DERIVED{color:#a8960a}.ESTIMATED{color:#2a8bc4}.UNAVAILABLE{color:#7b8494}.SCHEMATIC{color:#b05f8f}
#read{font-variant-numeric:tabular-nums}.small{color:var(--mut);font-size:12px}
</style></head><body><div id="app"><div>
<div class="card"><h1>FoundationVIO on TartanGround P0000: metric scale from IMU + a geometric foundation model</h1>
<div class="row"><b>time</b><input id="tsl" type="range" min="0" max="57.6" step="0.2" value="57.6"><span id="read"></span></div>
<div class="row" style="margin-top:4px"><label><input type="checkbox" id="Lgt" checked>ground truth</label><label><input type="checkbox" id="Lest" checked>estimate (error colour)</label><label><input type="checkbox" id="Lcl" checked>reconstruction</label><label><input type="checkbox" id="Lref" checked>reference scan</label><label><input type="checkbox" id="Lgr" checked>factor graph (schematic)</label><label><input type="checkbox" id="Lwh">error whiskers</label>
 <select id="run"></select><select id="cm"><option value="rgb">cloud: true colour</option><option value="dist">cloud: distance to reference</option></select><select id="rm"><option value="rgb">reference: colour</option><option value="heat">reference: coverage heat</option></select><button id="play">play</button></div>
<div id="scene"></div></div>
<div class="plots"><div class="card" id="p1"></div><div class="card" id="p2"></div><div class="card" id="p3"></div><div class="card" id="p4"></div></div>
<div class="card" style="margin-top:8px"><h2>Metric-scale morph (before / after inertial fusion, one 10-image batch)</h2><div class="row"><select id="bsel"></select><span>model units</span><input id="msl" type="range" min="0" max="1" step="0.01" value="1"><span>metric</span><span id="mread" class="small"></span></div><div id="morph" style="height:340px"></div>
<div class="small">Before = the foundation model's cloud in its own units, rigidly fitted to the ground-truth positions (no scale correction). After = metric cloud from the factor graph. The slider blends the corresponding points of the two states linearly, so the cloud inflates; colour = distance to the official reference scan.</div></div></div>
<div><div class="card"><h2>Provenance</h2><table>
<tr><td><span class="tag PROVIDED">PROVIDED</span></td><td>6-DoF body poses (ground truth), left RGB and depth images, official reference scan, IMU (synthetic, derived by the dataset from GT: noise-free gyro, spiky accelerometer)</td></tr>
<tr><td><span class="tag DERIVED">DERIVED</span></td><td>reference subset within 12 m of the path (observable region); 12 cm voxel display subsample; SE(3) alignment of estimates to GT; per-batch ratios</td></tr>
<tr><td><span class="tag ESTIMATED">ESTIMATED</span></td><td>all poses, clouds, scales and loop closures of FoundationVIO (DA3-LARGE-1.1, VGGT-Omega, SALAD); never used as ground truth</td></tr>
<tr><td><span class="tag SCHEMATIC">SCHEMATIC</span></td><td>factor graph drawn from logged factor counts and loop-closure events, not the GTSAM graph</td></tr>
<tr><td><span class="tag UNAVAILABLE">UNAVAILABLE</span></td><td>per-factor residuals; rejected loop-closure candidates (the repo does not record them)</td></tr></table></div>
<div class="card" style="margin-top:8px"><h2>Results (SE(3) alignment, scale fixed to 1)</h2><table id="mt"></table><div class="small" style="margin-top:6px">H1 (scale within 5 %, ATE under 2 % of path) is refuted: scale error 17 %, ATE 2.91 m = 2.7 % of the 109 m path. One trajectory, one run per configuration; the IMU is synthetic, so the consumer-grade IMU test is uninformative about IMU quality.</div></div>
<div class="card" style="margin-top:8px"><h2>Metric definitions</h2><div class="small">
<b>ATE</b>: RMSE of position after the SE(3) fit of the estimate to GT (no scale). <b>scale</b>: Sim(3) fit scale, read only. <b>path ratio</b>: estimated / true path length. <b>orientation error</b>: angle of R_gt^T R_est after the same fit. <b>RPE 1 s</b>: relative translation error over 1 s. <b>reconstruction median</b>: median distance of the estimated cloud to the official reference scan (point-weighted, evaluation.md). <b>step ratio</b>: fused / true path length in a batch (1 = metric).<br><br>
<b>Display notes</b>: 3D lines stand in for tubes. Clouds are a 12 cm voxel display subsample (voxel-weighted distances differ from the point-weighted evaluation numbers). Hover any trace for exact values. Downsampled: reference 28k of 955k points; clouds at most 30k points; morph clouds 5k of about 61k points. Not tested in an interactive desktop browser by the author: validated by headless rendering.</div></div>
<div class="card" style="margin-top:8px"><h2>Reading the scene</h2><div class="small">white line = ground truth; coloured line = estimate, blue (0 m error) to yellow to orange (3 m+); grey spheres with blue/white/orange strands above the map = factor-graph batches (IMU / visual / scale-scale), red arcs = loop closures. Plots below the scene follow the time slider.</div></div></div></div>
<script>""" + js + """</script><script>
const DATA=""" + data + """;
const $=id=>document.getElementById(id);const rs=DATA.runs;const C={slam:"#56B4E9",odom:"#009E73",noimu_slam:"#E69F00",noimu_odom:"#F5C46B",consumer_odom:"#CC79A7"};
const dark=!window.matchMedia||!window.matchMedia("(prefers-color-scheme: light)").matches;const INK=dark?"#e8ecf4":"#111826",GRID=dark?"#2a3345":"#d5dbe6",PAPER=dark?"#151b27":"#ffffff";
const ERRCS=[[0,"#56B4E9"],[0.5,"#F0E442"],[1,"#D55E00"]];
const col=(a,i)=>a.map(r=>r[i]);
const ref=DATA.ref,gt=DATA.gt,cl=DATA.clouds,G=DATA.graph;
Object.keys(rs).forEach(k=>{const o=document.createElement("option");o.value=k;o.textContent="run: "+rs[k].label;$("run").appendChild(o)});
Object.keys(DATA.batches).forEach(k=>{const o=document.createElement("option");o.value=k;o.textContent="batch "+k.slice(1)+" (S = "+DATA.batches[k].S+" model units / m)";$("bsel").appendChild(o)});
function idxT(arr,t){let n=0;while(n<arr.length&&arr[n]<=t)n++;return n}
const scene3={aspectmode:"data",xaxis:{title:"x (m)",gridcolor:GRID,color:INK,backgroundcolor:PAPER},yaxis:{title:"y (m)",gridcolor:GRID,color:INK,backgroundcolor:PAPER},zaxis:{title:"z up (m)",gridcolor:GRID,color:INK,backgroundcolor:PAPER},camera:{eye:{x:1.1,y:-1.4,z:0.9}},bgcolor:PAPER};
// graph geometry
function graphTraces(t){const n=idxT(G.t_end,t),P=G.pos.slice(0,n);const nodes={type:"scatter3d",mode:"markers",x:col(P,0),y:col(P,1),z:col(P,2),marker:{size:4,color:INK,opacity:.9},name:"batch nodes (schematic)",text:P.map((_,i)=>"batch "+i+"<br>"+G.n_imu[i]+" IMU, "+G.n_vis[i]+" visual, "+G.n_ss[i]+" scale-scale"),hoverinfo:"text"};
 const L=(dz,c,nm)=>({type:"scatter3d",mode:"lines",x:col(P,0),y:col(P,1),z:P.map(p=>p[2]+dz),line:{color:c,width:4},name:nm,hoverinfo:"name"});
 const lc=[];G.lc.forEach(l=>{if(l.tq<=t){const a=G.pos[l.bm],b=G.pos[Math.min(l.bq,G.pos.length-1)];const xs=[],ys=[],zs=[];for(let s=0;s<=30;s++){const u=s/30;xs.push(a[0]+(b[0]-a[0])*u);ys.push(a[1]+(b[1]-a[1])*u);zs.push(a[2]+(b[2]-a[2])*u+4*Math.sin(Math.PI*u))}lc.push({type:"scatter3d",mode:"lines",x:xs,y:ys,z:zs,line:{color:"#D55E00",width:7},name:"loop closure: image "+l.q+" matches "+l.m,hoverinfo:"name"})}});
 return [nodes,L(-0.2,"#56B4E9","IMU preintegration"),L(0,"#bbbbbb","visual (GFM scale-pose)"),L(0.2,"#E69F00","scale-scale")].concat(lc)}
const NG=4+G.lc.length;
let state={t:57.6};
function estTrace(t){const r=rs[$("run").value],n=idxT(r.t,t),P=r.p.slice(0,Math.max(n,2));return{type:"scatter3d",mode:"lines",x:col(P,0),y:col(P,1),z:col(P,2),line:{width:7,color:r.err.slice(0,P.length),colorscale:ERRCS,cmin:0,cmax:3,colorbar:{title:"error (m)",len:.4,thickness:10,x:.02,tickfont:{color:INK},titlefont:{color:INK}}},text:r.t.slice(0,P.length).map((tt,i)=>"t = "+tt+" s<br>position error "+r.err[i]+" m<br>orientation error "+r.rot[i]+" deg"),hoverinfo:"text",name:"estimate"}}
function gtTrace(t){const n=idxT(gt.t,t),P=gt.p.slice(0,Math.max(n,2));return{type:"scatter3d",mode:"lines",x:col(P,0),y:col(P,1),z:col(P,2),line:{width:4,color:dark?"#f2f2f2":"#222"},text:gt.t.slice(0,P.length).map(x=>"GT t = "+x+" s"),hoverinfo:"text",name:"ground truth"}}
function cloudTrace(t){const run=$("run").value in cl?$("run").value:"slam",c=cl[run],n=idxT(c.k.map(k=>k/10),t),m=$("cm").value;const P=c.p.slice(0,n);return{type:"scatter3d",mode:"markers",x:col(P,0),y:col(P,1),z:col(P,2),marker:m=="rgb"?{size:2,color:c.c.slice(0,n)}:{size:2,color:c.dist.slice(0,n),colorscale:ERRCS,cmin:0,cmax:0.6},text:c.dist.slice(0,n).map(v=>"distance to reference "+v+" m"),hoverinfo:"text",name:"reconstruction ("+run+")"}}
function refTrace(){const m=$("rm").value;return{type:"scatter3d",mode:"markers",x:col(ref.p,0),y:col(ref.p,1),z:col(ref.p,2),marker:m=="rgb"?{size:1.6,color:ref.c,opacity:.8}:{size:1.8,color:ref.heat,colorscale:ERRCS,cmin:0,cmax:1,opacity:.85},hoverinfo:"skip",name:"official reference scan (subsample)"}}
function whisk(t){const r=rs[$("run").value],n=idxT(r.t,t),xs=[],ys=[],zs=[];for(let i=0;i<n;i+=3){const g=gt.p[Math.min(i,gt.p.length-1)],e=r.p[i];xs.push(e[0],g[0],null);ys.push(e[1],g[1],null);zs.push(e[2],g[2],null)}return{type:"scatter3d",mode:"lines",x:xs,y:ys,z:zs,line:{color:"#F0E442",width:2},hoverinfo:"skip",name:"error whiskers"}}
function cur(t){const r=rs[$("run").value],i=Math.max(0,idxT(r.t,t)-1),j=Math.max(0,idxT(gt.t,t)-1);return{type:"scatter3d",mode:"markers",x:[r.p[i][0],gt.p[j][0]],y:[r.p[i][1],gt.p[j][1]],z:[r.p[i][2],gt.p[j][2]],marker:{size:6,color:[C[$("run").value],"#ffffff"],line:{color:"#000",width:1}},name:"current pose",text:["estimate: error "+r.err[i]+" m","ground truth"],hoverinfo:"text"}}
const NAMES=["ref","gt","est","cloud","cur","whisk"];
function build(t){const T=[refTrace(),gtTrace(t),estTrace(t),cloudTrace(t),cur(t),whisk(t)].concat(graphTraces(t));T[0].visible=$("Lref").checked;T[1].visible=$("Lgt").checked;T[2].visible=$("Lest").checked;T[3].visible=$("Lcl").checked;T[4].visible=true;T[5].visible=$("Lwh").checked;for(let i=6;i<T.length;i++)T[i].visible=$("Lgr").checked;return T}
function draw(t,first){const T=build(t);if(first)Plotly.newPlot("scene",T,{scene:scene3,margin:{l:0,r:0,t:0,b:0},paper_bgcolor:PAPER,font:{color:INK},legend:{x:.99,xanchor:"right",y:.99,font:{size:10},bgcolor:"rgba(0,0,0,0)"},uirevision:1},{responsive:true,displaylogo:false});
 else{const ix=[...T.keys()];Plotly.react("scene",T,Object.assign({},$("scene").layout,{uirevision:1}))}}
function readout(t){const r=rs[$("run").value],i=Math.max(0,idxT(r.t,t)-1);$("read").textContent="t = "+t.toFixed(1)+" s   err "+r.err[i].toFixed(2)+" m   orient "+r.rot[i].toFixed(1)+" deg"}
// linked 2D plots
const lay=(t,y)=>({title:{text:t,font:{size:12,color:INK}},margin:{l:42,r:8,t:26,b:30},paper_bgcolor:PAPER,plot_bgcolor:PAPER,font:{color:INK,size:10},xaxis:{title:"time (s)",gridcolor:GRID,range:[0,58]},yaxis:{title:y,gridcolor:GRID},legend:{font:{size:9},orientation:"h",y:1.02,x:0},showlegend:false,shapes:[{type:"line",x0:57.6,x1:57.6,yref:"paper",y0:0,y1:1,line:{color:INK,width:1.5,dash:"dot"}}]});
function plots(){
 Plotly.newPlot("p1",Object.keys(rs).map(k=>({x:rs[k].t,y:rs[k].err,mode:"lines",name:rs[k].label,line:{color:C[k],width:2},hovertemplate:"%{y:.2f} m at %{x} s<extra>"+rs[k].label+"</extra>"})),Object.assign(lay("position error after SE(3) fit","m"),{showlegend:false}),{displaylogo:false,responsive:true});
 Plotly.newPlot("p2",Object.keys(rs).map(k=>({x:rs[k].t,y:rs[k].rot,mode:"lines",name:rs[k].label,line:{color:C[k],width:2},hovertemplate:"%{y:.1f} deg at %{x} s<extra>"+rs[k].label+"</extra>"})),lay("orientation error","deg"),{displaylogo:false,responsive:true});
 const S=DATA.scale;Plotly.newPlot("p3",["slam","noimu_slam"].map(k=>({type:"bar",x:S[k].t,y:S[k].ratio,name:rs[k].label,marker:{color:C[k]},hovertemplate:"ratio %{y:.2f} at %{x} s<br>(fused "+"%{customdata[0]} m vs true %{customdata[1]} m)<extra>"+rs[k].label+"</extra>",customdata:S[k].fused.map((f,i)=>[f,S[k].gt[i]])})),Object.assign(lay("metric scale per batch: fused / true step (1 = metric)","ratio"),{barmode:"group",showlegend:true,shapes:[{type:"line",x0:0,x1:58,y0:1,y1:1,line:{color:INK,width:1,dash:"dash"}},{type:"line",x0:57.6,x1:57.6,yref:"paper",y0:0,y1:1,line:{color:INK,width:1.5,dash:"dot"}}]}),{displaylogo:false,responsive:true});
 Plotly.newPlot("p4",[{x:DATA.imu.t,y:DATA.imu.gz,mode:"lines",name:"|yaw rate| rad/s",line:{color:"#CC79A7",width:1},hovertemplate:"%{y:.2f} rad/s<extra>yaw rate</extra>"},{x:DATA.imu.t,y:DATA.imu.a.map(v=>v/10),mode:"lines",name:"|accel| / 10 (m/s^2)",line:{color:"#E69F00",width:1},hovertemplate:"%{customdata:.1f} m/s^2<extra>accel</extra>",customdata:DATA.imu.a}],Object.assign(lay("IMU excitation (synthetic IMU)","rad/s, accel/10"),{showlegend:true}),{displaylogo:false,responsive:true})}
function cursors(t){["p1","p2","p3","p4"].forEach(id=>{const sh=$(id).layout.shapes.slice();sh[sh.length-1]=Object.assign({},sh[sh.length-1],{x0:t,x1:t});Plotly.relayout(id,{shapes:sh})})}
// morph
function morph(){const b=DATA.batches[$("bsel").value],a=+$("msl").value,s=1/b.S;const lam=Math.pow(s,a),X=a<.5?b.before:b.after,c=a<.5?b.db:b.da;
 // linear blend of the corresponding points (exact at both ends): inflation + the small rotation/translation between the two states
 const P=b.before.map((p,i)=>[0,1,2].map(k=>(1-a)*p[k]+a*b.after[i][k]));const Q=a>=1?b.after:(a<=0?b.before:P);
 const med=v=>{const s=[...v].sort((x,y)=>x-y);return s[Math.floor(s.length/2)]};
 Plotly.react("morph",[{type:"scatter3d",mode:"markers",x:col(Q,0),y:col(Q,1),z:col(Q,2),marker:{size:2,color:a<.5?b.db:b.da,colorscale:ERRCS,cmin:0,cmax:1,colorbar:{title:"distance to reference (m)",len:.6,thickness:10,tickfont:{color:INK},titlefont:{color:INK}}},text:(a<.5?b.db:b.da).map(v=>"distance to reference "+v+" m"),hoverinfo:"text"},{type:"scatter3d",mode:"markers",x:col(ref.p,0),y:col(ref.p,1),z:col(ref.p,2),marker:{size:1,color:dark?"#777":"#999",opacity:.25},hoverinfo:"skip",name:"reference"}],{scene:Object.assign({},scene3,{camera:{eye:{x:1.0,y:-1.3,z:.8}}}),margin:{l:0,r:0,t:0,b:0},paper_bgcolor:PAPER,font:{color:INK},showlegend:false,uirevision:$("bsel").value},{displaylogo:false,responsive:true});
 $("mread").textContent="size x"+lam.toFixed(2)+" of model units (full inflation x"+s.toFixed(2)+"); median distance to reference "+med(a<.5?b.db:b.da).toFixed(2)+" m ("+(a<.5?"before":"after")+" colouring)"}
function metrics(){const keys=[["ate_se3_rmse","ATE (m)"],["scale_sim3","scale"],["path_ratio","path ratio"],["rot_err_mean","orient. (deg)"],["recon_median_m","recon. median (m)"]];let h="<tr><th></th>"+keys.map(k=>"<th>"+k[1]+"</th>").join("")+"</tr>";Object.keys(DATA.metrics).forEach(n=>{h+="<tr><td style='color:"+C[n]+"'><b>"+rs[n].label+"</b></td>"+keys.map(k=>"<td>"+DATA.metrics[n][k[0]].toFixed(2)+"</td>").join("")+"</tr>"});$("mt").innerHTML=h}
function upd(){const t=+$("tsl").value;state.t=t;draw(t,false);readout(t);cursors(t)}
["Lgt","Lest","Lcl","Lref","Lgr","Lwh","run","cm","rm"].forEach(i=>$(i).addEventListener("change",upd));$("tsl").addEventListener("input",upd);$("msl").addEventListener("input",morph);$("bsel").addEventListener("change",morph);
let tmr=null;$("play").onclick=()=>{if(tmr){clearInterval(tmr);tmr=null;$("play").textContent="play";return}$("play").textContent="pause";if(+$("tsl").value>=57.6)$("tsl").value=0;tmr=setInterval(()=>{let v=+$("tsl").value+0.6;if(v>57.6){v=57.6;clearInterval(tmr);tmr=null;$("play").textContent="play"}$("tsl").value=v;upd()},250)};
draw(57.6,true);plots();metrics();morph();readout(57.6);
</script></body></html>"""
V2 = E.V2; V2.mkdir(parents=True, exist_ok=True); (V2 / "interactive.html").write_text(HTML); print("wrote", V2 / "interactive.html", round((V2 / "interactive.html").stat().st_size / 1e6, 1), "MB")
