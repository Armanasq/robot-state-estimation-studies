"""SG-ODOM v2 interactive HTML (one self-contained file, plotly.js embedded, no network).   python3 -I sg_v2_html.py -> deliverables/v2/interactive.html
3D scene (orbit / zoom): ground truth, gated + ungated estimate (tube colour = error), drift curtains, footfalls (accepted / rejected), schematic kinematic robot (from /tf_static offsets + joint angles; not a mesh) at the slider time;
linked 2D plots (error, gait diagram, gate internals, foot speed) with a cursor that follows the slider; layer toggles; provenance + metric definitions side panel.
Downsampling: 3D trajectories and robot pose at 20 Hz (of 400 Hz), 2D series at 100 Hz."""
import sys, json, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import sg_v2_data as D, sg_analysis as A
S = D.sim(); X = S.X; M = D.metrics(); import plotly
r1 = lambda a, n=3: np.round(np.asarray(a, float), n).tolist()
def pack():
    st = 20; ti = np.arange(0, S.N, st); t20 = S.t[ti]; gt = S.pos[ti]; on = S.est["on"][0][ti]; off = S.est["off"][0][ti]
    eon = np.linalg.norm(on - gt, axis=1); eoff = np.linalg.norm(off - gt, axis=1)
    from scipy.spatial.transform import Slerp
    R = S.slerp(np.clip(t20, S.t[0], S.t[-4])).as_matrix().reshape(-1, 9)
    mask = lambda a: (a * (1 << np.arange(4))).sum(1).astype(int)
    d = dict(t0=float(S.t0), dt=float(st * S.dt), t=r1(t20, 3), gt=r1(gt), on=r1(on), off=r1(off), eon=r1(eon, 3), eoff=r1(eoff, 3), R=r1(R.reshape(-1), 4), legs=r1(S.fk[ti].reshape(-1), 3), pos=r1(gt), gz=r1(S.gz[ti], 3),
             cls=mask(S.cls[ti]).tolist(), flag=mask(S.fl[ti] != 0).tolist(), F=r1(S.F[ti], 0), vref=r1(S.X.c["vref"][ti].reshape(len(ti), -1), 2))
    s2 = np.arange(0, S.N, 4); d2 = dict(t=r1(S.t[s2], 3), F=r1(S.F[s2], 0), grf=r1(S.grf[s2], 0), dF=r1(S.delta[s2], 0), sp=r1(S.sp[s2], 3), cls=mask(S.cls[s2]).tolist(), flag=mask(S.fl[s2] != 0).tolist(), eon=r1(np.nan_to_num(S.err["on"][s2], nan=-1), 3), eoff=r1(np.nan_to_num(S.err["off"][s2], nan=-1), 3),
                                    spon=r1(np.where(S.cls.any(1), np.where(S.cls, S.sp, 0).max(1), 0)[s2], 3), spoff=r1(np.where((S.fl != 0).any(1), np.where(S.fl != 0, S.sp, 0).max(1), 0)[s2], 3))
    td = S.td; ev = [dict(t=round(float(r.t), 3), k=int(r.k), acc=bool(r.accepted), delay=None if not r.accepted else round(float(r.delay_s) * 1e3, 1), stance=round(float(r.stance_s) * 1e3, 1), x=round(float(S.fw[min(int(r.i0) + 6, S.N - 1), int(r.k)][0]), 3), y=round(float(S.fw[min(int(r.i0) + 6, S.N - 1), int(r.k)][1]), 3), z=round(float(S.gz[int(r.i0)]), 3)) for r in td.itertuples()]
    mt = []
    for c, (a, b) in A.PAIRS.items():
        if c == "N": continue
        for tag in (a, b): m = M.loc[tag]; mt.append(dict(cfg=c, gate=m.gate, ate=round(m.ate_se3_rmse_m, 3), fin=round(m.ate_se3_final_m, 3), rpe1=round(m.rpe_1s_trans_rmse_m, 3), rpe5=round(m.rpe_5s_trans_rmse_m, 3), pr=round(m.path_ratio, 3), hz=round(m.update_rate_hz, 1), mv=round(m.moving_contact_pct, 2)))
    defs = pd.read_csv(A.DEL / "metrics_definitions.csv").to_dict("records")
    return dict(d=d, d2=d2, ev=ev, mt=mt, defs=defs, prov=D.PROV, feet=D.FEET, body=[0.409, 0.135, 0.075], bodyc=[0, 0, 0.05])

HTML = r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SG-ODOM interactive</title>
<style>
:root{--bg:#0e1320;--panel:#151c2e;--ink:#e5e9f0;--dim:#94a3b8;--line:#2a3550;--on:#38bdf8;--off:#fb923c;--acc:#a3e635;--rej:#e879f9;--wait:#fbbf24}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:13px/1.4 "DejaVu Sans",system-ui,sans-serif}
header{padding:10px 16px;border-bottom:1px solid var(--line);display:flex;gap:16px;align-items:baseline;flex-wrap:wrap}h1{font-size:17px;margin:0}header span{color:var(--dim)}
.wrap{display:grid;grid-template-columns:minmax(0,1.35fr) minmax(0,1fr) 300px;gap:10px;padding:10px;height:calc(100vh - 52px);min-height:760px}
.col{display:flex;flex-direction:column;gap:8px;min-height:0}.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:8px;min-height:0}
#scene{flex:1;min-height:420px}.ctl{display:flex;gap:10px;align-items:center;flex-wrap:wrap}.ctl input[type=range]{flex:1;min-width:200px}
button,select{background:#1e2942;color:var(--ink);border:1px solid var(--line);border-radius:6px;padding:4px 10px;cursor:pointer}button:hover{background:#26345a}
label{cursor:pointer;white-space:nowrap}.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px;vertical-align:middle}
h3{margin:2px 0 6px;font-size:12px;color:var(--dim);text-transform:uppercase;letter-spacing:.06em}table{border-collapse:collapse;width:100%;font-size:11.5px}td,th{border-bottom:1px solid var(--line);padding:3px 4px;text-align:left}th{color:var(--dim)}
.pv{display:inline-block;padding:0 6px;border-radius:4px;font-size:10.5px;font-weight:700;border:1px solid}.PROVIDED{color:#6ee7b7}.DERIVED{color:#93c5fd}.ESTIMATED{color:#fdba74}.UNAVAILABLE{color:#94a3b8}
.side{overflow:auto}.mono{font-family:"DejaVu Sans Mono",monospace}.p{color:var(--dim);font-size:11.5px}details summary{cursor:pointer;color:var(--dim)}
#readout{font-family:"DejaVu Sans Mono",monospace;font-size:12px}.plot2{flex:1;min-height:130px}
</style></head><body>
<header><h1>SG-ODOM: stability-gated contact updates</h1><span>TartanGround ANYmal, Downtown / P2000, one trajectory (129.4 s, 142.7 m), config P (gate 95 / 85 N) vs ungated (robot contact flag)</span><span id="hdrnote"></span></header>
<div class="wrap">
<div class="col"><div class="card" style="flex:1;display:flex;flex-direction:column"><div id="scene"></div>
<div class="ctl"><button id="play">Play</button><input id="slider" type="range" min="0" max="1" step="1" value="0"><span id="readout"></span></div>
<div class="ctl"><select id="speed"><option value="0.25">0.25x</option><option value="1" selected>1x</option><option value="4">4x</option><option value="12">12x</option></select>
<button id="cam_ov">Overview</button><button id="cam_fol">Follow robot</button><button id="cam_top">Top view</button>
<label><input type="checkbox" id="l_gt" checked><span class="sw" style="background:#f1f5f9"></span>ground truth</label><label><input type="checkbox" id="l_on" checked><span class="sw" style="background:var(--on)"></span>gate ON</label><label><input type="checkbox" id="l_off" checked><span class="sw" style="background:var(--off)"></span>gate OFF</label>
<label><input type="checkbox" id="l_cur" checked>error curtain</label><label><input type="checkbox" id="l_heat">tube = error heat</label><label><input type="checkbox" id="l_fp" checked>footfalls</label><label><input type="checkbox" id="l_rob" checked>robot</label><label><input type="checkbox" id="l_frc" checked>force / foot velocity</label><label><input type="checkbox" id="cam_follow_on">keep following robot</label></div></div></div>
<div class="col"><div class="card plot2" id="p_err"></div><div class="card plot2" id="p_gait"></div><div class="card plot2" id="p_gate"></div><div class="card plot2" id="p_sp"></div></div>
<div class="col side"><div class="card"><h3>Now</h3><div id="now" class="mono p"></div><div class="ctl" style="margin-top:6px">foot for gate plot <select id="foot"></select></div></div>
<div class="card"><h3>Provenance</h3><table id="prov"></table></div>
<div class="card"><h3>Results (SE(3)-aligned)</h3><table id="mt"></table><div class="p" style="margin-top:4px">One deterministic trajectory: ratios, not statistics. RPE in metres.</div></div>
<div class="card"><h3>How to read</h3><div class="p">Foot colour: <span style="color:var(--acc)">lime</span> gate accepts, <span style="color:var(--wait)">amber</span> robot flag closed but not (yet) accepted, grey swing. <span style="color:var(--rej)">Magenta</span> footfall = touchdown never accepted. Orange/blue lines = estimates aligned to GT with one SE(3) fit over the whole run (retrospective). Robot = schematic from kinematics, not a mesh. Hover any point for exact numbers.</div></div>
<div class="card"><details><summary>Metric definitions</summary><table id="defs"></table></details></div>
<div class="card"><details open><summary>Not shown / limits</summary><div class="p">No annotated contact labels, URDF/mesh, real IMU, second trajectory or seeds exist (UNAVAILABLE). 3D data downsampled 400 Hz to 20 Hz, 2D series to 100 Hz; the 10 Hz GT is only used for the metrics. Both arms read the simulator orientation (absolute accuracy optimistic).</div></details></div></div>
</div>
<script>__PLOTLY__</script>
<script>
const P=__DATA__; const d=P.d, d2=P.d2, N=d.t.length, FEET=P.feet;
const C={gt:'#f1f5f9',on:'#38bdf8',off:'#fb923c',acc:'#a3e635',rej:'#e879f9',wait:'#fbbf24',swing:'#64748b'};
const bg='#151c2e',grid='#2a3550',ink='#e5e9f0';
const sl=document.getElementById('slider'); sl.max=N-1; const $=id=>document.getElementById(id);
const fsel=$('foot'); FEET.forEach((f,i)=>{const o=document.createElement('option');o.value=i;o.textContent=f;fsel.appendChild(o)}); fsel.value=1;
$('hdrnote').textContent='3D at 20 Hz of the 400 Hz data; 2D at 100 Hz; plotly.js embedded, works offline';
// ---------- static tables
$('prov').innerHTML=P.prov.map(r=>`<tr><td><span class="pv ${r[0]}">${r[0]}</span></td><td class="p">${r[1]}</td></tr>`).join('');
$('mt').innerHTML='<tr><th>cfg</th><th>gate</th><th>ATE</th><th>final</th><th>RPE1</th><th>RPE5</th><th>path</th><th>Hz</th></tr>'+P.mt.map(m=>`<tr><td>${m.cfg}</td><td style="color:${m.gate=='ON'?C.on:C.off}">${m.gate}</td><td>${m.ate}</td><td>${m.fin}</td><td>${m.rpe1}</td><td>${m.rpe5}</td><td>${m.pr}</td><td>${m.hz}</td></tr>`).join('');
$('defs').innerHTML=P.defs.map(r=>`<tr><td class="mono">${r.column}</td><td class="p">${r.definition}</td></tr>`).join('');
// ---------- helpers
const col3=(a,i)=>[a[3*i],a[3*i+1],a[3*i+2]];
function curtainMesh(key,ekey){const e=d[ekey],g=d.gt,p=d[key],x=[],y=[],z=[],I=[],J=[],K=[],inten=[];for(let i=0;i<N;i++){x.push(g[i][0],p[i][0]);y.push(g[i][1],p[i][1]);z.push(g[i][2],p[i][2]);inten.push(e[i],e[i]);if(i<N-1){const a=2*i;I.push(a,a+1);J.push(a+1,a+3);K.push(a+2,a+2)}}
 return {type:'mesh3d',x,y,z,i:I,j:J,k:K,intensity:inten,colorscale:'Magma',reversescale:false,cmin:0,cmax:3,opacity:0.35,showscale:false,hoverinfo:'skip',name:key+' curtain',flatshading:true,lighting:{ambient:1}}}
const line=(key,name,color,w,ekey)=>({type:'scatter3d',mode:'lines',x:d[key].map(r=>r[0]),y:d[key].map(r=>r[1]),z:d[key].map(r=>r[2]),line:{color:color,width:w},name:name,customdata:d.t.map((t,i)=>[t,ekey?d[ekey][i]:0]),
 hovertemplate:name+'<br>t = %{customdata[0]:.2f} s'+(ekey?'<br>error = %{customdata[1]:.2f} m':'')+'<br>x %{x:.2f} y %{y:.2f} z %{z:.2f}<extra></extra>'});
// traces: 0 gt,1 on,2 off,3 curOn,4 curOff,5 fp acc,6 fp rej,7 body,8 legs,9 feet,10 force,11 estOn,12 estOff
const ev=P.ev, acc=ev.filter(e=>e.acc), rej=ev.filter(e=>!e.acc&&e.stance>=20);
const fp=(arr,col,name,sym)=>({type:'scatter3d',mode:'markers',x:arr.map(e=>e.x),y:arr.map(e=>e.y),z:arr.map(e=>e.z+0.02),marker:{size:2.2,color:col,symbol:sym,opacity:0.8},name:name,
 customdata:arr.map(e=>[e.t,FEET[e.k],e.delay===null?NaN:e.delay,e.stance]),hovertemplate:name+'<br>t = %{customdata[0]:.2f} s, foot %{customdata[1]}<br>stance %{customdata[3]:.0f} ms<br>acceptance delay %{customdata[2]:.1f} ms<extra></extra>'});
const traces=[line('gt','ground truth (PROVIDED)',C.gt,3),line('on','gate ON (ESTIMATED)',C.on,4,'eon'),line('off','gate OFF (ESTIMATED)',C.off,4,'eoff'),curtainMesh('on','eon'),curtainMesh('off','eoff'),
 fp(acc,C.acc,'touchdown accepted','circle'),fp(rej,C.rej,'touchdown never accepted','diamond'),
 {type:'mesh3d',x:[0],y:[0],z:[0],i:[0],j:[0],k:[0],color:'#9fb0cc',opacity:1,flatshading:true,name:'robot body',hoverinfo:'skip',lighting:{ambient:0.6,diffuse:0.9}},
 {type:'scatter3d',mode:'lines',x:[0],y:[0],z:[0],line:{color:'#cbd5e1',width:7},name:'legs (schematic from kinematics)',hoverinfo:'skip'},
 {type:'scatter3d',mode:'markers',x:[0],y:[0],z:[0],marker:{size:6,color:[C.swing],line:{color:'#000',width:1}},name:'feet',customdata:[[0,0,0,0]],hovertemplate:'foot %{text}<br>measured |Fz| %{customdata[0]:.0f} N<br>gate %{customdata[3]}<extra></extra>',text:FEET},
 {type:'scatter3d',mode:'lines',x:[0],y:[0],z:[0],line:{color:'#fde68a',width:6},name:'measured force (PROVIDED) / foot velocity (DERIVED)',hoverinfo:'skip'},
 {type:'scatter3d',mode:'markers',x:[0],y:[0],z:[0],marker:{size:5,color:C.on,symbol:'diamond'},name:'est. ON now',hoverinfo:'name'},{type:'scatter3d',mode:'markers',x:[0],y:[0],z:[0],marker:{size:5,color:C.off,symbol:'diamond'},name:'est. OFF now',hoverinfo:'name'}];
const rng=a=>[Math.min(...a),Math.max(...a)]; const gx=d.gt.map(r=>r[0]),gy=d.gt.map(r=>r[1]); const xr=rng(gx.concat(d.on.map(r=>r[0]),d.off.map(r=>r[0]))),yr=rng(gy.concat(d.on.map(r=>r[1]),d.off.map(r=>r[1]))),zr=rng(d.gt.map(r=>r[2]));
const ctr=[(xr[0]+xr[1])/2,(yr[0]+yr[1])/2,(zr[0]+zr[1])/2]; const mx=Math.max(xr[1]-xr[0],yr[1]-yr[0],zr[1]-zr[0]+2);
const layout3={paper_bgcolor:bg,plot_bgcolor:bg,margin:{l:0,r:0,t:0,b:0},font:{color:ink},showlegend:true,legend:{x:0.01,y:0.99,bgcolor:'rgba(21,28,46,.7)',font:{size:10}},
 scene:{aspectmode:'data',xaxis:{title:'x [m]',gridcolor:grid,backgroundcolor:bg,showbackground:true,zerolinecolor:grid},yaxis:{title:'y [m]',gridcolor:grid,backgroundcolor:bg,showbackground:true,zerolinecolor:grid},zaxis:{title:'z [m]',gridcolor:grid,backgroundcolor:bg,showbackground:true,zerolinecolor:grid}},uirevision:'keep'};
Plotly.newPlot('scene',traces,layout3,{responsive:true,displaylogo:false});
// camera presets (aspectmode data: scene coordinates = (p-centre)/max range)
const arx=()=>{try{return document.getElementById('scene')._fullLayout.scene._scene.fullSceneLayout.aspectratio.x}catch(e){return 8.3}};
const AUTO={'scene.xaxis.autorange':true,'scene.yaxis.autorange':true,'scene.zaxis.autorange':true,'scene.aspectmode':'data'};
function setCam(kind){const A=arx(); let u;
 if(kind=='ov')u=Object.assign({},AUTO,{'scene.camera':{eye:{x:0.15*A,y:-1.3*A,z:0.55*A},center:{x:0,y:0,z:0},up:{x:0,y:0,z:1}}});
 else if(kind=='top')u=Object.assign({},AUTO,{'scene.camera':{eye:{x:0,y:-0.001,z:1.6*A},center:{x:0,y:0,z:0},up:{x:0,y:1,z:0}}});
 else{const i=+sl.value,p=d.pos[i],g=d.gz[i],h=3.0;   // follow: zoom the axis ranges onto the robot (robust: no camera-unit guessing)
  u={'scene.xaxis.range':[p[0]-h,p[0]+h],'scene.yaxis.range':[p[1]-h,p[1]+h],'scene.zaxis.range':[g-0.4,g+2.2],'scene.xaxis.autorange':false,'scene.yaxis.autorange':false,'scene.zaxis.autorange':false,'scene.aspectmode':'manual','scene.aspectratio':{x:1,y:1,z:2.6/(2*h)},'scene.camera':{eye:{x:0.9,y:-1.3,z:0.75},center:{x:0,y:0,z:-0.05},up:{x:0,y:0,z:1}}}}
 Plotly.relayout('scene',u)}
$('cam_ov').onclick=()=>setCam('ov');$('cam_top').onclick=()=>setCam('top');$('cam_fol').onclick=()=>setCam('fol');
// ---------- 2D plots
const base2=(extra)=>Object.assign({paper_bgcolor:bg,plot_bgcolor:bg,margin:{l:44,r:10,t:22,b:26},font:{color:ink,size:10},xaxis:{gridcolor:grid,zeroline:false,title:{text:'t [s] (bag clock)',font:{size:9}}},yaxis:{gridcolor:grid,zeroline:false},showlegend:true,legend:{orientation:'h',y:1.18,font:{size:9}},hovermode:'x unified',shapes:[]},extra||{});
const cursor=t=>[{type:'line',xref:'x',yref:'paper',x0:t,x1:t,y0:0,y1:1,line:{color:'#fff',width:1.5}}];
const t2=d2.t, bit=(m,k)=>m.map(v=>(v>>k)&1);
Plotly.newPlot('p_err',[{x:t2,y:d2.eoff.map(v=>v<0?null:v),name:'gate OFF',line:{color:C.off,width:1.6}},{x:t2,y:d2.eon.map(v=>v<0?null:v),name:'gate ON',line:{color:C.on,width:1.6}}],base2({title:{text:'position error vs ground truth [m] (SE(3)-aligned, retrospective)',font:{size:11},x:0.01},shapes:cursor(0)}),{responsive:true,displaylogo:false});
// gait diagram: 8 rows (flag / gate per foot)
const gz=[],gy_=[];for(let k=0;k<4;k++){gy_.push(FEET[k]+' flag',FEET[k]+' gate');gz.push(bit(d2.flag,k).map(v=>v?1:0),bit(d2.cls,k).map(v=>v?2:0))}
const gh=document.getElementById('p_gait');
Plotly.newPlot('p_gait',[{type:'heatmap',x:t2,y:gy_,z:gz,zsmooth:false,colorscale:[[0,'#1b2438'],[0.499,'#1b2438'],[0.5,'#9ca3af'],[0.74,'#9ca3af'],[0.75,'#a3e635'],[1,'#a3e635']],zmin:0,zmax:2,showscale:false,hovertemplate:'t=%{x:.2f}s %{y}<extra></extra>'}],
 base2({title:{text:'gait diagram (+/-3 s): grey = robot flag (PROVIDED), lime = gate accepts (ESTIMATED)',font:{size:11},x:0.01},showlegend:false,yaxis:{autorange:'reversed',gridcolor:grid,tickfont:{size:8}},shapes:cursor(0),margin:{l:70,r:10,t:22,b:26}}),{responsive:true,displaylogo:false});
function gatePlot(){const k=+fsel.value;Plotly.react('p_gate',[{x:t2,y:d2.F.map(r=>r[k]),name:'measured |Fz| (PROVIDED)',line:{color:'#9ca3af',width:1}},{x:t2,y:d2.grf.map(r=>r[k]),name:'gate GRF from J^T tau (ESTIMATED)',line:{color:C.on,width:1.4}},{x:t2,y:d2.dF.map(r=>r[k]),name:'|dF| steadiness [N]',line:{color:'#fdba74',width:1},visible:'legendonly'}],
 base2({title:{text:'gate internals, foot '+FEET[k]+' (+/-1 s): force vs 95 N on-threshold, |dF| <= 40 N for 50 ms',font:{size:11},x:0.01},shapes:cursor(+curT()).concat([{type:'line',xref:'paper',yref:'y',x0:0,x1:1,y0:95,y1:95,line:{color:C.wait,width:1,dash:'dash'}}]),yaxis:{gridcolor:grid,range:[0,520],title:{text:'N',font:{size:9}}}}),{responsive:true,displaylogo:false})}
Plotly.newPlot('p_sp',[{x:t2,y:d2.spoff,name:'gate OFF contact set',line:{color:C.off,width:1}},{x:t2,y:d2.spon,name:'gate ON contact set',line:{color:C.on,width:1}}],base2({title:{text:'max reference foot speed over the arm\'s contact set, +/-3 s [m/s] (DERIVED)',font:{size:11},x:0.01},yaxis:{gridcolor:grid,range:[0,1.0]},shapes:cursor(0).concat([{type:'line',xref:'paper',yref:'y',x0:0,x1:1,y0:0.1,y1:0.1,line:{color:C.rej,width:1,dash:'dash'}}])}),{responsive:true,displaylogo:false});
const curT=()=>d.t[+sl.value];
const WIN={p_gait:3,p_gate:1,p_sp:3};
function moveCursor(t){for(const id of ['p_err','p_gait','p_gate','p_sp']){const el=document.getElementById(id); const sh=(el.layout.shapes||[]).slice(); sh[0]=cursor(t)[0]; const u={shapes:sh}; if(WIN[id]){u['xaxis.range']=[t-WIN[id],t+WIN[id]]} Plotly.relayout(id,u)}}
// ---------- robot geometry per frame
function robot(i){const R=d.R.slice(9*i,9*i+9),p=d.pos[i],L=d.legs.slice(48*i,48*i+48); const W=v=>[R[0]*v[0]+R[1]*v[1]+R[2]*v[2]+p[0],R[3]*v[0]+R[4]*v[1]+R[5]*v[2]+p[1],R[6]*v[0]+R[7]*v[1]+R[8]*v[2]+p[2]+0];
 const h=P.body,c=P.bodyc,sg=[[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]].map(s=>W([c[0]+s[0]*h[0],c[1]+s[1]*h[1],c[2]+s[2]*h[2]]));
 const bi=[0,0,4,4,0,0,2,2,1,1,3,3],bj=[1,2,5,6,1,5,3,7,2,6,0,4],bk=[2,3,6,7,5,4,7,6,6,5,4,7]; // box triangles
 const T=[[0,1,2],[0,2,3],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[2,3,7],[2,7,6],[1,2,6],[1,6,5],[0,3,7],[0,7,4]];
 const body={x:[sg.map(v=>v[0])],y:[sg.map(v=>v[1])],z:[sg.map(v=>v[2])],i:[T.map(t=>t[0])],j:[T.map(t=>t[1])],k:[T.map(t=>t[2])]};
 const lx=[],ly=[],lz=[],fx=[],fy=[],fz=[],fc=[],fcd=[],ax=[],ay=[],az=[]; const cl=d.cls[i],fl=d.flag[i];
 for(let k=0;k<4;k++){for(let q=0;q<4;q++){const w=W(L.slice(12*k+3*q,12*k+3*q+3));lx.push(w[0]);ly.push(w[1]);lz.push(w[2]);if(q==3){fx.push(w[0]);fy.push(w[1]);fz.push(w[2]);const a=(cl>>k)&1,b=(fl>>k)&1;fc.push(a?C.acc:(b?C.wait:C.swing));fcd.push([d.F[i][k],0,0,a?'accepts':(b?'flag closed, not accepted':'swing')]);
   const F=d.F[i][k]; if(F>15){ax.push(w[0],w[0],null);ay.push(w[1],w[1],null);az.push(w[2],w[2]+Math.min(F*0.0016,1.1),null)}
   const v=d.vref[i].slice(3*k,3*k+3),sp=Math.hypot(v[0],v[1],v[2]); if(sp>0.015&&(a||b)){ax.push(w[0],w[0]+v[0]*0.9,null);ay.push(w[1],w[1]+v[1]*0.9,null);az.push(w[2],w[2]+v[2]*0.9,null)} }}
  lx.push(null);ly.push(null);lz.push(null)}
 return {body,legs:{x:[lx],y:[ly],z:[lz]},feet:{x:[fx],y:[fy],z:[fz],'marker.color':[fc],customdata:[fcd]},force:{x:[ax],y:[ay],z:[az]}}}
let lastTouch=-1;
function update(i){const r=robot(i);
 Plotly.restyle('scene',r.body,[7]);Plotly.restyle('scene',r.legs,[8]);Plotly.restyle('scene',r.feet,[9]);Plotly.restyle('scene',r.force,[10]);
 Plotly.restyle('scene',{x:[[d.on[i][0]]],y:[[d.on[i][1]]],z:[[d.on[i][2]]]},[11]);Plotly.restyle('scene',{x:[[d.off[i][0]]],y:[[d.off[i][1]]],z:[[d.off[i][2]]]},[12]);
 const t=d.t[i]; moveCursor(t);
 const cl=d.cls[i],fl=d.flag[i]; const st=k=>((cl>>k)&1)?'accepts':(((fl>>k)&1)?'flag closed, gate not accepting':'swing');
 $('readout').textContent='t = '+t.toFixed(2)+' s   err ON '+d.eon[i].toFixed(2)+' m   OFF '+d.eoff[i].toFixed(2)+' m';
 $('now').innerHTML='t = '+t.toFixed(2)+' s (bag clock)<br>error ON '+d.eon[i].toFixed(3)+' m, OFF '+d.eoff[i].toFixed(3)+' m<br>'+FEET.map((f,k)=>f+': '+d.F[i][k].toFixed(0)+' N, '+st(k)).join('<br>');
 if($('cam_follow_on').checked&&(i%4==0))setCam('fol')}
sl.oninput=()=>update(+sl.value);
let timer=null,tacc=0; $('play').onclick=()=>{if(timer){clearInterval(timer);timer=null;$('play').textContent='Play';return}$('play').textContent='Pause';timer=setInterval(()=>{tacc+=(+$("speed").value)*1.2; const st=Math.floor(tacc); if(st<1)return; tacc-=st; let i=+sl.value+st;if(i>=N){i=0}sl.value=i;update(i)},60)};
// layer toggles
const LAY={l_gt:[0],l_on:[1,11],l_off:[2,12],l_cur:[3,4],l_fp:[5,6],l_rob:[7,8,9],l_frc:[10]};
for(const id in LAY)$(id).onchange=()=>Plotly.restyle('scene',{visible:$(id).checked}, LAY[id]);
$('l_heat').onchange=()=>{const h=$('l_heat').checked;Plotly.restyle('scene',{'line.color':[h?d.eon:C.on],'line.colorscale':[h?'Magma':null],'line.cmin':0,'line.cmax':3},[1]);Plotly.restyle('scene',{'line.color':[h?d.eoff:C.off],'line.colorscale':[h?'Magma':null],'line.cmin':0,'line.cmax':3},[2])};
fsel.onchange=gatePlot; gatePlot(); update(0); setCam('ov');
// clicking a 2D plot moves the slider
for(const id of ['p_err','p_sp','p_gate','p_gait'])document.getElementById(id).on('plotly_click',e=>{const t=e.points[0].x;let i=Math.round((t-d.t0)/d.dt);i=Math.max(0,Math.min(N-1,i));sl.value=i;update(i)});
</script></body></html>"""

def main():
    P = pack(); js = open(os.path.join(os.path.dirname(plotly.__file__), "package_data/plotly.min.js")).read()
    html = HTML.replace("__PLOTLY__", js).replace("__DATA__", json.dumps(P, separators=(",", ":")))
    out = D.V2 / "interactive.html"; out.write_text(html); print("wrote", out, f"{out.stat().st_size / 1e6:.1f} MB; data JSON {len(json.dumps(P, separators=(',', ':'))) / 1e6:.2f} MB")
if __name__ == "__main__": main()
