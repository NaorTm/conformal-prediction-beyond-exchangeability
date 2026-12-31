"""Build the interactive lecture example from the first matched simulation path.

Run python demo.py once, then open demo.html directly in any current browser.
The generated page is self-contained. All forecasts are computed here using the
same routines and settings as the main study, never fitted in the browser.
"""
from pathlib import Path
import argparse
import json
from run import CFG, FLOORS, jobs
from conformal import forecast, old_weight


def simulation():
    """Two short windows from path 1. All indices in the page are one-based."""
    if CFG.floor != .10 or set(FLOORS) != {.05, .20} or CFG.alpha != .1:
        raise ValueError("Use the study's reference settings to build the lecture example.")
    windows = {}
    for scenario, trial, x, y in jobs(trials=1, seed=12345):
        if scenario not in ("jumps", "weak"):
            continue
        assert trial == 0
        times, intervals, diag = forecast(x, y, CFG, floors=FLOORS)
        old = [old_weight(diag["fraction"], f) for f in [.05, .1, .2]]
        first = 481 if scenario == "jumps" else 1481
        data = []
        for i, t in enumerate(times):
            if first <= t + 1 <= first + 120:
                data.append({
                    "t": int(t + 1), "y": float(y[t]), "x": float(x[t, 3]),
                    "cut": int(diag["start"][i] + 1), "stat": float(diag["stat"][i]),
                    "ratio": float(diag["fraction"][i]), "keep": [float(k[i]) for k in old],
                    "bounds": [intervals[k][i].tolist() for k in
                               ["base", "joint", "guarded_0.05", "guarded", "guarded_0.2"]],
                })
        assert len(data) == 121 and all(0 <= r["ratio"] <= 1 for r in data)
        windows[scenario] = data
        if len(windows) == 2:
            break
    if set(windows) != {"jumps", "weak"}:
        raise ValueError("Missing required simulations.")
    return windows


def build(destination):
    rows = json.dumps(simulation(), ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    destination.write_bytes(PAGE.replace("__OBSERVATIONS__", rows).encode("utf-8"))
    print("Saved lecture demo to", destination.name)


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; connect-src 'none'">
<title>Which intervals cover the response? | Conformal prediction</title>
<style>
:root {color-scheme:light; --ink:#112f46; --dim:#475f71; --rule:#d2dfe5; --teal:#006d66; --mint:#acedd9; --paper:#fff; --mat:#eef4f6}
* {box-sizing:border-box}
body {margin:0; min-height:100vh; display:grid; place-items:center; background:var(--mat); color:var(--ink);
  font-family:"Segoe UI",Arial,sans-serif; font-variant-numeric:tabular-nums}
button,input {font:inherit; color:inherit; cursor:pointer; touch-action:manipulation}
button {display:inline-flex; flex:none; align-items:center; justify-content:center; gap:.55em; font-weight:650; border:1px solid var(--rule); background:var(--paper); border-radius:.45em; padding:.5em .8em}
button:hover {background:#deefed; border-color:var(--teal)}
button:disabled {opacity:.3; cursor:default}
:focus-visible {outline:3px solid #ec8f15; outline-offset:3px}
button svg {height:1.15em; width:1.15em}
h1,h2,p {margin:0}
.frame {width:min(95vw,179vh,2090px); container-type:inline-size}
main {--u:1cqw; font-size:calc(1.45 * var(--u)); line-height:1.32; padding:calc(.9 * var(--u)) 0}
.flex {display:flex; align-items:center; justify-content:space-between; gap:1em}
.tag {color:var(--teal); font-size:.82em; font-weight:700; letter-spacing:.11em; text-transform:uppercase}
.brand {display:flex; align-items:center; gap:.72em}
.brand svg {width:2.15em; height:1.5em}
#fullscreen {font-size:.9em; padding:.33em .5em; background:transparent; border-color:transparent}
#fullscreen:hover {background:#dee9ee}
h1 {font-size:2.06em; font-weight:680; letter-spacing:-.045em; line-height:1.12}
header {margin-bottom:.98em}
nav {display:flex; gap:.36em; padding-top:.15em}
nav button {padding:.65em .8em; font-size:.93em; line-height:1.1; white-space:nowrap}
nav button[aria-pressed=true] {background:var(--ink); color:white; border-color:var(--ink)}
kbd {display:inline-block; border:1px solid currentColor; border-radius:.28em; padding:.05em .3em .1em; line-height:1; font:inherit; font-size:.82em; opacity:.85}
.paper {background:var(--paper); border:1px solid #d3dfe5; border-radius:.85em; overflow:hidden; box-shadow:0 .5em 1.5em #10304409}
.context {display:flex; align-items:center; gap:1em; padding:.82em 1.2em; border-bottom:1px solid var(--rule)}
#time {font-weight:700; font-size:1.19em; min-width:5.9em; letter-spacing:-.02em}
#story {flex:1; padding-left:1em; font-size:1.03em; border-left:2px solid var(--rule)}
#scenario {display:flex; align-items:center; gap:.65em; font-weight:600; color:var(--dim); font-size:.86em}
#scenario svg {width:10.8em; height:1.7em}
#scenario span {min-width:5em; text-align:right}
.body {display:grid; grid-template-columns:70% 30%}
.figure {padding:1em 1.25em .75em}
.chart-head {display:flex; align-items:center; justify-content:space-between; gap:1em; margin:0 0 .38em}
h2 {font-size:1.22em; line-height:1.18; letter-spacing:-.025em; font-weight:680}
#outcome {font-size:1em; font-weight:650; color:var(--dim); min-width:10em; text-align:right}
#outcome.shown {color:var(--ink)}
#chart {width:100%; display:block; height:auto; font-family:Arial,sans-serif}
#chart text {font-variant-numeric:tabular-nums}
aside {padding:1.05em 1.25em; background:var(--ink); color:white; display:flex; flex-direction:column; justify-content:space-between; gap:.45em}
aside h2 {line-height:1.25; font-size:1.2em}
.floors {display:flex; gap:.4em; margin-top:.72em}
.floors button {flex:1; background:#ffffff0b; color:white; padding:.44em .55em; border-color:#8296a4}
.floors button[aria-pressed=true] {background:var(--mint); color:#0e3942; border-color:var(--mint)}
.floors button:hover {border-color:#fff; box-shadow:0 0 0 1px #fff}
#retained {display:block; font-size:2.38em; letter-spacing:-.04em; font-weight:650; line-height:1.15; margin-bottom:.02em; color:var(--mint)}
#keep-label {display:block; font-size:.96em}
.info {border-top:1px solid #416275; padding-top:.68em}
.stats {display:flex; justify-content:space-between; align-items:baseline; gap:.4em}
.stats b {font-size:1.16em; color:var(--mint)}
#explanation {font-size:.91em; margin-top:.3em; color:#e0edef}
.tools {display:flex; align-items:center; padding:.95em 1.2em; border-top:1px solid var(--rule); gap:1.15em}
.steps {display:flex; align-items:center; gap:.33em}
.steps button {min-width:2.58em; padding:.6em .48em}
#play {min-width:5.95em}
.timeline {flex:1; min-width:0; display:flex; flex-direction:column}
input[type=range] {width:100%; margin:0; accent-color:var(--teal); height:1.45em}
input[type=range]::-webkit-slider-runnable-track {height:.4em; border-radius:.25em}
input[type=range]::-webkit-slider-thumb {margin-top:calc(.2em - 8px)}
.labels {display:flex; justify-content:space-between; color:var(--dim); font-size:.82em; font-weight:600}
#reveal {font-size:1.06em; color:white; background:var(--teal); border-color:var(--teal); min-width:12.5em; padding:.6em .8em}
#reveal:hover {background:#005950}
#reveal[aria-pressed=true] {color:var(--teal); background:#e4f4f0; border-color:var(--teal)}
footer {font-size:.82em; color:var(--dim); margin-top:.82em; gap:1em}
footer b {font-weight:650; color:var(--ink)}
.hidden {position:absolute; width:1px; height:1px; overflow:hidden; clip-path:inset(50%)}
@media (max-width:900px) and (max-aspect-ratio:7/5), (max-width:640px) {
 .frame {width:96vw}
 main {--u:1.4cqw}
 header.flex,footer.flex {display:block}
 nav {padding:.72em 0 0} nav button {flex:1}
 .body {grid-template-columns:1fr}
 .context {gap:.6em} #story {padding-left:.6em}
 #scenario,.foot-keys {display:none}
 aside {display:grid; grid-template-columns:1fr 1fr; gap:.9em 1.6em}
 .info {grid-column:1/-1}
 .tools {flex-wrap:wrap; gap:.8em; padding:.8em}
 .timeline {order:-1; flex:1 0 100%}
 #reveal {flex:1; min-width:auto}
 #reveal kbd {display:none}
}
@media (max-width:600px) {
 main {--u:clamp(8.8px,2.48cqw,11.5px)}
 header h1 {font-size:1.5em}
 #fullscreen,nav kbd,footer kbd {display:none}
 nav button {font-size:1em}
 h2,aside h2 {font-size:1.05em}
 .figure {padding:1em .45em .62em}
 .chart-head {padding:0 .3em .4em; gap:.1em; border-bottom:1px solid var(--rule)}
 #outcome {font-size:.92em; min-width:0}
 .steps button {padding:.55em .38em}
 #time {min-width:4.75em; font-size:1.1em}
 #retained {font-size:2em}
 .context {padding:.7em}
 .floors {gap:.3em} .floors button {padding:.5em .1em}
 aside {padding:.9em; gap:.75em}
 #reveal {font-size:1em}
 #explanation {font-size:1em}
}
</style>
</head>
<body>
<div class="frame">
<main>
<div class="flex">
 <div class="brand tag">
  <svg viewBox="0 0 40 24" fill="none" stroke="currentColor" stroke-width="3" aria-hidden="true">
   <path d="M2 0v11m0-5.5h35M37 0v11M9 13v11m0-5.5h19M28 13v11"/>
   <circle cx="19.5" cy="5.5" r="3" fill="#eef4f6"/><circle cx="18.5" cy="18.5" r="3" fill="#eef4f6"/>
  </svg>Weighted conformal prediction
 </div>
 <button id="fullscreen" aria-label="Toggle full screen" title="Toggle full screen (F)">
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="M9 3H3v6m12-6h6v6M3 15v6h6m6 0h6v-6"/></svg>
 </button>
</div>
<header class="flex">
 <h1>Which intervals cover the response?</h1>
 <nav aria-label="Forecast examples">
  <button data-example="0"><kbd>1</kbd>First jump</button>
  <button data-example="1"><kbd>2</kbd>Recovery</button>
  <button data-example="2"><kbd>3</kbd>Stress test</button>
 </nav>
</header>
<section class="paper" aria-label="Forecast experiment">
 <div class="context"><span id="time"></span><p id="story"></p><span id="scenario"></span></div>
 <div class="body">
  <div class="figure">
   <div class="chart-head"><h2>90% coverage target</h2><span id="outcome">Response hidden</span></div>
   <svg id="chart" viewBox="0 0 900 340" role="img" aria-label="Prediction intervals and widths"></svg>
   <span id="narration" class="hidden" aria-live="polite"></span>
  </div>
  <aside>
   <div>
    <h2>Information floor</h2>
    <div class="floors" role="group" aria-label="Minimum information retained in each direction">
     <button data-floor="0">5%</button><button data-floor="1">10%</button><button data-floor="2">20%</button>
    </div>
   </div>
   <div><strong id="retained"></strong><span id="keep-label"></span></div>
   <div class="info">
    <div class="stats">Weakest direction <b id="ratio"></b></div>
    <p id="explanation"></p>
   </div>
  </aside>
 </div>
 <div class="tools">
  <div class="steps">
   <button id="prev" title="Previous step (←)" aria-label="Previous step"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="m15 5-7 7 7 7" stroke="currentColor" stroke-width="2.4" fill="none"/></svg></button>
   <button id="play" title="Play or pause forecasts"></button>
   <button id="next" title="Next step (→)" aria-label="Next step"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="m9 5 7 7-7 7" stroke="currentColor" stroke-width="2.4" fill="none"/></svg></button>
  </div>
  <div class="timeline">
   <input id="slider" type="range" min="0" max="120" step="1" aria-label="Forecast step">
   <div class="labels"><span id="first"></span><span id="alarm"></span><span id="last"></span></div>
  </div>
  <button id="reveal"><span id="reveal-label">Reveal response</span><kbd>Space</kbd></button>
 </div>
</section>
<footer class="flex">
 <span><b>One simulated path</b> · Trial 1 of 200 · Seed 12345 · The circle marks the fitted value.</span>
 <span class="foot-keys">← → Step &nbsp; · &nbsp; 1–3 Examples &nbsp; · &nbsp; F Full screen</span>
</footer>
<noscript>Enable JavaScript to explore this offline example.</noscript>
</main>
</div>
<script>
"use strict";
const samples = __OBSERVATIONS__;
const el = id => document.getElementById(id);
const presets = [["jumps", 501], ["jumps", 571], ["weak", 1541]];
const names = ["Baseline", "Hard restart", "Guarded restart"];
const colors = ["#3859b6", "#b74621", "#006d66"];
const floors = [5, 10, 20];
const dec = (x, places = 2) => x.toFixed(places).replace("-", "−");
const step = n => n.toLocaleString("en-US");
const ink = "#112f46", gray = "#465f71";
let scenario, index, floorIndex, shown;
let timer = null;
const compact = window.matchMedia("(max-width: 600px)");
function featureTrace(rows, r) {
  if (scenario !== "weak") {
    el("scenario").textContent="Coefficient jumps";
    return;
  }
  const x4=rows.slice(Math.max(0,index-60),index+1).map(d=>d.x);
  const span=Math.max(2.5,...x4.map(Math.abs));
  const points=x4.map((v,i)=>[192-3.1*(x4.length-1-i),20-16*v/span]);
  const last=points[points.length-1];
  el("scenario").innerHTML='<svg viewBox="0 0 200 40" role="img" aria-label="Predictor 4 over the last '+x4.length+' steps">'+
    '<path d="M 5 20 H 195" stroke="#c4d2dd" stroke-width="1.5"/>'+
    '<polyline points="'+points.map(p=>p.join(",")).join(" ")+'" fill="none" stroke="#006d66" stroke-linejoin="round" stroke-width="2.4"/>'+
    '<circle cx="'+last[0]+'" cy="'+last[1]+'" r="4.6" fill="#b74621"/></svg><span>x₄ = '+dec(r.x)+'</span>';
}
function chart(intervals, truth) {
  // Before the reveal, only fitted intervals and a fixed minimum scale determine the axis.
  const visible = truth !== null;
  const values = intervals.flat();
  if (visible) values.push(truth);
  const lo = Math.min(-4, ...values), hi = Math.max(4, ...values);
  const delta = hi - lo <= 14 ? 2 : 4;
  const l = delta * Math.floor((lo - .3) / delta);
  const h = delta * Math.ceil((hi + .3) / delta);
  const x = value => 195 + 501 * (value - l) / (h - l);
  const tx = (a, b, s, size=20, color=ink, weight=400, anchor="start") =>
    '<text x="'+a+'" y="'+b+'" font-size="'+size+'" font-weight="'+weight+'" text-anchor="'+anchor+'" fill="'+color+'">'+s+'</text>';
  const ln = (a,b,c,d,col,width,more="") =>
    '<line x1="'+a+'" y1="'+b+'" x2="'+c+'" y2="'+d+'" stroke="'+col+'" stroke-width="'+width+'" '+more+'/>';
  let svg = tx(1,25,"Method",19,gray,600) + tx(445,25,"Response value",19,gray,600,"middle")
           + tx(766,25,"Width",19,gray,600,"middle") + tx(858,25,"Result",19,gray,600,"middle");
  let summary = [];
  [40,125,210,295].forEach(y => svg+=ln(0,y,900,y,"#d1dfe5",1.4));
  for (let t=l; t<=h; t+=delta) {
    svg += ln(x(t),40,x(t),295,t===0?"#a6bcca":"#dfe8ed",t===0?2:1.4);
    svg += tx(x(t),325,dec(t,0),21,gray,400,"middle");
  }
  intervals.forEach(([low, high], i) => {
    const y = 82.5 + 85*i, col = colors[i];
    const left = x(low), right = x(high), center = x((low+high)/2);
    const label = "["+dec(low)+", "+dec(high)+"]";
    const hit = visible && low <= truth && truth <= high;
    const result = !visible ? "—" : hit ? "Hit" : "Miss";
    const resultColor = !visible ? gray : hit ? "#006d66" : "#b33d1c";
    svg += tx(0,y-4,names[i],21.5,col,700)+tx(0,y+23,label,19.2,gray);
    svg += ln(left,y,right,y,col,12)+ln(left,y-16,left,y+16,col,4)+ln(right,y-16,right,y+16,col,4);
    svg += '<circle cx="'+center+'" cy="'+y+'" r="9.5" fill="white" stroke="'+col+'" stroke-width="4"/>';
    svg += tx(766,y+8,dec(high-low),23,ink,600,"middle")+tx(858,y+8,result,23,resultColor,700,"middle");
    summary.push(names[i]+" "+label+", width "+dec(high-low)+(visible?", "+result:""));
  });
  if (visible) {
    const pos=x(truth);
    svg += ln(pos,40,pos,295,"white",7)+ln(pos,40,pos,295,ink,3.5);
    svg += '<path d="M '+(pos-8)+' 40 h16 l-8 11 z M '+(pos-8)+' 295 h16 l-8 -11 z" fill="'+ink+'"/>';
  }
  el("chart").setAttribute("viewBox",compact.matches?"0 0 460 300":"0 0 900 340");
  if (compact.matches) {
    // Use stacked captions so interval endpoints remain legible on narrow screens.
    const pos = value => 18 + 424 * (value-l) / (h-l);
    svg = "";
    intervals.forEach(([low,high],i)=>{
      const y = 55+90*i, col=colors[i];
      const hit = visible && low <= truth && truth <= high;
      const status = visible ? hit ? "Hit" : "Miss" : "—";
      const statusCol = visible ? hit ? "#006d66" : "#b33d1c" : gray;
      svg+=tx(2,y-32,names[i],17.5,col,700);
      svg+=tx(154,y-32,"["+dec(low)+", "+dec(high)+"]",16,gray);
      svg+=tx(350,y-32,"Width "+dec(high-low),16,ink,600,"middle");
      svg+=tx(454,y-32,status,17,statusCol,700,"end");
      for (let n=l;n<=h;n+=delta) {
        svg+=ln(pos(n),y-20,pos(n),y+20,"#d1dfe5",1.5);
        if(i===2) svg+=tx(pos(n),286,dec(n,0),17,gray,400,"middle");
      }
      svg+=ln(pos(low),y,pos(high),y,col,10);
      for(const v of [low,high]) svg+=ln(pos(v),y-13,pos(v),y+13,col,3.5);
      svg+='<circle cx="'+pos((low+high)/2)+'" cy="'+y+'" r="7.5" fill="white" stroke="'+col+'" stroke-width="3.5"/>';
      if(visible){
        svg+=ln(pos(truth),y-21,pos(truth),y+21,"white",6);
        svg+=ln(pos(truth),y-21,pos(truth),y+21,ink,3);
      }
      if(i<2) svg+=ln(0,y+28,460,y+28,"#d1dfe5",1);
    });
  }
  el("chart").innerHTML=svg;
  el("chart").setAttribute("aria-label",summary.join(". "));
  el("narration").textContent=el("time").textContent+". "+el("outcome").textContent+". "+summary.join(". ");
}
function explain(r) {
  const ratio=r.ratio, multiplier=r.keep[floorIndex];
  const active = r.cut>1;
  el("ratio").textContent=dec(100*ratio,2)+"%";
  el("retained").textContent=active ? dec(100*multiplier)+"%" : "Full history";
  el("keep-label").textContent=active ?
    "of each older row’s weight stays in the guarded fit and calibration." :
    "All three methods still use the same observations.";
  el("explanation").textContent=!active ?
    "The detector has not raised an alarm. Earlier rows still lose 1% of their weight per step." :
    multiplier>0 ?
      "The hard restart falls below the floor. The guard restores some weight to rows before step "+step(r.cut)+"." :
      "Rows from step "+step(r.cut)+" onward meet the floor. Both restarts give the same interval.";
}
function describe(t) {
  const jump=scenario==="jumps"?501:1501;
  if(t<jump) return "Before the jump, compare the three interval widths.";
  if(t===jump) return "The coefficients just changed. All methods learned from earlier responses.";
  if(scenario==="weak"){
    if(t<1541) return "Predictor 4 has only 1% of its usual scale for 40 steps.";
    if(t===1541) return "Predictor 4 returns to full scale after 40 steps at 1%.";
    return "Predictor 4 is back at full scale. Watch the guarded interval adapt.";
  }
  if(t===514) return "The first alarm arrives 13 steps after the coefficients change.";
  if(t===571) return "Seventy steps after the jump, compare the interval widths.";
  return step(t-jump)+" "+(t===502?"step":"steps")+" after the jump at 501. Compare the three intervals.";
}
function render(){
  const rows=samples[scenario], r=rows[index];
  const last = rows.length-1;
  el("time").textContent="Step "+step(r.t);
  el("story").textContent=describe(r.t);
  featureTrace(rows,r);
  el("outcome").textContent=shown ? "Actual response  "+dec(r.y,3) : "Response hidden";
  el("outcome").classList.toggle("shown",shown);
  el("reveal-label").textContent=shown?"Hide response":"Reveal response";
  el("reveal").setAttribute("aria-pressed",String(shown));
  el("prev").disabled=index===0;
  el("next").disabled=index===last;
  el("slider").value=index;
  el("slider").setAttribute("aria-valuetext","Step "+step(r.t));
  el("first").textContent=step(rows[0].t);
  el("last").textContent=step(rows[last].t);
  el("alarm").textContent="Detector F = "+dec(r.stat)+"  ·  "+(r.stat>8?"Above 8":"At or below 8");
  document.querySelectorAll("[data-example]").forEach(b=>{
    const [sc,t]=presets[Number(b.dataset.example)];
    b.setAttribute("aria-pressed",String(scenario===sc && r.t===t));
  });
  document.querySelectorAll("[data-floor]").forEach(b=>b.setAttribute("aria-pressed",String(Number(b.dataset.floor)===floorIndex)));
  chart([r.bounds[0],r.bounds[1],r.bounds[2+floorIndex]],shown ? r.y : null);
  explain(r);
}
function setPlay(on) {
  const p = el("play");
  p.innerHTML='<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">'+
    (on?'<path d="M5 4h5v16H5zm9 0h5v16h-5z"/>':'<path d="M5 3L21 12 5 21Z"/>')+
    '</svg>'+(on?"Pause":"Play");
  p.setAttribute("aria-pressed",String(on));
}
function pause(){
  if(timer!==null) clearInterval(timer);
  timer=null;
  setPlay(false);
}
function jumpTo(n){
  pause();
  const target=presets[n];
  scenario=target[0];
  index=target[1]-samples[scenario][0].t;
  floorIndex=1;
  shown=false;
  render();
}
function seek(n){
  pause();
  index=Math.max(0,Math.min(samples[scenario].length-1,n));
  shown=false;
  render();
}
function reveal(){
  pause();
  shown=!shown;
  render();
}
function play(){
  if(timer!==null){pause();return;}
  if(index===samples[scenario].length-1 && shown) seek(0);
  setPlay(true);
  timer=setInterval(()=>{
    if(shown){
      index++; shown=false;
      if(presets.some(([sc,t])=>sc===scenario && t===samples[scenario][index].t)) pause();
    }else{
      shown=true;
      if(index===samples[scenario].length-1) pause();
    }
    render();
  },760);
}
async function fullscreen(){
  if(!document.fullscreenEnabled) return;
  try {
    if(document.fullscreenElement) await document.exitFullscreen();
    else await document.documentElement.requestFullscreen();
  } catch {el("fullscreen").style.display="none";}
}
document.querySelectorAll("[data-example]").forEach(b=>b.addEventListener("click",()=>jumpTo(Number(b.dataset.example))));
document.querySelectorAll("[data-floor]").forEach(b=>b.addEventListener("click",()=>{
  pause();floorIndex=Number(b.dataset.floor);render();
}));
el("prev").onclick=()=>seek(index-1);
el("next").onclick=()=>seek(index+1);
el("slider").oninput=event=>seek(Number(event.target.value));
el("reveal").onclick=reveal;
el("play").onclick=play;
el("fullscreen").onclick=fullscreen;
if(!document.fullscreenEnabled) el("fullscreen").style.display="none";
document.addEventListener("visibilitychange",()=>{if(document.hidden) pause();});
document.addEventListener("keydown",e=>{
  if(e.ctrlKey||e.altKey||e.metaKey) return;
  if(e.key===" "){ e.preventDefault(); if(!e.repeat) reveal(); }
  if(e.key==="ArrowLeft"||e.key==="ArrowRight"){
    e.preventDefault();seek(index+(e.key==="ArrowRight"?1:-1));
  }
  if(["1","2","3"].includes(e.key)) {
    jumpTo(Number(e.key)-1);
    document.querySelectorAll("[data-example]")[Number(e.key)-1].focus({preventScroll:true});
  }
  if(e.key.toLowerCase()==="f" && !e.repeat) fullscreen();
  if(e.key==="Escape") pause();
});
compact.addEventListener("change",render);
jumpTo(2);
</script>
</body>
</html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("demo.html"))
    build(parser.parse_args().out)
