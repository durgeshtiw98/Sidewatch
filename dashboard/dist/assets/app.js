"use strict";

const $ = (selector) => document.querySelector(selector);
const state = {data:null, scenario:0, frame:12, mode:"camera", algorithm:"footprint", playing:false, animation:null, lastTime:0, accumulator:0, chart:null};
const colors = {critical:"#ed817d",warning:"#f4a16a",caution:"#d1bd83",clear:"#8ac7ae",unknown:"#9ca7b6"};
const textColors = {critical:"#ac4038",warning:"#985616",caution:"#746021",clear:"#27674b",unknown:"#596777"};
const scene = () => state.data.scenarios[state.scenario];
const frame = () => scene().frames[state.frame];
const estimate = (f=frame()) => f.estimates[state.algorithm][state.mode];
const objects = () => estimate().objects;
const algorithm = () => state.data.algorithms.find((item)=>item.id===state.algorithm);
const text = (selector,value) => {$(selector).textContent=String(value);};
const capital = (value) => value.charAt(0).toUpperCase()+value.slice(1);
const number = (value) => Number.isFinite(value)?new Intl.NumberFormat("en-US").format(value):"—";
const percent = (value) => Number.isFinite(value)?(value*100).toFixed(1)+"%":"—";
const escapeHtml = (value) => String(value).replace(/[&<>"']/g,(char)=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[char]));
const timeLabel = (seconds) => "00:"+seconds.toFixed(1).padStart(4,"0");

function pause(){
  state.playing=false;
  if(state.animation!==null)cancelAnimationFrame(state.animation);
  state.animation=null;
  text("#play-button","Play");
  $("#play-button").setAttribute("aria-label","Play replay");
  text("#scene-state","Paused");
}
function play(){
  if(!state.data)return;
  if(state.frame===scene().frames.length-1)state.frame=0;
  state.playing=true;state.lastTime=performance.now();state.accumulator=0;
  text("#play-button","Pause");$("#play-button").setAttribute("aria-label","Pause replay");
  text("#scene-state","Playing");
  function tick(now){
    if(!state.playing)return;
    state.accumulator+=Math.min(now-state.lastTime,200);state.lastTime=now;
    if(state.accumulator>=100){
      state.frame=Math.min(state.frame+Math.floor(state.accumulator/100),scene().frames.length-1);
      state.accumulator%=100;renderFrame();
    }
    if(state.frame===scene().frames.length-1){pause();return;}
    state.animation=requestAnimationFrame(tick);
  }
  renderFrame();state.animation=requestAnimationFrame(tick);
}

function renderFrame(){
  if(!state.data)return;
  const current=frame();
  $("#timeline").value=String(state.frame);
  $("#timeline").max=String(scene().frames.length-1);
  text("#replay-time",timeLabel(current.timestamp));
  text("#scene-description",scene().description);
  text("#ego-speed",current.speed_kmh.toFixed(1));
  text("#ego-motion",current.speed_kmh>0?"Forward":current.speed_kmh<0?"Reverse":"Stationary");
  text("#ranging-source",state.mode==="fusion"?"Camera + LiDAR":"Camera");
  text("#object-count",objects().length);
  const worst=[...objects()].sort((a,b)=>(a.ttc_s??Infinity)-(b.ttc_s??Infinity))[0];
  const warming=worst?.track_status==="warming_up"&&worst.ttc_s===null;
  const level=!worst||warming?"unknown":worst.severity;
  document.documentElement.style.setProperty("--risk",textColors[level]);
  text("#risk-pill",!worst?"No observations":warming?"Warming up":capital(level));
  text("#tracking-status",!worst?"No observations":warming?"Warming up":"Tracked");
  const noTtc=!worst||worst.ttc_s===null;
  $(".readout").classList.toggle("no-ttc",noTtc);
  text("#current-ttc",!worst?"No estimate":warming?"Estimating":worst.ttc_s===null?"Clear path":worst.ttc_s.toFixed(2));
  $("#current-ttc-unit").hidden=noTtc;
  text("#forecast-explanation",!worst?"No current observations. This is not a road-clearance signal.":warming?"A second observation is needed to estimate object motion.":worst.ttc_s===null?(algorithm().radial?"No radial closure predicted within ":"No footprint entry predicted within ")+state.data.config.horizon_s+" seconds.":capital(worst.label)+(worst.ttc_s===0?" occupies the expanded vehicle footprint.":algorithm().radial?" is approaching by the radial baseline; the path may still miss the truck.":" is on an estimated collision path."));
  $("#object-list").innerHTML=objects().length?objects().map((obj)=>
    '<div class="object-row"><div class="object-info">'+escapeHtml(capital(obj.label))+
    '<small>Track #'+String(obj.track_id).padStart(2,"0")+" · "+Math.hypot(obj.x,obj.y).toFixed(1)+" m · "+
    (obj.confidence*100).toFixed(0)+'% confidence</small></div><span class="object-status">'+
    (obj.track_status==="warming_up"&&obj.ttc_s===null?"Warming up":escapeHtml(obj.severity))+"</span></div>"
  ).join(""):'<p class="empty">No current detections.</p>';
  $("#scene").dataset.frame=String(state.frame);
  $("#scene").dataset.scenario=scene().id;
  $("#scene").dataset.algorithm=state.algorithm;
  drawScene();
  if(state.chart)state.chart.draw();
}

function buildChart(){
  if(state.chart)state.chart.destroy();
  const label=scene().frames[0].truth[0].label;
  text("#chart-object",capital(label)+" · primary object");
  const cursor={
    id:"replayCursor",
    afterDatasetsDraw(chart){
      const area=chart.chartArea;if(!area)return;
      const x=chart.scales.x.getPixelForValue(frame().timestamp),ctx=chart.ctx;
      ctx.save();ctx.strokeStyle="#8b98a9";ctx.lineWidth=1;ctx.setLineDash([4,4]);
      ctx.beginPath();ctx.moveTo(x,area.top);ctx.lineTo(x,area.bottom);ctx.stroke();ctx.restore();
    }
  };
  Chart.defaults.font.family='Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif';
  Chart.defaults.font.size=14;
  state.chart=new Chart($("#ttc-chart"),{
    type:"line",
    data:{datasets:[
      {label:algorithm().radial?"Radial TTC (baseline)":"Estimated TTC",data:scene().frames.map((f)=>({x:f.timestamp,y:estimate(f).objects.find((obj)=>obj.label===label)?.ttc_s??null})),borderColor:"#2563eb",borderWidth:2,pointRadius:0,pointHitRadius:9,tension:0,spanGaps:false},
      {label:"Simulated reference",data:scene().frames.map((f)=>({x:f.timestamp,y:f.truth[0].ttc_s})),borderColor:"#8b98aa",borderWidth:1.6,borderDash:[5,4],pointRadius:0,pointHitRadius:8,tension:0,spanGaps:false}
    ]},
    options:{
      responsive:true,maintainAspectRatio:false,animation:false,
      interaction:{mode:"nearest",axis:"x",intersect:false},
      plugins:{legend:{position:"top",align:"end",labels:{boxWidth:20,boxHeight:2,color:"#566578",padding:18}},
        tooltip:{callbacks:{title:(items)=>"Replay: "+items[0].parsed.x.toFixed(1)+" s",label:(item)=>item.dataset.label+": "+item.parsed.y.toFixed(2)+" s"}}},
      scales:{x:{type:"linear",min:0,max:8,title:{display:true,text:"Replay time (s)",color:"#7c8797"},ticks:{stepSize:2,color:"#7c8797"},grid:{display:false},border:{display:false}},
        y:{min:0,max:8,ticks:{stepSize:2,color:"#7c8797",callback:(value)=>value+" s"},grid:{color:"#e8edf2"},border:{display:false}}}
    },
    plugins:[cursor]
  });
}

function renderSnapshot(){
  const data=state.data,results=data.test_results;
  text("#execution-backend",(data.backend==="cpp"?"C++ tracking + TTC · Python replay":"Python tracking + TTC")+" · Chart.js plot");
  const benchmark=data.benchmarks.heldout_synthetic||data.benchmarks.small_test_split;
  const pool=data.benchmarks.stress_all;
  text("#validation-summary",number(results.passed)+" tests passed"+(pool?" · "+number(pool.scenarios_evaluated)+" simulated scenarios":""));
  text("#validation-tests",number(results.passed)+" passed · "+number(results.skipped)+" skipped");
  text("#validation-scenarios",pool?number(pool.scenarios_evaluated)+" scenarios / "+number(pool.metrics.frames)+" frames":"Not included in this snapshot");
  text("#validation-mae",benchmark?benchmark.metrics.ttc_mae_ms.toFixed(1)+" ms":"Not measured");
  text("#validation-coverage",benchmark?percent(benchmark.metrics.ttc_coverage):"Not measured");
  text("#validation-date","Saved validation run: "+new Date(data.generated_at_utc).toLocaleString());
  text("#source-match",data.source_matches_report?"The source matched the saved report when this bundle was exported.":"The source changed after this saved validation run. These are snapshot results, not a fresh verification of the dashboard.");
  text("#horizon",data.config.horizon_s+" seconds");
  if(data.repository_url){$("#repository-link").href=data.repository_url;$("#repository-link").hidden=false;}
}

async function initialize(){
  try{
    const response=await fetch("data/simulation.json");if(!response.ok)throw new Error("Simulation data returned HTTP "+response.status);
    const data=await response.json();
    if(data.schema_version!==1||data.simulation_only!==true||!data.scenarios?.length||!data.algorithms?.length)throw new Error("Invalid simulation bundle; re-export the dashboard data");
    if(typeof Chart==="undefined")throw new Error("The local Chart.js library did not load");
    state.data=data;
    state.algorithm=data.default_algorithm;
    const params=new URL(window.location.href).searchParams;
    if(data.algorithms.some((item)=>item.id===params.get("algorithm")))state.algorithm=params.get("algorithm");
    const scenarioIndex=data.scenarios.findIndex((item)=>item.id===params.get("scenario"));
    if(scenarioIndex>=0)state.scenario=scenarioIndex;
    state.mode=params.get("fusion")==="1"?"fusion":"camera";
    $("#scenario-select").innerHTML=data.scenarios.map((item,index)=>'<option value="'+index+'">'+escapeHtml(item.name)+"</option>").join("");
    $("#scenario-select").value=String(state.scenario);
    $("#algorithm-select").innerHTML=data.algorithms.map((item)=>'<option value="'+escapeHtml(item.id)+'">'+escapeHtml(item.name)+"</option>").join("");
    $("#algorithm-select").value=state.algorithm;
    $("#fusion-toggle").checked=state.mode==="fusion";
    renderAlgorithm();renderSnapshot();buildChart();renderFrame();
    document.body.dataset.ready="true";
  }catch(error){
    $("#load-error").hidden=false;$("#load-error").textContent=error.message+". Serve dashboard/dist over HTTP after running python3 -m blindspot.dashboard.";
    $("#play-button").disabled=true;
  }
}

function drawScene() {
  if (!state.data || $("#view-replay").hidden) return;
  const canvas = $("#scene");
  const rect = canvas.getBoundingClientRect();
  const width = rect.width, height = rect.height;
  if (!width || !height) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (canvas.width !== Math.round(width*dpr) || canvas.height !== Math.round(height*dpr)) {
    canvas.width = Math.round(width*dpr); canvas.height = Math.round(height*dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);
  const initial = scene().frames[0].truth;
  const forward = Math.max(10, ...initial.map((obj) => obj.x + 3));
  const rear = Math.min(-12, ...initial.map((obj) => obj.x - 3));
  const scale = (height-50)/(forward-rear+2);
  const ox = width*0.5, oy = 25+(forward+1)*scale;
  const point = (x, y) => [ox-y*scale, oy-x*scale];
  const line = (a, b, color, dash = []) => { ctx.beginPath(); ctx.setLineDash(dash); ctx.strokeStyle = color; ctx.moveTo(...a); ctx.lineTo(...b); ctx.stroke(); ctx.setLineDash([]); };
  const box = (x, y, w, h, radius, fill, stroke) => { ctx.beginPath(); ctx.roundRect(x, y, w, h, radius); if (fill) {ctx.fillStyle=fill;ctx.fill();} if (stroke) {ctx.strokeStyle=stroke;ctx.stroke();} };
  const gradient = ctx.createRadialGradient(ox, oy+50, 10, ox, oy+50, width*0.7);
  gradient.addColorStop(0, "#1d242b"); gradient.addColorStop(1, "#12161b");
  ctx.fillStyle = gradient; ctx.fillRect(0, 0, width, height);
  ctx.lineWidth = 0.6;
  for (let y = -24; y <= 24; y += 2) line(point(forward+5, y), point(rear-5, y), "#29313b77");
  for (let x = Math.floor(rear/2)*2; x <= forward+5; x += 2) line(point(x, -30), point(x, 30), "#29313b77");
  ctx.lineWidth = 1;
  for (const lateral of [-5.2, 5.2]) line(point(forward+3, lateral), point(rear-3, lateral), "#515b664d", [11, 13]);
  for (const lateral of [-1, 1]) {
    const [left, top] = point(2, lateral > 0 ? 5 : -1.25);
    box(left, top, 3.75*scale, 10*scale, 4, "#f4a16a08", "#dba47640");
  }
  ctx.fillStyle = "#a1adbd"; ctx.font = "14px ui-monospace, monospace"; ctx.textAlign = "center";
  ctx.fillText("FORWARD", ox, 24);
  line([ox, 31], [ox, 45], "#728091"); line([ox, 31], [ox-4, 36], "#728091"); line([ox, 31], [ox+4, 36], "#728091");
  ctx.textAlign = "left";
  ctx.fillStyle = "#a1adbd"; ctx.font = "14px ui-monospace, monospace";
  ctx.fillText("y", 16, height/2); ctx.fillText("x", width-24, height/2);
  const bodyWidth = state.data.config.vehicle_width_m*scale;
  const bodyLength = state.data.config.vehicle_length_m*scale;
  const bx = ox-bodyWidth/2, by = oy;
  box(bx-3, by+6, bodyWidth+6, bodyLength, 7, "#06090c77");
  box(bx, by, bodyWidth, bodyLength, 5, "#414951", "#9ba4ac");
  box(bx+3, by+bodyLength*0.24, bodyWidth-6, bodyLength*0.7, 2, "#303840", "#66717b");
  for (let i=1; i<9; i++) line([bx+5, by+bodyLength*(0.27+i*0.074)], [bx+bodyWidth-5, by+bodyLength*(0.27+i*0.074)], "#66727c66");
  box(bx+3, by+4, bodyWidth-6, bodyLength*0.11, 2, "#1c2932", "#a3b1ba66");
  for (const side of [-1,1]) {
    box(ox+side*bodyWidth/2-(side<0?3:1), by+bodyLength*0.09, 4, 8, 1, "#7c8790");
    for(const fraction of [0.2,0.73,0.85]) box(ox+side*bodyWidth/2-(side<0?3:0), by+bodyLength*fraction, 3, 11, 1, "#0a0c0f");
    box(ox+side*(bodyWidth/2-4)-1, by+1, 3, 3, 1, "#f2c997");
  }
  ctx.fillStyle="#c4ccd2"; ctx.textAlign="center";ctx.font="14px ui-monospace, monospace";ctx.fillText("EGO",ox,by+bodyLength*0.61);ctx.textAlign="left";
  for (const truth of frame().truth) {
    const [px,py]=point(truth.x,truth.y);
    ctx.beginPath();ctx.arc(px,py,6,0,Math.PI*2);ctx.strokeStyle="#a6b2bf66";ctx.stroke();
  }
  if (state.mode === "fusion") {
    for (const [x,y] of frame().lidar) {const [px,py]=point(x,y);line([px-3,py],[px+3,py],"#8ac7ae");line([px,py-3],[px,py+3],"#8ac7ae");}
  }
  for(const obj of objects()) {
    const [px,py]=point(obj.x,obj.y);
    if(px < -30 || px > width+30 || py < -30 || py > height+30) continue;
    const color=colors[obj.severity] || colors.unknown;
    if(obj.relative_vx !== null) {
      const end = point(obj.x+obj.relative_vx*2, obj.y+obj.relative_vy*2);
      line([px,py],end,`${color}88`,[4,5]);
      ctx.beginPath();ctx.arc(...end,3,0,Math.PI*2);ctx.strokeStyle=`${color}99`;ctx.stroke();
    }
    box(px-7,py-7,14,14,3,`${color}18`,`${color}99`);
    ctx.beginPath();ctx.arc(px,py,3,0,Math.PI*2);ctx.fillStyle=color;ctx.fill();
    const labelWidth=208, labelX=Math.max(12,Math.min(width-labelWidth-12,px+20));
    const labelY=Math.max(58,Math.min(height-95,py-34));
    box(labelX,labelY,labelWidth,60,6,"#1c2026f5","#536070");
    ctx.fillStyle="#e7ecf2";ctx.font="16px -apple-system, sans-serif";
    ctx.fillText(`${capital(obj.label)}  #${String(obj.track_id).padStart(2,"0")}`,labelX+12,labelY+24);
    ctx.fillStyle=color;ctx.font="16px ui-monospace, monospace";
    ctx.fillText(obj.ttc_s === null ? (obj.track_status === "warming_up" ? "Estimating motion" : "No collision path") : `TTC  ${obj.ttc_s.toFixed(2)} s`,labelX+12,labelY+47);
  }
  ctx.fillStyle="#a1adbd";ctx.font="14px ui-monospace, monospace";
  const rulerX=width-70,rulerY=height-45;
  line([rulerX,rulerY],[rulerX+2*scale,rulerY],"#788596");line([rulerX,rulerY-3],[rulerX,rulerY+3],"#788596");line([rulerX+2*scale,rulerY-3],[rulerX+2*scale,rulerY+3],"#788596");
  ctx.fillText("2 m",rulerX+3,rulerY-6);
}


$("#scenario-select").addEventListener("change",(event)=>{
  if(!state.data)return;pause();state.scenario=Number(event.target.value);state.frame=12;buildChart();renderFrame();saveSelection();
});
function saveSelection(){
  const url=new URL(window.location.href);
  url.searchParams.set("algorithm",state.algorithm);
  url.searchParams.set("scenario",scene().id);
  url.searchParams.set("fusion",state.mode==="fusion"?"1":"0");
  history.replaceState(null,"",url);
}
function renderAlgorithm(){
  text("#algorithm-description",algorithm().description);
  $("#algorithm-description").classList.toggle("baseline",algorithm().radial);
}
$("#algorithm-select").addEventListener("change",(event)=>{
  if(!state.data)return;pause();state.algorithm=event.target.value;renderAlgorithm();buildChart();renderFrame();saveSelection();
});
$("#fusion-toggle").addEventListener("change",(event)=>{
  if(!state.data)return;state.mode=event.target.checked?"fusion":"camera";buildChart();renderFrame();saveSelection();
});
$("#play-button").addEventListener("click",()=>state.playing?pause():play());
$("#reset-button").addEventListener("click",()=>{pause();state.frame=0;renderFrame();});
$("#timeline").addEventListener("input",(event)=>{pause();state.frame=Number(event.target.value);renderFrame();});
document.addEventListener("visibilitychange",()=>{if(document.hidden)pause();});
window.addEventListener("resize",()=>drawScene());
initialize();
