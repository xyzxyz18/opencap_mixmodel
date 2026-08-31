const $ = id => document.getElementById(id);
const form = $("jobForm"), input = $("videoInput"), dropzone = $("dropzone");
const comparisonForm = $("comparisonForm");
let localVideoUrl = null, pose = null, activation = null, yaw = -.18, lastFrame = -1;
let muscleOrder = [], muscleGroups = {}, peakByMuscle = {}, renderHandle = null;
let processingStartedAt = null, elapsedTimer = null;
let comparisonState = null;
let comparisonPlaying = false, comparisonProgress = 0, comparisonAnimationHandle = null, comparisonLastTick = 0;

const backendUi = {
  gvhmr: {short:"GVHMR", stage:"GVHMR 姿态", button:"开始 GVHMR + 混合模型分析", note:"GVHMR 速度优先 · 适合快速单视频处理"},
  wham: {short:"WHAM + OpenCap", stage:"WHAM + OpenCap 精修", button:"开始 WHAM + OpenCap + 混合模型分析", note:"保留 OptimizeExtrinsics / OptimizePose · 处理时间通常更长"},
};

function applyBackendUi(backend, updateForm=false) {
  const key = backendUi[backend] ? backend : "gvhmr", copy = backendUi[key];
  $("pipelineBackend").textContent = copy.short;
  $("processingPoseStage").textContent = copy.stage;
  $("resultBackend").textContent = copy.short;
  $("backendRequirement").textContent = copy.note;
  $("submitBtn").querySelector("span").textContent = copy.button;
  if (updateForm) $("hmrBackend").value = key;
}

$("hmrBackend").addEventListener("change", event => applyBackendUi(event.target.value));
$("comparisonHmrBackend").addEventListener("change", event => {
  const copy = backendUi[event.target.value] || backendUi.gvhmr;
  $("comparisonSubmitBtn").querySelector("span").textContent = `用 ${copy.short} 分析并对比`;
});
applyBackendUi("gvhmr");

const clamp = (value, min=0, max=1) => Math.max(min, Math.min(max, Number(value) || 0));
const wait = ms => new Promise(resolve => setTimeout(resolve, ms));

function setMode(mode) {
  if (!$("processingPanel").classList.contains("hidden")) return;
  markMode(mode); cancelAnimationFrame(renderHandle); stopComparisonAnimation();
  $("setupPanel").classList.toggle("hidden", mode !== "single");
  $("comparisonSetupPanel").classList.toggle("hidden", mode !== "comparison");
  $("existingJobsPanel").classList.toggle("hidden", mode !== "existing");
  $("workspace").classList.add("hidden");
  $("comparisonWorkspace").classList.add("hidden");
  if (mode === "existing") loadExistingJobs();
}
function markMode(mode) { document.querySelectorAll("[data-mode]").forEach(button => button.classList.toggle("active", button.dataset.mode === mode)); }
document.querySelectorAll("[data-mode]").forEach(button => button.addEventListener("click", () => setMode(button.dataset.mode)));

function chooseVideo(file) {
  if (!file) return;
  input.files = (() => { const dt = new DataTransfer(); dt.items.add(file); return dt.files; })();
  $("dropTitle").textContent = file.name;
  $("dropHint").textContent = `${(file.size / 1024 / 1024).toFixed(1)} MB · 已准备上传`;
  if (localVideoUrl) URL.revokeObjectURL(localVideoUrl);
  localVideoUrl = URL.createObjectURL(file);
}
input.addEventListener("change", () => chooseVideo(input.files[0]));
for (const name of ["dragenter", "dragover"]) dropzone.addEventListener(name, event => { event.preventDefault(); dropzone.classList.add("drag"); });
for (const name of ["dragleave", "drop"]) dropzone.addEventListener(name, event => { event.preventDefault(); dropzone.classList.remove("drag"); });
dropzone.addEventListener("drop", event => chooseVideo(event.dataTransfer.files[0]));

function bindComparisonVideo(inputId, titleId, hintId) {
  const fileInput = $(inputId);
  fileInput.addEventListener("change", () => {
    const file = fileInput.files[0]; if (!file) return;
    $(titleId).textContent = file.name;
    $(hintId).textContent = `${(file.size / 1024 / 1024).toFixed(1)} MB · 已准备上传`;
  });
}
bindComparisonVideo("expertVideoInput", "expertDropTitle", "expertDropHint");
bindComparisonVideo("noviceVideoInput", "noviceDropTitle", "noviceDropHint");

function showProcessing(progress, title, message, failed=false) {
  if (processingStartedAt === null) {
    processingStartedAt = Date.now();
    elapsedTimer = setInterval(updateElapsed, 1000);
  }
  $("setupPanel").classList.add("hidden");
  $("comparisonSetupPanel").classList.add("hidden");
  $("workspace").classList.add("hidden");
  $("comparisonWorkspace").classList.add("hidden");
  $("existingJobsPanel").classList.add("hidden");
  $("processingPanel").classList.remove("hidden");
  $("progressValue").textContent = `${Math.round(progress)}%`;
  $("progressBar").style.width = `${progress}%`;
  $("stageTitle").textContent = title;
  $("stageTitle").style.color = failed ? "var(--red)" : "";
  $("progressMessage").textContent = message || "";
  document.querySelectorAll("[data-step]").forEach(step => step.classList.toggle("active", progress >= Number(step.dataset.step)));
}

function updateElapsed() {
  if (processingStartedAt === null) return;
  const seconds = Math.floor((Date.now() - processingStartedAt) / 1000);
  $("elapsedTime").textContent = `${String(Math.floor(seconds / 60)).padStart(2,"0")}:${String(seconds % 60).padStart(2,"0")}`;
}

function stopElapsed() {
  clearInterval(elapsedTimer); elapsedTimer = null; processingStartedAt = null;
}

async function pollJob(job) {
  while (["queued", "running"].includes(job.status)) {
    applyBackendUi(job.hmr_backend || "gvhmr");
    showProcessing(job.progress, job.stage, job.message);
    await wait(1800);
    const status = await fetch(`/api/jobs/${job.id}`);
    job = await status.json();
    if (!status.ok) throw new Error(job.error || "无法读取任务状态");
  }
  if (job.status !== "completed") throw new Error(job.error || job.message || "处理失败");
  showProcessing(100, "分析完成", job.message);
  return job;
}

function showFailure(error, returnMode) {
  console.error(error); stopElapsed();
  showProcessing(0, "处理失败", error.message, true); stopElapsed();
  document.querySelector(".processing .retry-button")?.remove();
  const retry = document.createElement("button");
  retry.className = "primary retry-button"; retry.textContent = "返回检查设置";
  retry.onclick = () => {
    history.replaceState(null,"","/");
    $("processingPanel").classList.add("hidden");
    $("submitBtn").disabled = false; $("comparisonSubmitBtn").disabled = false;
    retry.remove(); setMode(returnMode);
  };
  $("processingPanel").append(retry);
}

form.addEventListener("submit", async event => {
  event.preventDefault();
  if (!input.files[0]) return alert("请先选择视频");
  $("submitBtn").disabled = true;
  applyBackendUi($("hmrBackend").value);
  showProcessing(1, "正在上传视频", "大文件上传可能需要一点时间，请保持页面开启");
  try {
    const response = await fetch("/api/jobs", { method: "POST", body: new FormData(form) });
    const created = await response.json();
    if (!response.ok) throw new Error(created.error || "无法创建任务");
    history.replaceState(null, "", `?job=${created.id}`);
    const job = await pollJob(created);
    await loadResults(job);
  } catch (error) {
    showFailure(error, "single");
  }
});

comparisonForm.addEventListener("submit", async event => {
  event.preventDefault();
  if (!$("expertVideoInput").files[0] || !$("noviceVideoInput").files[0]) return alert("请分别选择专家和初学者视频");
  $("comparisonSubmitBtn").disabled = true;
  applyBackendUi($("comparisonHmrBackend").value);
  showProcessing(1, "正在上传两个视频", "上传完成后将先分析专家，再分析初学者");
  try {
    const response = await fetch("/api/comparisons", {method:"POST", body:new FormData(comparisonForm)});
    const created = await response.json();
    if (!response.ok) throw new Error(created.error || "无法创建对比任务");
    history.replaceState(null, "", `?job=${created.id}`);
    const job = await pollJob(created);
    await loadComparisonResults(job);
  } catch (error) {
    showFailure(error, "comparison");
  }
});

function parseMot(text) {
  const lines = text.replace(/^\uFEFF/, "").split(/\r?\n/);
  let at = lines.findIndex(line => /^\s*endheader\s*$/i.test(line));
  at = at >= 0 ? at + 1 : lines.findIndex(line => /^\s*time(?:\s|,)/i.test(line));
  while (at < lines.length && !lines[at].trim()) at++;
  const split = line => line.trim().split(/[\t, ]+/).filter(Boolean);
  const labels = split(lines[at]);
  const timeIndex = labels.findIndex(label => label.toLowerCase() === "time");
  const columns = labels.map((label, index) => ({label, index})).filter(({label}) => /(?:\/activation|_activation)$/i.test(label));
  if (timeIndex < 0 || !columns.length) throw new Error("激活 MOT 缺少 time 或 activation 列");
  const muscles = columns.map(({label}) => label.replace(/\/activation|_activation/ig, ""));
  const samples = lines.slice(at + 1).map(line => split(line).map(Number)).filter(values => values.length >= labels.length && Number.isFinite(values[timeIndex])).map(values => ({
    time: values[timeIndex], values: Object.fromEntries(columns.map(({index}, i) => [muscles[i], clamp(values[index])]))
  }));
  return {muscles, samples};
}

function muscleGroupDescriptor(name) {
  const n=name.toLowerCase(),side=/_l$/i.test(name)?"left":/_r$/i.test(name)?"right":"center";
  const definitions=[
    [/^glut_max/,"glute_max","臀大肌"],[/^glut_med/,"glute_med","臀中肌"],[/^bifem/,"hamstring","股二头肌"],
    [/^(sar|tfl|iliacus|psoas)/,"hip_flexor","髋屈肌群"],[/^(add_mag|pect_|grac)/,"adductor","髋内收肌群"],
    [/^(quad_fem|gem_|peri_)/,"hip_rotator","髋外旋肌群"],[/^(rect_fem|vas_int)/,"quadriceps","股四头肌"],
    [/^(med_gas|soleus)/,"calf","小腿三头肌"],[/^tib_ant/,"tibialis_ant","胫骨前肌"],[/^tib_post/,"tibialis_post","胫骨后肌"],
    [/^ercspn/,"spinal","竖脊肌"],[/^(intobl|extobl)/,"oblique","腹斜肌"],[/^delt/,"deltoid","三角肌"],
    [/^(supsp|infsp|subsc|tmin)/,"rotator_cuff","肩袖肌群"],[/^(tmaj|lat)/,"latissimus","背阔肌与大圆肌"],
    [/^pecm/,"chest","胸大肌"],[/^(corb|bic|bra_|brd)/,"arm_flexor","上臂屈肌群"],[/^(tri|anc)/,"triceps","肱三头肌"],
    [/^sup_/,"supinator","前臂旋后肌"],[/^(pt_|pq_)/,"pronator","前臂旋前肌"],[/^(ecr|ecu)/,"wrist_extensor","腕伸肌群"],[/^(fcr|fcu|pl_)/,"wrist_flexor","腕屈肌群"],
  ];
  const match=definitions.find(([pattern])=>pattern.test(n));
  const kind=match?.[1]||n.replace(/_[lr]$/,""),label=match?.[2]||name.replace(/_[lr]$/i,"");
  const sideLabel=side==="left"?"左侧":side==="right"?"右侧":"";
  return {id:`${kind}_${side}`,kind,side,label:`${sideLabel}${label}`};
}

function buildMuscleGroups(names) {
  const groups={};
  for(const name of names){const descriptor=muscleGroupDescriptor(name);if(!groups[descriptor.id])groups[descriptor.id]={...descriptor,members:[]};groups[descriptor.id].members.push(name)}
  return groups;
}

function groupActivation(raw) {
  const groups=buildMuscleGroups(raw.muscles),ids=Object.keys(groups);
  const samples=raw.samples.map(sample=>({time:sample.time,values:Object.fromEntries(ids.map(id=>{
    const members=groups[id].members;return[id,members.reduce((sum,name)=>sum+(sample.values[name]||0),0)/members.length]
  }))}));
  return {activation:{muscles:ids,samples},groups};
}

function valuesAt(normalized) {
  if (!activation?.samples.length) return {};
  const samples = activation.samples, target = samples[0].time + clamp(normalized) * (samples.at(-1).time - samples[0].time);
  let right = samples.findIndex(sample => sample.time >= target); if (right < 0) right = samples.length - 1;
  const left = Math.max(0, right - 1), span = samples[right].time - samples[left].time, mix = span ? (target - samples[left].time) / span : 0;
  return Object.fromEntries(activation.muscles.map(name => [name, samples[left].values[name] + (samples[right].values[name] - samples[left].values[name]) * mix]));
}

async function loadResults(job) {
  applyBackendUi(job.hmr_backend || "gvhmr", true);
  const [poseResponse, motResponse] = await Promise.all([fetch(job.result_urls.pose), fetch(job.result_urls.activation)]);
  if (!poseResponse.ok || !motResponse.ok) throw new Error("无法下载 3D 节点或激活结果");
  pose = await poseResponse.json();
  const grouped=groupActivation(parseMot(await motResponse.text()));activation=grouped.activation;muscleGroups=grouped.groups;
  peakByMuscle = Object.fromEntries(activation.muscles.map(name => [name, Math.max(...activation.samples.map(sample => sample.values[name] || 0))]));
  muscleOrder = [...activation.muscles].sort((a,b) => peakByMuscle[b] - peakByMuscle[a]);
  $("nodeCount").textContent = pose.node_count; $("muscleCount").textContent = activation.muscles.length;
  $("activationDownload").href = job.result_urls.activation; $("poseDownload").href = job.result_urls.pose; $("manifestDownload").href = job.result_urls.manifest;
  $("kinematicsDownload").href = job.result_urls.kinematics || "#";
  $("modelDownload").href = job.result_urls.model || "#";
  $("markedModelDownload").href = job.result_urls.marked_model || "#";
  $("resultVideo").src = job.result_urls.video || localVideoUrl; $("resultVideo").load();
  buildMuscleList();
  $("processingPanel").classList.add("hidden"); $("existingJobsPanel").classList.add("hidden"); $("workspace").classList.remove("hidden");
  markMode("single");
  stopElapsed();
  lastFrame = -1; startRender();
}

function hash(name) { let value=0; for (const char of name) value=(value*31+char.charCodeAt(0))>>>0; return value; }
function heat(value) { const v=clamp(value); return `hsl(${158-v*150} 90% ${32+v*28}%)`; }

function projectedFrame(index, width, height, poseData=pose) {
  const raw = poseData.frames[Math.max(0, Math.min(poseData.frames.length - 1, index))];
  const names = poseData.node_names, map = Object.fromEntries(names.map((name,i)=>[name,i]));
  const find = (...aliases) => { for (const name of aliases) if (map[name] !== undefined) return raw[map[name]]; return null; };
  const pelvis = find("pelvis", "mid_hip") || raw[0];
  const head = find("head", "nose", "head_top") || raw[15] || raw[0];
  const verticalSign = head[1] >= pelvis[1] ? 1 : -1;
  const points = raw.map(point => {
    const x = point[0]-pelvis[0], y=(point[1]-pelvis[1])*verticalSign, z=point[2]-pelvis[2];
    return {x:x*Math.cos(yaw)-z*Math.sin(yaw), y, z:x*Math.sin(yaw)+z*Math.cos(yaw)};
  });
  const ys=points.map(p=>p.y).filter(Number.isFinite), xs=points.map(p=>p.x).filter(Number.isFinite);
  const spanY=Math.max(.2,Math.max(...ys)-Math.min(...ys)),spanX=Math.max(.2,Math.max(...xs)-Math.min(...xs));
  const scale=Math.min(width*.72/spanX,height*.78/spanY), centerY=(Math.max(...ys)+Math.min(...ys))/2;
  const screen=points.map(p=>({x:width/2+p.x*scale,y:height/2-(p.y-centerY)*scale,z:p.z}));
  return {screen,map,findIndex:(...aliases)=>{for(const name of aliases)if(map[name]!==undefined)return map[name];return null;}};
}

function groupedMuscleRoute(group,frame){
  if(!group)return null;const side=group.side,other=side==="left"?"right":"left",get=(...names)=>frame.findIndex(...names);
  const pelvis=get("pelvis","mid_hip"),neck=get("neck","spine3","head"),hip=get(`${side}_hip`),knee=get(`${side}_knee`),ankle=get(`${side}_ankle`,`${side}_foot`),shoulder=get(`${side}_shoulder`,`${side}_collar`),otherShoulder=get(`${other}_shoulder`,`${other}_collar`),elbow=get(`${side}_elbow`),wrist=get(`${side}_wrist`);
  const kind=group.kind,pair=["glute_max","glute_med","hip_flexor","adductor","hip_rotator"].includes(kind)?[pelvis,hip]:["hamstring","quadriceps"].includes(kind)?[hip,knee]:["calf","tibialis_ant","tibialis_post"].includes(kind)?[knee,ankle]:["spinal","oblique"].includes(kind)?[pelvis,neck]:["deltoid","rotator_cuff"].includes(kind)?[neck,shoulder]:kind==="latissimus"?[pelvis,shoulder]:kind==="chest"?[otherShoulder,shoulder]:["arm_flexor","triceps"].includes(kind)?[shoulder,elbow]:[elbow,wrist];
  return pair.every(Number.isInteger)?pair:null;
}

function paintMuscleGroup(ctx,fiber,color,strength){
  const f=fiber,ax=f.A.x+f.nx*f.offset,ay=f.A.y+f.ny*f.offset,bx=f.B.x+f.nx*f.offset,by=f.B.y+f.ny*f.offset,mx=(ax+bx)/2+f.nx*f.curve*3,my=(ay+by)/2+f.ny*f.curve*3;
  if(f.kind==="glute_max"||f.kind==="glute_med"){
    const cx=f.A.x*.42+f.B.x*.58+f.nx*f.offset,cy=f.A.y*.42+f.B.y*.58+f.ny*f.offset,angle=Math.atan2(by-ay,bx-ax);
    ctx.save();ctx.translate(cx,cy);ctx.rotate(angle);ctx.globalAlpha=.18+strength*.5;ctx.fillStyle=color;ctx.shadowColor=color;ctx.shadowBlur=8+strength*12;ctx.beginPath();ctx.ellipse(0,0,f.kind==="glute_max"?20:15,f.kind==="glute_max"?12:8,0,0,Math.PI*2);ctx.fill();ctx.restore();
  }
  ctx.strokeStyle=color;ctx.globalAlpha=.22+strength*.78;ctx.lineWidth=2+strength*7;ctx.shadowColor=color;ctx.shadowBlur=strength*14;ctx.beginPath();ctx.moveTo(ax,ay);ctx.quadraticCurveTo(mx,my,bx,by);ctx.stroke();
}

function drawModel(frameIndex, values) {
  const canvas=$("muscleCanvas"),rect=canvas.getBoundingClientRect(),dpr=devicePixelRatio||1;
  canvas.width=Math.max(1,Math.round(rect.width*dpr));canvas.height=Math.max(1,Math.round(rect.height*dpr));
  const ctx=canvas.getContext("2d");ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,rect.width,rect.height);
  if(!pose?.frames.length)return;const frame=projectedFrame(frameIndex,rect.width,rect.height),P=frame.screen;
  const glow=ctx.createRadialGradient(rect.width/2,rect.height*.48,20,rect.width/2,rect.height*.48,rect.height*.55);glow.addColorStop(0,"#28463755");glow.addColorStop(1,"#07100a00");ctx.fillStyle=glow;ctx.fillRect(0,0,rect.width,rect.height);
  ctx.lineCap="round";for(const [a,b] of pose.edges){if(!P[a]||!P[b])continue;ctx.strokeStyle="#52605855";ctx.lineWidth=8;ctx.beginPath();ctx.moveTo(P[a].x,P[a].y);ctx.lineTo(P[b].x,P[b].y);ctx.stroke();ctx.strokeStyle="#a7b4ac66";ctx.lineWidth=2;ctx.stroke()}
  const fibers=[];for(const name of activation.muscles){const group=muscleGroups[name],route=groupedMuscleRoute(group,frame);if(!route)continue;const [a,b]=route,A=P[a],B=P[b],value=values[name]||0,h=hash(name),offset=(h%17-8)*1.25,curve=((h>>4)%9-4)*1.1,dx=B.x-A.x,dy=B.y-A.y,len=Math.max(1,Math.hypot(dx,dy)),nx=-dy/len,ny=dx/len;fibers.push({name,kind:group?.kind,value,A,B,offset,curve,nx,ny,z:(A.z+B.z)/2})}
  fibers.sort((a,b)=>a.z-b.z);for(const f of fibers)paintMuscleGroup(ctx,f,heat(f.value),f.value);
  ctx.shadowBlur=0;ctx.globalAlpha=1;for(const p of P){if(!Number.isFinite(p.x)||!Number.isFinite(p.y))continue;ctx.fillStyle="#101713";ctx.strokeStyle="#8fa096";ctx.lineWidth=1;ctx.beginPath();ctx.arc(p.x,p.y,2.5,0,Math.PI*2);ctx.fill();ctx.stroke()}
  const peak=Object.entries(values).reduce((best,item)=>item[1]>best[1]?item:best,["—",0]);$("peakName").textContent=muscleGroups[peak[0]]?.label||peak[0];$("peakValue").textContent=`${(peak[1]*100).toFixed(1)}%`;
}

function buildMuscleList(filter="") {
  const needle=filter.toLowerCase(),selected=muscleOrder.filter(name=>muscleGroups[name].label.toLowerCase().includes(needle)||muscleGroups[name].members.some(member=>member.toLowerCase().includes(needle)));
  $("muscleList").innerHTML=selected.map(name=>`<div class="muscle-row" data-name="${name}"><code title="${muscleGroups[name].members.join(', ')}">${muscleGroups[name].label}</code><i><b style="width:0"></b></i><span>0.0%</span></div>`).join("");
}
$("muscleSearch").addEventListener("input",event=>{buildMuscleList(event.target.value);lastFrame=-1});

function updateList(values){document.querySelectorAll(".muscle-row").forEach(row=>{const value=values[row.dataset.name]||0;row.querySelector("i b").style.width=`${value*100}%`;row.querySelector("span").textContent=`${(value*100).toFixed(1)}%`})}

function drawTrend(activeIndex) {
  const canvas=$("trendCanvas"),rect=canvas.getBoundingClientRect(),dpr=devicePixelRatio||1;canvas.width=rect.width*dpr;canvas.height=rect.height*dpr;const ctx=canvas.getContext("2d");ctx.scale(dpr,dpr);ctx.clearRect(0,0,rect.width,rect.height);const pad={l:42,r:16,t:22,b:28},w=rect.width-pad.l-pad.r,h=rect.height-pad.t-pad.b;
  ctx.font="9px ui-monospace";for(let i=0;i<=4;i++){const y=pad.t+h*i/4;ctx.strokeStyle="#26312b";ctx.beginPath();ctx.moveTo(pad.l,y);ctx.lineTo(rect.width-pad.r,y);ctx.stroke();ctx.fillStyle="#657269";ctx.fillText(`${100-i*25}`,8,y+3)}
  const colors=["#c9ff43","#42e8a3","#ffb84d","#63a7ff","#ff6d91","#b88aff"],top=muscleOrder.slice(0,6);top.forEach((name,k)=>{ctx.strokeStyle=colors[k];ctx.lineWidth=1.8;ctx.beginPath();activation.samples.forEach((sample,i)=>{const x=pad.l+i/Math.max(1,activation.samples.length-1)*w,y=pad.t+(1-sample.values[name])*h;i?ctx.lineTo(x,y):ctx.moveTo(x,y)});ctx.stroke();ctx.fillStyle=colors[k];ctx.fillText(muscleGroups[name].label,pad.l+8+(k%2)*150,pad.t+12+Math.floor(k/2)*13)});const x=pad.l+activeIndex/Math.max(1,pose.frames.length-1)*w;ctx.strokeStyle="#fff8";ctx.beginPath();ctx.moveTo(x,pad.t);ctx.lineTo(x,pad.t+h);ctx.stroke();
}

function updateFrame(force=false) {
  const video=$("resultVideo"),normalized=video.duration?clamp(video.currentTime/video.duration):0,index=Math.round(normalized*Math.max(0,pose.frames.length-1));
  $("timeline").value=normalized*1000;$("timeLabel").textContent=formatTime(video.currentTime);
  if(force||index!==lastFrame){lastFrame=index;const values=valuesAt(normalized);drawModel(index,values);updateList(values);drawTrend(index)}
}
function startRender(){cancelAnimationFrame(renderHandle);const tick=()=>{updateFrame();renderHandle=requestAnimationFrame(tick)};tick()}
function formatTime(value){const t=Number.isFinite(value)?value:0,m=Math.floor(t/60),s=t-m*60;return`${String(m).padStart(2,"0")}:${s.toFixed(1).padStart(4,"0")}`}
$("resultVideo").addEventListener("loadedmetadata",()=>{$("durationLabel").textContent=formatTime($("resultVideo").duration);updateFrame(true)});
$("timeline").addEventListener("input",event=>{const video=$("resultVideo");if(video.duration)video.currentTime=event.target.value/1000*video.duration;updateFrame(true)});
$("rotateLeft").onclick=()=>{yaw-=Math.PI/8;updateFrame(true)};$("rotateRight").onclick=()=>{yaw+=Math.PI/8;updateFrame(true)};$("resetView").onclick=()=>{yaw=-.18;updateFrame(true)};
$("newBtn").onclick=()=>{history.replaceState(null,"","/");$("submitBtn").disabled=false;setMode("single")};

function differenceColor(value, magnitude=1) {
  if (Math.abs(value) < 1e-5) return "#64716a";
  return value < 0
    ? `hsl(215 95% ${48 + magnitude * 14}%)`
    : `hsl(4 92% ${48 + magnitude * 13}%)`;
}

async function loadComparisonResults(job) {
  applyBackendUi(job.hmr_backend || "gvhmr");
  const urls = job.result_urls;
  const responses = await Promise.all([fetch(urls.expert_pose), fetch(urls.novice_pose), fetch(urls.comparison)]);
  if (responses.some(response => !response.ok)) throw new Error("无法下载完整的 3D 对比结果");
  const expertPose = await responses[0].json(), novicePose = await responses[1].json(), comparison = await responses[2].json();
  if (comparison.schema !== "opencap-muscle-comparison.v2") throw new Error("该任务仍是旧版逐时刻报告，请新建对比任务");
  const rawRows=Object.fromEntries(comparison.summary.map(row=>[row.muscle,row])),groups=buildMuscleGroups(comparison.muscles);
  const summary=Object.values(groups).map(group=>({muscle:group.id,label:group.label,expert_share:group.members.reduce((sum,name)=>sum+rawRows[name].expert_share,0),novice_share:group.members.reduce((sum,name)=>sum+rawRows[name].novice_share,0),share_difference:group.members.reduce((sum,name)=>sum+rawRows[name].share_difference,0)})).sort((a,b)=>Math.abs(b.share_difference)-Math.abs(a.share_difference));
  const rows = Object.fromEntries(summary.map(row => [row.muscle, row]));
  const allDifferences = summary.map(row => Math.abs(row.share_difference)).sort((a,b)=>a-b);
  const expertShares = summary.map(row => row.expert_share).sort((a,b)=>a-b);
  const noviceShares = summary.map(row => row.novice_share).sort((a,b)=>a-b);
  comparisonState = {
    expertPose, novicePose, comparison, groups, summary, rows,
    order: summary.map(row => row.muscle),
    scale: Math.max(.002, allDifferences[Math.floor(allDifferences.length * .95)] || .002),
    expertScale: Math.max(.005, expertShares[Math.floor(expertShares.length * .95)] || .005),
    noviceScale: Math.max(.005, noviceShares[Math.floor(noviceShares.length * .95)] || .005),
  };
  $("comparisonMuscleCount").textContent = summary.length;
  $("comparisonCsvDownload").href = urls.report_csv; $("comparisonJsonDownload").href = urls.comparison;
  $("expertActivationDownload").href = urls.expert_activation; $("noviceActivationDownload").href = urls.novice_activation;
  $("expertKinematicsDownload").href = urls.expert_kinematics; $("noviceKinematicsDownload").href = urls.novice_kinematics;
  $("expertModelDownload").href = urls.expert_model; $("noviceModelDownload").href = urls.novice_model;
  buildComparisonList();
  $("processingPanel").classList.add("hidden"); $("existingJobsPanel").classList.add("hidden"); $("comparisonWorkspace").classList.remove("hidden");
  markMode("comparison");
  stopElapsed(); stopComparisonAnimation(); comparisonProgress=0; renderComparisonAnimations();
}

function buildComparisonList(filter="") {
  if (!comparisonState) return;
  const needle=filter.toLowerCase(),selected = comparisonState.order.filter(name => comparisonState.groups[name].label.toLowerCase().includes(needle)||comparisonState.groups[name].members.some(member=>member.toLowerCase().includes(needle)));
  $("comparisonMuscleList").innerHTML = selected.map(name => {
    const row=comparisonState.rows[name], difference=row.share_difference;
    const color=differenceColor(difference,clamp(Math.abs(difference)/comparisonState.scale));
    const group=comparisonState.groups[name];return `<div class="comparison-row"><code title="${group.members.join(', ')}">${group.label}</code><span>${(row.expert_share*100).toFixed(2)}%</span><span>${(row.novice_share*100).toFixed(2)}%</span><span style="color:${color}">${difference>=0?"+":""}${(difference*100).toFixed(2)} pp</span></div>`;
  }).join("");
}

function drawAggregateModel(canvasId, poseData, shareKey, normalized) {
  if (!poseData?.frames?.length) return;
  const canvas=$(canvasId), rect=canvas.getBoundingClientRect(), dpr=devicePixelRatio||1;
  canvas.width=Math.max(1,Math.round(rect.width*dpr)); canvas.height=Math.max(1,Math.round(rect.height*dpr));
  const ctx=canvas.getContext("2d"); ctx.setTransform(dpr,0,0,dpr,0,0); ctx.clearRect(0,0,rect.width,rect.height);
  const state=comparisonState, poseIndex=Math.round(clamp(normalized)*Math.max(0,poseData.frames.length-1));
  const frame=projectedFrame(poseIndex,rect.width,rect.height,poseData), P=frame.screen;
  const isDifference=shareKey==="share_difference", scale=isDifference?state.scale:(shareKey==="expert_share"?state.expertScale:state.noviceScale);
  const glow=ctx.createRadialGradient(rect.width/2,rect.height*.48,20,rect.width/2,rect.height*.48,rect.height*.55);glow.addColorStop(0,isDifference?"#24314366":"#28463755");glow.addColorStop(1,"#07100a00");ctx.fillStyle=glow;ctx.fillRect(0,0,rect.width,rect.height);
  ctx.lineCap="round";for(const [a,b] of poseData.edges){if(!P[a]||!P[b])continue;ctx.strokeStyle="#5d686355";ctx.lineWidth=8;ctx.beginPath();ctx.moveTo(P[a].x,P[a].y);ctx.lineTo(P[b].x,P[b].y);ctx.stroke();ctx.strokeStyle="#a7b4ac55";ctx.lineWidth=2;ctx.stroke()}
  const fibers=[];
  for(const name of state.order){const group=state.groups[name],route=groupedMuscleRoute(group,frame);if(!route)continue;const [a,b]=route,A=P[a],B=P[b],value=state.rows[name][shareKey],magnitude=clamp(Math.abs(value)/scale),h=hash(name),offset=(h%17-8)*1.25,curve=((h>>4)%9-4)*1.1,dx=B.x-A.x,dy=B.y-A.y,len=Math.max(1,Math.hypot(dx,dy)),nx=-dy/len,ny=dx/len;fibers.push({name,kind:group.kind,value,magnitude,A,B,offset,curve,nx,ny,z:(A.z+B.z)/2})}
  fibers.sort((a,b)=>a.z-b.z);for(const f of fibers)paintMuscleGroup(ctx,f,isDifference?differenceColor(f.value,f.magnitude):heat(f.magnitude),f.magnitude);
  ctx.shadowBlur=0;ctx.globalAlpha=1;for(const p of P){ctx.fillStyle="#101713";ctx.strokeStyle="#8fa096";ctx.lineWidth=1;ctx.beginPath();ctx.arc(p.x,p.y,2.5,0,Math.PI*2);ctx.fill();ctx.stroke()}
  const peak=isDifference?(state.summary[0]||{muscle:"—",label:"—",share_difference:0}):state.summary.reduce((best,row)=>row[shareKey]>best[shareKey]?row:best,{muscle:"—",label:"—",[shareKey]:0});
  if(isDifference){$("differencePeakName").textContent=peak.label;$("differencePeakValue").textContent=`${peak.share_difference>=0?"+":""}${(peak.share_difference*100).toFixed(2)} 百分点`;$("differencePeakValue").style.color=differenceColor(peak.share_difference,1);if(!comparisonPlaying)$("comparisonImageDownload").href=canvas.toDataURL("image/png")}
  else {const prefix=shareKey==="expert_share"?"expert":"novice";$(`${prefix}SharePeakName`).textContent=peak.label;$(`${prefix}SharePeakValue`).textContent=`${(peak[shareKey]*100).toFixed(2)}%`}
}

function renderComparisonAnimations(){
  if(!comparisonState)return;
  drawAggregateModel("expertAggregateCanvas",comparisonState.expertPose,"expert_share",comparisonProgress);
  drawAggregateModel("noviceAggregateCanvas",comparisonState.novicePose,"novice_share",comparisonProgress);
  drawAggregateModel("comparisonCanvas",comparisonState.novicePose,"share_difference",comparisonProgress);
  $("comparisonAnimationTimeline").value=comparisonProgress*1000;$("comparisonAnimationPercent").textContent=`${Math.round(comparisonProgress*100)}%`;
}
function stopComparisonAnimation(){comparisonPlaying=false;cancelAnimationFrame(comparisonAnimationHandle);comparisonAnimationHandle=null;comparisonLastTick=0;if($("comparisonPlayButton"))$("comparisonPlayButton").textContent="播放";const canvas=$("comparisonCanvas");if(comparisonState&&canvas?.width)$("comparisonImageDownload").href=canvas.toDataURL("image/png")}
function comparisonAnimationTick(timestamp){
  if(!comparisonPlaying)return;if(!comparisonLastTick)comparisonLastTick=timestamp;
  const frames=Math.max(comparisonState.expertPose.frames.length,comparisonState.novicePose.frames.length),duration=Math.max(1,frames/30);
  comparisonProgress+=(timestamp-comparisonLastTick)/1000/duration;comparisonLastTick=timestamp;
  if(comparisonProgress>=1){comparisonProgress=1;renderComparisonAnimations();stopComparisonAnimation();return}
  renderComparisonAnimations();comparisonAnimationHandle=requestAnimationFrame(comparisonAnimationTick);
}

$("comparisonSearch").addEventListener("input",event=>buildComparisonList(event.target.value));
$("comparisonPlayButton").onclick=()=>{if(comparisonPlaying){stopComparisonAnimation();return}if(comparisonProgress>=1)comparisonProgress=0;comparisonPlaying=true;comparisonLastTick=0;$("comparisonPlayButton").textContent="暂停";comparisonAnimationHandle=requestAnimationFrame(comparisonAnimationTick)};
$("comparisonAnimationTimeline").addEventListener("input",event=>{comparisonProgress=Number(event.target.value)/1000;comparisonLastTick=0;renderComparisonAnimations()});
$("comparisonRotateLeft").onclick=()=>{yaw-=Math.PI/8;renderComparisonAnimations()};
$("comparisonRotateRight").onclick=()=>{yaw+=Math.PI/8;renderComparisonAnimations()};
$("comparisonResetView").onclick=()=>{yaw=-.18;renderComparisonAnimations()};
$("newComparisonBtn").onclick=()=>{stopComparisonAnimation();history.replaceState(null,"","/");$("comparisonWorkspace").classList.add("hidden");$("comparisonSubmitBtn").disabled=false;setMode("comparison")};

function jobDate(timestamp) {
  if (!timestamp) return "时间未知";
  return new Intl.DateTimeFormat("zh-CN", {month:"2-digit",day:"2-digit",hour:"2-digit",minute:"2-digit"}).format(new Date(timestamp * 1000));
}

async function openExistingJob(summary) {
  history.replaceState(null, "", `?job=${summary.id}`);
  showProcessing(summary.progress || 98, "正在打开已有任务", summary.message || "正在读取本机结果");
  try {
    const response = await fetch(`/api/jobs/${summary.id}`), fresh = await response.json();
    if (!response.ok) throw new Error(fresh.error || "任务不存在");
    const job = ["queued", "running"].includes(fresh.status) ? await pollJob(fresh) : fresh;
    if (job.status !== "completed") throw new Error(job.error || job.message || "该任务未完成");
    if (job.mode === "comparison") await loadComparisonResults(job); else await loadResults(job);
  } catch (error) {
    stopElapsed();
    $("processingPanel").classList.add("hidden");
    $("existingJobsPanel").classList.remove("hidden");
    markMode("existing");
    alert(error.message);
  }
}

async function regenerateExistingJob(summary) {
  const confirmed = confirm("将保留原始视频、SMPL 和 TRC，并重新生成 OpenSim IK、MOT、SO 模型和肌肉激活。继续吗？");
  if (!confirmed) return;
  history.replaceState(null, "", `?job=${summary.id}`);
  showProcessing(2, "等待重新生成", "正在提交合成模型重新计算任务");
  try {
    const response = await fetch(`/api/jobs/${summary.id}/regenerate`, {method:"POST"});
    const created = await response.json();
    if (!response.ok) throw new Error(created.error || "无法启动重新生成");
    const job = await pollJob(created);
    if (job.mode === "comparison") await loadComparisonResults(job); else await loadResults(job);
  } catch (error) {
    stopElapsed();
    $("processingPanel").classList.add("hidden");
    $("existingJobsPanel").classList.remove("hidden");
    markMode("existing");
    alert(error.message);
    loadExistingJobs();
  }
}

async function loadExistingJobs() {
  const list = $("existingJobList");
  list.innerHTML = '<p class="empty-jobs">正在扫描已有任务…</p>';
  try {
    const response = await fetch("/api/jobs"), payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "无法读取任务列表");
    const jobs = payload.jobs || [];
    $("existingJobCount").textContent = jobs.length;
    if (!jobs.length) {
      list.innerHTML = '<p class="empty-jobs">尚未发现可恢复的已完成任务。</p>';
      return;
    }
    list.innerHTML = "";
    for (const job of jobs) {
      const card = document.createElement("article");
      card.className = "existing-job-card";
      const statusClass = job.status === "failed" ? "failed" : "";
      const statusText = {completed:"已完成",running:"处理中",queued:"排队中",failed:"失败"}[job.status] || job.status;
      card.innerHTML = `<header><div><h3></h3><code></code></div><span class="job-status ${statusClass}">${statusText}</span></header><div class="existing-job-meta"><span>${job.mode === "comparison" ? "专家对比" : "单视频"}</span><span>${jobDate(job.updated_at)}</span><span></span></div><p></p><div class="existing-job-actions"><button class="open-job" type="button">${job.status === "completed" ? "打开结果" : job.status === "failed" ? "结果不可用" : "查看进度"}</button><button class="regenerate-job" type="button">用合成模型重新生成</button></div>`;
      card.querySelector("h3").textContent = job.display_name || `任务 ${job.id.slice(0,8)}`;
      card.querySelector("code").textContent = job.id;
      card.querySelector(".existing-job-meta span:last-child").textContent = job.pipeline_label || "已有结果";
      card.querySelector("p").textContent = job.message || "本机分析任务";
      const openButton = card.querySelector(".open-job");
      openButton.disabled = job.status === "failed";
      openButton.onclick = () => openExistingJob(job);
      const regenerateButton = card.querySelector(".regenerate-job");
      regenerateButton.disabled = ["queued", "running"].includes(job.status);
      regenerateButton.onclick = () => regenerateExistingJob(job);
      list.append(card);
    }
  } catch (error) {
    list.innerHTML = "";
    const message = document.createElement("p");
    message.className = "empty-jobs"; message.textContent = error.message; list.append(message);
  }
}

$("refreshJobsBtn").onclick = loadExistingJobs;

async function restoreJobFromUrl() {
  const jobId = new URLSearchParams(location.search).get("job");
  if (!/^[a-f0-9]{32}$/.test(jobId || "")) return;
  showProcessing(98, "正在恢复分析结果", "正在读取已完成的肌肉激活文件");
  try {
    const response = await fetch(`/api/jobs/${jobId}`), job = await response.json();
    if (!response.ok || job.status !== "completed") throw new Error(job.error || "找不到已完成的任务");
    if (job.mode === "comparison") await loadComparisonResults(job); else await loadResults(job);
  } catch (error) {
    stopElapsed();
    showProcessing(0, "恢复失败", error.message, true);
    stopElapsed();
  }
}
restoreJobFromUrl();
if (!new URLSearchParams(location.search).get("job")) loadExistingJobs();
