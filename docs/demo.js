"use strict";
const geo = ["x","y","r","theta","sin_theta","cos_theta","x2","y2","xy","dx","dy",
    "displacement","heading","sin_heading","cos_heading"];
const proxy = ["csi_abs_proxy","csi_real_proxy","csi_imag_proxy","csi_phase_proxy",
    "csi_phase_sin","csi_phase_cos","phase_shift_proxy","path_loss_proxy",
    "log_distance","channel_real_proxy","channel_imag_proxy"];

function raw(x,y,previous=null){
    const r=Math.hypot(x,y), theta=Math.atan2(y,x);
    const dx=previous ? x-previous[0] : 0, dy=previous ? y-previous[1] : 0;
    const heading=Math.atan2(dy,dx), arg=2*Math.PI*r, loss=1/(r+1e-6);
    return {x,y,r,theta,sin_theta:Math.sin(theta),cos_theta:Math.cos(theta),
        x2:x*x,y2:y*y,xy:x*y,dx,dy,displacement:Math.hypot(dx,dy),heading,
        sin_heading:Math.sin(heading),cos_heading:Math.cos(heading),
        csi_abs_proxy:r,csi_real_proxy:x,csi_imag_proxy:y,csi_phase_proxy:theta,
        csi_phase_sin:Math.sin(theta),csi_phase_cos:Math.cos(theta),phase_shift_proxy:arg,
        path_loss_proxy:loss,log_distance:Math.log1p(r),
        channel_real_proxy:loss*Math.cos(arg),channel_imag_proxy:loss*Math.sin(arg)};
}
const reference=[];
for(let b=0;b<4;b++){
    for(let s=0;s<5;s++){
        const x=-1+.5*s,y=-.75+.5*b+.1*s;
        const previous=s>0?[-1+.5*(s-1),-.75+.5*b+.1*(s-1)]:null;
        reference.push(raw(x,y,previous));
    }
}
const mean=a=>a.reduce((sum,v)=>sum+v,0)/a.length;
const gstats=Object.fromEntries(geo.map(k=>{
    const a=reference.map(r=>r[k]), m=mean(a);
    const std=Math.sqrt(a.reduce((sum,v)=>sum+(v-m)**2,0)/(a.length-1)) || 1;
    return [k,[m,std]];
}));
const pstats=Object.fromEntries(proxy.map(k=>{
    const a=reference.map(r=>Math.abs(r[k])), low=Math.min(...a);
    return [k,[low,Math.max(...a)-low || 1]];
}));
function compute(x,y,previous=null){
    const v=raw(x,y,previous);
    return {raw:v, geometry:geo.map(k=>[k,(v[k]-gstats[k][0])/gstats[k][1]]),
        synthetic:proxy.map(k=>[k==="csi_abs_proxy"?"csi_index_0_1":k,
            Math.min(1,Math.max(0,(Math.abs(v[k])-pstats[k][0])/pstats[k][1]))])};
}
window.CSIImageFeatures={compute}; // public pure calculation for tests and examples
const $=id=>document.getElementById(id);
let group="synthetic";
let trail=[], flightTimer=null, orbitAngle=0;
let imageMode="simulated", imageRevision=0;
function render(){
    const x=+$("x").value, y=+$("y").value, previous=$("history").checked?[+$("prev-x").value,+$("prev-y").value]:null;
    for(const id of ["x","y","prev-x","prev-y"]) $(id+"-val").textContent=(+$(id).value).toFixed(2);
    $("history-controls").hidden=!previous;
    const r=compute(x,y,previous);
    const beam=window.CSIImageBeamScene.draw($("beam-scene"),x,y,previous,trail,$("view-mode").value,$("candidates").checked);
    if(imageMode==="simulated")window.CSIImageBeamScene.drawCamera($("image"),x,y,previous);
    $("beam-index").textContent=beam.index===null?"—":String(beam.index).padStart(2,"0");
    $("bearing").textContent=beam.bearing===null?"—":(beam.bearing*180/Math.PI).toFixed(1)+"°";
    $("range").textContent=r.raw.r.toFixed(3);
    $("displacement").textContent=r.raw.displacement.toFixed(3);
    $("heading").textContent=r.raw.heading.toFixed(3);
    const selected=r[group];
    $("features").replaceChildren(...selected.map(([name,value])=>{
        const row=document.createElement("div");row.className="feature-row";
        const nameEl=document.createElement("span");nameEl.className="feature-name";nameEl.textContent=name;
        const track=document.createElement("div");track.className="track";
        const bar=document.createElement("div");bar.className="bar";
        if(group==="geometry"){
            const width=Math.min(50,Math.abs(value)/4*50);
            bar.style.width=width+"%";bar.style.left=(value<0?50-width:50)+"%";
            if(value<0) bar.style.background="#8e70bf";
        }else{bar.style.left="0";bar.style.width=value*100+"%";}
        track.append(bar);
        const val=document.createElement("span");val.className="feature-value";val.textContent=value.toFixed(3);
        row.append(nameEl,track,val);return row;
    }));
}
function select(which){
    group=which;
    for(const [id,name] of [["radio-tab","synthetic"],["geo-tab","geometry"]]){
        const active=group===name;$(id).classList.toggle("active",active);$(id).setAttribute("aria-selected",String(active));
    }
    $("features").setAttribute("aria-labelledby",group==="synthetic"?"radio-tab":"geo-tab");
    $("scale-label").textContent=group==="synthetic"?"Min-max scaled · [0, 1]":"Z-score · ±4 display";
    render();
}
const canvas=$("image"),ctx=canvas.getContext("2d");
function restoreCamera(){
    imageRevision++;imageMode="simulated";$("upload").value="";
    $("image-caption").textContent="Simulated tracking view";
    $("restore-camera").hidden=true;render();
}
$("restore-camera").addEventListener("click",restoreCamera);
$("upload").addEventListener("change",()=>{
    const ticket=++imageRevision;
    const file=$("upload").files[0];if(!file)return;
    if(file.size>20*1024*1024){$("image-caption").textContent="Image exceeds 20 MB";return;}
    const url=URL.createObjectURL(file),image=new Image();
    image.onload=()=>{
        if(ticket!==imageRevision){URL.revokeObjectURL(url);return;}
        imageMode="local";$("restore-camera").hidden=false;
        const scale=Math.min(canvas.width/image.width,canvas.height/image.height),w=image.width*scale,h=image.height*scale;
        ctx.fillStyle="#15242b";ctx.fillRect(0,0,canvas.width,canvas.height);ctx.drawImage(image,(canvas.width-w)/2,(canvas.height-h)/2,w,h);
        $("image-caption").textContent="Local image preview · not uploaded";URL.revokeObjectURL(url);
    };
    image.onerror=()=>{if(ticket===imageRevision)$("image-caption").textContent="Unable to read image";URL.revokeObjectURL(url);};image.src=url;
});
function stopFlight(){
    if(flightTimer!==null)clearInterval(flightTimer);
    flightTimer=null;$("flight-status").textContent="Position hold";$("play").setAttribute("aria-pressed","false");$("play").textContent="▶ Simulate flight";
}
function toggleFlight(){
    if(flightTimer!==null){stopFlight();return;}
    orbitAngle=Math.atan2(+$("y").value,+$("x").value);
    trail=[[+$("x").value,+$("y").value]];
    $("flight-status").textContent="Flight in progress";$("play").setAttribute("aria-pressed","true");$("play").textContent="⏸ Pause flight";
    flightTimer=setInterval(()=>{
        orbitAngle+=.044;
        const x=(1.65*Math.cos(orbitAngle)).toFixed(2), y=(1.45*Math.sin(orbitAngle)).toFixed(2);
        $("prev-x").value=$("x").value;$("prev-y").value=$("y").value;
        $("x").value=x;$("y").value=y;
        $("history").checked=true;
        trail.push([+$("x").value,+$("y").value]);if(trail.length>36)trail.shift();
        render();
    },100);
}
$("play").addEventListener("click",toggleFlight);
for(const id of ["x","y","prev-x","prev-y","history"])$(id).addEventListener("input",()=>{
    stopFlight();trail=[];render();
});
$("radio-tab").addEventListener("click",()=>select("synthetic"));
$("geo-tab").addEventListener("click",()=>select("geometry"));
$("reset").addEventListener("click",()=>{
    stopFlight();trail=[];
    for(const [id,val] of [["x",1.4],["y",1.0],["prev-x",1.0],["prev-y",.8]])$(id).value=val;
    $("history").checked=false;$("view-mode").value="perspective";$("candidates").checked=true;restoreCamera();select("synthetic");
});
function move(dx,dy){
    stopFlight();
    const x=+$("x").value,y=+$("y").value;
    $("prev-x").value=x;$("prev-y").value=y;
    $("x").value=Math.max(-2,Math.min(2,x+dx)).toFixed(2);
    $("y").value=Math.max(-2,Math.min(2,y+dy)).toFixed(2);
    $("history").checked=true;
    trail.push([x,y],[+$("x").value,+$("y").value]);if(trail.length>36)trail.splice(0,trail.length-36);
    render();
}
document.querySelectorAll(".dpad button").forEach(button=>button.addEventListener("click",()=>move(+(button.dataset.dx||0),+(button.dataset.dy||0))));
document.addEventListener("keydown",event=>{
    if(event.ctrlKey||event.metaKey||event.altKey||["INPUT","SELECT","TEXTAREA","BUTTON"].includes(document.activeElement.tagName))return;
    const keys={ArrowUp:[0,.15],w:[0,.15],ArrowDown:[0,-.15],s:[0,-.15],ArrowLeft:[-.15,0],a:[-.15,0],ArrowRight:[.15,0],d:[.15,0]};
    const delta=keys[event.key]||keys[event.key.toLowerCase()];if(delta){event.preventDefault();move(...delta);}
});
$("view-mode").addEventListener("change",render);
$("candidates").addEventListener("change",render);
render();
