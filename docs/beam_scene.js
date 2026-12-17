"use strict";
// Illustrative scene and a uniform 32-direction azimuth codebook; no RF simulation,
// measured antenna pattern, or trained-model inference. Height is visual only.
(() => {
  const N=32, TAU=2*Math.PI, Z=.72, ANT=.27;
  const clamp=(n,a,b)=>Math.max(a,Math.min(b,n));
  const norm=a=>((a%TAU)+TAU)%TAU;
  function beamFor(x,y){
    const range=Math.hypot(x,y);
    if(range<1e-9)return {index:null,bearing:null,angle:null,range};
    const bearing=norm(Math.atan2(y,x)),index=Math.round(bearing/(TAU/N))%N;
    return {index,bearing,angle:index*TAU/N,range};
  }
  const sub=(a,b)=>a.map((v,i)=>v-b[i]), dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
  const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
  const unit=v=>{const m=Math.hypot(...v)||1;return v.map(n=>n/m);};
  function renderer(canvas,eye,target,fov){
    const ctx=canvas.getContext("2d"),w=canvas.width,h=canvas.height;
    const f=unit(sub(target,eye)),r=unit(cross(f,[0,0,1])),u=cross(r,f),focal=h/2/Math.tan(fov*Math.PI/360);
    const camera=p=>{const v=sub(p,eye);return [dot(v,r),dot(v,u),dot(v,f)];};
    const screen=p=>[w/2+p[0]*focal/p[2],h/2-p[1]*focal/p[2]];
    const project=p=>{const v=camera(p);return v[2]>.045?screen(v):null;};
    function clip(points){
      const result=[];const near=.045;
      points.forEach((a,i)=>{const b=points[(i+1)%points.length],on=a[2]>=near,bn=b[2]>=near;
        if(on)result.push(a);
        if(on!==bn){const t=(near-a[2])/(b[2]-a[2]);result.push(a.map((v,k)=>v+(b[k]-v)*t));}
      });
      return result;
    }
    const faces=[];
    function polygon(points,color,stroke=null){
      const p=clip(points.map(camera));if(p.length<3)return;
      faces.push({p:p.map(screen),d:p.reduce((s,a)=>s+a[2],0)/p.length,color,stroke});
    }
    function fillFace(face){ctx.beginPath();face.p.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.closePath();ctx.fillStyle=face.color;ctx.fill();if(face.stroke){ctx.lineWidth=.6;ctx.strokeStyle=face.stroke;ctx.stroke();}}
    function flush(){faces.sort((a,b)=>b.d-a.d).forEach(fillFace);faces.length=0;}
    function line(a,b,color,width=1,dash=[]){
      let p=camera(a),q=camera(b);if(p[2]<.045&&q[2]<.045)return;
      if(p[2]<.045||q[2]<.045){if(q[2]<.045)[p,q]=[q,p];const t=(.045-p[2])/(q[2]-p[2]);p=p.map((v,i)=>v+(q[i]-v)*t);}
      p=screen(p);q=screen(q);ctx.strokeStyle=color;ctx.lineWidth=width;ctx.setLineDash(dash);ctx.beginPath();ctx.moveTo(...p);ctx.lineTo(...q);ctx.stroke();ctx.setLineDash([]);
    }
    function circle(center,radius,color,stroke=null,n=32){polygon(Array.from({length:n},(_,i)=>[center[0]+radius*Math.cos(i*TAU/n),center[1]+radius*Math.sin(i*TAU/n),center[2]]),color,stroke);}
    function box(x,y,z,a,b,c,colors){
      const p=[[x,y,z],[x+a,y,z],[x+a,y+b,z],[x,y+b,z],[x,y,z+c],[x+a,y,z+c],[x+a,y+b,z+c],[x,y+b,z+c]];
      // Draw only outward visible faces to keep the polygon painter stable.
      const sides=[[[0,1,5,4],[0,-1,0],colors[0]],[[1,2,6,5],[1,0,0],colors[1]],[[2,3,7,6],[0,1,0],colors[0]],[[3,0,4,7],[-1,0,0],colors[1]],[[4,5,6,7],[0,0,1],colors[2]]];
      const visible=[];
      for(const [idx,n,col] of sides){const pts=idx.map(i=>p[i]);if(dot(sub(eye,pts[0]),n)>0){polygon(pts,col);visible.push(n);}}
      return visible;
    }
    return {ctx,w,h,eye,project,polygon,flush,line,circle,box};
  }
  // An original procedural urban environment, independent of the research dataset.
  const buildings=[];
  let seed=41;const rnd=()=>{seed=(seed*1664525+1013904223)>>>0;return seed/4294967296;};
  const materials=[["#8d9c9e","#697b82","#b5c4c5"],["#c4ac8e","#97836f","#dfcfbb"],["#a3b0ba","#758897","#d3dde3"],["#b6b3a7","#8c8c80","#dedcd0"]];
  for(let i=-3;i<=3;i++)for(let j=-3;j<=3;j++){
    if(Math.abs(i)<=1&&Math.abs(j)<=1)continue;
    const a=.66+rnd()*.30,b=.64+rnd()*.31,z=.43+rnd()*1.08;
    buildings.push({x:i*1.56-.48,y:j*1.56-.48,a,b,z,mat:materials[Math.floor(rnd()*materials.length)]});
  }
  const trees=Array.from({length:20},(_,i)=>{const t=TAU*i/20;return [2.58*Math.cos(t),2.58*Math.sin(t),.15+rnd()*.11];});
  function environment(v,cutaway=false){
    const {ctx,w,h,polygon,box,flush,line}=v;
    const sky=ctx.createLinearGradient(0,0,0,h);sky.addColorStop(0,"#78a8cc");sky.addColorStop(.56,"#d2e6ee");sky.addColorStop(1,"#d9e1db");ctx.fillStyle=sky;ctx.fillRect(0,0,w,h);
    // Distant haze and wide ground plane.
    polygon([[-40,-40,-.015],[40,-40,-.015],[40,40,-.015],[-40,40,-.015]],"#a4b0a3");flush();
    // Road grid, center park and perimeter sidewalks (laid down before mesh faces).
    for(let i=-4;i<=4;i++){
      if(Math.abs(i)<2)continue;
      const d=i*1.56-.76;
      polygon([[d-.27,-8,0],[d+.27,-8,0],[d+.27,8,0],[d-.27,8,0]],"#727c81"); 
      polygon([[-8,d-.27,.001],[8,d-.27,.001],[8,d+.27,.001],[-8,d+.27,.001]],"#727c81");
    }
    polygon([[-2.48,-2.48,.005],[2.48,-2.48,.005],[2.48,2.48,.005],[-2.48,2.48,.005]],"#c5c9be");flush();
    polygon([[-2.20,-2.20,.009],[2.20,-2.20,.009],[2.20,2.20,.009],[-2.20,2.20,.009]],"#9aad96");flush();
    // Concrete flight plaza with thin expansion joints and a central station pad.
    polygon([[-2.12,-2.12,.012],[2.12,-2.12,.012],[2.12,2.12,.012],[-2.12,2.12,.012]],"#bcc5b9");flush();
    for(let i=-4;i<=4;i++){const d=i*.48;line([d,-2.12,.015],[d,2.12,.015],"#81938988",.8);line([-2.12,d,.015],[2.12,d,.015],"#81938988",.8);}
    for(let i=-4;i<=4;i++){
      if(Math.abs(i)<2)continue;const d=i*1.56-.76;
      for(let j=-9;j<9;j++){line([d,j*.72,.012],[d,j*.72+.32,.012],"#e4dfc9aa",1);line([j*.72,d,.012],[j*.72+.32,d,.012],"#e4dfc9aa",1);}
    }
    for(const b of buildings){
      const {x,y,a,b:depth,z,mat}=b;
      if(cutaway && (x+a/2)*v.eye[0]+(y+depth/2)*v.eye[1]>2.55*Math.hypot(v.eye[0],v.eye[1]))continue;
      polygon([[x+.13,y+.14,.02],[x+a+.35,y+.14,.02],[x+a+.35,y+depth+.26,.02],[x+.13,y+depth+.26,.02]],"#62726a52");
      const visible=box(x,y,.02,a,depth,z,mat);
      // Roof detailing.
      box(x+a*.32,y+depth*.35,z+.02,a*.30,depth*.32,.09,["#a4b5b8","#85999e","#dce2e0"]);
      // Window strips on the visible facade, offset slightly to avoid coplanar artifacts.
      const rows=Math.floor(z/.21);for(let r=0;r<rows;r++){
        const zz=.10+r*.21;
        for(let k=0;k<3;k++){
          const t=.10+k*.29,ww=.16;const col=(r+k)%5===0?"#a8c9cf":"#526f7e";
          for(const n of visible){
            if(n[1]){const yy=n[1]<0?y-.003:y+depth+.003;polygon([[x+a*t,yy,zz],[x+a*(t+ww),yy,zz],[x+a*(t+ww),yy,zz+.09],[x+a*t,yy,zz+.09]],col);}
            if(n[0]){const xx=n[0]<0?x-.003:x+a+.003;polygon([[xx,y+depth*t,zz],[xx,y+depth*(t+ww),zz],[xx,y+depth*(t+ww),zz+.09],[xx,y+depth*t,zz+.09]],col);}
          }
        }
      }
    }
    for(const [x,y,s] of trees){
      box(x-.025,y-.025,0,.05,.05,.18,["#7d6650","#66513e","#a18c71"]);
      // Low-poly canopy, sunlit top and shaded sides.
      const ring=Array.from({length:7},(_,i)=>[x+s*Math.cos(i*TAU/7),y+s*Math.sin(i*TAU/7),.26]);
      for(let i=0;i<7;i++)polygon([ring[i],ring[(i+1)%7],[x,y,.44+s*.2]],["#628c58","#84ab70","#729765","#46774b"][i%4]);
    }
    flush();
  }
  function drone(v,x,y,z=Z,heading=0){
    const {polygon,box,line,flush}=v;
    const pose=(a,b,c)=>[x+a*Math.cos(heading)-b*Math.sin(heading),y+a*Math.sin(heading)+b*Math.cos(heading),z+c];
    // Individual arms, propellers, motors, and camera housing.
    for(const a of [-1,1])for(const b of [-1,1]){
      const pt=pose(a*.15,b*.15,.024);
      line(pose(0,0,.016),pt,"#263541",5);
      const [px,py,pz]=pt;
      box(px-.026,py-.026,pz-.016,.052,.052,.055,["#35434a","#27343e","#b0bdc2"]);
      const ring=Array.from({length:24},(_,i)=>[px+.102*Math.cos(i*TAU/24),py+.102*Math.sin(i*TAU/24),pz+.048]);
      polygon(ring,"rgba(26,43,53,.23)","#5c737c88");
      for(let k=0;k<2;k++){
        const th=heading+(a*b>0?.32:1.1)+k*Math.PI;
        const tip=[px+.10*Math.cos(th),py+.10*Math.sin(th),pz+.052];
        polygon([[px-.011*Math.sin(th),py+.011*Math.cos(th),pz+.052],tip,[px+.011*Math.sin(th),py-.011*Math.cos(th),pz+.052]],"#27323b");
      }
    }
    flush();
    box(x-.082,y-.065,z-.018,.164,.13,.075,["#dce3e4","#8b9da5","#f5f6f2"]);
    box(x-.044,y-.042,z-.052,.088,.084,.042,["#242e36","#192832","#6e858e"]);
    flush();
    for(const a of [-1,1])line(pose(a*.055,0,-.01),pose(a*.075,0,-.07),"#263b45",2);
  }
  function station(v){
    const {circle,box,flush,line}=v;
    circle([0,0,.023],.23,"#e8e9dd","#798c91");flush();
    box(-.09,-.09,.025,.18,.18,.045,["#819297","#586c75","#b6cbd0"]);
    box(-.021,-.021,.07,.042,.042,.24,["#d7e4e9","#8da5b0","#e9f0f3"]);
    box(-.075,-.040,.25,.15,.08,.085,["#3b5666","#234758","#b1d5dc"]);
    box(-.027,-.070,.215,.054,.04,.045,["#243841","#1a2f3d","#b3d9e8"]);
    flush();
    for(const a of [-1,1])line([a*.075,0,.065],[0,0,.245],"#637c86",2);
  }
  function tag(v,p,label,detail,accent="#72eff0",side=1){
    const q=v.project(p);if(!q)return;const {ctx,w,h}=v;
    ctx.font="700 13px system-ui";const tw=Math.max(ctx.measureText(label).width,(ctx.font="11px system-ui",ctx.measureText(detail).width))+22;
    const tx=clamp(q[0]+(side>0?24:-tw-24),10,w-tw-10),ty=clamp(q[1]-40,10,h-49);
    ctx.strokeStyle=accent;ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(...q);ctx.lineTo(side>0?tx:tx+tw,ty+30);ctx.stroke();
    ctx.fillStyle="#11252eea";ctx.beginPath();ctx.roundRect(tx,ty,tw,43,5);ctx.fill();ctx.strokeStyle=accent+"90";ctx.stroke();
    ctx.fillStyle=accent;ctx.font="700 13px system-ui";ctx.fillText(label,tx+11,ty+17);
    ctx.fillStyle="#d9e6e7";ctx.font="11px system-ui";ctx.fillText(detail,tx+11,ty+32);
  }
  function draw(canvas,x,y,previous=null,trail=[],view="perspective",showCandidates=true){
    const beam=beamFor(x,y),eye=view==="top"?[0,-.01,8.8]:[3.9,-5.7,4.9];
    const v=renderer(canvas,eye,[0,0,.02],view==="top"?40:45);environment(v,view!=="top");
    const {ctx,polygon,flush,line,circle}=v;
    // Candidate directions at ground level. The translucent selected sector is
    // projected from the antenna toward the illustrative constant flight height.
    for(let i=0;i<N&&showCandidates;i++){const a=i*TAU/N;line([0,0,.027],[2.03*Math.cos(a),2.03*Math.sin(a),.027],"#385d6d66",1,[4,5]);}
    for(const r of [.65,1.30,1.95]){for(let i=0;i<64;i++){const a=i*TAU/64,b=(i+1)*TAU/64;line([r*Math.cos(a),r*Math.sin(a),.028],[r*Math.cos(b),r*Math.sin(b),.028],"#4b78805c",.8);}}
    if(beam.index!==null){
      const a=beam.angle,half=Math.PI/N,L=Math.max(1.9,beam.range+.19);
      const end=[L*Math.cos(a),L*Math.sin(a),Z],lo=[L*Math.cos(a-half),L*Math.sin(a-half),Z],hi=[L*Math.cos(a+half),L*Math.sin(a+half),Z];
      const footlo=[lo[0],lo[1],.04],foothi=[hi[0],hi[1],.04],start=[0,0,ANT];
      polygon([[0,0,.035],footlo,foothi],"#00c9b738","#008d8b90");flush();
      polygon([start,lo,hi],"#06e9ce66","#008b8e");polygon([start,lo,footlo],"#14cdbd29");polygon([start,hi,foothi],"#04b2b82b");flush();
      line(start,end,"#006e73",4);line(start,end,"#44ffdc",2);
      line(start,[x,y,Z],"#fff6d7",2,[6,4]);
    }
    if(trail.length>1)for(let i=1;i<trail.length;i++)line([...trail[i-1],Z],[...trail[i],Z],"#146a7eaa",2);
    else if(previous)line([...previous,Z],[x,y,Z],"#4c6a88bb",2,[4,4]);
    circle([x,y,.03],.17,"#243c473f");flush();
    line([x,y,.03],[x,y,Z],"#203d5299",1,[4,4]);station(v);
    const heading=previous?Math.atan2(y-previous[1],x-previous[0]):0;
    drone(v,x,y,Z,heading);
    const q=v.project([x,y,Z]);if(q){ctx.strokeStyle="#06a89b";ctx.lineWidth=2;ctx.beginPath();ctx.arc(...q,23,0,TAU);ctx.stroke();}
    tag(v,[0,0,ANT],"BASE STATION","mmWave antenna", "#c5f1f2",-1);
    tag(v,[x,y,Z],"UAV","RGB + planar position","#7bf5dd",q&&q[0]>v.w*.68?-1:1);
    return beam;
  }
  function drawCamera(canvas,x,y,previous=null){
    // This is a virtual tracking camera looking from the station toward the
    // UAV, not a recorded frame or a claim about the dataset's camera pose.
    const range=Math.hypot(x,y),direction=range>.04?Math.atan2(y,x):0;
    // Position just behind the visible station antenna; keep target away from near plane.
    const eye=[-.32*Math.cos(direction),-.32*Math.sin(direction),.28];
    const v=renderer(canvas,eye,[x,y,Z-.035],58);
    environment(v);drone(v,x,y,Z,previous?Math.atan2(y-previous[1],x-previous[0]):0);
    const {ctx,w,h}=v;
    // Subtle lens vignette and reticle; the displayed marker is not a detector.
    const g=ctx.createRadialGradient(w*.5,h*.5,h*.23,w*.5,h*.5,w*.68);g.addColorStop(0,"#07171d00");g.addColorStop(1,"#07171d55");ctx.fillStyle=g;ctx.fillRect(0,0,w,h);
    const q=v.project([x,y,Z]);
    if(q){
      const size=clamp(65/(range+.4),24,72),c="#baffd9";
      ctx.strokeStyle="#142e37aa";ctx.lineWidth=4;ctx.strokeRect(q[0]-size,q[1]-size,2*size,2*size);
      ctx.strokeStyle=c;ctx.lineWidth=1.5;ctx.setLineDash([11,5]);ctx.strokeRect(q[0]-size,q[1]-size,2*size,2*size);ctx.setLineDash([]);
      ctx.fillStyle="#11282edb";ctx.fillRect(q[0]-size,q[1]-size-21,112,20);ctx.fillStyle=c;ctx.font="600 12px monospace";ctx.fillText("UAV · VIRTUAL",q[0]-size+7,q[1]-size-7);
    }
    ctx.fillStyle="#12333ae0";ctx.fillRect(14,14,172,24);ctx.fillStyle="#d9f7e9";ctx.font="600 11px monospace";ctx.fillText("●  SIMULATED RGB",23,30);
  }
  window.CSIImageBeamScene={beamFor,draw,drawCamera,N};
})();
