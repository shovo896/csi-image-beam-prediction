"use strict";
// A geometric illustration only. These 32 uniformly spaced azimuth directions
// are not the measured beam codebook or a prediction from a trained network.
(() => {
    const N = 32, TAU = 2 * Math.PI;
    const normalize = a => ((a % TAU) + TAU) % TAU;
    function beamFor(x, y) {
        const range = Math.hypot(x, y);
        if (range < 1e-9) return {index:null, bearing:null, angle:null, range};
        const bearing = normalize(Math.atan2(y, x));
        const index = Math.round(bearing / (TAU / N)) % N;
        return {index, bearing, angle:index * TAU/N, range};
    }

    function draw(canvas, x, y, previous = null, trail = []) {
        const ctx=canvas.getContext("2d"), w=canvas.width, h=canvas.height;
        const cx=w*.5, cy=h*.5, scale=Math.min(w*.225, h*.205);
        const point=(px,py)=>[cx+px*scale,cy-py*scale];
        const [ux,uy]=point(x,y);
        const beam=beamFor(x,y);
        const R=Math.min(w*.43,h*.43);
        const line=(ax,ay,bx,by,color,width=1)=>{
            ctx.strokeStyle=color;ctx.lineWidth=width;ctx.beginPath();
            ctx.moveTo(ax,ay);ctx.lineTo(bx,by);ctx.stroke();
        };
        const rounded=(x,y,w,h,r,fill,stroke)=>{
            ctx.beginPath();ctx.roundRect(x,y,w,h,r);
            if(fill){ctx.fillStyle=fill;ctx.fill();}
            if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=1;ctx.stroke();}
        };
        const label=(title,detail,x,y,align="left")=>{
            ctx.font="700 13px system-ui, sans-serif";
            const tw=Math.max(ctx.measureText(title).width, (ctx.font="11px system-ui, sans-serif",ctx.measureText(detail).width))+20;
            const left=align==="right"?x-tw:x;
            rounded(left,y,tw,42,6,"#152d43","#55758b");
            ctx.textAlign="left";ctx.fillStyle="#ebf7ff";ctx.font="700 13px system-ui, sans-serif";
            ctx.fillText(title,left+10,y+17);
            ctx.font="11px system-ui, sans-serif";ctx.fillStyle="#b6cede";ctx.fillText(detail,left+10,y+32);
        };
        const grad=ctx.createLinearGradient(0,0,w,h);
        grad.addColorStop(0,"#112b40");grad.addColorStop(1,"#0c1d30");
        ctx.fillStyle=grad;ctx.fillRect(0,0,w,h);
        // Subtle geographic grid and schematic roads, not a recorded flight map.
        for(let i=0;i<w;i+=48)line(i,0,i,h,"#254052",.6);
        for(let i=0;i<h;i+=48)line(0,i,w,i,"#254052",.6);
        ctx.fillStyle="#162e42";ctx.fillRect(0,h*.84,w,h*.065);ctx.fillRect(w*.1,0,w*.045,h);
        const buildings=[[.025,.12,.048,.13],[.17,.07,.11,.14],[.76,.07,.1,.12],[.89,.12,.087,.15],
            [.02,.68,.063,.12],[.16,.72,.09,.1],[.76,.74,.1,.10],[.89,.67,.075,.14]];
        for(const [bx,by,bw,bh] of buildings){
            rounded(w*bx,h*by,w*bw,h*bh,4,"#1e3a4f","#2a4b60");
            line(w*bx+5,h*by+7,w*(bx+bw)-5,h*by+7,"#426079",1);
        }
        // Concentric reference rings.
        for(const radius of [.33,.66,1]){
            ctx.strokeStyle="#385267";ctx.lineWidth=.9;ctx.setLineDash([4,6]);
            ctx.beginPath();ctx.arc(cx,cy,R*radius,0,TAU);ctx.stroke();
        }
        ctx.setLineDash([]);
        // Render the schematic codebook and selected beam sector.
        for(let i=0;i<N;i++){
            const angle=i*TAU/N;
            line(cx,cy,cx+R*Math.cos(angle),cy-R*Math.sin(angle),"#7b9bb747",1);
        }
        if(beam.index!==null){
            const angle=-beam.angle, half=Math.PI/N, reach=Math.max(R,Math.hypot(ux-cx,uy-cy)+22);
            const glow=ctx.createRadialGradient(cx,cy,0,cx,cy,reach);
            glow.addColorStop(0,"#51cfe23b");glow.addColorStop(1,"#62e7f878");
            ctx.fillStyle=glow;ctx.beginPath();ctx.moveTo(cx,cy);
            ctx.arc(cx,cy,reach,angle-half,angle+half);ctx.closePath();ctx.fill();
            line(cx,cy,cx+reach*Math.cos(angle),cy+reach*Math.sin(angle),"#68e1f2",2.5);
            // Dashed LOS is distinct from the centre azimuth of a codebook beam.
            ctx.setLineDash([7,4]);line(cx,cy,ux,uy,"#f8d790",2);ctx.setLineDash([]);
        }
        // Historical positions make movement visible without claiming tracked physical trajectories.
        if(trail.length>1){
            ctx.beginPath();ctx.strokeStyle="#c0e7ed73";ctx.lineWidth=2;
            trail.forEach((p,i)=>{const a=point(...p);i?ctx.lineTo(...a):ctx.moveTo(...a);});ctx.stroke();
        }else if(previous){
            const [px,py]=point(...previous);ctx.fillStyle="#e9ca7a";ctx.beginPath();ctx.arc(px,py,3.5,0,TAU);ctx.fill();
            ctx.setLineDash([4,4]);line(px,py,ux,uy,"#e5be70",1);ctx.setLineDash([]);
        }
        // Base-station tower and antenna icon, centered on origin.
        ctx.beginPath();ctx.arc(cx,cy,24,0,TAU);ctx.fillStyle="#163c51";ctx.fill();ctx.strokeStyle="#83c9db";ctx.lineWidth=1.5;ctx.stroke();
        line(cx-9,cy+15,cx,cy-12,"#e5eff4",2.6);
        line(cx+9,cy+15,cx,cy-12,"#e5eff4",2.6);
        line(cx-9,cy+15,cx+9,cy+15,"#e5eff4",2);
        line(cx-5,cy+5,cx+5,cy+5,"#e5eff4",1.8);
        rounded(cx-11,cy-13,7,14,2,"#5be0ed");rounded(cx+4,cy-13,7,14,2,"#5be0ed");
        label("Ground base station","32 candidate directions",cx+32,cy+26);
        // UAV top-view silhouette: body, four arms, rotor rings.
        ctx.save();ctx.translate(ux,uy);ctx.rotate(-Math.PI/4);
        ctx.shadowColor="#49d2e0";ctx.shadowBlur=10;
        for(const sx of [-1,1])for(const sy of [-1,1]){
            line(0,0,sx*19,sy*19,"#d8e7ec",3.3);
            ctx.shadowBlur=0;ctx.beginPath();ctx.arc(sx*19,sy*19,9,0,TAU);
            ctx.fillStyle="#27485a";ctx.fill();ctx.lineWidth=2;ctx.strokeStyle="#9adddf";ctx.stroke();
            line(sx*19-6,sy*19,sx*19+6,sy*19,"#e8f7fb",1.8);
        }
        rounded(-11,-14,22,28,6,"#cfe1e9","#e8f4f5");
        rounded(-5,-10,10,8,2,"#1b536b");ctx.restore();
        const right=ux>w*.67, lx=right?ux-27:ux+27;
        label("UAV","Camera + planar position",lx,Math.max(12,uy-42),right?"right":"left");
        ctx.textAlign="left";ctx.fillStyle="#91afc3";ctx.font="11px system-ui, sans-serif";
        ctx.fillText("x–y plane · schematic geometry",16,22);
        // Compass: positive x to the right and positive y upward, consistent with bearing.
        const ax=43,ay=h-40;
        line(ax,ay,ax+24,ay,"#91afc3",1.2);line(ax,ay,ax,ay-24,"#91afc3",1.2);
        ctx.fillStyle="#b2cbdc";ctx.fillText("+x",ax+27,ay+4);ctx.fillText("+y",ax-7,ay-29);
        return beam;
    }
    window.CSIImageBeamScene={beamFor,draw,N};
})();
