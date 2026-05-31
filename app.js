const canvas = document.querySelector("#glCanvas");
const overlay = document.querySelector("#overlayCanvas");
const gl = canvas.getContext("webgl", { antialias: true, alpha: false });
const ctx = overlay.getContext("2d");
if (!gl) throw new Error("WebGL is not supported by this browser.");

const TAU = Math.PI * 2;
const tools = {
  draw: ["Draw", "Raises or lowers the surface with a soft circular falloff."],
  inflate: ["Inflate", "Expands the surface along each vertex normal for organic volume."],
  smooth: ["Smooth", "Relaxes nearby vertices to soften ridges and blend rough areas."],
  flatten: ["Flatten", "Presses the selected area toward a shared surface plane."],
  pinch: ["Pinch", "Pulls vertices inward toward the brush center for sharper creases."]
};
const state = {
  tool: "draw", radius: 72, strength: .42, symmetry: true, wireframe: false,
  cursor: true, sculpting: false, orbiting: false, pointer: { x: -999, y: -999 },
  lastPointer: null, camera: { yaw: -.55, pitch: .08, distance: 3.15 },
  undo: [], redo: [], strokeStart: null
};

function createSphere(lat = 54, lon = 72) {
  const positions = [], triangles = [], lines = [], neighbors = [];
  for (let y = 0; y <= lat; y++) {
    const v = y / lat, phi = v * Math.PI;
    for (let x = 0; x < lon; x++) {
      const theta = x / lon * TAU, r = 1 + .018 * Math.sin(theta * 3) * Math.sin(phi * 2);
      positions.push(r * Math.sin(phi) * Math.cos(theta), r * Math.cos(phi), r * Math.sin(phi) * Math.sin(theta));
      neighbors.push(new Set());
    }
  }
  for (let y = 0; y < lat; y++) for (let x = 0; x < lon; x++) {
    const a = y * lon + x, b = y * lon + (x + 1) % lon, c = (y + 1) * lon + x, d = (y + 1) * lon + (x + 1) % lon;
    triangles.push(a, b, c, b, d, c);
    [[a,c],[c,b],[b,a],[b,d],[d,c]].forEach(([i,j]) => { neighbors[i].add(j); neighbors[j].add(i); });
  }
  for (const set of neighbors) for (const n of set) lines.push(neighbors.indexOf(set), n);
  return { positions: new Float32Array(positions), indices: new Uint16Array(triangles), lines: new Uint16Array(lines), neighbors };
}

const mesh = createSphere();
let normals = new Float32Array(mesh.positions.length);
const originalPositions = mesh.positions.slice();
const projected = new Float32Array(mesh.positions.length / 3 * 3);
const mirrorIndices = new Uint16Array(mesh.positions.length / 3);
for (let i=0;i<mirrorIndices.length;i++) {
  const p=i*3, target=[-mesh.positions[p],mesh.positions[p+1],mesh.positions[p+2]];
  let best=0, bestDistance=Infinity;
  for (let j=0;j<mirrorIndices.length;j++) {
    const q=j*3, distance=(mesh.positions[q]-target[0])**2+(mesh.positions[q+1]-target[1])**2+(mesh.positions[q+2]-target[2])**2;
    if(distance<bestDistance){best=j;bestDistance=distance;}
  }
  mirrorIndices[i]=best;
}

const vertexShader = `
attribute vec3 aPosition; attribute vec3 aNormal;
uniform mat4 uViewProj; varying vec3 vNormal; varying vec3 vPosition;
void main(){ vPosition=aPosition; vNormal=aNormal; gl_Position=uViewProj*vec4(aPosition,1.0); }`;
const fragmentShader = `
precision mediump float; varying vec3 vNormal; varying vec3 vPosition;
uniform vec3 uCamera; uniform bool uWire; uniform vec4 uColor;
void main(){
  vec3 n=normalize(vNormal); vec3 light=normalize(vec3(-.45,.78,.56));
  float diffuse=max(dot(n,light),0.0); float rim=pow(1.0-max(dot(n,normalize(uCamera-vPosition)),0.0),2.2);
  float shade=.18+diffuse*.68+rim*.14; gl_FragColor=vec4(uColor.rgb*shade,uColor.a);
}`;
function compile(type, source) {
  const shader = gl.createShader(type); gl.shaderSource(shader, source); gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
  return shader;
}
const program = gl.createProgram();
gl.attachShader(program, compile(gl.VERTEX_SHADER, vertexShader));
gl.attachShader(program, compile(gl.FRAGMENT_SHADER, fragmentShader));
gl.linkProgram(program); gl.useProgram(program);
const loc = {
  position: gl.getAttribLocation(program, "aPosition"), normal: gl.getAttribLocation(program, "aNormal"),
  viewProj: gl.getUniformLocation(program, "uViewProj"), camera: gl.getUniformLocation(program, "uCamera"),
  color: gl.getUniformLocation(program, "uColor"), wire: gl.getUniformLocation(program, "uWire")
};
const positionBuffer = gl.createBuffer(), normalBuffer = gl.createBuffer(), indexBuffer = gl.createBuffer(), lineBuffer = gl.createBuffer();
gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, indexBuffer); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.indices, gl.STATIC_DRAW);
gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, lineBuffer); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.lines, gl.STATIC_DRAW);

const vec3 = {
  cross: (a,b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]],
  sub: (a,b) => [a[0]-b[0],a[1]-b[1],a[2]-b[2]],
  add: (a,b) => [a[0]+b[0],a[1]+b[1],a[2]+b[2]],
  scale: (a,s) => [a[0]*s,a[1]*s,a[2]*s],
  dot: (a,b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2],
  norm: a => { const l=Math.hypot(...a)||1; return [a[0]/l,a[1]/l,a[2]/l]; }
};
function mat4Perspective(fovy, aspect, near, far) {
  const f=1/Math.tan(fovy/2), nf=1/(near-far);
  return new Float32Array([f/aspect,0,0,0, 0,f,0,0, 0,0,(far+near)*nf,-1, 0,0,2*far*near*nf,0]);
}
function mat4LookAt(eye, center=[0,0,0], up=[0,1,0]) {
  const z=vec3.norm(vec3.sub(eye,center)), x=vec3.norm(vec3.cross(up,z)), y=vec3.cross(z,x);
  return new Float32Array([x[0],y[0],z[0],0, x[1],y[1],z[1],0, x[2],y[2],z[2],0, -vec3.dot(x,eye),-vec3.dot(y,eye),-vec3.dot(z,eye),1]);
}
function mat4Mul(a,b) {
  const o=new Float32Array(16);
  for(let c=0;c<4;c++) for(let r=0;r<4;r++) o[c*4+r]=a[r]*b[c*4]+a[4+r]*b[c*4+1]+a[8+r]*b[c*4+2]+a[12+r]*b[c*4+3];
  return o;
}
function cameraPosition() {
  const {yaw,pitch,distance}=state.camera, cp=Math.cos(pitch);
  return [distance*Math.sin(yaw)*cp, distance*Math.sin(pitch), distance*Math.cos(yaw)*cp];
}
function recalculateNormals() {
  normals.fill(0);
  for (let i=0;i<mesh.indices.length;i+=3) {
    const ia=mesh.indices[i]*3, ib=mesh.indices[i+1]*3, ic=mesh.indices[i+2]*3;
    const a=mesh.positions.slice(ia,ia+3), b=mesh.positions.slice(ib,ib+3), c=mesh.positions.slice(ic,ic+3);
    const n=vec3.cross(vec3.sub(b,a),vec3.sub(c,a));
    for (const idx of [ia,ib,ic]) { normals[idx]+=n[0]; normals[idx+1]+=n[1]; normals[idx+2]+=n[2]; }
  }
  for (let i=0;i<normals.length;i+=3) {
    const n=vec3.norm(normals.slice(i,i+3)); normals.set(n,i);
  }
  gl.bindBuffer(gl.ARRAY_BUFFER, positionBuffer); gl.bufferData(gl.ARRAY_BUFFER, mesh.positions, gl.DYNAMIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, normalBuffer); gl.bufferData(gl.ARRAY_BUFFER, normals, gl.DYNAMIC_DRAW);
}
function bindAttribute(buffer, attr) {
  gl.bindBuffer(gl.ARRAY_BUFFER, buffer); gl.enableVertexAttribArray(attr); gl.vertexAttribPointer(attr,3,gl.FLOAT,false,0,0);
}
function projectVertices(viewProj) {
  for (let i=0;i<mesh.positions.length;i+=3) {
    const x=mesh.positions[i], y=mesh.positions[i+1], z=mesh.positions[i+2];
    const w=viewProj[3]*x+viewProj[7]*y+viewProj[11]*z+viewProj[15];
    const nx=(viewProj[0]*x+viewProj[4]*y+viewProj[8]*z+viewProj[12])/w;
    const ny=(viewProj[1]*x+viewProj[5]*y+viewProj[9]*z+viewProj[13])/w;
    projected[i/3*3]=(nx*.5+.5)*canvas.clientWidth;
    projected[i/3*3+1]=(1-(ny*.5+.5))*canvas.clientHeight;
    projected[i/3*3+2]=w;
  }
}
function getViewProj() {
  return mat4Mul(mat4Perspective(.78, canvas.clientWidth/canvas.clientHeight,.1,20), mat4LookAt(cameraPosition()));
}
function resize() {
  const dpr=Math.min(devicePixelRatio,2), w=Math.floor(canvas.clientWidth*dpr), h=Math.floor(canvas.clientHeight*dpr);
  if(canvas.width!==w||canvas.height!==h){ canvas.width=overlay.width=w; canvas.height=overlay.height=h; gl.viewport(0,0,w,h); }
}
function render() {
  resize();
  const vp=getViewProj(), camera=cameraPosition();
  projectVertices(vp);
  gl.clearColor(.105,.125,.115,1); gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
  gl.enable(gl.DEPTH_TEST); gl.enable(gl.CULL_FACE); gl.cullFace(gl.BACK);
  gl.useProgram(program); gl.uniformMatrix4fv(loc.viewProj,false,vp); gl.uniform3fv(loc.camera,camera);
  bindAttribute(positionBuffer,loc.position); bindAttribute(normalBuffer,loc.normal);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,indexBuffer); gl.uniform4f(loc.color,.79,.85,.79,1); gl.uniform1i(loc.wire,false);
  gl.drawElements(gl.TRIANGLES,mesh.indices.length,gl.UNSIGNED_SHORT,0);
  if(state.wireframe){
    gl.disable(gl.CULL_FACE); gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,lineBuffer); gl.uniform4f(loc.color,.18,.24,.2,.2);
    gl.drawElements(gl.LINES,mesh.lines.length,gl.UNSIGNED_SHORT,0); gl.disable(gl.BLEND);
  }
  drawOverlay();
  requestAnimationFrame(render);
}
function drawOverlay() {
  const dpr=Math.min(devicePixelRatio,2); ctx.clearRect(0,0,overlay.width,overlay.height);
  if(!state.cursor||state.pointer.x<0)return;
  ctx.save(); ctx.scale(dpr,dpr); ctx.beginPath(); ctx.arc(state.pointer.x,state.pointer.y,state.radius,0,TAU);
  ctx.strokeStyle="rgba(217,255,98,.82)"; ctx.lineWidth=1; ctx.stroke();
  ctx.beginPath(); ctx.arc(state.pointer.x,state.pointer.y,3,0,TAU); ctx.fillStyle="rgba(217,255,98,.9)"; ctx.fill(); ctx.restore();
}
function pushHistory(snapshot=mesh.positions.slice()) {
  state.undo.push(snapshot); if(state.undo.length>18)state.undo.shift(); state.redo=[];
  updateHistoryButtons();
}
function restore(snapshot) { mesh.positions.set(snapshot); recalculateNormals(); updateHistoryButtons(); }
function undo() { if(!state.undo.length)return; state.redo.push(mesh.positions.slice()); restore(state.undo.pop()); }
function redo() { if(!state.redo.length)return; state.undo.push(mesh.positions.slice()); restore(state.redo.pop()); }
function updateHistoryButtons() {
  document.querySelector("#undoButton").style.opacity=state.undo.length?"1":".35";
  document.querySelector("#redoButton").style.opacity=state.redo.length?"1":".35";
}
function applyBrush(x,y,event) {
  const active=event.shiftKey?"smooth":state.tool, invert=event.ctrlKey?-1:1, radius=state.radius;
  const camera=vec3.norm(cameraPosition()), affected=[];
  for(let i=0;i<mesh.positions.length/3;i++){
    const px=projected[i*3], py=projected[i*3+1], dx=px-x, dy=py-y, dist=Math.hypot(dx,dy);
    const p=i*3, facing=vec3.dot(normals.slice(p,p+3),camera);
    if(dist<radius&&projected[i*3+2]>0&&facing>.03) affected.push([i, Math.pow(1-dist/radius,2)]);
  }
  if(!affected.length)return;
  const center=affected.reduce((s,[i,w])=>[s[0]+mesh.positions[i*3]*w,s[1]+mesh.positions[i*3+1]*w,s[2]+mesh.positions[i*3+2]*w,s[3]+w],[0,0,0,0]);
  center[0]/=center[3]; center[1]/=center[3]; center[2]/=center[3];
  const avgNormal=vec3.norm(affected.reduce((s,[i,w])=>[s[0]+normals[i*3]*w,s[1]+normals[i*3+1]*w,s[2]+normals[i*3+2]*w],[0,0,0]));
  const deform=(i,w) => {
    const p=i*3, strength=state.strength*w*.035;
    const pos=mesh.positions.slice(p,p+3), normal=normals.slice(p,p+3);
    if(active==="draw") for(let j=0;j<3;j++)mesh.positions[p+j]+=avgNormal[j]*strength*invert;
    if(active==="inflate") for(let j=0;j<3;j++)mesh.positions[p+j]+=normal[j]*strength*invert*.85;
    if(active==="smooth"){
      const avg=[0,0,0]; for(const n of mesh.neighbors[i])for(let j=0;j<3;j++)avg[j]+=mesh.positions[n*3+j]/mesh.neighbors[i].size;
      for(let j=0;j<3;j++)mesh.positions[p+j]+=(avg[j]-pos[j])*w*state.strength*.22;
    }
    if(active==="flatten"){
      const delta=vec3.dot(vec3.sub(center,pos),avgNormal);
      for(let j=0;j<3;j++)mesh.positions[p+j]+=avgNormal[j]*delta*w*state.strength*.28;
    }
    if(active==="pinch")for(let j=0;j<3;j++)mesh.positions[p+j]+=(center[j]-pos[j])*w*state.strength*.08*invert;
  };
  const before=mesh.positions.slice();
  affected.forEach(([i,w])=>deform(i,w));
  if(state.symmetry){
    affected.forEach(([i])=>{
      const p=i*3, mirrored=mirrorIndices[i]*3;
      if(mirrored===p)return;
      mesh.positions[mirrored]-=mesh.positions[p]-before[p];
      mesh.positions[mirrored+1]+=mesh.positions[p+1]-before[p+1];
      mesh.positions[mirrored+2]+=mesh.positions[p+2]-before[p+2];
    });
  }
  recalculateNormals();
}
canvas.addEventListener("contextmenu",e=>e.preventDefault());
canvas.addEventListener("pointerdown",e=>{
  canvas.setPointerCapture(e.pointerId); state.pointer={x:e.offsetX,y:e.offsetY}; state.lastPointer={x:e.offsetX,y:e.offsetY};
  if(e.button===2||e.altKey){state.orbiting=true;return;}
  if(e.button===0){state.sculpting=true;state.strokeStart=mesh.positions.slice();applyBrush(e.offsetX,e.offsetY,e);}
});
canvas.addEventListener("pointermove",e=>{
  state.pointer={x:e.offsetX,y:e.offsetY};
  if(state.orbiting){const dx=e.offsetX-state.lastPointer.x,dy=e.offsetY-state.lastPointer.y;state.camera.yaw-=dx*.009;state.camera.pitch=Math.max(-1.35,Math.min(1.35,state.camera.pitch+dy*.009));}
  if(state.sculpting)applyBrush(e.offsetX,e.offsetY,e);
  state.lastPointer={x:e.offsetX,y:e.offsetY};
});
canvas.addEventListener("pointerup",()=>{ if(state.sculpting)pushHistory(state.strokeStart); state.sculpting=state.orbiting=false; });
canvas.addEventListener("pointerleave",()=>state.pointer={x:-999,y:-999});
canvas.addEventListener("wheel",e=>{e.preventDefault();state.camera.distance=Math.max(1.75,Math.min(6,state.camera.distance+e.deltaY*.0025));},{passive:false});

function setTool(tool) {
  state.tool=tool; document.querySelectorAll(".tool-button[data-tool]").forEach(b=>b.classList.toggle("active",b.dataset.tool===tool));
  document.querySelector("#brushTitle").textContent=tools[tool][0]; document.querySelector("#brushDescription").textContent=tools[tool][1];
}
document.querySelectorAll(".tool-button[data-tool]").forEach(b=>b.addEventListener("click",()=>setTool(b.dataset.tool)));
function bindRange(id,key,format) {
  const input=document.querySelector(`#${id}Input`), output=document.querySelector(`#${id}Value`);
  const update=()=>{state[key]=key==="strength"?+input.value/100:+input.value;output.textContent=format(input.value);input.style.background=`linear-gradient(to right,var(--accent) 0 ${(+input.value-input.min)/(input.max-input.min)*100}%,#313734 0)`;};
  input.addEventListener("input",update); update();
}
bindRange("radius","radius",v=>`${v} px`); bindRange("strength","strength",v=>`${v}%`);
document.querySelector("#symmetryInput").addEventListener("change",e=>state.symmetry=e.target.checked);
function toggleWire(value=!state.wireframe){state.wireframe=value;document.querySelector("#wireframeInput").checked=value;document.querySelector("#wireframeButton").classList.toggle("active",value);}
document.querySelector("#wireframeInput").addEventListener("change",e=>toggleWire(e.target.checked));
document.querySelector("#wireframeButton").addEventListener("click",()=>toggleWire());
document.querySelector("#cursorInput").addEventListener("change",e=>state.cursor=e.target.checked);
document.querySelector("#undoButton").addEventListener("click",undo); document.querySelector("#redoButton").addEventListener("click",redo);
document.querySelector("#resetButton").addEventListener("click",()=>{pushHistory();mesh.positions.set(originalPositions);recalculateNormals();});
document.querySelector("#exportButton").addEventListener("click",()=>{
  let obj="# Form Studio OBJ export\n";
  for(let i=0;i<mesh.positions.length;i+=3)obj+=`v ${mesh.positions[i]} ${mesh.positions[i+1]} ${mesh.positions[i+2]}\n`;
  for(let i=0;i<mesh.indices.length;i+=3)obj+=`f ${mesh.indices[i]+1} ${mesh.indices[i+1]+1} ${mesh.indices[i+2]+1}\n`;
  const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([obj],{type:"text/plain"}));a.download="form-studio-sculpt.obj";a.click();URL.revokeObjectURL(a.href);
});
addEventListener("keydown",e=>{if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==="z"){e.preventDefault();e.shiftKey?redo():undo();}});
document.querySelector("#meshInfo").textContent=`${mesh.positions.length/3} vertices · ${mesh.indices.length/3} faces`;
recalculateNormals(); updateHistoryButtons(); render();
