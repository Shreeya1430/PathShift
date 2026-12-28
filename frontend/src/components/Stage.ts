import * as T from 'three'
import {RoundedBoxGeometry} from 'three/examples/jsm/geometries/RoundedBoxGeometry.js'
import {photo} from '../lib/study'
export const reduced=matchMedia('(prefers-reduced-motion: reduce)').matches
export function stage(el:HTMLDivElement,setup:(scene:T.Scene,cam:T.PerspectiveCamera,canvas:HTMLCanvasElement)=>{draw:(t:number)=>void|boolean,stop?:()=>void}){
 let clean:(()=>void)|undefined
 const near=new IntersectionObserver(([entry])=>{
 if(!entry.isIntersecting)return
 near.disconnect()
 clean=activate()
 },{rootMargin:'280px'})
 near.observe(el)
 return ()=>{near.disconnect();clean?.()}
 function activate(){
 const canvas=document.createElement('canvas')
 if(!canvas.getContext('webgl2',{alpha:true,antialias:true})){el.dataset.fallback='true';return}
 const renderer=new T.WebGLRenderer({canvas,alpha:true,antialias:true})
 const scene=new T.Scene(),camera=new T.PerspectiveCamera(36,1,.025,80)
 camera.position.z=10
 el.append(canvas)
 const light=new T.DirectionalLight(0xffede5,2.2)
 light.position.set(-4,7,5)
 scene.add(light,new T.HemisphereLight(0xfff6eb,0xb44671,1.65))
 const {draw,stop}=setup(scene,camera,canvas)
 let dirty=true,frame=0,last=0,visible=false,quality='',ratio=1,slow=0
 function resize(){dirty=true;
 const w=el.clientWidth||1,h=el.clientHeight||1
 camera.aspect=w/h;camera.updateProjectionMatrix()
 quality=localStorage.getItem('quality')||'Balanced'
 ratio=Math.min(devicePixelRatio,quality==='Low'?.75:quality==='High'?2:1.1)
 renderer.setPixelRatio(ratio);renderer.setSize(w,h)
 }
 const monitor=new URLSearchParams(location.search).has('perf')?document.createElement('output'):null
 if(monitor){monitor.style.cssText='position:absolute;top:12%;right:6%;background:#220d19;color:ivory;padding:8px;z-index:15;pointer-events:none';el.append(monitor)}
 let sampled=0,previous=0,count=0;const intervals:number[]=[]
 const loop=(now:number)=>{
 if(!visible)return
 frame=requestAnimationFrame(loop)
 const dt=now-last
 if(dt<(reduced?65:quality==='Low'?47:quality==='Balanced'?30:15))return
 if(quality!== (localStorage.getItem('quality')||'Balanced'))resize()
 if(dt<38)slow=Math.max(0,slow-1)
 if(dt>41&&quality==='Balanced'&&ratio>.76&&++slow>9){renderer.setPixelRatio(ratio=Math.max(.65,ratio*.8));slow=0}
 last=now;if(draw(reduced?0:now*.001)!==false||dirty){renderer.render(scene,camera)
 if(monitor){
 if(previous){intervals.push(now-previous);count++;if(intervals.length>300)intervals.shift()}
 previous=now}
 if(monitor&&now-sampled>600){sampled=now;const {render,memory}=renderer.info;monitor.textContent=count+' frames · '+(1000*intervals.length/(intervals.reduce((a,b)=>a+b,0)||1)).toFixed(1)+' fps · p95 '+Math.round([...intervals].sort((a,b)=>a-b)[Math.floor(.95*intervals.length)]||dt)+' ms · '+render.calls+' draws · '+memory.geometries+' geometries · '+memory.textures+' textures'}}else previous=0;dirty=false
 }
 const io=new IntersectionObserver(([r])=>{dirty=true;visible=r.isIntersecting;previous=0;last=0;cancelAnimationFrame(frame);if(visible)frame=requestAnimationFrame(loop)})
 const ro=new ResizeObserver(resize);resize();ro.observe(el);io.observe(el)
 return ()=>{visible=false;cancelAnimationFrame(frame);io.disconnect();ro.disconnect();stop?.()
 scene.traverse(o=>{if(o instanceof T.Mesh||o instanceof T.Points||o instanceof T.Line){o.geometry.dispose();o.material.map?.dispose();o.material.dispose();if(o instanceof T.InstancedMesh)o.dispose()}})
 renderer.dispose();monitor?.remove();canvas.remove()}}
}
export function texture(id:number){
 const tex=new T.TextureLoader().load(photo(id))
 tex.colorSpace=T.SRGBColorSpace;return tex
}
export function makeLabelCanvas(id:number,c:number){
 const label=document.createElement('canvas');label.width=620;label.height=1024
 const ctx=label.getContext('2d')!
 ctx.fillStyle='#efe4d5';ctx.fillRect(0,0,620,1024);ctx.fillStyle='#411522';ctx.fillRect(0,0,620,54)
 ctx.font='88px Times New Roman';ctx.fillText('PathShift',56,181)
 ctx.font='40px monospace';ctx.fillText('CAMELYON 17',60,268);ctx.fillRect(60,320,500,3)
 ctx.font='133px Times New Roman';ctx.fillText('C0'+c,55,505)
 ctx.font='37px monospace';ctx.fillText('H&E   /   PATCH',60,610)
 for(let i=60;i<550;i+=9)ctx.fillRect(i,700,2+i%6,130)
 ctx.fillText(String(id).padStart(8,'0'),60,900)
 return label
}
export function slide(id:number,c:number){
 const group=new T.Group()
 const glass=new T.ShaderMaterial({transparent:true,side:T.DoubleSide,depthWrite:false,
 vertexShader:`varying vec3 n,v; varying vec2 p;
 void main(){p=uv;n=normalMatrix*normal;vec4 q=modelViewMatrix*vec4(position,1.);v=-q.xyz;gl_Position=projectionMatrix*q;}`,
 fragmentShader:`varying vec3 n,v; varying vec2 p;
 void main(){vec3 N=normalize(n),V=normalize(v),R=reflect(-V,N),Q=refract(-V,N,.66);
 float rim=pow(1.-abs(dot(N,V)),2.);
 float s=R.x+R.y*.55;
 float strip=pow(max(0.,cos(9.*s)),22.)+.5*pow(max(0.,cos(14.*R.y)),40.);
 float glint=pow(max(0.,dot(R,normalize(vec3(.35,.75,.55)))),28.);
 float dust=fract(sin(dot(floor(p*1000.),vec2(12.9898,78.233)))*43758.);
 vec3 warmIridescence=mix(vec3(.88,.66,.68),vec3(.92,.82,.64),.5+.5*sin(Q.x*7.5+Q.y*5.2));
 vec3 col=mix(vec3(.44,.17,.24),warmIridescence,.52+.38*sin(Q.x*9.+Q.y*4.));
 gl_FragColor=vec4(col+strip*.58+glint*.72+rim*.56+dust*.035,.19+strip*.34+glint*.45+rim*.78+dust*.035);}`})
 const body=new T.Mesh(new RoundedBoxGeometry(6.6,2.28,.115,4,.055),glass)
 group.add(body)
 for(const z of [-.055,.058]){
 const edge=new T.LineSegments(new T.EdgesGeometry(new T.BoxGeometry(6.53,2.21,.003)),new T.LineBasicMaterial({color:z<0?0xd49b98:0xfff8e6,transparent:true,opacity:.79}))
 edge.position.z=z;group.add(edge)}
 const tag=new T.CanvasTexture(makeLabelCanvas(id,c));tag.colorSpace=T.SRGBColorSpace
 const sticker=new T.Mesh(new T.PlaneGeometry(1.34,2.19),new T.MeshStandardMaterial({map:tag,side:T.DoubleSide}))
 sticker.position.set(-2.575,0,.065);group.add(sticker)
 const specimen=new T.Mesh(new T.PlaneGeometry(1.96,1.96),new T.MeshBasicMaterial({map:texture(id),side:T.DoubleSide}))
 specimen.position.set(.66,0,.073);group.add(specimen)
 const cover=new T.Mesh(new RoundedBoxGeometry(2.07,2.07,.03,2,.014),glass)
 cover.position.set(.66,0,.094);group.add(cover)
 return group
}
