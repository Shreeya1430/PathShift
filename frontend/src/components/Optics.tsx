import {Follow} from './Specimen'
import {useEffect,useRef,useState} from 'react'
import {api} from '../lib/api'
import {photo,samples} from '../lib/study'
const methods=[
 ['macenko','Macenko','Normalises stain vectors in optical density space against a training reference.'],
 ['reinhard','Reinhard','Matches channel means and spread in Lab colour space to a training reference.'],
 ['stain_aug','Stain augmentation','Perturbs stain concentrations and colour vectors with a repeatable patch seed.'],
 ['illustration','Illustrative tint','A display-only saturation adjustment. No model uses this image.'],
 ['raw','Original','Unmodified RGB input on both sides.']]
function Histogram({src,base,amount=100}:{src:string,base?:string,amount?:number}){
 const ref=useRef<HTMLCanvasElement>(null)
 useEffect(()=>{let cancelled=false;const img=new Image();const ctx=ref.current!.getContext('2d')!;ctx.canvas.dataset.ready="no";ctx.clearRect(0,0,256,80)
 const original=new Image();original.src=base??src
 img.onload=async()=>{const tmp=document.createElement('canvas').getContext('2d')!;tmp.drawImage(img,0,0)
 if(base&&amount<100){await original.decode();tmp.globalAlpha=1-amount/100;tmp.drawImage(original,0,0)}
 if(cancelled)return
 const pixels=tmp.getImageData(0,0,96,96).data
 ;['#862743','#4b704e','#674967'].forEach((col,j)=>{const a=Array(256).fill(0);for(let i=j;i<pixels.length;i+=4)a[pixels[i]]++
 ctx.strokeStyle=col;ctx.beginPath();a.forEach((v,i)=>ctx.lineTo(i,79-Math.min(78,v*.45)));ctx.stroke()});ctx.canvas.dataset.ready="yes"}
 img.src=src;return()=>{cancelled=true;img.onload=null}},[src,amount,base])
 return <canvas aria-label="RGB histogram, pixel intensity 0 to 255" width="256" height="80" ref={ref}/>
}
export function Optics({full=false,selected,onSample,sweep=1}:{full?:boolean,selected?:number,onSample?:(id:number)=>void,sweep?:number}){
 const [id,pick]=useState(selected??47644),[mode,choose]=useState(0),[manual,split]=useState(50),[amount,mix]=useState(100),[zoom,scale]=useState(1),[pan,setPan]=useState([0,0]),[failed,fail]=useState(false)
 const [radius,size]=useState(13),[lens,setLens]=useState(1)
 const [view,present]=useState(0)
 const divider=100-(100-manual)*sweep
 useEffect(()=>{if(selected!==undefined)pick(selected)},[selected])
 const stage=useRef<HTMLDivElement>(null),hist=useRef<HTMLDivElement>(null)
 const [notice,notify]=useState('')
 const contact=useRef<[number,number]|null>(null)
 const modal=useRef<HTMLDialogElement>(null)
 const [file,show]=useState({url:'',name:'',info:''})
 async function preview(url:string,name:string,w:number,h:number){
 try{
 const response=await fetch(url)
 if(!response.ok)throw Error()
 const blob=await response.blob()
 const signature=new Uint8Array(await blob.slice(0,8).arrayBuffer())
 if(signature.join()!=='137,80,78,71,13,10,26,10')throw Error()
 const image=await createImageBitmap(blob)
 const valid=image.width===w&&image.height===h
 image.close()
 if(!valid)throw Error()
 show({url:URL.createObjectURL(blob),name,info:w+' × '+h+' pixels · '+blob.size+' bytes'})
 modal.current?.showModal()
 }catch{notify('Could not verify this PNG. Please retry after the image loads.')}
 }
 useEffect(()=>()=>{if(file.url)URL.revokeObjectURL(file.url)},[file.url])
 function exportPlot(){
 if(hist.current?.querySelectorAll('canvas[data-ready="yes"]').length!==2){notify('Wait for both plots to load and try again.');return}
 notify('')
 const canvas=document.createElement('canvas')
 canvas.width=560;canvas.height=140
 const ctx=canvas.getContext('2d')!
 ctx.fillStyle='#fff9ef';ctx.fillRect(0,0,560,140);ctx.fillStyle='#351423'
 ctx.fillText('#'+id+' · RGB intensity 0–255 · original',16,22)
 ctx.fillText(methods[mode][1]+' · '+amount+'% blend',288,22)
 hist.current?.querySelectorAll('canvas').forEach((c,i)=>ctx.drawImage(c,16+272*i,35))
 ctx.fillText('Red / green / blue channels · display clipped at 174 pixels per bin',16,130)
 void preview(canvas.toDataURL(),id+'-'+code+'-histogram.png',560,140)
 }
 const [code,,desc]=methods[mode],src=photo(id),target=mode>=3?src:api.patchImageUrl(id,code)
 function reset(){split(50);mix(100);scale(1);setPan([0,0])}
 const layer=(mag:boolean,side=0)=> <div className="layers" style={{transform:mag?'scale(1.85)':'none',transformOrigin:'var(--lx) var(--ly)'}}>
 <img src={src} alt={'Raw patch '+id}/><img key={target} src={target} alt={methods[mode][1]} onError={()=>fail(true)} style={{clipPath:'inset(0 0 0 '+(side===1?100:side===2?0:divider)+'%)',opacity:amount/100,filter:mode===3?'saturate(1.9)':'none'}}/></div>
 return <div className="optics"><div><div className="compare" data-view={view} ref={stage} onPointerDown={e=>{
 if(e.target!==e.currentTarget)return
 const el=e.currentTarget,b=el.getBoundingClientRect()
 el.style.setProperty('--lx',(e.clientX-b.left)/b.width*100+'%')
 el.style.setProperty('--ly',(e.clientY-b.top)/b.height*100+'%')
 contact.current=[e.clientX,e.clientY];el.setPointerCapture(e.pointerId)
 }} onLostPointerCapture={()=>contact.current=null} style={{touchAction:zoom>1?'none':'pan-y',backgroundSize:100*zoom+'%', '--zoom':1+(zoom-1)*sweep,'--dx':pan[0]*sweep+'%','--dy':pan[1]*sweep+'%'} as React.CSSProperties}
 onPointerMove={e=>{const b=e.currentTarget.getBoundingClientRect();e.currentTarget.style.setProperty('--lx',(e.clientX-b.left)/b.width*100+'%');e.currentTarget.style.setProperty('--ly',(e.clientY-b.top)/b.height*100+'%')
 const last=contact.current;if(last)contact.current=[e.clientX,e.clientY];if(last&&e.buttons&&zoom>1)setPan(([x,y])=>[x+100*(e.clientX-last[0])/b.width,y+100*(e.clientY-last[1])/b.height].map(v=>Math.max(-50*(zoom-1),Math.min(50*(zoom-1),v))))}}>
 {view===1?<div className="twins">{layer(false,1)}{layer(false,2)}</div>:view===2?layer(false,2):layer(false)}{(view!==0?[]:lens===2?[1,2]:lens?[0]:[]).map(side=><div key={side} className="loupe" style={{clipPath:'circle('+radius+'% at var(--lx) var(--ly))',transform:'translateX('+(side===0?0:side===1?-radius:radius)+'%)'}}>{layer(true,side)}</div>)}<span className="tagline">{view===2?"RGB difference · display":"Raw"}</span><span className="tagline right">{methods[mode][1]}</span>
 {view===0&&<><b style={{left:divider+'%'}}/><input aria-label="Comparison divider" type="range" value={divider} onChange={e=>split(+e.target.value)}/></>}
 </div><small>Patch {id} · 96 × 96 pixels · Touch or hover to magnify{zoom>1?' · Drag above the divider control to pan':''}</small></div>
 <div className="rail"><div className="choices">{["Divider","Linked views","Difference"].map((x,i)=><button aria-pressed={view===i} key={x} onClick={()=>present(i)}>{x}</button>)}</div>{view===2&&<small>Absolute channel difference at full blend. Lower blend fades back to raw.</small>}<div className="choices">{methods.map((m,i)=><button key={m[0]} aria-pressed={i===mode} onClick={()=>{choose(i);fail(false)}}>{m[1]}</button>)}</div>
 <p>{desc}</p>{failed&&<p role="alert">Image unavailable. Connect the local API to compare stains.</p>}
 <label>Display blend · {amount}%<input type="range" value={amount} onChange={e=>mix(+e.target.value)}/></label>
 <label>Linked zoom · {zoom}×<input type="range" min="1" max="4" step=".25" value={zoom} onChange={e=>{scale(+e.target.value);setPan([0,0])}}/></label>
 <label>Lens radius · {radius}%<input type="range" min="7" max="21" value={radius} onChange={e=>size(+e.target.value)}/></label>
 <div className="choices">{['Off','Loupe','Linked pair'].map((v,i)=><button key={v} aria-pressed={lens===i} onClick={()=>setLens(i)}>{v}</button>)}</div>
 {lens===2&&<small>Same location · raw left, blend right</small>}
 <small>Blending is illustrative. Only 100% shows the method output.</small>
 <div className="thumbs">{samples.map(n=><button key={n} aria-pressed={id===n} onClick={()=>{pick(n);onSample?.(n);fail(false);reset()}}><img src={photo(n)} alt={'Select patch '+n}/></button>)}</div>
 {full&&mode!==3&&<><small>RGB distributions · original / blend · 0–255</small><div className="hist" ref={hist}><Histogram src={src}/>{!failed&&<Histogram src={target} base={src} amount={amount}/>}</div>{!failed&&<button onClick={exportPlot}>Save RGB plots ↓</button>}</>}
 <dialog className="pngProof" ref={modal}><button onClick={()=>modal.current?.close()}>Close ×</button>{file.url&&<><img alt="PNG preview" src={file.url}/><p>{file.info}</p><a href={file.url} download={file.name}>Save {file.name} ↓</a></>}</dialog>{notice&&<small role="status">{notice}</small>}<div className="actions"><Follow id={id}/><button onClick={()=>{reset();present(0);choose(0);size(13);setLens(1);pick(selected??47644);onSample?.(selected??47644);fail(false)}}>Reset</button>{!failed&&mode!==3&&<button onClick={()=>preview(target,id+'-'+code+'.png',96,96)}>Download method output ↓</button>}</div></div></div>
}
