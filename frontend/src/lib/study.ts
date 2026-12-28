import {useEffect,useState} from 'react'
export type Patch={image_id:number,center:number,node:number,slide:number,patient:number,label:number,partition:string,x_coord:number,y_coord:number}
export type Run={id:string,protocol:string,model:string,strategy:string,seed:number,center:number,accuracy:number,auroc:number,f1:number,balanced_accuracy:number,precision:number,recall:number,matrix:number[],roc:number[][],ci:number[],n:number,train:number,patients:number,errors:number[],k:number,support:number[],probabilities:number[]}
export type Study={protocol:string,patches:Patch[],runs:Run[],few:Run[],centres:{delta_e_from_c0:number}[],pca:number[][],test:number[],date:string,command:string}
let pending:Promise<Study>|undefined
export function useStudy(){
 const [study,set]=useState<Study>(),[error,fail]=useState(false)
 useEffect(()=>{ pending??=fetch('/study/evidence.json').then(r=>r.json());pending.then(set).catch(()=>fail(true)) },[])
 return {study,waiting:error?'Saved study unavailable. Run the evidence export.':'Opening the saved pilot…'}
}
export const photo=(id:number)=>'/samples/'+id+'.png'
export const pct=(v:number)=>Number.isFinite(v)?(v*100).toFixed(1)+'%':'—'
export const avg=(a:number[])=>a.reduce((x,y)=>x+y,0)/a.length
export const sd=(a:number[])=>Math.sqrt(avg(a.map(x=>(x-avg(a))**2)))
export const models=['phikon','resnet50_imagenet','densenet121_imagenet']
export const names=['Phikon','ResNet-50','DenseNet-121']
export const samples=[10,31026,47644,90147,158478]
export const routes=[
 ['dataset','Dataset explorer','Browse tissue from five centres'],
 ['preprocessing','Stain laboratory','Compare the same field of tissue'],
 ['lab','Model laboratory','Run a patch through a classifier'],
 ['studio','Experiment studio','Configure a training run'],
 ['viewer','Slide viewer','Locate sampled patches on a slide'],
 ['results','Results observatory','Inspect errors and ROC curves'],
 ['cross-centre','Cross-centre analysis','Compare five held-out hospitals'],
 ['few-shot','Learning with less','Change the number of labels'],
 ['experiments','Experiments','Inspect the saved comparisons'],
 ['methodology','Methodology','Follow the data through the model'],
 ['research','Research brief','Read the question and its limits'],
 ['insights','Findings','Interpret the pilot'],
 ['docs','Reproducibility','Trace the study to its source']
]
