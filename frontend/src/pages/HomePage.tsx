import {useState} from 'react'
import {Dive} from '../components/Dive'
import {Budget} from '../components/StudyFigures'
import {Directory} from '../components/Layout'
import {ResultsPage} from './ResultsPage'
import {useStudy} from '../lib/study'
export function HomePage(){
 const {study,waiting}=useStudy(),[model,setModel]=useState(0),[budget,setBudget]=useState(4)
 return <div className="story" onClick={e=>{if((e.target as Element).closest('a[href="#slideStudy"]'))document.querySelector("details.requirements")?.setAttribute("open","")}}><Dive onModel={setModel} onBudget={setBudget}/>
 <section id="slideStudy" className="learning"><div className="container"><details className="requirements"><summary>Switch sampling units · inspect slide availability</summary>{study?<Budget slides d={study} initial={model} budget={budget}/>:waiting}</details></div></section>
 <section className="publication" id="part9"><div className="container"><small>09 / Saved experiments</small><h2>Results <em>&amp; evidence.</em></h2></div><ResultsPage encoder={model} embedded/></section>
 <section className="outro" id="part10"><div className="container"><small>10 / PathShift</small><h2>Continue <em>exploring.</em></h2><Directory/></div></section></div>
}
