import {useSpecimen} from '../components/Specimen'
import {Optics} from '../components/Optics'
export function PreprocessingPage(){const id=useSpecimen();return <div className="container sheet"><span className="kicker">Same patch / linked views</span><h1 className="page-title">Stain laboratory</h1><Optics full key={id} selected={id??undefined}/><p>Macenko and Reinhard use references from the pilot training partition. This preview does not run inference. Augmentation here uses a deterministic seed for each image.</p></div>}
