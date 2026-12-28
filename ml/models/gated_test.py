"""Verify local weights and run a repeatability test on two training-only patches."""
import csv
import io
import json
import os
import sys
import time
from pathlib import Path

from ml.models.gated_store import ROOT, STORE, WEIGHTS, SIZE, decode, verify


class Reader(io.RawIOBase):
    """Seekable checkpoint with one decompressed block resident at a time."""
    def __init__(self, name):
        self.folder = STORE / name
        self.length = WEIGHTS[name][0]
        self.position = 0
        self.block = -1

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        value = (0, self.position, self.length)[whence] + offset
        if value < 0:
            raise ValueError("Negative seek")
        self.position = value
        return value

    def readinto(self, buffer):
        pos = self.position
        if pos >= self.length:
            return 0
        block = pos // SIZE * SIZE
        if block != self.block:
            self.data = decode(self.folder / str(block))
            self.block = block
        n = min(len(buffer),len(self.data)-(pos-block))
        buffer[:n] = memoryview(self.data)[pos-block:pos-block+n]
        self.position += n
        return n


def samples():
    from PIL import Image
    rows, images = {}, []
    with (ROOT / "artifacts/protocol_v2/wilds/audit/index.csv").open() as f:
        for row in csv.DictReader(f):
            if (row["official_split"]=="train" and row["center"] in ("0","3","4")
                    and row["in_planned_wsi_patients"]=="False"):
                rows.setdefault(row["label"],row)
                if len(rows)==2:
                    break
    for key in ("0","1"):
        with Image.open(ROOT/"data/wilds_full/patches"/rows[key]["filename"]) as img:
            images.append(img.convert("RGB"))
    return [int(rows[k]["image_id"]) for k in ("0","1")], images


def encoder(name, dry=False):
    import torch
    if not dry:
        verify(name)
    if name=="CONCH":
        from conch.open_clip_custom.coca_model import _build_vision_tower, resize_pos_embed
        from conch.open_clip_custom.factory import CFG_DIR, image_transform, OPENAI_DATASET_MEAN, OPENAI_DATASET_STD
        from types import SimpleNamespace
        cfg=json.loads((CFG_DIR/"conch_ViT-B-16.json").read_text())
        model=_build_vision_tower(cfg["embed_dim"],cfg["vision_cfg"],cfg["embed_dim_caption"])
        transform=image_transform(model.image_size,mean=OPENAI_DATASET_MEAN,std=OPENAI_DATASET_STD)
    else:
        import timm
        from timm.data import create_transform
        cfg=json.loads((STORE/"UNI/config.json").read_text())
        model=timm.create_model(cfg["architecture"],pretrained=False,num_classes=0,
                                init_values=cfg["init_values"],dynamic_img_size=True)
        transform=create_transform(**{k:cfg["pretrained_cfg"][k] for k in
                                     ("input_size","mean","std","crop_pct","interpolation")})
    if not dry:
        with io.BufferedReader(Reader(name)) as f:
            weights=torch.load(f,map_location="cpu",weights_only=True)
        weights=weights.get("state_dict",weights)
        weights={k.removeprefix("module."):v for k,v in weights.items()}
        if name=="CONCH":
            weights={k:v for k,v in weights.items() if k.startswith("visual.")}
            resize_pos_embed(weights,SimpleNamespace(visual=model))
            weights={k.removeprefix("visual."):v for k,v in weights.items()}
        model.load_state_dict(weights,strict=True)
    model.eval().requires_grad_(False)
    return (model.forward_no_head if name=="CONCH" else model),transform


def test(name,dry=False):
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(42)
    ids,images=samples()
    run,transform=encoder(name,dry)
    with torch.inference_mode():
        batch=torch.stack([transform(img) for img in images])
        x=run(batch)
        if x.shape!=(2,512 if name=="CONCH" else 1024) or not torch.isfinite(x).all():
            raise ValueError("Invalid embedding")
        if torch.allclose(x[0],x[1]) or not (x.norm(dim=1)>0).all():
            raise ValueError("Degenerate outputs")
        torch.testing.assert_close(run(batch),x)
    report=dict(model=name, image_ids=ids, partition="train", shape=list(x.shape),
                repeated=True, finite=True, norms=x.norm(dim=1).tolist(),
                verified_sha256=None if dry else WEIGHTS[name][1],dry_run=dry)
    print(report,flush=True)
    if not dry:
        (STORE/name/"sample_test.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    sys.path.insert(0,str(STORE/"packages"))
    os.environ["HF_HUB_OFFLINE"]="1"
    name=sys.argv[1]
    if "--wait" in sys.argv:
        deadline=time.monotonic()+48*3600
        while any(not (STORE/name/str(i)).exists() for i in range(0,WEIGHTS[name][0],SIZE)):
            if time.monotonic()>deadline:
                raise TimeoutError("Rerun after the download completes")
            time.sleep(20)
    test(name,"--dry" in sys.argv)
