"""Pack patch textures in evidence order. Keep the full-size originals for inspection."""
import json
from pathlib import Path
from PIL import Image
root=Path("frontend/public")
study=json.loads((root/"study/evidence.json").read_text())
projections=json.loads((root/"study/projection.json").read_text())
ids=[p["image_id"] for p in study["patches"]]
assert len(ids)==len(set(ids))==1200
assert all(model["ids"]==ids for model in projections.values())
grid=Image.new("RGB",(36*56,36*56))
for i,n in enumerate(ids):
    with Image.open(root/f"samples/{n}.png") as im:
        grid.paste(im.convert("RGB").resize((56,56),Image.Resampling.LANCZOS),(i%36*56,i//36*56))
for r in study["few"]:
    if r["seed"]==42 and r["k"]==4:
        assert [study["patches"][ids.index(n)]["label"] for n in r["support"]]==[0]*4+[1]*4
grid.save(root/"study/tiles.webp",quality=91)
print(len(ids),"matched tiles")
