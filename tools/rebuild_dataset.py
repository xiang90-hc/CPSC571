"""Regenerate the final report's images entirely offline from the 144 original JPEGs.

The model input hashes in the original three task manifests and the three-object
confirmation manifest are the acceptance criteria. No Torch or GPU is used.
"""
from __future__ import annotations
from pathlib import Path
import argparse
import csv
import json
import sys
import tempfile

from inputs import (BASE, PHOTO, REF, GROUPS, Rebuild, paths, tasks, require,
                    save_json, verified, write)
from run_control import design, csv_bytes


def check_sources():
    raw = BASE/"datasets"
    with (raw/"sources.csv").open(newline="",encoding="utf-8") as f:
        items = list(csv.DictReader(f))
    require(len(items)==len({r['sha256'] for r in items})==144,"Expected 44 COCO and 100 What'sUp sources")
    for x in items:
        require(verified(raw/x["file"],x["sha256"]) is not None, "Missing JPEG "+x["file"])
    return raw


def render_control(builder, out):
    # Current scorer uses the frozen RGB scenes directly. Redraw them from the
    # frozen COCO objects to check both the scenes and the geometric masks.
    sys.path.insert(0,str(BASE/"original/control"))
    from endpoint import stimuli as s
    coco = builder.raw/"coco"
    original = REF/"control"
    meta = json.loads((original/"manifest.json").read_bytes())
    registry = json.loads((original/"frozen_confirm.json").read_bytes())
    require(verified(coco/"annotations/instances_val2017.json",registry["registry_sha256"]) is not None,
            "Incorrect annotation file")
    annotations,images = builder.annotations()
    objects = {}
    for gid,group in meta["groups"].items():
        sprites = {}
        for slot,record in group["source_objects"].items():
            ann=annotations[record["annotation_id"]]
            require(s.sha(s.canonical(ann)) == record["annotation_sha256"], "Bad polygon for "+gid)
            require(images[record["image_id"]]["file_name"]==Path(record["source_image"]).name,"Bad COCO identity")
            crop=builder.crop(record["annotation_id"],record["image_id"],record["source_sha256"])
            sprite=builder.data._resize_object(crop,s.SPRITE_SIZE)
            require(s.sha(sprite.tobytes())==record["sprite_sha256"] and
                    s.sha(sprite.getchannel("A").tobytes())==record["alpha_sha256"], "Bad sprite for "+gid)
            sprites[slot]=sprite
        objects[gid]=s.Assets(sprites,group["source_objects"])
    drawn = {}
    for pair in design():
        for t in pair:
            if t["image"] in drawn:
                continue
            gid=t["triplet_id"]
            image,mask=s.render_scene(t,objects[gid],out/"groups"/gid)
            for target,k in ((image,"image"),(mask,"mask")):
                require(target==out/t[k] and verified(target,t[k+"_sha256"]) is not None,
                        "Incorrect scene or mask: "+t[k])
            drawn[t["image"]]=t["image_sha256"]
    require(len(drawn)==72,"Incomplete three-object control")
    return drawn


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--output",type=Path,default=BASE/"runs/rebuilt_inputs")
    out=arg.parse_args().output.expanduser().resolve()
    require(out!=BASE and not any(out.is_relative_to(BASE/d)
            for d in ("reference","verified","datasets","original","tools","report")), "Use a separate output path")
    builder=Rebuild(check_sources(),False)
    checked=[]
    for g in GROUPS:
        group_n=0
        for t in tasks(g):
            with tempfile.TemporaryDirectory() as td:
                tmp=Path(td)
                (builder.photo_task if g==PHOTO else builder.coco_task)(g,t,tmp)
                for rel,h in paths(g,t):
                    image=tmp/"sequences"/t["id"]/rel.name
                    data=verified(image,h)
                    require(data is not None,f"Missing {image}")
                    dest=out/"suite/experiments"/rel
                    write(dest,data)
                    if g!=PHOTO:
                        for role in ("a","b"):
                            mask=image.with_name(image.name.replace("frame_",f"mask_{role}_"))
                            write(dest.parent/mask.name,mask.read_bytes())
                    checked.append(dict(group=g,path=dest.relative_to(out).as_posix(),sha256=h))
                    group_n+=1
        print(g,group_n,"verified frames",flush=True)
    scenes=render_control(builder,out/"control")
    checked.extend(dict(group="control",path="control/"+p,sha256=h) for p,h in sorted(scenes.items()))
    require(len(checked)==532,"Incomplete rendering")
    write(out/"images.csv",csv_bytes(checked))
    save_json(out/"validation.json",dict(source_jpegs=144,model_input_paths=len(checked),
              distinct_inputs=len(set(r["sha256"] for r in checked)),control_masks=len(scenes)))
    print("Control: 72 images and masks verified. All 532 inputs match their original SHA-256 values.")


if __name__=="__main__":
    main()
