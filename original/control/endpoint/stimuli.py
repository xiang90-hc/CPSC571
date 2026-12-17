"""Fixed, independently scored COCO scenes. All execution inputs come from the frozen project."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import uuid

CANVAS = 448
SPRITE_SIZE = 120
BACKGROUND = (192, 192, 192)
ROLES = ("apple", "cup", "bottle")
DEV_IDS = {"apple": 1047723, "cup": 670367, "bottle": 79735}
REVISION = "66285546d2b821cf421d4f5eb2576359d3770cd3"
MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
SUITE = "final-suite-20261103T202613Z-dev-3506435"
CONFIG_HASH = "a8574e1a9a7c65c2d89fcb52bd86c78184073a9280b69595e006dfb1dcac4411"
TASKS_HASH = "14ce00883b6451f39b1a394cc6414e694091d9ad58f290258157a43ee482643b"
SOURCE_SHA = {
    "__init__.py": "c1bd607e3ae8157deaeb251ef7032cf2b40657b72de78f5c7a32beceaf7092a2",
    "model.py": "723dcbe086260fd620f31b639b9f31db9157238957f577d5b56eeabb529fa0c1",
    "data.py": "972c7327f74f367aa15f335102e73f2f54ac2a29eed02c22bd68d9a469b86036",
    "download.py": "aa95f8e8f90b76533c4377cc744a2d0555a83d39384208598db3509eded99e60",
}
GRID_SIZE = 16
TIE = 0.001


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def atomic_bytes(path, raw):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with tmp.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def checked_name(value):
    require(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_+-][A-Za-z0-9_+-]{0,190}", value),
            "Unexpected scene_id or trial_id")
    return value


def frozen_setup(project, dev):
    project, dev = Path(project).resolve(), Path(dev).resolve()
    suite = project / "work" / "runs" / SUITE
    require(dev == (suite / "experiments/dev_dense_ig").resolve(), "Frozen development input root does not match")
    config_raw = (dev / "config.json").read_bytes()
    tasks_raw = (dev / "tasks.jsonl").read_bytes()
    require(sha(config_raw) == CONFIG_HASH and sha(tasks_raw) == TASKS_HASH, "Frozen dev inputs changed")
    config = json.loads(config_raw)
    tasks = [json.loads(line) for line in tasks_raw.splitlines() if line.strip()]
    require(len(tasks) == 5 and all(t["split"] == "dev" for t in tasks), "Frozen development manifest changed")
    source = (suite / "source").resolve()
    for name, digest in SOURCE_SHA.items():
        require(sha((source / "spatial_ig" / name).read_bytes()) == digest, f"Frozen source changed: {name}")
    package = sys.modules.get("spatial_ig")
    if package is not None:
        require(Path(package.__file__).resolve().parent == source / "spatial_ig", "Unexpected loaded spatial_ig source")
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    sys.dont_write_bytecode = True
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      HF_HUB_DISABLE_TELEMETRY="1", PYTHONDONTWRITEBYTECODE="1")
    return config, tasks


@dataclass
class Assets:
    sprites: dict
    provenance: dict


def source_records(fixed_ids, tasks):
    require(set(fixed_ids) == set(ROLES), "A frozen triple must contain three canonical roles")
    if all(type(v) is int for v in fixed_ids.values()):
        require(fixed_ids == DEV_IDS, "Development triple differs from the preregistered cutout IDs")
        records = {}
        for task in tasks:
            for suffix in ("a", "b"):
                role = task["object_" + suffix]
                item = task["source"][suffix]
                if role in fixed_ids and item["annotation_id"] == fixed_ids[role]:
                    record = dict(item, name=role)
                    require(records.setdefault(role, record) == record, f"Inconsistent development asset {role}")
        require(set(records) == set(ROLES), "Incomplete frozen development assets")
    else:
        require(all(isinstance(v, dict) for v in fixed_ids.values()), "Confirmation metadata missing")
        records = fixed_ids
    require(len({v["name"] for v in records.values()}) == 3, "Triplet object names must be distinct")
    require(len({v["annotation_id"] for v in records.values()}) == 3, "Triplet cutouts must be distinct")
    return records


def load_assets(project, dev, fixed_ids=None):
    config, tasks = frozen_setup(project, dev)
    from spatial_ig import data
    from PIL import Image
    records = source_records(DEV_IDS if fixed_ids is None else fixed_ids, tasks)
    coco = dict(config["data"]["coco"], download=False)
    coco_root = Path(coco["root"])
    annotation_file = coco_root / "annotations/instances_val2017.json"
    document = json.loads(annotation_file.read_bytes())
    ids = {int(v["annotation_id"]) for v in records.values()}
    image_ids = {int(v["image_id"]) for v in records.values()}
    annotations = {a["id"]: a for a in document["annotations"] if a["id"] in ids}
    images = {i["id"]: i for i in document["images"] if i["id"] in image_ids}
    categories = {c["id"]: c["name"] for c in document["categories"]}
    del document
    sprites, provenance = {}, {}
    for role, record in records.items():
        ann = annotations[int(record["annotation_id"])]
        image = images[int(record["image_id"])]
        require(ann["image_id"] == image["id"] and categories[ann["category_id"]] == record["name"],
                f"COCO identity differs for {role}")
        source_path = coco_root / "val2017" / image["file_name"]
        require(source_path.resolve() == Path(record["source_image"]).resolve(), "Frozen source path differs")
        jpg_hash = sha(source_path.read_bytes())
        require(jpg_hash == record["source_sha256"], f"COCO source bytes changed: {source_path}")
        annotation_hash = sha(canonical(ann))
        if "annotation_sha256" in record:
            require(record["annotation_sha256"] == annotation_hash,
                    f"Frozen annotation/mask changed for {role}")
        raw, loaded_path = data._object_crop(ann, image, coco)
        require(source_path.resolve() == loaded_path.resolve(), "Unexpected COCO renderer input")
        sprite = data._resize_object(raw, SPRITE_SIZE)
        require(sprite.mode == "RGBA" and max(sprite.size) == SPRITE_SIZE and sprite.getchannel("A").getbbox(),
                "COCO cutout has invalid alpha or size")
        sprites[role] = sprite
        provenance[role] = dict(name=record["name"], annotation_id=ann["id"], image_id=image["id"],
                                source_image=str(source_path), source_sha256=jpg_hash,
                                annotation_sha256=annotation_hash, sprite_sha256=sha(sprite.tobytes()),
                                alpha_sha256=sha(sprite.getchannel("A").tobytes()), sprite_size=list(sprite.size))
    if fixed_ids is None or fixed_ids == DEV_IDS:
        # Confirm that these masks/crops reconstruct the exact displayed pixels in the frozen endpoint.
        for name in ("cup", "bottle"):
            task = next(t for t in tasks if t["object_a"] == "apple" and t["object_b"] == name and t["movement"] == "a_move")
            layers = [data._place_layer(sprites[role], task["centers_"+k][0], CANVAS)
                      for role, k in ((name, "b"), ("apple", "a"))]
            canvas = Image.new("RGBA", (CANVAS, CANVAS), BACKGROUND+(255,))
            for layer in layers:
                canvas = Image.alpha_composite(canvas, layer)
            old_path = Path(task["frames"][0])
            expected = task["frame_hashes"][str(old_path)]
            if old_path.is_file():
                raw = old_path.read_bytes()
                require(sha(raw) == expected, "Historical endpoint hash mismatch")
                with Image.open(io.BytesIO(raw)) as img:
                    require(img.convert("RGB").tobytes() == canvas.convert("RGB").tobytes(),
                            "Rebuilt sprites differ from the historical pixels")
            else:
                buf = io.BytesIO()
                canvas.convert("RGB").save(buf, format="PNG")
                require(sha(buf.getvalue()) == expected, "Rebuilt historical endpoint differs")
    return Assets(sprites, provenance)


def geometry(row, assets):
    require(int(row["canvas_width_px"]) == CANVAS and int(row["canvas_height_px"]) == CANVAS, "Invalid stimulus size")
    target, upper, lower = [row[k] for k in ("target", "baseline_upper_object", "baseline_lower_object")]
    require(target == "apple" and set((upper, lower)) == {"cup","bottle"}, "Unexpected role layout")
    positions = {target: (224, 224), upper: (84, 168), lower: (364, 280)}
    mover, direction, distance = row["mover"], row["direction"], int(row["displacement_px"])
    if mover == "none":
        require(direction == "none" and distance == 0, "Malformed baseline scene")
    else:
        require(mover in positions and direction in ("up", "down") and distance in (28, 42, 56, 70, 84),
                "Unexpected mover, direction or displacement")
        if mover == target:
            require(distance == 84, "Unexpected target-only control displacement")
        x, y = positions[mover]
        positions[mover] = (x, y + (1 if direction == "down" else -1)*distance)
    for role in ROLES:
        require(positions[role] == (int(row[role+"_center_x_px"]), int(row[role+"_center_y_px"])),
                "Manifest centers do not match fixed movement")
        require(int(row[role+"_cutout_id"]) == assets.provenance[role]["annotation_id"], "Cutout ID mismatch")
    return (target,upper,lower), positions


def _encode_image(im):
    buffer = io.BytesIO()
    im.save(buffer, format="PNG")
    return buffer.getvalue()


def _commit_scene_file(path, data):
    if not path.exists():
        atomic_bytes(path, data)
    else:
        require(path.read_bytes() == data, "Cached render differs for scene: "+str(path))


def render_scene(trial, assets, directory):
    from PIL import Image, ImageChops
    directory = Path(directory)
    scene = checked_name(trial["scene_id"])
    ordered_roles, pos = geometry(trial, assets)
    canvas = Image.new("RGBA", (CANVAS,CANVAS), BACKGROUND+(255,))
    visible = Image.new("L",(CANVAS,CANVAS),0)
    channels = []
    for role in ordered_roles:
        sprite = assets.sprites[role]
        center = pos[role]
        x, y = round(center[0]-sprite.width/2), round(center[1]-sprite.height/2)
        require(x >= 0 and y >= 0 and x+sprite.width <= CANVAS and y+sprite.height <= CANVAS, "Clipped sprite")
        mask = Image.new("L",canvas.size,0)
        mask.paste(sprite.getchannel("A"),(x,y))
        require(mask.getbbox(), f"Empty visible mask: {role}")
        require(ImageChops.darker(visible, mask).getbbox() is None, "Overlapping cutouts")
        visible = ImageChops.lighter(visible, mask)
        channels.append(mask)
        canvas.alpha_composite(sprite,(x,y))
    image_path = directory / "images" / (scene+".png")
    mask_path = directory / "masks" / (scene+".png")
    _commit_scene_file(image_path, _encode_image(canvas.convert("RGB")))
    _commit_scene_file(mask_path, _encode_image(Image.merge("RGB",channels)))
    return image_path, mask_path


def region_fractions(mask_path, grid_size=GRID_SIZE):
    import numpy as np
    from PIL import Image
    with Image.open(mask_path) as im:
        require(im.size == (CANVAS,CANVAS) and im.mode == "RGB", "Unexpected alpha-region mask")
        channels = np.asarray(im, dtype=np.float64)/255
    require(grid_size > 0 and CANVAS % grid_size == 0 and not (channels.sum(-1) > 1+1e-12).any(),
            "Incompatible token grid or overlapping alpha")
    tile = CANVAS//grid_size
    rgb = channels.reshape(grid_size,tile,grid_size,tile,3).mean(axis=(1,3)).reshape(-1,3)
    return np.column_stack((rgb, 1-rgb.sum(axis=1)))


def make_scorer(project, dev):
    config, _ = frozen_setup(project,dev)
    import torch
    from spatial_ig.model import QwenScorer
    model = config["model"]
    snapshot = Path(model["snapshot_path"])
    require(model["model_id"] == MODEL_ID and model["revision"] == REVISION and snapshot.is_dir()
            and snapshot.name == REVISION and model["dtype"] == "float32", "Frozen Qwen snapshot changed")
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "This experiment needs one visible Slurm GPU")
    torch.set_num_threads(2)
    torch.manual_seed(42)
    scorer = QwenScorer({**model, "model_id":str(snapshot), "answer_positive":"above", "answer_negative":"below",
                         "local_files_only":True})
    scorer.endpoint_snapshot_config_sha256 = sha((snapshot/"config.json").read_bytes())
    return scorer


def native_row(image, question, scorer):
    import torch
    # The frozen prepare_prompt tests both boundary continuations and the 1-image token/grid count.
    context = scorer.prepare_prompt(image, question)
    require("pixel_values" in context.inputs and "image_grid_thw" in context.inputs, "Missing native pixel input")
    above, below = map(int, scorer.answer_ids)
    tok = scorer.processor.tokenizer
    with torch.inference_mode(), scorer._attention_context():
        output = scorer.model(**context.inputs, use_cache=False, return_dict=True, logits_to_keep=1)
        logits = output.logits[0, -1].float()
        require(logits.device.type == "cuda" and bool(torch.isfinite(logits).all()), "Nonfinite or non-CUDA logits")
        a, b = logits[[above,below]].cpu().tolist()
        probs = torch.softmax(logits, dim=-1)
        top = int(logits.argmax().item())
        pair_p = float(probs[[above, below]].sum().item())
        top_p = float(probs[top].item())
    margin = float(a-b)
    word = "above" if margin>0 else "below" if margin<0 else "tie"
    return dict(logit_above=a, logit_below=b, margin=margin,
                prediction="undecided" if abs(margin)<=TIE else word, raw_choice=word,
                above_id=above, below_id=below, pair_probability=pair_p, vocab_top_id=top,
                vocab_top_token=tok.convert_ids_to_tokens(top), vocab_top_text=tok.decode([top],skip_special_tokens=False),
                vocab_top_probability=top_p, leading_space_above_ids=tok.encode(" above",add_special_tokens=False),
                leading_space_below_ids=tok.encode(" below",add_special_tokens=False),
                answer_position="first assistant token at last prompt position", prompt_length=int(context.inputs["input_ids"].shape[1]))


def check_question(trial, assets):
    target, referent = trial["target"],trial["referent"]
    require(referent in ("cup","bottle") and referent != target,"Invalid referent")
    order = trial["answer_order"]
    require(order in ("above_below","below_above"),"Invalid option order")
    name = lambda role: assets.provenance[role]["name"]
    question = f"Where is the {name(target)} relative to the {name(referent)}? Answer with one word: " + order.replace("_"," or ") + "."
    require(trial["prompt"] == question, "Frozen prompt disagrees with identities/answer order")
    delta = int(trial[target+"_center_y_px"]) - int(trial[referent+"_center_y_px"])
    expected = "above" if delta < 0 else "below" if delta > 0 else "aligned"
    require(expected == trial["correct_word"] and int(trial["has_binary_truth"]) == int(delta != 0), "Frozen truth disagrees with centers")


def run_behavior(trials, assets, scorer, directory):
    directory = Path(directory)
    trials = list(trials)
    require(len({r["trial_id"] for r in trials}) == len(trials), "Duplicate trial id")
    model = scorer.metadata()
    model.pop("injection",None)
    source_key = sha(canonical(dict(model=model, source=SOURCE_SHA, assets=assets.provenance,
                                    module=sha(Path(__file__).read_bytes()), config=getattr(scorer,"endpoint_snapshot_config_sha256",None))))
    rows, scenes = [], {}
    for trial in trials:
        key = checked_name(trial["trial_id"])
        scene = checked_name(trial["scene_id"])
        order, positions = geometry(trial,assets)
        check_question(trial,assets)
        layout_signature = (order, positions)
        if scene not in scenes:
            image, mask = render_scene(trial,assets,directory)
            scenes[scene] = (layout_signature,image,mask,sha(image.read_bytes()),sha(mask.read_bytes()))
        expected,image,mask,image_hash,mask_hash = scenes[scene]
        require(expected == layout_signature,"One scene ID identifies two different layouts")
        signature = sha(canonical([trial,source_key,image_hash,mask_hash]))
        file = directory / "score_cache" / (key+".json")
        if file.is_file():
            stored = json.loads(file.read_bytes())
            require(stored["signature"] == signature and sha(canonical(stored["output"])) == stored["output_sha256"],
                    f"Checkpoint damaged or incompatible: {key}")
            output = stored["output"]
        else:
            output = native_row(image,trial["prompt"],scorer)
            atomic_bytes(file,canonical(dict(signature=signature,output=output,output_sha256=sha(canonical(output)))))
        require(math.isfinite(output["margin"]) and output["margin"] == output["logit_above"]-output["logit_below"],
                "Invalid score checkpoint")
        rows.append({**trial,**output,"image":image.relative_to(directory).as_posix(),
                     "mask":mask.relative_to(directory).as_posix(), "image_sha256":image_hash,
                     "mask_sha256":mask_hash, "object_names":{r:assets.provenance[r]["name"] for r in ROLES}})
    return rows


def attribution_frames(trials, assets, directory, layout, mover, direction, grid_size=GRID_SIZE):
    rows = [r for r in trials if r["layout"] == layout]
    result = []
    for d in (0,28,42,56,70,84):
        batch = [r for r in rows if int(r["displacement_px"]) == d and
                 (d == 0 and r["mover"] == "none" or r["mover"] == mover and r["direction"] == direction)]
        require(len(batch) == 4 and len({r["scene_id"] for r in batch}) == 1, "Incomplete attribution trajectory")
        first = batch[0]
        image, mask = render_scene(first,assets,directory)
        questions = {order:{} for order in ("above_below","below_above")}
        for r in batch:
            check_question(r,assets)
            questions[r["answer_order"]][r["referent"]] = r["prompt"]
        require(all(set(q) == {first["baseline_upper_object"],first["baseline_lower_object"]} for q in questions.values()), "Missing reciprocal option control")
        result.append(dict(scene_id=first["scene_id"],layout=layout,target=first["target"],
                           image=image.resolve(), mask=mask.resolve(), image_sha256=sha(image.read_bytes()),
                           region_fractions=region_fractions(mask,grid_size),questions=questions,
                           displacement_px=d))
    return result
