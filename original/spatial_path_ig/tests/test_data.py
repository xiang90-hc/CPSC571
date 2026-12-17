import io
import json
from pathlib import Path
import tarfile

import numpy as np
from PIL import Image
import pytest

from spatial_ig.data import (generate_shapes, generate_coco, prepare_whatsup,
                             parse_whatsup_annotations, select_pairs, _sequence)
from spatial_ig.download import safe_extract_tar


def read_manifest(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def test_shapes_motion_labels_masks_and_canvas(tmp_path):
    cfg = {"size": 112, "frames": 3, "smoke_sequences": 3}
    manifest = generate_shapes(cfg, tmp_path)
    records = read_manifest(manifest)
    assert [x["movement"] for x in records] == ["a_move", "b_move", "both_move"]
    assert records[0]["labels_ab"] == ["left", None, "right"]
    assert records[1]["labels_ab"] == ["right", None, "left"]
    assert records[2]["labels_ab"] == ["left"] * 3
    for record in records:
        assert record["dataset"] == "shapes"
        assert record["split"] == "smoke"
        for key in ("frames", "masks_a", "masks_b"):
            for name in record[key]:
                with Image.open(tmp_path / name) as image:
                    assert image.size == (112, 112)
        for index in range(3):
            a = np.asarray(Image.open(tmp_path / record["masks_a"][index]), dtype=float)
            b = np.asarray(Image.open(tmp_path / record["masks_b"][index]), dtype=float)
            assert np.max(a + b) <= 255 + 1  # B is occluded by A, not double counted.
            assert a.sum() > 0 and b.sum() > 0
            # Borders contain no object pixels; geometry cannot exploit clipping.
            assert not a[0].any() and not a[-1].any() and not a[:, 0].any() and not a[:, -1].any()
    ca = np.asarray(records[2]["centers_a"])
    cb = np.asarray(records[2]["centers_b"])
    np.testing.assert_allclose(ca - cb, np.repeat((ca - cb)[:1], 3, axis=0))


def test_shapes_reproducible_and_geometry_validation(tmp_path):
    first = generate_shapes({"size": 112, "frames": 3}, tmp_path / "a")
    second = generate_shapes({"size": 112, "frames": 3}, tmp_path / "b")
    assert first.read_bytes() == second.read_bytes()
    frame = read_manifest(first)[0]["frames"][0]
    assert (first.parent / frame).read_bytes() == (second.parent / frame).read_bytes()
    with pytest.raises(ValueError, match="clips"):
        generate_shapes({"travel": 200}, tmp_path / "bad")
    with pytest.raises(ValueError, match="multiple of 28"):
        generate_shapes({"size": 100}, tmp_path / "bad2")


def test_explicit_horizontal_relation_preserves_existing_output(tmp_path):
    config = {"size": 112, "frames": 3, "smoke_sequences": 3}
    default = generate_shapes(config, tmp_path / "default")
    explicit = generate_shapes({**config, "relation": "left_right"}, tmp_path / "explicit")
    assert default.read_bytes() == explicit.read_bytes()
    for record in read_manifest(default):
        for key in ("frames", "masks_a", "masks_b"):
            for name in record[key]:
                assert (default.parent / name).read_bytes() == (explicit.parent / name).read_bytes()


def test_vertical_shapes_labels_centers_and_distinct_paths(tmp_path):
    config = {"size": 112, "frames": 3, "smoke_sequences": 3}
    horizontal = read_manifest(generate_shapes(config, tmp_path))
    vertical = read_manifest(generate_shapes({**config, "relation": "above_below"}, tmp_path))
    assert vertical[0]["labels_ab"] == ["above", None, "below"]
    assert vertical[1]["labels_ab"] == ["below", None, "above"]
    assert vertical[2]["labels_ab"] == ["above"] * 3
    for old, new in zip(horizontal, vertical):
        assert new["relation"] == "above_below"
        assert new["id"] != old["id"]
        assert new["pair_id"] == old["pair_id"]
        assert set(new["frames"]).isdisjoint(old["frames"])
        for key in ("centers_a", "centers_b"):
            np.testing.assert_allclose(new[key], np.asarray(old[key])[:, ::-1])
        for name in old["frames"] + new["frames"]:
            assert (tmp_path / name).is_file()
        for name in new["masks_a"] + new["masks_b"]:
            mask = np.asarray(Image.open(tmp_path / name))
            assert mask.sum() > 0
            assert not mask[0].any() and not mask[-1].any()
            assert not mask[:, 0].any() and not mask[:, -1].any()
    ca, cb = np.asarray(vertical[2]["centers_a"]), np.asarray(vertical[2]["centers_b"])
    np.testing.assert_allclose(ca - cb, np.repeat((ca - cb)[:1], 3, axis=0))
    with pytest.raises(ValueError, match="data.relation"):
        generate_shapes({**config, "relation": "front_behind"}, tmp_path / "invalid")


@pytest.mark.parametrize("movement", ["a_move", "b_move", "both_move"])
def test_vertical_motion_keeps_object_orientation(tmp_path, movement):
    config = {"size": 112, "frames": 3}
    # A non-square sprite reveals an accidental image rotation or transpose.
    image_a = Image.new("RGBA", (60, 20), (255, 0, 0, 255))
    image_b = Image.new("RGBA", (20, 40), (0, 0, 255, 255))
    rows = []
    for relation in ("left_right", "above_below"):
        rows.append(_sequence({**config, "relation": relation}, tmp_path,
                              "shapes", "smoke", "pair", "wide", "tall",
                              image_a, image_b, movement))
    for record in rows:
        with Image.open(tmp_path / record["masks_a"][0]) as mask:
            left, top, right, bottom = mask.getbbox()
        assert right - left == 30
        assert bottom - top == 10


def test_pairs_cover_objects_and_are_reproducible():
    names = [f"object{i}" for i in range(8)]
    pairs = select_pairs(names, 10, 42)
    assert pairs == select_pairs(names, 10, 42)
    assert len(set(pairs)) == 10
    assert set(sum((list(x) for x in pairs[:4]), [])) == set(names)
    with pytest.raises(ValueError):
        select_pairs(names, 29, 42)


def test_real_coco_generation_count_and_split_integrity(tmp_path):
    pytest.importorskip("pycocotools")
    raw = tmp_path / "raw"
    images = raw / "val2017"
    images.mkdir(parents=True)
    names = [f"category{i}" for i in range(11)]
    document = {"categories": [], "images": [], "annotations": []}
    for i, name in enumerate(names, 1):
        filename = f"{i:012d}.jpg"
        Image.new("RGB", (100, 100), (i * 15, 120, 200)).save(images / filename)
        document["categories"].append({"id": i, "name": name})
        document["images"].append({"id": i, "width": 100, "height": 100, "file_name": filename})
        document["annotations"].append({"id": i, "image_id": i, "category_id": i, "area": 3600,
            "bbox": [20, 20, 60, 60], "segmentation": [[20, 20, 80, 20, 80, 80, 20, 80]], "iscrowd": 0})
    annotation = raw / "annotations/instances_val2017.json"
    annotation.parent.mkdir()
    annotation.write_text(json.dumps(document))
    cfg = {"size": 112, "frames": 3, "seed": 42, "coco": {"root": str(raw), "download": False,
        "dev_categories": names[:3], "test_categories": names[3:], "candidates_per_category": 1}}
    manifest = generate_coco(cfg, tmp_path / "generated")
    records = read_manifest(manifest)
    dev = [x for x in records if x["split"] == "dev"]
    test = [x for x in records if x["split"] == "test"]
    assert len(dev) == 5 and len(test) == 24
    assert len({r["pair_id"] for r in test}) == 10
    dev_objects = {r[key] for r in dev for key in ("object_a", "object_b")}
    test_objects = {r[key] for r in test for key in ("object_a", "object_b")}
    assert dev_objects.isdisjoint(test_objects)
    assert test_objects == set(names[3:])
    assert (manifest.parent / "candidate_contact_sheet.jpg").is_file()
    assert all(r["dataset"] == "coco" for r in records)


def whatsup_item(a, b, relation):
    return {"image_path": f"data/controlled_images/{a}_{relation}_of_{b}.jpeg",
            "caption_options": [f"A {a} to the {relation} of a {b}"]}


def test_whatsup_annotation_pairing_and_crosscheck(tmp_path):
    doc = [whatsup_item("cup", "mug", x) for x in ("left", "right")]
    doc += [whatsup_item("mug", "cup", x) for x in ("left", "right")]
    doc += [{"image_path": "unused", "caption_options": ["A cup on a table"]}]
    pairs = parse_whatsup_annotations(doc, "A", tmp_path, check_images=False)
    assert len(pairs) == 2
    assert pairs[0]["pair_id"] == pairs[1]["pair_id"]
    assert pairs[0]["id"] != pairs[1]["id"]
    bad = [dict(doc[0], image_path="data/controlled_images/cup_right_of_mug.jpeg"), doc[1]]
    with pytest.raises(ValueError, match="mismatch"):
        parse_whatsup_annotations(bad, "A", tmp_path, check_images=False)
    with pytest.raises(ValueError, match="Incomplete"):
        parse_whatsup_annotations(doc[:1], "A", tmp_path, check_images=False)


def test_whatsup_csv_import_keeps_aspect_and_explicit_labels(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    Image.new("RGB", (120, 60), (255, 0, 0)).save(source / "left.png")
    Image.new("RGB", (60, 120), (0, 255, 0)).save(source / "right.png")
    csv_path = source / "pairs.csv"
    csv_path.write_text("pair_id,object_a,object_b,left_image,right_image\npair1,cup,mug,left.png,right.png\n")
    cfg = {"size": 112, "whatsup": {"pairs_csv": str(csv_path), "max_pairs": 1}}
    manifest = prepare_whatsup(cfg, tmp_path / "generated")
    row = read_manifest(manifest)[0]
    assert row["labels_ab"] == ["left", "right"]
    assert row["dataset"] == "whatsup"
    im = np.asarray(Image.open(manifest.parent / row["frames"][0]))
    assert np.all(im[0] == 192) and np.all(im[56, 56] == (255, 0, 0))
    cfg["whatsup"]["max_pairs"] = 2
    with pytest.raises(ValueError, match="only 1"):
        prepare_whatsup(cfg, tmp_path / "missing")


def test_safe_archive_rejects_traversal(tmp_path):
    archive = tmp_path / "bad.tar.gz"
    with tarfile.open(archive, "w:gz") as container:
        info = tarfile.TarInfo("../escape.txt")
        info.size = 4
        container.addfile(info, io.BytesIO(b"evil"))
    with pytest.raises(ValueError, match="Unsafe"):
        safe_extract_tar(archive, tmp_path / "extract")
    assert not (tmp_path / "escape.txt").exists()


def test_missing_real_data_fails_instead_of_generating_shapes(tmp_path):
    with pytest.raises(FileNotFoundError):
        generate_coco({"coco": {"root": str(tmp_path), "download": False}}, tmp_path / "out")
    with pytest.raises(FileNotFoundError):
        prepare_whatsup({"whatsup": {"root": str(tmp_path), "download": False}}, tmp_path / "out2")
