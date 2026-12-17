# Preparing and selecting data

The formal experiments use **COCO val2017 segmentation instances** and **real photographs from What'sUp**. The smoke test uses a red circle and a blue square. The output carries the labels `dataset=shapes, split=smoke`. Exclude those tests from research conclusions.

## Automatic preparation

The preparation job downloads the COCO annotation ZIP (about 241 MB), extracts only `instances_val2017.json` and downloads a small number of val2017 JPEGs containing candidate objects. The full COCO image archive is unnecessary. For What'sUp, the job uses the Google Drive file IDs in the authors' official loader to download the Controlled-A and Controlled-B annotations and image archives. It extracts the archives safely before reading them.

The default COCO development categories are `apple, bottle, cup`. The test categories are `banana, bowl, clock, scissors, teddy bear, vase, backpack, remote`. The procedure selects one instance per category. The development and test splits have disjoint categories, instances and selected source photographs. Candidates must be individual objects with segmentation data and must meet thresholds for area, distance from the image border and mask area relative to the bounding box. The filter excludes crowd annotations.

The 11 selections in `configs/coco_selection.json` were checked individually against real COCO candidate thumbnails when the original project was packaged. Visual recognizability determined which instances to keep. For example, automatic area ranking chose an apple-shaped clock as its first apple and a device resembling a recorder as its first remote. Both were replaced. The default selection used no model scores. **Visual review cannot rule out occlusion or semantic ambiguity.** Inspect the generated `candidate_contact_sheet.jpg`. Set `selection_json: null` to select candidates automatically in descending order of mask area.

The development set has two pairs with separate movements of A and B plus one joint translation, giving five sequences. The test set has ten pairs with separate movements of A and B plus four joint translations, giving 24 sequences. Pair selection covers all objects before adding other combinations. A always occupies the top layer. The manifest records which object moves in each sequence and the center coordinates. Joint translation keeps the relative displacement exactly constant.

Each sequence defaults to nine frames at 448 × 448. The settings `object_size=120`, `travel=150` and `vertical_offset=25` are **reference values for a 448-pixel canvas**. Geometry scales proportionally with `data.size`. When the centers coincide along the evaluated axis, the left/right label is `null`. These frames contribute to the path integral and are excluded from answer accuracy. The saved masks cover only visible pixels. B's mask excludes areas hidden by A.

## Data settings in YAML

```yaml
data:
  size: 448
  frames: 9
  seed: 42
  object_size: 120
  travel: 150
  vertical_offset: 25
  background: [192, 192, 192]
  coco:
    enabled: true
    root: data/raw/coco
    download: true
    min_area: 5000
    border_margin: 4
    min_fill_ratio: 0.20
    candidates_per_category: 3
    dev_categories: [apple, bottle, cup]
    test_categories: [banana, bowl, clock, scissors, teddy bear, vase, backpack, remote]
    dev_pairs: 2
    test_pairs: 10
    dev_controls: 1
    test_controls: 4
    selection_json: configs/coco_selection.json
  whatsup:
    enabled: true
    root: data/raw/whatsup
    subsets: [A, B]
    max_pairs: 50
    download: true
    pairs_csv: null
```

You can move the download directory to your project storage. To reuse an existing COCO dataset, set `coco.annotations` to the JSON path and `coco.images` to the val2017 image directory, then set `download: false`. Missing files raise an error. The program never substitutes simulated data.

## Reviewing and replacing candidates

The generated directory contains `candidate_contact_sheet.jpg`, `candidates.json`, `selection.json` and `source_provenance.json`. You can run the entire procedure with the defaults. Review the selected cutouts before drawing conclusions for publication. **When changing development or test categories, first set `selection_json` to `null` or update the category mapping. Unknown categories in an old mapping raise an explicit error.** To replace instances, copy `selection.json` to a persistent configuration directory, edit the annotation IDs for the affected categories and point `data.coco.selection_json` to that file. It uses a simple mapping.

```json
{"apple": 123456, "bottle": 234567}
```

The IDs above illustrate the format only. Supply valid IDs from the contact sheet or COCO annotations. List only the categories you want to replace. The program rechecks the category, area, border clearance and uniqueness of the source photograph. Finish selection before examining test performance and retain the frozen `selection.json` and provenance records. Neither the default automatic ranking nor the random seed depends on model outputs.

## Pairing What'sUp photographs

According to the authors' README and loader, `caption_options[0]` is the correct description. The program accepts only the form `A {object_a} to the left/right of a {object_b}`. It extracts the objects and label from the caption and cross-checks the filename for `_left_of_` or `_right_of_`. It never infers object names from filenames. The analysis excludes on, under, front and behind relations.

A check of the official JSON files on 2026-10-30 found 412 images in Controlled-A with 103 complete left/right pairs and 408 images in Controlled-B with 102 complete pairs, for a total of 205. The code recomputes the actual count at runtime. It samples 50 complete pairs in advance using the configured seed. Image preprocessing preserves each aspect ratio and adds gray padding to reach 448 × 448. The order in every record is `[left, right]`.

Reversing the object order, as in cup relative to mug and mug relative to cup, may produce records with different IDs. Within each subset, these records share one unordered `pair_id` to keep the bootstrap clustering conservative. Role swaps and multiple movements of the same pair also share a cluster. Subsets A and B have separate clusters. The number of clusters can be smaller than the number of photographic pair records. Report the actual count from the summary.

Google Drive may throttle downloads. If the automatic download fails, preparation stops and lists the missing files. Completed downloads remain available. Use the Google Drive links in the [authors' repository README](https://github.com/amitakamath/whatsup_vlms#downloading-the-data) to download the missing files. Arrange them under `whatsup.root` as shown below and rerun preparation.

```text
controlled_images_dataset.json
controlled_clevr_dataset.json
controlled_images/...
controlled_clevr/...
```

The loader also accepts archives that retain the authors' `data/controlled_images` and `data/controlled_clevr` directory prefixes. Integrity checks verify the existence of each image. Rerunning preparation recovers an interrupted extraction.

## Importing existing photographs from CSV

Set `whatsup.pairs_csv` to a manually verified CSV file to skip Google Drive downloads. Relative paths resolve from the directory containing the CSV. Use the following format.

```csv
pair_id,object_a,object_b,left_image,right_image
cup_mug,cup,mug,images/cup_left.jpeg,images/cup_right.jpeg
```

In `left_image`, **object_a must be to the left of object_b**. In `right_image`, the relationship must be reversed. The program makes no assumptions beyond these explicit column labels. Set `max_pairs` no higher than the number of imported pairs. Duplicate IDs, missing images and incomplete pairs raise errors. Use the stated data sources for imported images. Only photographs from What'sUp qualify for results labeled What'sUp.

## Reproducibility and limitations

Generated image paths in the manifest are relative to its directory. The records retain original source paths, image and annotation SHA-256 hashes, selected annotation IDs and the seed. The original standalone code distribution excluded both the authors' photographs and COCO source images. The full reproduction archive separately includes the source images used in the final report. COCO annotations and source images have different terms of use. Copyright in individual images belongs to their respective creators. Consult the [COCO Terms of Use](https://cocodataset.org/#termsofuse). The What'sUp code repository lists an MIT license. Check the authors' data release for the terms governing photographs, which may differ, and cite the original paper.

Before the original release, data generation was checked using real COCO val2017 annotations and the 11 reviewed instances. The test used `configs/full.yaml` with only the local download cache directory changed. It produced five development sequences and 24 test sequences of nine frames each at 448 × 448, for 261 frames. Left/right movement reversed between the A-moving and B-moving sequences. Labels stayed constant during joint translation. All selected instances passed the `min_area=5000` filter. This checked data generation only. Occlusion varies as objects cross in intermediate frames, so intervening along the path does not hold every other visual property constant.

Different pairs reuse individual objects. Even a bootstrap clustered by object pair cannot eliminate all resulting dependencies. Given the small sample, interpret the intervals as estimates for the observed combinations. Generalization to arbitrary populations of objects remains uncertain.

## Original sources

- [COCO data downloads](https://cocodataset.org/#download)
- [COCO API](https://github.com/cocodataset/cocoapi)
- [What'sUp authors' repository](https://github.com/amitakamath/whatsup_vlms)
- [Authors' data loader](https://github.com/amitakamath/whatsup_vlms/blob/main/dataset_zoo/aro_datasets.py)
- [EMNLP 2023 paper](https://aclanthology.org/2023.emnlp-main.568/)
