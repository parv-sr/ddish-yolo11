"""Spatial attribution of apparent background false positives on frozen Experiment 18."""
import json
import random
import re
from collections import Counter, defaultdict

import numpy as np
import torch
from PIL import Image, ImageDraw

from experiments.experiment_14_full_patches.data import (
    CLASS_NAMES, category, decode_mask, resolve_filename, _box,
)
from experiments.experiment_14_full_patches.run import write_json
from experiments.experiment_16_p3_baseline.report import truth
from experiments.experiment_19_confidence_sweep.common import (
    arguments, setup, pixels, nms, prediction,
)
from experiments.experiment_20_spectral_probe.run import classify, KINDS

GROUPS = ("nucleus", "exclusion", "cluster")
COLORS = {"nucleus": "#36bc65", "exclusion": "#ffae00", "cluster": "#b35aff"}
SIGNAL_COLORS = ("#00e5ff", "#ff40a0", "#ffda00")


def region_group(name):
    mapped = category(name)
    if mapped == "nucleus":
        return "nucleus"
    if mapped == "omit":
        key = re.sub(r"[^a-z0-9]", "", name.lower())
        if key.startswith("exclude"):
            return "exclusion"
        if key.startswith("her2cluster"):
            return "cluster"
        raise ValueError(f"Unknown spatial category: {name}")
    return None


def polygon_contains(points, polygon):
    """Continuous even-odd ray test, including points on polygon edges."""
    p = np.asarray(polygon, dtype=float)
    if p.ndim != 1 or len(p) < 6 or len(p) % 2 or not np.isfinite(p).all():
        raise ValueError("Malformed COCO polygon")
    vertices = p.reshape(-1, 2)
    x, y = points.T
    inside = np.zeros(len(points), dtype=bool)
    boundary = inside.copy()
    for a, b in zip(vertices, np.roll(vertices, -1, axis=0)):
        dx, dy = b - a
        if dx == 0 and dy == 0:
            continue
        cross = (x-a[0])*dy - (y-a[1])*dx
        boundary |= ((np.abs(cross) <= 1e-8 * max(1., np.hypot(dx,dy)))
                     & (x >= min(a[0], b[0])-1e-8) & (x <= max(a[0], b[0])+1e-8)
                     & (y >= min(a[1], b[1])-1e-8) & (y <= max(a[1], b[1])+1e-8))
        if dy != 0:
            inside ^= ((a[1] > y) != (b[1] > y)) & (x < a[0] + (y-a[1])*dx/dy)
    return inside | boundary


def make_region(ann, name):
    group = region_group(name)
    if group is None:
        return None
    seg = ann.get("segmentation")
    if isinstance(seg, list) and len(seg):
        for polygon in seg:
            polygon_contains(np.empty((0,2)), polygon)
        return {"group": group, "name": name, "geometry": "polygon", "data": seg}
    if isinstance(seg, dict):
        return {"group": group, "name": name, "geometry": "rle_mask", "data": decode_mask(seg).astype(bool)}
    if seg is not None and not (isinstance(seg, list) and not seg):
        raise ValueError(f"Unsupported segmentation in annotation {ann['id']}")
    if group == "nucleus":
        raise ValueError("Nucleus segmentation required by baseline protocol")
    box, _ = _box(ann)
    return {"group": group, "name": name, "geometry": "bbox", "data": box}


def contains(points, region):
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    data = region["data"]
    if region["geometry"] == "polygon":
        result = np.zeros(len(points), bool)
        for polygon in data:
            result |= polygon_contains(points, polygon)
        return result
    if region["geometry"] == "rle_mask":
        # COCO RLE describes pixels rather than continuous polygons.
        xy = np.floor(points).astype(int)
        valid = ((xy >= 0) & (xy < 256)).all(axis=1)
        result = np.zeros(len(points), bool)
        result[valid] = data[xy[valid,1],xy[valid,0]]
        return result
    x,y,w,h = data
    return ((points[:,0] >= x) & (points[:,0] <= x+w)
            & (points[:,1] >= y) & (points[:,1] <= y+h))


def load_regions(root, records):
    """Resolve original COCO images using the baseline's filename policy."""
    by_path = {}
    audit = defaultdict(Counter)
    for subject in sorted({r["slide"] for r in records}):
        by_name = {r["path"].name:r["relative_path"] for r in records if r["slide"] == subject}
        coco = json.loads((root/subject/"initial_annotations"/"instances_default.json").read_bytes())
        names = {c["id"]:c["name"] for c in coco["categories"]}
        paths = {}
        for item in coco["images"]:
            name = item["file_name"].replace(chr(92),"/").rsplit("/",1)[-1]
            resolved = resolve_filename(name, by_name, subject)
            paths[item["id"]] = by_name[resolved]
            by_path[by_name[resolved]] = []
        for ann in coco["annotations"]:
            region = make_region(ann, names[ann["category_id"]])
            if region is not None:
                by_path[paths[ann["image_id"]]].append(region)
                audit[region["name"]][region["geometry"]] += 1
    if set(by_path) != {r["relative_path"] for r in records}:
        raise ValueError("Spatial annotation image mapping differs from baseline")
    return by_path, {name:dict(counts) for name,counts in sorted(audit.items())}


def memberships(points, regions):
    flags = np.zeros((len(points),len(GROUPS)), bool)
    subtypes = {}
    for region in regions:
        hit = contains(points, region)
        flags[:,GROUPS.index(region["group"])] |= hit
        subtypes.setdefault(region["name"], np.zeros(len(points),bool))
        subtypes[region["name"]] |= hit
    return flags, subtypes


def combo_name(bits):
    return "+".join(g for g,b in zip(GROUPS,bits) if b) or "outside_all"


COMBOS = tuple(combo_name([bool(i & (1<<j)) for j in range(3)]) for i in range(8))


class Attribution:
    def __init__(self):
        self.total = 0
        self.combos = Counter(dict.fromkeys(COMBOS,0))
        self.subtypes = Counter()

    def update(self, flags, subtypes):
        self.total += len(flags)
        self.combos.update(combo_name(bits) for bits in flags)
        for name, hit in subtypes.items():
            self.subtypes[name] += int(hit.sum())

    def summarize(self, categories):
        def row(n):
            return {"n":int(n), "fraction":float(n/self.total) if self.total else None}
        marginal = {g:row(sum(n for k,n in self.combos.items() if g in k.split("+"))) for g in GROUPS}
        marginal["outside_nucleus"] = row(self.total-marginal["nucleus"]["n"])
        marginal["outside_all"] = row(self.combos["outside_all"])
        assert sum(self.combos.values()) == self.total
        return {"total":self.total, "marginal":marginal,
                "exclusive_intersections":{k:row(n) for k,n in self.combos.items()},
                "raw_category_overlap":{k:row(self.subtypes[k]) for k in categories}}


def draw_regions(image, regions):
    # Draw larger regions first; no filling of polygon/box interiors.
    draw = ImageDraw.Draw(image)
    for group in GROUPS:
        for r in regions:
            if r["group"] != group:
                continue
            color = COLORS[group]
            if r["geometry"] == "polygon":
                for polygon in r["data"]:
                    xy = [(float(x)*3,float(y)*3) for x,y in zip(polygon[::2],polygon[1::2])]
                    draw.line(xy+[xy[0]],fill=color,width=2)
            elif r["geometry"] == "bbox":
                x,y,w,h = r["data"]
                draw.rectangle((x*3,y*3,(x+w)*3,(y+h)*3),outline=color,width=2)
            else:
                mask = r["data"]
                padded = np.pad(mask,1)
                interior = (padded[:-2,1:-1] & padded[2:,1:-1]
                            & padded[1:-1,:-2] & padded[1:-1,2:])
                edge = Image.fromarray(((mask & ~interior)*255).astype(np.uint8))
                edge = edge.resize(image.size,Image.Resampling.NEAREST)
                image.paste(color,(0,0),edge)


def overlay(record, regions, gt, labels, boxes, classes, kinds, flags, output):
    with Image.open(record["path"]) as source:
        raw = source.convert("RGB").resize((768,768),Image.Resampling.NEAREST)
    annotated = raw.copy()
    draw_regions(annotated, regions)
    draw = ImageDraw.Draw(annotated)
    for b,c in zip(gt,labels):
        x,y = (b[:2]+b[2:])*1.5
        draw.ellipse((x-3,y-3,x+3,y+3),fill=SIGNAL_COLORS[int(c)])
    attributed = annotated.copy()
    draw = ImageDraw.Draw(attributed)
    for b,c,k,bits in zip(boxes,classes,kinds,flags):
        if k != "BG_FP":
            continue
        x,y = (b[:2]+b[2:])*1.5
        draw.rectangle(tuple(float(v)*3 for v in b),outline=SIGNAL_COLORS[int(c)],width=2)
        draw.line((x-5,y,x+5,y),fill="white",width=2)
        draw.line((x,y-5,x,y+5),fill="white",width=2)
        tag = "".join(g[0].upper() for g,hit in zip(GROUPS,bits) if hit) or "O"
        draw.text((x+4,y+4),tag,fill="white",stroke_width=1,stroke_fill="black")
    canvas = Image.new("RGB",(2304,832),"white")
    header = ImageDraw.Draw(canvas)
    titles = ("Original", "GT signals and regions", "Apparent background FPs (+ centre)")
    for i,(im,title) in enumerate(zip((raw,annotated,attributed),titles)):
        canvas.paste(im,(i*768,64))
        header.text((i*768+8,6),title,fill="black")
        header.text((i*768+8,23),"Regions: green nucleus | orange exclusion | purple cluster",fill="black")
        header.text((i*768+8,40),"Signals: cyan HER2 | pink Chr17 | yellow Fusion; N=nucleus E=exclusion C=cluster O=outside all",fill="black")
    canvas.save(output)


@torch.inference_mode()
def evaluate(model, records, root, device, split, gallery=None):
    regions_by_path, audit = load_regions(root, records)
    categories = sorted(audit)
    # TP is a spatial reference group, not a biological eligibility label.
    acc = {kind:{cls:Attribution() for cls in (*CLASS_NAMES,"all")}
           for kind in ("BG_FP","TP")}
    errors = {cls:Counter(dict.fromkeys(KINDS,0)) for cls in CLASS_NAMES}
    availability = Counter(dict.fromkeys(GROUPS,0))
    indices = random.Random(42).sample(range(len(records)),5) if gallery is not None else []
    chosen = {i:n+1 for n,i in enumerate(indices)}
    for i,record in enumerate(records):
        regions = regions_by_path[record["relative_path"]]
        availability.update({r["group"] for r in regions})
        boxes,scores,classes = prediction(nms(model(pixels(record,device))["signals"][0]))
        keep = scores >= .25
        boxes,classes = boxes[keep],classes[keep]
        gt,labels = truth(record)
        kinds = classify(boxes,classes,gt,labels)
        points = (boxes[:,:2]+boxes[:,2:])/2
        flags,subtypes = memberships(points,regions)
        for ci,cls in enumerate(CLASS_NAMES):
            errors[cls].update(kinds[classes==ci].tolist())
        for kind,groups in acc.items():
            for ci,cls in enumerate(CLASS_NAMES):
                pick = (kinds==kind)&(classes==ci)
                groups[cls].update(flags[pick],{k:v[pick] for k,v in subtypes.items()})
            pick = kinds==kind
            groups["all"].update(flags[pick],{k:v[pick] for k,v in subtypes.items()})
        if i in chosen:
            overlay(record,regions,gt,labels,boxes,classes,kinds,flags,gallery/f"{chosen[i]:02d}.png")
        if (i+1)%30==0 or i+1==len(records):
            print(f"{split}: {i+1}/{len(records)}",flush=True)
    result = {"region_annotation_geometry":audit, "images_with_region_group":dict(availability),
              "error_decomposition":{cls:dict(v) for cls,v in errors.items()},
              "attribution":{kind:{cls:a.summarize(categories) for cls,a in groups.items()}
                             for kind,groups in acc.items()},
              "overlay_images":[records[i]["relative_path"] for i in indices]}
    for cls,row in result["attribution"]["BG_FP"].items():
        print(f"{split} {cls}: BG_FP={row['total']} | "+
              " | ".join(f"{k}={v['n']} ({100*v['fraction']:.2f}%)" if v["fraction"] is not None
                         else f"{k}=0 (n/a)" for k,v in row["marginal"].items()),flush=True)
    print(f"{split} region availability: {dict(availability)}",flush=True)
    return result


def main(argv=None):
    args = arguments(__doc__, "runs/experiment_21_spatial_attribution", argv)
    model,splits,device,meta = setup(args)
    valid = evaluate(model,splits["valid"],args.dataset_root,device,"Validation")
    args.run_root.mkdir(parents=True,exist_ok=True)
    gallery = args.run_root/"overlays"
    gallery.mkdir()
    test = evaluate(model,splits["test"],args.dataset_root,device,"Test",gallery)
    write_json(args.run_root/"metrics.json",{**meta,"experiment":21,"confidence":.25,
        "matching":"Experiment 20 error labels; BG_FP centre >5px from every annotated three-class signal",
        "geometry":"continuous polygon union including boundary; RLE floor-index pixel; clipped COCO bbox inclusive boundary if no segmentation",
        "denominators":"per split, predicted class, and error kind; all pools classes; marginal overlaps not mutually exclusive; eight exclusive combinations partition predictions",
        "caveat":"Regions refer only to available annotations; outside annotated nuclei is not necessarily extranuclear. Exclusion/cluster overlap does not prove biological eligibility. Annotation coverage can differ by subject.",
        "validation":valid,"test":test})
    print(f"Saved {args.run_root/'metrics.json'}",flush=True)


if __name__ == "__main__":
    main()
