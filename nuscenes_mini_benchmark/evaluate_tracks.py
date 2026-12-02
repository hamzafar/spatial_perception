
#!/usr/bin/env python3
"""
Custom 10-class HOTA / MOTA evaluation for AB3DMOT tracks on nuScenes.

BEVFusion prediction class IDs:
    0 car
    1 truck
    2 construction_vehicle
    3 bus
    4 trailer
    5 barrier
    6 motorcycle
    7 bicycle
    8 pedestrian
    9 traffic_cone

The official nuScenes tracking benchmark evaluates only 7 classes.
This script extends the evaluation to all 10 detection classes.

The 3 additional classes and their range settings are custom,
not part of the official nuScenes tracking benchmark.

HOTA:
    Distance-based BEV similarity:
        similarity = max(0, 1 - distance / dmax)

MOTA:
    CLEAR-MOT matching with persistent assignments.
"""

import argparse
import json
import os

import numpy as np

from track_metrics import (
    ALPHAS,
    clear_combine,
    clear_sequence,
    hota_combine,
    hota_sequence,
)


# ---------------------------------------------------------
# 1. nuScenes category -> 10 tracking class mapping
# ---------------------------------------------------------

CATEGORY_TO_TRACKING = {
    # Vehicles
    "vehicle.bicycle": "bicycle",
    "vehicle.bus.bendy": "bus",
    "vehicle.bus.rigid": "bus",
    "vehicle.car": "car",
    "vehicle.motorcycle": "motorcycle",
    "vehicle.trailer": "trailer",
    "vehicle.truck": "truck",
    "vehicle.construction": "construction_vehicle",

    # Pedestrians
    "human.pedestrian.adult": "pedestrian",
    "human.pedestrian.child": "pedestrian",
    "human.pedestrian.construction_worker": "pedestrian",
    "human.pedestrian.police_officer": "pedestrian",

    # Movable objects
    "movable_object.barrier": "barrier",
    "movable_object.trafficcone": "traffic_cone",
}


def category_to_tracking_name(category_name):
    return CATEGORY_TO_TRACKING.get(category_name)


# ---------------------------------------------------------
# 2. BEVFusion 10-class mapping
# ---------------------------------------------------------

PRED_CLASS = {
    0: "car",
    1: "truck",
    2: "construction_vehicle",
    3: "bus",
    4: "trailer",
    5: "barrier",
    6: "motorcycle",
    7: "bicycle",
    8: "pedestrian",
    9: "traffic_cone",
}

TRACK_CLASSES = [
    "car",
    "truck",
    "construction_vehicle",
    "bus",
    "trailer",
    "barrier",
    "motorcycle",
    "bicycle",
    "pedestrian",
    "traffic_cone",
]


# ---------------------------------------------------------
# 3. Per-class evaluation ranges
# ---------------------------------------------------------
# Official nuScenes tracking ranges:
#   car, truck, bus, trailer: 50 m
#   pedestrian, motorcycle, bicycle: 40 m
#
# Custom experimental ranges:
#   construction_vehicle: 50 m
#   barrier: 40 m
#   traffic_cone: 40 m

CLASS_RANGE = {
    "car": 50,
    "truck": 50,
    "construction_vehicle": 50,
    "bus": 50,
    "trailer": 50,
    "barrier": 40,
    "motorcycle": 40,
    "bicycle": 40,
    "pedestrian": 40,
    "traffic_cone": 40,
}


# ---------------------------------------------------------
# 4. Scene utilities
# ---------------------------------------------------------

def scene_samples(nusc, scene):
    tok = scene["first_sample_token"]
    out = []

    while tok:
        out.append(tok)
        tok = nusc.get("sample", tok)["next"]

    return out


def ego_xy(nusc, sample):
    sd = nusc.get(
        "sample_data",
        sample["data"]["LIDAR_TOP"],
    )

    pose = nusc.get(
        "ego_pose",
        sd["ego_pose_token"],
    )

    return np.array(pose["translation"][:2])


# ---------------------------------------------------------
# 5. Build per-frame GT and prediction data
# ---------------------------------------------------------

def build_frames(
    nusc,
    scene,
    results,
    class_range,
    category_to_name,
    score_thr=0.0,
    filter_gt=True,
):
    """
    Returns:
        {
            class_name: [
                (gt_ids, gt_xy, pred_ids, pred_xy),
                ...
            ]
        }
    """

    per_cls = {c: [] for c in TRACK_CLASSES}

    # IDs are mapped independently for each class and scene.
    id_maps = {
        c: ({}, {})
        for c in TRACK_CLASSES
    }

    for tok in scene_samples(nusc, scene):

        sample = nusc.get("sample", tok)
        ego = ego_xy(nusc, sample)

        gt = {
            c: ([], [])
            for c in TRACK_CLASSES
        }

        pr = {
            c: ([], [])
            for c in TRACK_CLASSES
        }

        # -------------------------
        # Ground truth
        # -------------------------

        for at in sample["anns"]:

            annotation = nusc.get(
                "sample_annotation",
                at,
            )

            name = category_to_name(
                annotation["category_name"]
            )

            if name is None:
                continue

            if filter_gt:

                # Ignore GT without LiDAR or radar support.
                if (
                    annotation["num_lidar_pts"]
                    + annotation["num_radar_pts"]
                ) <= 0:
                    continue

                distance = np.linalg.norm(
                    np.array(annotation["translation"][:2])
                    - ego
                )

                if distance > class_range[name]:
                    continue

            gt[name][0].append(
                annotation["instance_token"]
            )

            gt[name][1].append(
                annotation["translation"][:2]
            )

        # -------------------------
        # Predictions
        # -------------------------

        for record in results.get(tok, []):

            if record.get(
                "scene_name",
                scene["name"],
            ) != scene["name"]:
                continue

            name = PRED_CLASS.get(
                int(record["class_id"])
            )

            if name is None:
                continue

            if float(record.get("score", 1.0)) < score_thr:
                continue

            xy = np.array(
                record["translation"][:2],
                dtype=float,
            )

            if filter_gt:

                distance = np.linalg.norm(xy - ego)

                if distance > class_range[name]:
                    continue

            pr[name][0].append(
                int(record["track_id"])
            )

            pr[name][1].append(xy)

        # -------------------------
        # Convert IDs to dense IDs
        # -------------------------

        for c in TRACK_CLASSES:

            gm, pm = id_maps[c]

            g_ids = np.array(
                [
                    gm.setdefault(i, len(gm))
                    for i in gt[c][0]
                ],
                dtype=int,
            )

            p_ids = np.array(
                [
                    pm.setdefault(i, len(pm))
                    for i in pr[c][0]
                ],
                dtype=int,
            )

            g_xy = np.array(
                gt[c][1],
                dtype=float,
            ).reshape(-1, 2)

            p_xy = np.array(
                pr[c][1],
                dtype=float,
            ).reshape(-1, 2)

            per_cls[c].append(
                (g_ids, g_xy, p_ids, p_xy)
            )

    return per_cls


# ---------------------------------------------------------
# 6. HOTA / MOTA evaluation
# ---------------------------------------------------------

def evaluate(
    nusc,
    results,
    scene_names,
    class_range,
    category_to_name,
    dmax=2.0,
    thr=2.0,
    score_thr=0.0,
    filter_gt=True,
):

    scenes = [
        s for s in nusc.scene
        if s["name"] in scene_names
    ]

    missing = (
        set(scene_names)
        - {s["name"] for s in scenes}
    )

    if missing:
        raise RuntimeError(
            f"Scenes not in dataset: {sorted(missing)}"
        )

    hota_seq = {
        c: []
        for c in TRACK_CLASSES
    }

    clear_seq = {
        c: []
        for c in TRACK_CLASSES
    }

    # Process each scene independently.
    for scene in scenes:

        frames = build_frames(
            nusc,
            scene,
            results,
            class_range,
            category_to_name,
            score_thr,
            filter_gt,
        )

        for c, fr in frames.items():

            gt_count = sum(
                len(frame[0])
                for frame in fr
            )

            pred_count = sum(
                len(frame[2])
                for frame in fr
            )

            if gt_count == 0 and pred_count == 0:
                continue

            hota_seq[c].append(
                hota_sequence(fr, dmax)
            )

            clear_seq[c].append(
                clear_sequence(fr, thr)
            )

    # -------------------------
    # Combine sequence metrics
    # -------------------------

    out = {}

    for c in TRACK_CLASSES:

        if not hota_seq[c]:
            continue

        h = hota_combine(hota_seq[c])
        m = clear_combine(clear_seq[c])

        if m["gt"] == 0:
            continue

        out[c] = {
            "HOTA": float(h["HOTA"].mean()),
            "DetA": float(h["DetA"].mean()),
            "AssA": float(h["AssA"].mean()),
            "LocA": float(h["LocA"].mean()),

            "MOTA": float(m["MOTA"]),
            "MOTP_m": float(m["MOTP"]),

            "GT": int(m["gt"]),
            "FN": int(m["fn"]),
            "FP": int(m["fp"]),
            "IDSW": int(m["idsw"]),
            "pred": int(m["match"] + m["fp"]),
        }

    # -------------------------
    # Class-averaged metrics
    # -------------------------

    keys = [
        "HOTA",
        "DetA",
        "AssA",
        "LocA",
        "MOTA",
    ]

    evaluated_classes = list(out.keys())

    if evaluated_classes:

        out["MEAN"] = {
            key: float(
                np.mean([
                    out[c][key]
                    for c in evaluated_classes
                ])
            )
            for key in keys
        }

    else:

        out["MEAN"] = {
            key: 0.0
            for key in keys
        }

    out["MEAN"]["classes"] = evaluated_classes

    return out


# ---------------------------------------------------------
# 7. Main
# ---------------------------------------------------------

def main():

    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.splits import create_splits_scenes

    ap = argparse.ArgumentParser(
        description="10-class nuScenes HOTA / MOTA evaluation"
    )

    ap.add_argument(
        "--dataroot",
        required=True,
    )

    ap.add_argument(
        "--tracks",
        required=True,
    )

    ap.add_argument(
        "--version",
        default="v1.0-mini",
    )

    ap.add_argument(
        "--scenes",
        nargs="*",
        help="Scene names; default = scenes found in tracks",
    )

    ap.add_argument(
        "--split",
        choices=[
            "mini_train",
            "mini_val",
            "mini_all",
            "val",
        ],
    )

    ap.add_argument(
        "--dmax",
        type=float,
        default=2.0,
    )

    ap.add_argument(
        "--thr",
        type=float,
        default=2.0,
    )

    ap.add_argument(
        "--score-thr",
        type=float,
        default=0.0,
    )

    ap.add_argument(
        "--no-filter",
        action="store_true",
    )

    ap.add_argument(
        "--out",
        default="hota_mota_10class.json",
    )

    args = ap.parse_args()

    with open(args.tracks, encoding="utf-8") as f:
        results = json.load(f)["results"]

    splits = create_splits_scenes()

    if args.split == "mini_all":

        names = (
            splits["mini_train"]
            + splits["mini_val"]
        )

    elif args.split:

        names = splits[args.split]

    elif args.scenes:

        names = args.scenes

    else:

        names = sorted({
            record["scene_name"]
            for rows in results.values()
            for record in rows
            if "scene_name" in record
        })

    # Check prediction scene coverage.
    have = {
        record.get("scene_name")
        for rows in results.values()
        for record in rows
        if "scene_name" in record
    }

    for name in names:

        if name not in have:
            print(
                f"WARNING: no predictions for {name}; "
                "all its GT counts as missed"
            )

    nusc = NuScenes(
        version=args.version,
        dataroot=args.dataroot,
        verbose=False,
    )

    res = evaluate(
        nusc,
        results,
        set(names),
        CLASS_RANGE,
        category_to_tracking_name,
        args.dmax,
        args.thr,
        args.score_thr,
        not args.no_filter,
    )

    # -------------------------
    # Print results
    # -------------------------

    print(f"\nScenes evaluated: {len(names)}")

    print(
        f"\n{'Class':<24}"
        f"{'HOTA':>7}"
        f"{'DetA':>7}"
        f"{'AssA':>7}"
        f"{'MOTA':>8}"
        f"{'GT':>9}"
        f"{'FN':>8}"
        f"{'FP':>8}"
        f"{'IDSW':>8}"
    )

    for c, values in res.items():

        if c == "MEAN":
            continue

        print(
            f"{c:<24}"
            f"{values['HOTA']:7.3f}"
            f"{values['DetA']:7.3f}"
            f"{values['AssA']:7.3f}"
            f"{values['MOTA']:8.3f}"
            f"{values['GT']:9d}"
            f"{values['FN']:8d}"
            f"{values['FP']:8d}"
            f"{values['IDSW']:8d}"
        )

    mean = res["MEAN"]

    print(
        f"\n{'MEAN':<24}"
        f"{mean['HOTA']:7.3f}"
        f"{mean['DetA']:7.3f}"
        f"{mean['AssA']:7.3f}"
        f"{mean['MOTA']:8.3f}"
    )

    print(
        f"\nClass mean over "
        f"{len(mean['classes'])} classes with GT"
    )

    # -------------------------
    # Save results and settings
    # -------------------------

    res["settings"] = {
        "dataset_version": args.version,
        "split": args.split,
        "scenes": names,
        "num_classes": 10,
        "classes": TRACK_CLASSES,
        "dmax": args.dmax,
        "mota_thr": args.thr,
        "score_thr": args.score_thr,
        "filtering_enabled": not args.no_filter,
        "alphas": [
            round(float(x), 2)
            for x in ALPHAS
        ],
        "class_ranges_m": CLASS_RANGE,
        "official_tracking_classes": [
            "car",
            "truck",
            "bus",
            "trailer",
            "pedestrian",
            "motorcycle",
            "bicycle",
        ],
        "custom_additional_classes": [
            "construction_vehicle",
            "barrier",
            "traffic_cone",
        ],
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    print(
        "\nSaved:",
        os.path.abspath(args.out),
    )


if __name__ == "__main__":
    main()
