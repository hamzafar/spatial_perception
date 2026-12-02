import argparse
import logging
from datetime import datetime
from pathlib import Path

from nuscenes.utils.splits import create_splits_scenes

from data_preprocessor import NuScenesDataPreprocessor
from ab3dmot_nuscenes_adapter import NuScenesAB3DMOTAdapter

BASE = Path(
    "/mnt/e/autonomous_vision/learned-perception/"
    "full_nuscenes_bevfusion_inference"
)
DEFAULT_PREDICTION_DIR = BASE / "inference-dataset" / "bevfusion_full_val_npz"
DEFAULT_NUSCENES_ROOT = BASE / "nuscenes_metadata"
NUSCENES_VERSION = "v1.0-trainval"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prediction-dir", type=Path, default=DEFAULT_PREDICTION_DIR)
    ap.add_argument("--dataroot", type=Path, default=DEFAULT_NUSCENES_ROOT)
    ap.add_argument(
        "--limit", type=int, default=None,
        help="smoke test: only track the first N val scenes",
    )
    args = ap.parse_args()

    prediction_dir = args.prediction_dir
    nuscenes_root = args.dataroot

    # Output paths
    output_dir = Path("outputs") / "val"
    output_dir.mkdir(parents=True, exist_ok=True)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = "val" if args.limit is None else f"val_first{args.limit}"
    json_path = output_dir / f"ab3dmot_tracks_{tag}_{run_id}.json"
    log_path = output_dir / f"ab3dmot_{tag}_{run_id}.log"
    main_log_path = output_dir / f"main_{tag}_{run_id}.log"

    # Log both this script's messages and console output.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(main_log_path, encoding="utf-8"),
            logging.StreamHandler(),
        ],
        force=True,
    )
    logger = logging.getLogger("val")

    logger.info("Starting AB3DMOT full val run")
    logger.info("Dataset root: %s", nuscenes_root)
    logger.info("Prediction directory: %s", prediction_dir)

    # Load predictions (rglob walks all blob folders) and nuScenes metadata
    preprocessor = NuScenesDataPreprocessor(prediction_dir)
    predictions = preprocessor.load_predictions()

    nusc = preprocessor.load_nuscenes(
        dataroot=str(nuscenes_root),
        version=NUSCENES_VERSION,
    )

    scenes = preprocessor.organize_scenes(nusc, predictions)
    logger.info("Loaded prediction samples: %d", len(predictions))

    # Resolve the official val scene names (150 scenes).
    val_names = set(create_splits_scenes()["val"])
    val_scenes = {
        name: scenes[name]
        for name in sorted(val_names)
        if name in scenes
    }

    missing_scenes = sorted(val_names - set(val_scenes))
    if missing_scenes:
        raise RuntimeError(
            f"Official val scenes missing from organized data: {missing_scenes}"
        )

    # Every val frame must have a prediction, otherwise the adapter silently
    # feeds empty detections and lowers the scores.
    n_frames = sum(len(f) for f in val_scenes.values())
    n_missing = sum(
        fr["prediction"] is None
        for f in val_scenes.values()
        for fr in f
    )
    logger.info("Val scenes: %d, frames: %d, frames without predictions: %d",
                len(val_scenes), n_frames, n_missing)
    if n_missing:
        raise RuntimeError(f"{n_missing} val frames have no prediction NPZ")

    if args.limit is not None:
        val_scenes = dict(list(val_scenes.items())[: args.limit])
        logger.info("SMOKE TEST: limited to %d scenes: %s",
                    len(val_scenes), list(val_scenes))

    # Run AB3DMOT on val.
    adapter = NuScenesAB3DMOTAdapter(nusc, predictions)

    tracks = adapter.run(
        val_scenes,
        output_path=str(json_path),
        log_path=str(log_path),
    )

    logger.info("Tracking finished.")
    logger.info("Scenes processed: %d", len(val_scenes))
    logger.info("Total frames: %d", sum(len(f) for f in val_scenes.values()))
    logger.info("Sample tokens with track results: %d", len(tracks))
    logger.info("Track JSON: %s", json_path.resolve())
    logger.info("AB3DMOT log: %s", log_path.resolve())
    logger.info("Main log: %s", main_log_path.resolve())

    print("\n=== VAL COMPLETE ===")
    print(f"Scenes:      {len(val_scenes)}")
    print(f"Track JSON:  {json_path.resolve()}")
    print(f"Tracker log: {log_path.resolve()}")
    print(f"Main log:    {main_log_path.resolve()}")


if __name__ == "__main__":
    main()
