"""Train your own detector: cows seen from a drone.

It needs two more libraries than the rest of the lab. Install them once:
  uv sync --extra train
Then:
  uv run python p4-detector/train.py                train on tiles, the way that works
  uv run python p4-detector/train.py --no-tiles     train on whole frames squeezed to 640 px, to compare
  uv run python p4-detector/train.py --split random deal the frames out at random, to see the leak
  uv run python p4-detector/train.py --epochs 3     a quick look that the loop turns, on any laptop
  uv run python p4-detector/train.py --data thermal --weights runs/cows/weights/best.pt --name thermal
                                                    go on from the cow model on thermal frames with cars

Without a graphics card a full run takes hours. The notebook train.ipynb does the same on a free GPU in Colab.
"""
import argparse
import shutil
from pathlib import Path

import tiles

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"


def forget_local_paths(path, data):
    """The export writes the full path of the dataset on your disk into the model file. A model gets shared,
    your folder names should not: replace that line."""
    import onnx

    model = onnx.load(str(path))
    for prop in model.metadata_props:
        if prop.key == "description":
            prop.value = f"YOLO26n detector trained on the {data} of the lab by p4-detector/train.py"
    onnx.save(model, str(path))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--no-tiles", action="store_true", help="whole frames squeezed to 640 px instead of tiles")
    p.add_argument("--split", choices=["order", "random"], default="order", help="how frames are divided into train and val")
    p.add_argument("--device", default=None, help="cpu, or 0 for the first graphics card; chosen automatically when left out")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--data", choices=["cows", "thermal"], default="cows")
    p.add_argument("--weights", type=Path, default=RUNS / "yolo26n.pt",
                   help="where to start from: weights trained on everyday photos, fetched once")
    p.add_argument("--name", default=None, help="the run is saved in runs/<name>; the name of the data when left out")
    a = p.parse_args(argv)

    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit("Training needs two more libraries. Install them once:  uv sync --extra train")

    name = a.name or a.data
    if a.data == "cows":
        data = tiles.build_dataset(RUNS / "data" / name, a.split, not a.no_tiles)
    else:
        data = tiles.build_thermal_dataset(RUNS / "data" / name)
    print("dataset written:", data)

    RUNS.mkdir(exist_ok=True)
    model = YOLO(str(a.weights))
    model.train(data=str(data), imgsz=640, epochs=a.epochs, batch=a.batch, device=a.device, seed=0,
                project=str(RUNS), name=name, exist_ok=True, plots=True, workers=4)

    best = RUNS / name / "weights" / "best.pt"
    exported = YOLO(str(best)).export(format="onnx", imgsz=640, dynamic=True, simplify=True)
    onnx = RUNS / name / f"{a.data}-n.onnx"
    shutil.copyfile(exported, onnx)
    forget_local_paths(onnx, a.data)
    print(f"\nthe model: {onnx}")
    print(f"the curves and the confusion matrix: {RUNS / name}")
    print(f"read its mistakes on the cows: uv run python p4-detector/worst.py --model {onnx}")
    print(f"see it live, mode 3: uv run python demo/demo.py --detector {onnx}")


if __name__ == "__main__":
    main()
