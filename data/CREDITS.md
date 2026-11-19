# Data

Everything here is a small slice of a public dataset, cut down so that the whole lab fits in one repository.
The slices keep the licences of their sources.

| Folder | What it is | Source | Licence |
|---|---|---|---|
| `cows/` | 78 photos of a cattle yard from a drone, 2330 boxes around cows | Roboflow Universe, [nsg/dec-15](https://universe.roboflow.com/nsg/dec-15), version 3 | CC BY 4.0 |
| `thermal-cars/` | 280 thermal frames from a drone: cars, people, bicycles | HIT-UAV, version 1.2.1, [zenodo.org/records/7633134](https://zenodo.org/records/7633134) | CC0 1.0 in the archive, CC BY 4.0 in the [repository of the authors](https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset) |

`ball.mp4` is not from a dataset: `p2-classic/make_clip.py` draws it, a ball on a noisy background.

## cows

Provided by a Roboflow user, workspace `nsg`, project `dec-15`. The two files written by the Roboflow export,
`README.dataset.txt` and `README.roboflow.txt`, are kept next to the photos.

What was changed: the photos were shrunk from 4000 x 3000 to 1600 x 1200 and saved as JPEG at quality 75;
the files were renamed from `DJI_0001_JPG.rf.<hash>.jpg` to `DJI_0001.jpg`. The boxes are untouched.

- `images/`, `labels/`: one label file per photo, YOLO format: `class cx cy w h`, all between 0 and 1.
- `train.txt`, `val.txt`: the fixed split, 62 and 16 photos. The held-out photos are the last ones of the flight.

One photo, `DJI_0305`, is labelled only in part: eleven cows have boxes and about forty do not. It is kept
as the source has it, and project 4 uses it as a lesson.

All photos show the same yard on the same day. A model trained here knows this yard, not cows in general:
project 4 makes a task out of that.

## thermal-cars

Jiashun Suo, Tianyi Wang, Xingzhou Zhang, Haiyang Chen, Wei Zhou, Weisong Shi.
HIT-UAV: A high-altitude infrared thermal dataset for Unmanned Aerial Vehicle-based object detection.
Scientific Data 10, 227 (2023). https://doi.org/10.1038/s41597-023-02066-6

What was changed: 280 of the 2898 frames were taken, five for every pair of height and camera angle; the
boxes were converted from XML to text; boxes of the class `DontCare` were left out. The pictures themselves
are byte for byte the originals.

- `images/`: 640 x 512, named `T_HH_AA_W_NNNNN`: T is 0 for day and 1 for night, HH the height in metres,
  AA the angle of the camera below the horizon in degrees (90 is straight down), W the weather, NNNNN a serial number.
- `labels/`: plain boxes, YOLO format. Classes: 0 Person, 1 Car, 2 Bicycle, 3 OtherVehicle.
- `oriented/`: the same objects as boxes turned along the object: `class cx cy w h angle`, in pixels and radians.
- `frames.csv`: the date of the flight for every frame, read from the annotation files of the source.
