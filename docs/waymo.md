# Using Waymo data

Use the **Waymo Open Perception Dataset v2.0.1** for camera detection evaluation. Its modular Parquet format lets us read images and native camera labels without the TensorFlow Waymo SDK. This project now has a reader and a pilot detection benchmark for that format. No Waymo files have been downloaded or evaluated here; the reader is tested against artificial Parquet/JPEG fixtures.

## Get a small pilot set

1. Visit the [official access page](https://waymo.com/open/terms/), sign in with Google, and accept the dataset agreement yourself. The published agreement is for non-commercial use; use this integration for offline research and review those terms before deployment or distributing derived work.
2. On the [download page](https://waymo.com/open/download/), select **Perception v2.0.1**, which points to the `waymo_open_dataset_v_2_0_1` bucket. Start with three segments from the **validation** partition.
3. For each chosen segment, download the file with the same name from both `camera_image` and `camera_box`. Keep the original segment filename. Store them as follows:

```text
data/waymo/validation/
  camera_image/
    <segment-context-name>.parquet
  camera_box/
    <segment-context-name>.parquet
```

The data is not supplied in ROS bag format. The new reader accesses the Parquet files directly; it does not require ROS for the detection benchmark. See the [official modular dataset tutorial](https://github.com/waymo-research/waymo-open-dataset/blob/master/tutorial/tutorial_v2.ipynb) for the dataset structure.

## Inspect and benchmark

From this repository's root:

```bash
python3 -m pip install -r requirements-waymo.txt
python3 -m blindspot.waymo --data-root data/waymo/validation --inspect
```

Inspection checks matching component files and required schema columns; it does not run inference or validate every record. For actual inference, provide your own local YOLO detector checkpoint:

```bash
python3 -m blindspot.waymo --data-root data/waymo/validation --weights models/detector.pt --cameras FRONT SIDE_LEFT SIDE_RIGHT --max-segments 3 --max-frames 100 --output reports/waymo-pilot.json
```

The default pilot is capped at 100 **camera images across all selected cameras**, across at most three segments. It streams images from one segment at a time and joins labels using segment, frame timestamp, and camera ID. Images without boxes remain in the benchmark as negative images. Duplicate keys, missing matching component files, malformed boxes, and dangling label references fail a complete read. A capped run does not validate unconsumed records.

The report contains actual measured precision, recall, and F1 at IoU >= 0.5, evaluated segment IDs, image counts by camera, confidence threshold, and a checkpoint SHA-256. It does not claim official Waymo AP/APH or a completed held-out study. Freeze the model and thresholds before using a dedicated evaluation subset; keep correlated camera views in the same segment group.

This initial benchmark scores **pedestrians and vehicles**. Waymo VEHICLE and CYCLIST labels map to the project's broad vehicle category, consistent with the detector's bicycle/motorcycle mapping. Signs and unknown labels, and detector classes mapped to `other`, are outside this benchmark's scope. This does not validate the full `other` class.

## What still needs to happen for TTC

The detection report explicitly sets `ttc_evaluated: false` and omits TTC scores. Native 2D boxes do not provide TTC ground truth. A complete pipeline evaluation will additionally need:

- Camera calibration/extrinsics and the appropriate ego pose and velocity, with camera timing and rolling shutter handled consistently.
- Independently derived reference TTC using 3D labels and object/ego trajectories, plus an explicit collision footprint and horizon. The reference must not call the estimator being evaluated.
- A coordinate conversion from Waymo's vehicle frame to our front-bumper origin. Applying an 8-metre truck footprint to the sensor vehicle is a counterfactual geometry experiment, not a real truck recording.
- An adapter to the tracking/TTC replay contract, or an explicit ROS bag export if ROS transport is part of the validation target.

Waymo's Perception Dataset contains **2,030 segments and about 390,000 frames**. Its separate Motion Dataset has **103,354 trajectory segments**. These are different data products; the trajectory count cannot substantiate a claim of 100,000 camera scenarios. These counts are from the [official dataset description](https://waymo.com/open/about/).

Waymo data can establish a useful baseline, but it does not establish performance in Indian commercial-vehicle blind spots. That requires recordings with the intended camera placement, vehicle geometry, and operating conditions.
