# Selecting the TTC algorithm

The dashboard's **TTC algorithm** selector changes the actual Python estimator used for the replay. Each choice uses the same generated observations and reference trajectories. The graph, object velocities, TTC readout, and warning severity update together. Camera-only versus optional LiDAR-centre fusion is an independent setting.

| Choice | Motion estimate | TTC calculation |
|---|---|---|
| Smoothed footprint TTC (default) | Exponential smoothing of observed world velocity | First entry into the expanded truck rectangle |
| Raw-velocity footprint TTC | Displacement over the latest observation interval | The same rectangle intersection |
| Radial TTC (baseline) | The default smoothed velocity | Radial clearance divided by current radial closing speed |

The first two choices use the configured truck length/width and object radius to test both longitudinal and lateral motion. The raw method is more sensitive to observation noise because it does not smooth velocity after the first pair of observations.

For the radial baseline, with vehicle-relative position **p** and velocity **v**:

```text
distance = length(p)
closing_speed = -dot(p, v) / distance
estimated_time = (distance - object_radius) / closing_speed
```

Only positive closing speed and estimates within the configured horizon produce a finite baseline time. Immediate truck-footprint occupancy warns at TTC zero in every mode. New tracks require two observations unless already occupying the footprint. The radial baseline otherwise ignores lateral clearance and the truck's longitudinal extent; an object can be closing in range while passing safely beside the truck. Its time is an educational approximation, not proof of future contact.

All modes share the same configurable TTC-to-severity rules and pedestrian warning margin. These are deterministic algorithms, not separately trained warning classifiers. Selecting an estimator does not change the object detector or train a model. No estimator has been established as best on real recordings.

## Try the comparison

Open the local dashboard at `http://127.0.0.1:8765/`, choose **Parallel near miss**, and switch between **Smoothed footprint TTC** and **Radial TTC (baseline)**. Observation noise can affect either estimate; use the grey simulated reference to see whether the underlying trajectory enters the footprint. The selected scenario, algorithm, and fusion mode are saved in the URL for sharing or reloading.

The dashboard's validation snapshot continues to describe the default estimator's saved benchmark. Selecting an algorithm changes the six illustrative scenes; it does not silently relabel those saved benchmark figures as results for a different algorithm.

## Evaluate a selected estimator offline

```bash
python3 -m blindspot.replay --manifest examples/synthetic.json --split test --algorithm raw_footprint --output reports/raw-footprint.json
python3 -m blindspot.replay --manifest examples/synthetic.json --split test --algorithm radial --output reports/radial-baseline.json
```

Valid identifiers are `footprint`, `raw_footprint`, and `radial`. The report records the algorithm and its assumptions. A Python caller can also use `Pipeline(config, algorithm="raw_footprint")`. Unknown identifiers fail immediately.

The 12 algorithm tests check analytical head-on timing, near-miss limitations, occupancy and horizon behavior, bad input, motion warmup, known raw/smoothed warning differences, independent fusion selection, shared dashboard inputs, and algorithm provenance in offline reports. The existing geometry and replay tests still exercise the default estimator.
