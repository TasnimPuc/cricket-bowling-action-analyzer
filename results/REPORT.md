# Results — Cricket bowling action analyzer

Data: DeepSportradar cricket bowl-release dataset (ACM MMSports 2023; CC BY-NC-ND 4.0, research only):
40 broadcast videos (train: 18, challenge: 14, test: 8),
30 fps median. Only aggregate numbers and skeleton plots are published here.

## A · Where are the deliveries? (temporal detector)
Frozen `efficientnet_b0` features every 2 frames → TCN + BiGRU → per-frame P(bowling) →
segments. Post-processing tuned on the 3 validation video(s): threshold 0.5,
minimum length 1.5 s, merge gap 0.2 s. Metric: Panoptic Quality
(official challenge metric, IoU > 0.5).

| model | split | videos | frame_f1 | pq | sq | rq | tp | fp | fn |
|---|---|---|---|---|---|---|---|---|---|
| TCN+BiGRU (ours) | validation | 3 | 0.139 | 0.201 | 0.785 | 0.256 | 5 | 6 | 23 |
| TCN+BiGRU (ours) | test | 8 | 0.264 | 0.099 | 0.679 | 0.145 | 8 | 16 | 78 |
| per-frame LogReg (baseline) | validation | 3 | 0.207 | 0.111 | 0.627 | 0.176 | 6 | 34 | 22 |
| per-frame LogReg (baseline) | test | 8 | 0.284 | 0.084 | 0.631 | 0.133 | 11 | 69 | 75 |

![timeline](figures/timeline.png)

Per test video:

| video | pq | sq | rq | tp | fp | fn |
|---|---|---|---|---|---|---|
| 20221001_4139134_2overs | 0.000 | 0.000 | 0.000 | 0 | 0 | 10 |
| 20221105_4139079_2overs | 0.000 | 0.000 | 0.000 | 0 | 0 | 11 |
| 20221112_4142385_2overs | 0.000 | 0.000 | 0.000 | 0 | 0 | 11 |
| 20221126_4139156_2overs | 0.097 | 0.580 | 0.167 | 1 | 0 | 10 |
| 20221126_4139157_2overs | 0.000 | 0.000 | 0.000 | 0 | 0 | 12 |
| 20221203_4139160_2overs | 0.233 | 0.640 | 0.364 | 4 | 7 | 7 |
| 20221203_4142396_2overs | 0.209 | 0.765 | 0.273 | 3 | 9 | 7 |
| 20221203_4156185_2overs | 0.000 | 0.000 | 0.000 | 0 | 0 | 10 |

## B · Elbow extension (ICC 15° rule, screening only)
For each delivery window: YOLOX + RTMPose for every person, IoU tracking, bowler = annotated bowler box (if given)
else the track whose wrist rises highest above the shoulder; MediaPipe world landmarks (3-D, metres) on the bowler
crop. Release = highest wrist of the bowling arm, UAH = upper arm crossing the horizontal before it; extension =
max flexion between UAH and release − flexion at release. `reliable` needs ≥ 3 frames between UAH and release
and visible arm joints.

| split | window_source | deliveries | reliable | median_ext_deg | above_limit | median_phase_frames |
|---|---|---|---|---|---|---|
| challenge | detected | 119 | 18 | 0.665 | 10 | 0.000 |
| test | annotated | 86 | 44 | 15.665 | 27 | 3.000 |
| train | annotated | 196 | 77 | 15.323 | 52 | 2.000 |


Estimated release vs annotated release frame: median |error| **10.0 frames** (n=279).

![hist](figures/extension_hist.png)
![curves](figures/angle_curves.png)
![stick](figures/stick.png)

Reliable deliveries above 15°: **89 of 139**.

**Read this before using a number:** broadcast video at 30 fps leaves only a few frames
between UAH and release, a single camera hides the elbow plane, and pose models are not trained on bowling arms.
A flag here means "worth a proper lab test", never "illegal action". The ICC test uses 3-D motion capture.

---
Runtime 0.5 min.
