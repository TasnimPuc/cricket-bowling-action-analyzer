---
library_name: pytorch
tags: [cricket, sports-analytics, temporal-action-detection, pose-estimation]
license: cc-by-nc-4.0
---
# Cricket bowl-window detector

TCN + BiGRU over frozen per-frame CNN features (`efficientnet_b0`, every 2nd frame) that finds bowling actions in
broadcast cricket video. Trained on the DeepSportradar cricket bowl-release dataset (ACM MMSports 2023,
**CC BY-NC-ND 4.0, research only** -> this model is for non-commercial research use).

- File: `bowl_window_detector.pth` = `{"state_dict", "d_in", "hidden", "backbone", "frame_stride", "img_size", "postproc"}`.
- Evaluation: Panoptic Quality on the 8 official test videos; see `results/REPORT.md` in the GitHub repo.
- The elbow-extension stage (RTMPose + MediaPipe) is a screening aid. It is not an ICC test.
