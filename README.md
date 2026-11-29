# Cricket Bowling Action Analyzer — ICC 15° screening 🏏📐

![repo health](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/TasnimPuc/cricket-bowling-action-analyzer/main/.github/health/badge.json)

Finds every delivery in broadcast cricket video, tracks the bowler's arm with pose estimation and estimates how
much the elbow straightens between **upper arm horizontal (UAH)** and **ball release (BR)**, the quantity behind
the ICC 15° rule. The project reports more than a single angle:

- **Stage A — where are the deliveries?** Frozen ImageNet CNN features for every 2nd frame of all 40 videos →
  TCN + BiGRU → per-frame P(bowling) → segments. Evaluated with the official **Panoptic Quality** of the
  DeepSportradar challenge on the 8 official test videos, against a per-frame logistic-regression baseline.
  Post-processing (threshold, minimum length, merge gap) is tuned on held-out training videos only.
- **Stage B — the elbow.** Inside every delivery: YOLOX + RTMPose (rtmlib) for each person, IoU tracking, bowler =
  annotated bowler box when the dataset has one, else the track whose wrist rises highest; MediaPipe world
  landmarks (metric 3-D) on the bowler crop around the release. Release = highest wrist, UAH = upper arm crossing
  the horizontal before it, extension = max flexion in UAH→BR − flexion at BR.
- **Checked where labels allow it:** bowler-choice agreement with the annotated boxes, estimated vs annotated
  release frame, 2-D vs 3-D extension. Every delivery carries the number of frames between UAH and release and the
  arm visibility; few frames ⇒ `reliable = False`.
- **Licence-safe outputs.** The videos are CC BY-NC-ND 4.0: only tables and skeleton plots are exported, never frames.

## Run on Kaggle (~1.5–2 h on one T4)
1. Import `notebooks/kaggle_run.ipynb`. Set GPU T4 and Internet On. The dataset downloads via `kagglehub`; you can
   also attach `dzambrano/cricket-bowlrelease-dataset` as an input.
2. Optional:
   - **Cache + checkpoints:** add the GCS add-on (Cloud Storage) and keep `project_id`. Frame features, detector
     epochs and pose results go to the bucket (created on first use), so a dead session resumes where it stopped.
   - **Publishing:** add the `HF_TOKEN` secret and set `HF_USER`.
3. Run All. Then download `results_for_github.zip` and unzip it here as `results/`.

## Streamlit demo
```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```
Upload a short clip of one delivery: elbow-flexion curve, UAH/release frames, extension and a reliability note.
With `HF_USER` set, the notebook also deploys this app as a Hugging Face Space (Docker, `space/`).

## Model files
- `bowl_window_detector.pth`: TCN + BiGRU weights, feature backbone name, frame stride, tuned post-processing.
  Trained on CC BY-NC-ND data → research / non-commercial use only.

## Results
See **[results/REPORT.md](results/REPORT.md)** (detector PQ table + timeline, delivery table, extension histogram,
angle curves, skeleton plot).

## Local / CI
```bash
python -m pytest -q             # synthetic videos + mock pose: annotation parsing, PQ, detector training + resume, UAH/BR, extension
python tools/build_notebook.py  # regenerate the Kaggle notebook after editing the code
```
CI install line: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu && pip install numpy pandas scikit-learn opencv-python-headless matplotlib pytest ipython nbformat`

## Data & licences
- Cricket bowl-release dataset: DeepSportradar / Sportradar, ACM MMSports 2023 challenge, CC BY-NC-ND 4.0
  (github.com/DeepSportradar/cricket-bowl-release-challenge).
- RTMPose / YOLOX via rtmlib (Apache-2.0), MediaPipe Pose Landmarker (Apache-2.0).

**Limitation:** this is a screening aid, not an ICC test. Broadcast video (25–50 fps, one moving camera) leaves
only a few frames between UAH and release, the camera rarely sees the elbow plane side-on, and pose models are not
trained on fast bowling arms. A high value means "worth a proper 3-D lab test", never "illegal action".
