"""Builds notebooks/kaggle_run.ipynb from the repo (self-contained). Run: python tools/build_notebook.py"""
from pathlib import Path

import sys

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nbsteps import cells as step_cells  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

INTRO = """# Cricket Bowling Action Analyzer (Kaggle)

**Before Run All:** GPU **T4** · Internet **On**. The dataset (`dzambrano/cricket-bowlrelease-dataset`, 40 broadcast
videos) is pulled with `kagglehub`; you can also attach it via *Add Input*. Optional: Add-ons → Google Cloud Services →
tick **Cloud Storage** (features, checkpoints and pose results are cached in your bucket → a stopped session resumes),
and the secret `HF_TOKEN` to publish the detector and a Streamlit Space.

Pipeline (~1.5–2 h on a T4): frozen CNN features for every 2nd frame of all 40 videos (cached per video) →
TCN + BiGRU bowling-window detector (checkpoint every epoch → bucket) → Panoptic Quality on the 8 official test
videos vs a per-frame baseline → RTMPose + MediaPipe 3-D inside every delivery (cached per video) → elbow
extension vs the ICC 15° limit → `bowl_window_detector.pth` + report. Licence of the videos: CC BY-NC-ND 4.0 —
only aggregate tables and skeleton plots are exported."""

INSTALL = """!pip install -q --no-deps rtmlib mediapipe 2>&1 | tail -1
!pip install -q absl-py flatbuffers sounddevice kagglehub "huggingface_hub>=1.3,<2.0" 2>&1 | tail -1
!pip uninstall -y -q onnxruntime 2>/dev/null; pip install -q onnxruntime-gpu 2>&1 | tail -1
import importlib.metadata as md, torch, onnxruntime as ort
print({p: md.version(p) for p in ("torch", "onnxruntime-gpu", "rtmlib", "mediapipe")},
      "| ORT:", ort.get_available_providers(), "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")"""

CONFIG = """import sys
sys.path.insert(0, "/kaggle/working/repo")
from src.config import Config

HF_USER = "YOUR_HF_USERNAME"          # <-- set to publish model + demo (needs HF_TOKEN secret)
publish = HF_USER != "YOUR_HF_USERNAME"
cfg = Config(
    work_dir="/kaggle/working/cricket",
    project_id="mimic-cxr-training",   # GCS bucket for features/checkpoints/pose cache ("" to skip); created if missing
    epochs=40, pose_mode="balanced", use_mediapipe_3d=True,
    hub_model_repo=f"{HF_USER}/cricket-bowl-window-detector" if publish else "",
    hub_space_repo=f"{HF_USER}/bowling-action-analyzer" if publish else "",
)
if cfg.project_id:
    from src.gcp import check_access
    check_access(cfg.project_id, ("gcs",))"""

SHOW = """import re, shutil, glob
from IPython.display import Markdown, Image, display
rep = f"{cfg.work_dir}/report"
md = open(f"{rep}/REPORT.md", encoding="utf-8").read()
display(Markdown(re.sub(r"!\\[.*?\\]\\(figures/.*?\\)", "", md)))
for f in sorted(glob.glob(f"{rep}/figures/*.png")):
    display(Image(filename=f))
shutil.make_archive("/kaggle/working/results_for_github", "zip", rep)
print("Results zip  : /kaggle/working/results_for_github.zip -> unzip into the repo as results/")
print("Model (.pth) :", f"{cfg.work_dir}/model/bowl_window_detector.pth")"""


def main():
    nb = nbf.v4.new_notebook()
    cells = [nbf.v4.new_markdown_cell(INTRO), nbf.v4.new_markdown_cell("## 1 · Setup"), nbf.v4.new_code_cell(INSTALL),
             nbf.v4.new_markdown_cell("## 2 · Project code\nThese cells write the package to `/kaggle/working/repo`. "
                                      "No need to edit them; the steps further down call this code."),
             nbf.v4.new_code_cell("!mkdir -p /kaggle/working/repo/src /kaggle/working/repo/app /kaggle/working/repo/space")]
    files = sorted((ROOT / "src").glob("*.py")) + sorted((ROOT / "app").glob("*.py")) + sorted((ROOT / "space").glob("*"))
    for f in files:
        rel = f.relative_to(ROOT).as_posix()
        cells.append(nbf.v4.new_code_cell(f"%%writefile /kaggle/working/repo/{rel}\n" + f.read_text(encoding="utf-8")))
    cells += [nbf.v4.new_markdown_cell("## 3 · Config\nChange only this cell."), nbf.v4.new_code_cell(CONFIG)]
    steps, n = step_cells(ROOT / "src" / "pipeline.py", 4)
    cells += steps + [nbf.v4.new_markdown_cell(f"## {n} · Results report\nAggregate results only (safe for GitHub)."),
                      nbf.v4.new_code_cell(SHOW)]
    nb["cells"] = cells
    nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                      "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}}
    nbf.write(nb, ROOT / "notebooks" / "kaggle_run.ipynb")
    print("wrote notebooks/kaggle_run.ipynb")


if __name__ == "__main__":
    main()
