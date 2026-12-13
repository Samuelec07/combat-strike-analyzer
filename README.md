# Combat Strike Analyzer

Computer-vision and machine-learning pipeline for detecting and classifying boxing/combat-sport strikes (`CLEAN_HIT`, `GUARD_HIT`, `NONE`) from match footage using **Ultralytics YOLO Pose Estimation** and kinematic feature analysis.

## Features

- **Two-Fighter Pose Tracking:** Tracks two fighters (`Fighter A` and `Fighter B`) with spatial anchor smoothing to prevent ID swaps during close exchanges.
- **Glove Point Estimation:** Projects forearm vectors (elbow to wrist) to estimate glove contact points while filtering out low-confidence keypoints.
- **Signal Smoothing & Gap Bridging:**
  - `PointGapBridge` bridges short 1–2 frame keypoint dropouts.
  - Sliding-window median filter smooths normalized glove speed (`speed_norm`) and approach velocity (`approach_norm`).
  - Startup warmup (`warmup_sec`) suppresses initial tracking artifacts.
- **ML & Heuristic Classification:** Uses a trained scikit-learn/Joblib classifier (`models/hit_classifier.joblib`) with biomechanical plausibility checks, falling back to kinematic heuristics if no model file is present.
- **Annotated Video & CSV Export:** Renders bounding boxes, skeletons, hit overlays, and live counters into an output video and logs per-frame features to CSV.

## Project Structure

```text
combat-strike-analyzer/
├── fight_hit_features.py     # Main video analysis, skeleton tracking, and hit prediction
├── train_hit_model.py        # Classifier training script
├── labels.csv                # Ground-truth labels for training
├── data/
│   └── training_windows.csv  # Extracted training feature windows
├── models/
│   └── hit_classifier.joblib # Trained hit classification model (optional/local)
├── requirements.txt
└── README.md
