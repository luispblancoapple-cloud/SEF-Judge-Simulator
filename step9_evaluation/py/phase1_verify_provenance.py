import os
import json
import torch
import torch.nn as nn
from torchvision import models
import pandas as pd
import numpy as np

repo_root = r"C:\Users\LPBla\Downloads\strong-lens-failure-modes-main\strong-lens-failure-modes-main"
register_path = os.path.join(repo_root, "outputs", "step8", "run_register.csv")
out_step9 = os.path.join(repo_root, "outputs", "step9")
os.makedirs(out_step9, exist_ok=True)
os.makedirs(os.path.join(out_step9, "predictions"), exist_ok=True)
os.makedirs(os.path.join(out_step9, "figures"), exist_ok=True)

df_reg = pd.read_csv(register_path)
print(f"Loaded run_register with {len(df_reg)} entries.")

def get_model():
    model = models.resnet18(weights=None)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model

audit_records = []

for idx, row in df_reg.iterrows():
    condition = row["condition"]
    seed = int(row["seed"])
    out_rel = row["output_directory"]
    run_dir = os.path.join(repo_root, out_rel)
    
    ckpt_path = os.path.join(run_dir, "best_model.pt")
    metrics_path = os.path.join(run_dir, "metrics.json")
    meta_path = os.path.join(run_dir, "run_metadata.json")
    
    assert os.path.exists(ckpt_path), f"Missing checkpoint: {ckpt_path}"
    assert os.path.exists(metrics_path), f"Missing metrics: {metrics_path}"
    assert os.path.exists(meta_path), f"Missing metadata: {meta_path}"
    
    with open(metrics_path, "r") as f:
        metrics = json.load(f)
    with open(meta_path, "r") as f:
        meta = json.load(f)
        
    thresh = float(metrics["selected_threshold"])
    norm = metrics["datasets"]["normalization"]
    mean = float(norm["mean_from_training_pixels_only"])
    std = float(norm["std_from_training_pixels_only"])
    best_epoch = int(metrics.get("checkpoint_epoch", row.get("selected_checkpoint_epoch", -1)))
    
    # Load model and verify weights
    model = get_model()
    state_dict = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    
    # Quick sanity inference with dummy normalized input
    with torch.no_grad():
        dummy_input = torch.zeros(1, 1, 96, 96)
        out = model(dummy_input)
        prob = torch.softmax(out, dim=1)[0, 1].item()
    
    audit_records.append({
        "condition": condition,
        "seed": seed,
        "output_directory": out_rel,
        "checkpoint_exists": True,
        "checkpoint_epoch": best_epoch,
        "selected_threshold": thresh,
        "train_mean": mean,
        "train_std": std,
        "dummy_pred_prob": prob,
        "model_loaded_cleanly": True,
        "git_commit": meta.get("source_provenance", {}).get("git_commit", meta.get("git_commit", ""))
    })
    print(f"[{condition:<32} | seed {seed:2d}] Validated. Thresh={thresh:.4f}, Mean={mean:.4f}, Std={std:.4f}, dummy_prob={prob:.4f}")

audit_df = pd.DataFrame(audit_records)
audit_csv_path = os.path.join(out_step9, "preflight_15runs_audit.csv")
audit_df.to_csv(audit_csv_path, index=False)
print(f"\nAll 15 runs successfully verified and saved to {audit_csv_path}")
