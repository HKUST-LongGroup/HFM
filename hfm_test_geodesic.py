import sys
import os
import datetime
import random
import torch
import torch.nn.functional as F
import numpy as np
import clip
from torch.utils.data import DataLoader, TensorDataset

# Local imports
from config import DefaultConfig, set_seed
from models.hfm import DeepFlowMatchingNet
from models.model_factory import build_model
from models import geoopt_math as L
from datasets import build_dataset
from datasets.utils import gen_hyper_offline_few_shot_data
from run_utils import get_arguments
from loralib.utils import apply_lora

def project_x_lorentz(x, k):
    """
    Projects points that have deviated from the manifold back onto the Lorentz 
    Hyperboloid.
    
    Principle: Keeps the spatial components (x_space) fixed and recomputes 
    the time component (t) such that the constraint -t^2 + ||x_space||^2 = -k holds.
    """
    # x format: [..., t, x_1, x_2, ...]
    x_space = x[..., 1:]
    
    # 1. Compute squared norm of spatial components
    sq_norm_space = torch.sum(x_space**2, dim=-1, keepdim=True)
    
    # 2. Restore time component based on hyperboloid constraint:
    # -t^2 + x^2 = -k  =>  t = sqrt(k + x^2)
    # This method is more robust than radial scaling as it avoids numerical 
    # issues with space-like vectors.
    t_new = torch.sqrt(k + sq_norm_space)
    
    # 3. Concatenate back to (B, D+1)
    return torch.cat([t_new, x_space], dim=-1)

def restore_time_dim(x_space, k):
    """
    Restores the time dimension for a spatial vector (e.g., from Meru output)
    to form a Lorentz Ambient vector (B, D+1).
    Formula: t = sqrt(k + ||x||^2)
    """
    sq_norm = torch.sum(x_space ** 2, dim=-1, keepdim=True)
    t = torch.sqrt(k + sq_norm)
    x_full = torch.cat([t, x_space], dim=-1)
    return x_full

@torch.no_grad()
def riemannian_euler_step(x_t, v_t, dt, k):
    """
    Performs a Riemannian Euler integration step with projection correction:
    1. Compute Exponential Map: Exp_{x_t}(dt * v_t)
    2. Project back to the manifold to eliminate numerical drift.
    """
    step_vec = dt * v_t
    
    # 1. Execute Riemannian Exponential Map
    x_next = L.expmap(x_t, step_vec, k=k)
    
    # 2. Projection correction (addressing drift from long-term integration)
    x_next = project_x_lorentz(x_next, k=k)
    
    return x_next

@torch.no_grad()
def test(
    feat_model, 
    flow_model, 
    data_loader, 
    steps, 
    class_embeddings, 
    config, 
    stepsize=None 
):
    """
    Performs inference using Riemannian Flow Matching in Lorentz Ambient Space.
    """
    device = config.device
    feat_model.eval()
    flow_model.eval()
    
    correct = 0
    total = 0
    
    # Retrieve curvature k
    k_value = 1.0 / feat_model.curv.exp().detach()
    
    # Pre-compute all Text Prototypes in Lorentz Ambient Space
    # class_embeddings are Euclidean features from CLIP (N_classes, D)
    is_dynamic_cocoop = config.model_name in ['cocoop', 'cocoop_meru']
    is_adapter_series = config.model_name in ['clipadapter', 'clipadapter_meru']
    if not is_dynamic_cocoop:
        all_text_feats_space = feat_model.project_to_hyper(class_embeddings, modality='text')
        all_text_feats_lor = restore_time_dim(all_text_feats_space, k=k_value)
    
    # Initialize distance monitoring history
    dist_history = {step: [] for step in range(steps + 1)}

    # Determine step size
    if stepsize is None and steps > 0:
        dt = 1.0 / steps
    else:
        dt = stepsize if steps > 0 else 0.0

    for batch_idx, batch in enumerate(data_loader):
        euc_image_features, labels = batch
        euc_image_features = euc_image_features.float().to(device)
        labels = labels.to(device)
        
        # 1. Initialize start point x0 (Lorentz Ambient Space)
        # Project Euclidean -> Hyperbolic Space -> Ambient Space
        if is_adapter_series:
            x_adapt = feat_model.adapter(euc_image_features)
            euc_image_features = feat_model.ratio * x_adapt + (1 - feat_model.ratio) * euc_image_features

        x0_space = feat_model.project_to_hyper(euc_image_features, modality='image')
        x_t = restore_time_dim(x0_space, k=k_value)
        
        # 2. Get Ground Truth text features for current batch
        # batch_gt_text = all_text_feats_lor[labels]
        # --- B. Get Text Prototypes (Dynamic vs Static) ---
        if is_dynamic_cocoop:
            prompts = feat_model.prompt_learner(euc_image_features)
            B, N_cls, N_ctx, Dim = prompts.shape
            prompts_flat = prompts.reshape(B * N_cls, N_ctx, Dim)
            class_features = feat_model.text_encoder(prompts_flat, feat_model.tokenized_prompts, B)
            class_feats_lor = feat_model.project_to_hyper(class_features, modality='text')
            all_text_feats_lor = restore_time_dim(class_feats_lor, k_value)
            batch_gt_text = all_text_feats_lor[torch.arange(B, device=device), labels]
        else:
            batch_gt_text = all_text_feats_lor[labels]
        # 3. Record initial distance (t=0)
        # Use L.dist to compute geodesic distance between points
        dists_0 = L.dist(x_t, batch_gt_text, k=k_value)
        dist_history[0].append(dists_0.mean().item())

        # --- 4. ODE Solver Loop ---
        if steps > 0:
            # Initial time t=0
            current_time = torch.zeros((x_t.shape[0], 1), device=device)
            
            for step in range(steps):
                # A. Predict Velocity (Ambient Vector)
                # flow_model input: (B, D+1), output: (B, D+1)
                vt_pred = flow_model(x_t, current_time)
                
                # B. Project to Tangent Space
                # This step is critical to ensure the vector stays on the manifold's tangent plane
                vt_tangent = L.project_u(x_t, vt_pred, k=k_value)
                
                # C. Riemannian Euler Step
                # x_{t+1} = Exp(dt * v_t)
                x_t = riemannian_euler_step(x_t, vt_tangent, dt, k=k_value)
                
                # Update time
                current_time += dt
                
                # D. Record Distance
                dists_t = L.dist(x_t, batch_gt_text, k=k_value)
                dist_history[step+1].append(dists_t.mean().item())

        # --- 5. Classification Accuracy ---
        # Compute Pairwise Distances manually to handle broadcasting if needed
        # Inner product: -<x, y>
        if is_dynamic_cocoop:
            inner_prod = L.inner(x_t.unsqueeze(1), all_text_feats_lor, dim=-1)
        else:
            inner_prod = L.inner(x_t.unsqueeze(1), all_text_feats_lor.unsqueeze(0), dim=-1)
        
        # dist = sqrt(k) * acosh(-<x,y>/k)
        # Clamping minimum value for numerical stability
        pairwise_dists = torch.sqrt(k_value) * L.arcosh(torch.clamp_min(-inner_prod / k_value, 1.0 + 1e-7))
        
        # Logits = -Distance * Scale
        logits = -pairwise_dists * feat_model.clip.logit_scale.exp()
        predicted_labels = torch.argmax(logits, dim=1)
        correct += (predicted_labels == labels).sum().item()
        total += labels.size(0)

    accuracy = correct / total
    
    # --- 6. Print Analysis Report ---
    if steps > 0:
        print("\n" + "="*60)
        print(f"Geodesic Distance Analysis (Steps={steps}, dt={dt:.3f})")
        print(f"{'Step':<10} | {'Avg Dist to GT':<20} | {'Change':<10}")
        print("-" * 60)
        
        avg_dists = [np.mean(dist_history[i]) for i in range(steps + 1)]
        
        for i, d in enumerate(avg_dists):
            if i == 0:
                print(f"{i:<10} | {d:.6f}             | -")
            else:
                delta = d - avg_dists[i-1]
                trend = "↓" if delta < 0 else "↑"
                print(f"{i:<10} | {d:.6f}             | {delta:+.6f} {trend}")
        
        total_reduction = avg_dists[0] - avg_dists[-1]
        print("-" * 60)
        print(f"Total Distance Reduction: {total_reduction:.6f}")
        print("="*60 + "\n")

    print(f'[Testing]: Steps:{steps}, Acc: {accuracy:.4f} ({correct}/{total})')
    return accuracy
