import sys
import os
import torch
import torch.nn.functional as F
import numpy as np
import clip
from torch.utils.data import DataLoader, TensorDataset

from config import DefaultConfig, set_seed
from models.hfm import DeepFlowMatchingNet
from models.model_factory import build_model
from datasets import build_dataset
from datasets.utils import gen_hyper_offline_few_shot_data
from run_utils import get_arguments
from loralib.utils import apply_lora
import models.geoopt_math as L
import math

def restore_time_dim(x_space, k):
    """
    Restores the time dimension to form a Lorentz Ambient vector (t, x).
    Formula: t = sqrt(k + ||x_space||^2)
    """
    sq_norm = torch.sum(x_space ** 2, dim=-1, keepdim=True)
    t = torch.sqrt(k + sq_norm)
    x_full = torch.cat([t, x_space], dim=-1)
    return x_full

def project_x_lorentz(x, k):
    """
    Projects points back onto the Hyperboloid to maintain the manifold constraint.
    """
    x_space = x[..., 1:]
    sq_norm_space = torch.sum(x_space**2, dim=-1, keepdim=True)
    t_new = torch.sqrt(k + sq_norm_space)
    return torch.cat([t_new, x_space], dim=-1)

@torch.no_grad()
def riemannian_euler_step(x_t, v_t, dt, k):
    """
    Performs a Riemannian Euler integration step.
    """
    step_vec = dt * v_t
    x_next = L.expmap(x_t, step_vec, k=k)
    x_next = project_x_lorentz(x_next, k=k)
    return x_next

def calculate_logits_and_dist(x, text_prototypes, k_value, logit_scale):
    """
    Calculates pairwise hyperbolic distances and converts them to logits.
    """
    if text_prototypes.dim() == 2:
        inner_prod = L.inner(x.unsqueeze(1), text_prototypes.unsqueeze(0), dim=-1)
    else:
        inner_prod = L.inner(x.unsqueeze(1), text_prototypes, dim=-1)

    val = torch.clamp_min(-inner_prod / k_value, 1.0 + 1e-7)
    pairwise_dists = torch.sqrt(k_value) * L.arcosh(val)
    logits = -pairwise_dists * logit_scale.exp()
    return logits, pairwise_dists

@torch.no_grad()
def test_diameter_convergence(
    feat_model,
    flow_model,
    data_loader,
    class_embeddings,
    config,
    max_steps=10
):
    """
    Strategy: Cluster Diameter Convergence (Early Stopping)
    """
    device = config.device
    feat_model.eval()
    flow_model.eval()

    if hasattr(feat_model, 'curv'):
        k_value = 1.0 / feat_model.curv.exp().detach()
    else:
        k_value = torch.tensor(1.0).to(device)

    is_dynamic_cocoop = config.model_name in ['cocoop', 'cocoop_meru']
    is_adapter_series = config.model_name in ['clipadapter', 'clipadapter_meru']
    if not is_dynamic_cocoop:
        all_text_feats_space = feat_model.project_to_hyper(class_embeddings, modality='text')
        all_text_feats_lor = restore_time_dim(all_text_feats_space, k=k_value)

    if hasattr(feat_model, 'logit_scale'):
        logit_scale = feat_model.logit_scale
    elif hasattr(feat_model, 'clip'):
        logit_scale = feat_model.clip.logit_scale
    elif hasattr(feat_model, 'clip_model'):
        logit_scale = feat_model.clip_model.logit_scale
    else:
        logit_scale = torch.tensor(4.6052).to(device) # ln(100)

    dt = 1.0 / max_steps

    num_classes = len(class_embeddings)
    scale_factor = 0.5 * math.log10(num_classes)

    if not is_dynamic_cocoop:
        t1 = all_text_feats_lor.unsqueeze(1)
        t2 = all_text_feats_lor.unsqueeze(0)
        inner_prod = L.inner(t1, t2, dim=-1)
        val = torch.clamp_min(-inner_prod / k_value, 1.0 + 1e-7)
        all_pairs_dist = torch.sqrt(k_value) * L.arcosh(val)
        diameter_base = all_pairs_dist.max()

        final_threshold = scale_factor * diameter_base

        print(f"\nClass-Density Adaptive Analysis:")
        print(f"   - Num Classes: {num_classes}")
        print(f"   - Log10(N):    {math.log10(num_classes):.2f}")
        print(f"   - Auto Scale:  {scale_factor:.4f}")
        print(f"   - Stop Thresh: {final_threshold:.4f}")
    else:
        print(f"\nDynamic Density Analysis (CoCoOp detected):")
        print(f"   - Threshold will be calculated per-batch.")
        print(f"   - Scale Factor: {scale_factor:.4f}")

    total_correct = 0
    total_samples = 0
    stop_steps_record = []

    start_ensemble_step = 1

    for batch in data_loader:
        img_feats, labels = batch
        img_feats, labels = img_feats.float().to(device), labels.to(device)
        B = img_feats.shape[0]

        if is_adapter_series:
            x_adapt = feat_model.adapter(img_feats)
            img_feats = feat_model.ratio * x_adapt + (1 - feat_model.ratio) * img_feats

        if is_dynamic_cocoop:
            prompts = feat_model.prompt_learner(img_feats)
            B, N_cls, N_ctx, Dim = prompts.shape
            prompts_flat = prompts.reshape(B * N_cls, N_ctx, Dim)
            class_features = feat_model.text_encoder(prompts_flat, feat_model.tokenized_prompts, B)
            class_feats_lor = feat_model.project_to_hyper(class_features, modality='text')
            all_text_feats_lor = restore_time_dim(class_feats_lor, k_value)


            t1 = all_text_feats_lor.unsqueeze(2)  # 变身 -> (B, N, 1, D)

            t2 = all_text_feats_lor.unsqueeze(1)  # 变身 -> (B, 1, N, D)

            inner_prod = L.inner(t1, t2, dim=-1)

            val = torch.clamp_min(-inner_prod / k_value, 1.0 + 1e-7)
            dists_matrix = torch.sqrt(k_value) * L.arcosh(val) # (B, N, N)

            batch_diameters = dists_matrix.amax(dim=(1, 2)) # (B,)

            final_threshold = scale_factor * batch_diameters

        x0_space = feat_model.project_to_hyper(img_feats, modality='image')


        x_t = restore_time_dim(x0_space, k=k_value)
        current_time = torch.zeros((B, 1), device=device)

        has_stopped = torch.zeros(B, dtype=torch.bool, device=device)
        running_probs_sum = torch.zeros(B, num_classes, device=device)
        steps_count = torch.zeros(B, device=device)

        logits_0, dists_0 = calculate_logits_and_dist(x_t, all_text_feats_lor, k_value, logit_scale)
        probs_0 = F.softmax(logits_0, dim=-1)
        final_probs = probs_0.clone()


        min_dist_0, _ = torch.min(dists_0, dim=-1)
        stopped_at_0 = (min_dist_0 <= final_threshold)

        if stopped_at_0.any():
            has_stopped[stopped_at_0] = True
            stop_steps_record.extend([0] * stopped_at_0.sum().item())

        for step in range(1, max_steps + 1):
            if has_stopped.all():
                break

            vt_pred = flow_model(x_t, current_time)
            vt_tangent = L.project_u(x_t, vt_pred, k=k_value)
            x_next = riemannian_euler_step(x_t, vt_tangent, dt, k=k_value)

            logits_curr, dists_curr = calculate_logits_and_dist(x_next, all_text_feats_lor, k_value, logit_scale)
            probs_curr = F.softmax(logits_curr, dim=-1)

            min_dist_to_text, _ = torch.min(dists_curr, dim=-1)
            has_arrived = (min_dist_to_text <= final_threshold) & (~has_stopped)

            should_accumulate = (step >= start_ensemble_step)

            if has_arrived.any():
                if should_accumulate:
                    running_probs_sum[has_arrived] += probs_curr[has_arrived]
                    steps_count[has_arrived] += 1

                arrived_counts = steps_count[has_arrived].unsqueeze(1)

                final_probs[has_arrived] = torch.where(
                    arrived_counts > 0,
                    running_probs_sum[has_arrived] / arrived_counts,
                    probs_curr[has_arrived]
                )

                has_stopped[has_arrived] = True
                stop_steps_record.extend([step] * has_arrived.sum().item())

            is_active = ~has_stopped
            if is_active.any():
                if should_accumulate:
                    running_probs_sum[is_active] += probs_curr[is_active]
                    steps_count[is_active] += 1
                x_t[is_active] = x_next[is_active]

            current_time += dt

        still_active = ~has_stopped
        if still_active.any():
            valid_mask = (steps_count > 0) & still_active
            if valid_mask.any():
                final_probs[valid_mask] = running_probs_sum[valid_mask] / steps_count[valid_mask].unsqueeze(1)

            stop_steps_record.extend([max_steps] * still_active.sum().item())

        pred_labels = torch.argmax(final_probs, dim=1)
        total_correct += (pred_labels == labels).sum().item()
        total_samples += labels.size(0)

    accuracy = total_correct / total_samples
    avg_stop = np.mean(stop_steps_record) if stop_steps_record else 0

    print("-" * 65)
    print(f"{'Class-Adaptive':<35} | {accuracy:.4f}       | Avg Stop: {avg_stop:.2f}")
    print("-" * 65)

    return accuracy


if __name__ == "__main__":
    config = DefaultConfig()
    args = get_arguments()
    for key, value in vars(args).items():
        if value is not None:
            setattr(config, key, value)

    config_path = os.path.join(args.checkpoint_root, args.dataset, args.hfm_name, "config.json")
    model_path = os.path.join(args.checkpoint_root, args.dataset, args.hfm_name, "final_model.pth")

    set_seed(config.seed)
    device = config.device
    print(f"Seed: {config.seed}")
    print(f"Loading HFM Model from: {model_path}")

    _, preprocess = clip.load(config.backbone)
    dataset = build_dataset(config.dataset, config.root_path, config.shots, preprocess)

    feat_model = build_model(config, dataset.classnames, config.target_prompt).to(device)

    is_coop_series = config.model_name in ['coop', 'cocoop', 'coop_meru', 'cocoop_meru']
    is_adapter_series = config.model_name in ['clipadapter', 'clipadapter_meru']

    if is_coop_series:
        print(f"[{config.model_name}] Detected CoOp series.")
        checkpoint_path = os.path.join(args.save_path, f'best_model_{config.model_name}.pth')
        if not os.path.exists(checkpoint_path):
            checkpoint_path = os.path.join(args.save_path, f'final_model_{config.model_name}.pth')

        if os.path.exists(checkpoint_path):
            state_dict = torch.load(checkpoint_path, map_location=device)
            if 'prompt_learner' in state_dict:
                feat_model.prompt_learner.load_state_dict(state_dict['prompt_learner'], strict=True)
            else:
                try:
                    feat_model.prompt_learner.load_state_dict(state_dict, strict=True)
                except Exception as exc:
                    raise RuntimeError("Cannot load prompt learner checkpoint") from exc

            if 'meru' in config.model_name:
                if 'curv' in state_dict and hasattr(feat_model, 'curv'):
                    feat_model.curv.data = state_dict['curv']
                    print(f"Loaded Curv: {feat_model.curv.exp().item():.4f}")
                if 'visual_alpha' in state_dict: feat_model.visual_alpha.data = state_dict['visual_alpha']
                if 'textual_alpha' in state_dict: feat_model.textual_alpha.data = state_dict['textual_alpha']
        else:
             raise FileNotFoundError(checkpoint_path)

    elif is_adapter_series:
        print(f"[{config.model_name}] Detected CLIP-Adapter series.")
        checkpoint_path = os.path.join(args.save_path, f'best_model_{config.model_name}.pth')
        if not os.path.exists(checkpoint_path):
            checkpoint_path = os.path.join(args.save_path, f'final_model_{config.model_name}.pth')

        if os.path.exists(checkpoint_path):
            state_dict = torch.load(checkpoint_path, map_location=device)
            if 'adapter' in state_dict:
                feat_model.adapter.load_state_dict(state_dict['adapter'], strict=True)
            if hasattr(feat_model, 'curv') and 'curv' in state_dict:
                feat_model.curv.data = state_dict['curv']
                print(f"Loaded Curv: {feat_model.curv.exp().item():.4f}")
            if hasattr(feat_model, 'visual_alpha') and 'visual_alpha' in state_dict:
                feat_model.visual_alpha.data = state_dict['visual_alpha']
            if hasattr(feat_model, 'textual_alpha') and 'textual_alpha' in state_dict:
                feat_model.textual_alpha.data = state_dict['textual_alpha']
        else:
            raise FileNotFoundError(checkpoint_path)

    else:
        print("Detected LoRA model.")
        apply_lora(args, feat_model.clip)
        feat_model = feat_model.to(device)
        checkpoint_path = os.path.join(args.save_path, 'best_model_lora_only.pth')
        if os.path.exists(checkpoint_path):
            state_dict = torch.load(checkpoint_path, map_location=device)
            feat_model.load_state_dict(state_dict, strict=False)
            print("LoRA weights loaded.")
        else:
            raise FileNotFoundError(checkpoint_path)

    feat_model.eval()

    k_value = 1.0
    if hasattr(feat_model, 'curv'):
        k_value = 1.0 / feat_model.curv.exp().detach()
    print(f'Using Curvature k: {k_value.item():.4f}')

    print("Generating offline features...")
    _, _, test_features, test_labels, _, _, class_names = gen_hyper_offline_few_shot_data(
        config, feat_model, dataset, preprocess
    )

    test_labels = torch.tensor(test_labels, dtype=torch.long)
    test_dataset = TensorDataset(test_features, test_labels)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False)

    if hasattr(feat_model, 'image_encoder'):
        vis_dim = feat_model.image_encoder.output_dim
    elif hasattr(feat_model, 'clip'):
        vis_dim = feat_model.clip.visual.output_dim
    else:
        vis_dim = 512

    dim = vis_dim + 1
    flow_model = DeepFlowMatchingNet(
        in_channels=dim,
        model_channels=dim,
        out_channels=dim,
        num_res_blocks=config.blocks
    ).to(device)

    if os.path.exists(model_path):
        state_dict = torch.load(model_path, map_location=config.device)
        flow_model.load_state_dict(state_dict)
        print("Flow Model weights loaded.")
    else:
        print(f"Error: Model path {model_path} does not exist.")
        sys.exit(1)

    print("Pre-computing Text Prototypes...")
    with torch.no_grad():
        if is_coop_series:
            if config.model_name == 'cocoop' or config.model_name == 'cocoop_meru':
                class_embs = class_names
            else:
                prompts = feat_model.prompt_learner()

                tokenized_prompts = feat_model.tokenized_prompts
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    class_embs = feat_model.text_encoder(prompts, tokenized_prompts)

        else:

            text_tokens = feat_model.construct_prompt(classnames=class_names, template=config.target_prompt)
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                class_embs = feat_model.clip.encode_text(text_tokens)


    print("\n" + "="*50)
    print("Starting Diameter Convergence Test")
    print("="*50)

    test_diameter_convergence(feat_model, flow_model, test_loader, class_embs, config, max_steps=config.max_steps)
