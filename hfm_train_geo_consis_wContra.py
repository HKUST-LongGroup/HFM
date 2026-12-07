import sys
import os
import datetime
import torch
import torch.nn.functional as F
import torch.func as func
import numpy as np
import clip
from torch.utils.data import DataLoader, TensorDataset

from config import DefaultConfig, SimpleLogger, set_seed
from models.hfm import DeepFlowMatchingNet
from models.model_factory import build_model
from models import geoopt_math as L
from datasets import build_dataset
from datasets.utils import gen_hyper_offline_few_shot_data
from run_utils import get_arguments
from loralib.utils import apply_lora
from hfm_test_geodesic import test
from tqdm import tqdm


def restore_time_dim(x_space, k):
    """
    Restores the time dimension for a spatial vector on the Lorentz model.
    Formula: t = sqrt(k + ||x_space||^2)
    """
    sq_norm = torch.sum(x_space ** 2, dim=-1, keepdim=True)
    t = torch.sqrt(k + sq_norm)
    x_full = torch.cat([t, x_space], dim=-1)
    return x_full

def compute_hyperbolic_infonce_loss(
    xt_pred,
    labels,
    all_text_prototypes,
    k_value,
    temperature=0.1
):
    """
    Computes Hyperbolic InfoNCE Loss.
    """
    if all_text_prototypes.dim() == 2:
        dists = L.dist(xt_pred.unsqueeze(1), all_text_prototypes.unsqueeze(0), k=k_value)
    else:
        dists = L.dist(xt_pred.unsqueeze(1), all_text_prototypes, k=k_value)



    logits = -dists / temperature

    loss = F.cross_entropy(logits, labels)

    return loss


class HyperbolicConsistencyMatcher:
    """
    Handles sampling and projection for Consistency Flow Matching on the
    Hyperbolic manifold.
    """
    def __init__(self, k_value, delta_fn=None):
        self.k = k_value
        self.compute_delta = delta_fn if delta_fn else lambda x: 0.1

    def sample_xt_and_xtt(self, x0, x1):
        """
        Samples two points along the geodesic connecting x0 and x1:
        x_t at time t, and x_{t+delta} at time t+delta.
        """
        B = x0.shape[0]
        device = x0.device

        delta = self.compute_delta(None)

        u_full = L.logmap(x0, x1, k=self.k)

        t = torch.rand(B, 1, device=device) * (1.0 - delta - 1e-4)
        tt = t + delta

        xt = L.expmap(x0, t * u_full, k=self.k)
        xtt = L.expmap(x0, tt * u_full, k=self.k)

        xt = self.project(xt)
        xtt = self.project(xtt)

        ut_target = L.logmap(xt, xtt, k=self.k) / delta

        return {
            "xt": xt,
            "xtt": xtt,
            "t": t,
            "ut_target": ut_target,
            "dt": tt - t
        }

    def project(self, x):
        x_space = x[..., 1:]
        t_coord = torch.sqrt(self.k + torch.sum(x_space**2, dim=-1, keepdim=True))
        return torch.cat([t_coord, x_space], dim=-1)


def main():
    config = DefaultConfig()
    args = get_arguments()
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    for key, value in vars(args).items():
        if value is not None:
            setattr(config, key, value)

    set_seed(config.seed)
    config.hfm_dir = os.path.join(config.checkpoint_root, config.dataset, config.hfm_name)
    os.makedirs(config.hfm_dir, exist_ok=True)
    config.save(os.path.join(config.hfm_dir, "config.json"))

    sys.stdout = SimpleLogger(os.path.join(config.hfm_dir, "train_log.txt"))
    print("Starting Hyperbolic Consistency Flow Matching...")
    print(config)
    device = config.device

    print(f"Loading backbone: {config.backbone}")
    _, preprocess = clip.load(config.backbone)
    dataset = build_dataset(config.dataset, config.root_path, config.shots, preprocess)



    feat_model = build_model(config, dataset.classnames, config.target_prompt).to(device)

    is_coop_series = config.model_name in ['coop', 'cocoop', 'coop_meru', 'cocoop_meru']
    is_adapter_series = config.model_name in ['clipadapter', 'clipadapter_meru']

    if is_coop_series:
        print(f"[{config.model_name}] Detected CoOp series model. Loading specific weights...")

        checkpoint_path = os.path.join(args.save_path, f'best_model_{config.model_name}.pth')
        if not os.path.exists(checkpoint_path):
            checkpoint_path = os.path.join(args.save_path, f'final_model_{config.model_name}.pth')

        if os.path.exists(checkpoint_path):
            print(f"Loading checkpoint from: {checkpoint_path}")
            state_dict = torch.load(checkpoint_path, map_location=device)

            if 'prompt_learner' in state_dict:
                feat_model.prompt_learner.load_state_dict(state_dict['prompt_learner'], strict=True)
            else:
                try:
                    feat_model.prompt_learner.load_state_dict(state_dict, strict=True)
                except:
                    raise RuntimeError("Cannot load prompt learner checkpoint")

            if 'meru' in config.model_name:
                if 'curv' in state_dict and hasattr(feat_model, 'curv'):
                    feat_model.curv.data = state_dict['curv']
                    print(f"Loaded curvature: {feat_model.curv.exp().item():.4f}")
                if 'visual_alpha' in state_dict and hasattr(feat_model, 'visual_alpha'):
                    feat_model.visual_alpha.data = state_dict['visual_alpha']
                if 'textual_alpha' in state_dict and hasattr(feat_model, 'textual_alpha'):
                    feat_model.textual_alpha.data = state_dict['textual_alpha']

            print("Feature model weights loaded successfully.")
        else:
            raise FileNotFoundError(f"No checkpoint found for {config.model_name} at {args.save_path}")

    elif is_adapter_series:
        print(f"[{config.model_name}] Detected CLIP-Adapter series model. Loading adapter weights...")

        checkpoint_path = os.path.join(args.save_path, f'best_model_{config.model_name}.pth')
        if not os.path.exists(checkpoint_path):
            checkpoint_path = os.path.join(args.save_path, f'final_model_{config.model_name}.pth')

        if os.path.exists(checkpoint_path):
            print(f"Loading checkpoint from: {checkpoint_path}")
            state_dict = torch.load(checkpoint_path, map_location=device)

            if 'adapter' in state_dict:
                feat_model.adapter.load_state_dict(state_dict['adapter'], strict=True)
                print("Loaded Adapter MLP weights.")
            else:
                raise KeyError("Alignment checkpoint has no adapter weights")

            if hasattr(feat_model, 'curv') and 'curv' in state_dict:
                feat_model.curv.data = state_dict['curv']
                print(f"Loaded curvature: {feat_model.curv.exp().item():.4f}")

            if hasattr(feat_model, 'visual_alpha') and 'visual_alpha' in state_dict:
                feat_model.visual_alpha.data = state_dict['visual_alpha']

            if hasattr(feat_model, 'textual_alpha') and 'textual_alpha' in state_dict:
                feat_model.textual_alpha.data = state_dict['textual_alpha']

            print("Adapter model weights loaded successfully.")
        else:
            raise FileNotFoundError(f"Missing alignment checkpoint: {checkpoint_path}")

    else:
        print("Detected Standard/LoRA model. Applying LoRA...")
        list_lora_layers = apply_lora(args, feat_model.clip)
        feat_model = feat_model.to(device)

        checkpoint_path = os.path.join(args.save_path, 'best_model_lora_only.pth')
        if os.path.exists(checkpoint_path):
            state_dict = torch.load(checkpoint_path, map_location=device)
            feat_model.load_state_dict(state_dict, strict=False)
            print("LoRA weights loaded.")
        else:
            raise FileNotFoundError(f"Missing alignment checkpoint: {checkpoint_path}")

    feat_model.eval()

    if hasattr(feat_model, 'curv'):
        k_value = 1.0 / feat_model.curv.exp().detach()
    else:
        k_value = torch.tensor(1.0).to(device)
    print(f'Using Curvature k: {k_value.item()}')

    print("Generating offline features...")
    train_features, train_labels, test_features, test_labels, val_features, val_labels, class_names = \
        gen_hyper_offline_few_shot_data(config, feat_model, dataset, preprocess)

    train_loader = DataLoader(
        TensorDataset(torch.tensor(train_features), torch.tensor(train_labels)),
        batch_size=config.batch_size, shuffle=True
    )
    test_loader = DataLoader(
        TensorDataset(torch.tensor(test_features), torch.tensor(test_labels)),
        batch_size=config.batch_size, shuffle=False
    )
    val_loader = DataLoader(
        TensorDataset(torch.tensor(val_features), torch.tensor(val_labels)),
        batch_size=config.batch_size, shuffle=False
    )

    if hasattr(feat_model, 'image_encoder'):
        vis_dim = feat_model.image_encoder.output_dim
    elif hasattr(feat_model, 'clip'):
        vis_dim = feat_model.clip.visual.output_dim
    else:
        vis_dim = 512 # Fallback

    dim_lorentz = vis_dim + 1
    flow_model = DeepFlowMatchingNet(
        in_channels=dim_lorentz,
        model_channels=dim_lorentz,
        out_channels=dim_lorentz,
        num_res_blocks=config.blocks
    ).to(device)

    num_training_steps = config.epochs * len(train_loader)
    warmup_steps = config.warmup_epochs * len(train_loader)
    optimizer = torch.optim.AdamW(flow_model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, num_training_steps - warmup_steps), eta_min=0
    )

    print("Pre-computing Text Prototypes...")
    with torch.no_grad():
        if is_coop_series:
            if config.model_name == 'cocoop' or config.model_name == 'cocoop_meru':
                class_embeddings_euc = None
            else:
                prompts = feat_model.prompt_learner()

                tokenized_prompts = feat_model.tokenized_prompts
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    class_embeddings_euc = feat_model.text_encoder(prompts, tokenized_prompts)
        else:
            text_tokens = feat_model.construct_prompt(classnames=class_names, template=config.target_prompt)
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                class_embeddings_euc = feat_model.clip.encode_text(text_tokens)

        is_dynamic_cocoop = config.model_name in ['cocoop', 'cocoop_meru']
        if not is_dynamic_cocoop:
            all_text_ambient = restore_time_dim(
                feat_model.project_to_hyper(class_embeddings_euc, modality='text').detach(),
                k=k_value
                )


    best_test_acc = 0.0
    cur_step = 0

    consistency_matcher = HyperbolicConsistencyMatcher(k_value=k_value, delta_fn=lambda x: config.stepsize)


    print("Start Training Loop...")
    flow_model.train()
    best_epoch = None

    for epoch in range(config.epochs):
        torch.save(flow_model.state_dict(), os.path.join(config.hfm_dir, 'current_model.pth'))
        if epoch > 0 and epoch % 20 == 0:
            print(f'\n--- Evaluation at Epoch {epoch} ---')

            test_steps = int(1.0 / config.stepsize)

            acc1 = test(
                feat_model, flow_model, val_loader, steps=4,
                class_embeddings=class_embeddings_euc, config=config, stepsize=config.stepsize
            )
            acc4 = test(
                feat_model, flow_model, val_loader, steps=8,
                class_embeddings=class_embeddings_euc, config=config, stepsize=config.stepsize
            )
            train_acc10 = test(
                feat_model, flow_model, train_loader, steps=test_steps,
                class_embeddings=class_embeddings_euc, config=config, stepsize=config.stepsize
            )
            print('train_acc10:', train_acc10)

            test_acc = max(acc1, acc4)

            if test_acc > best_test_acc:
                best_test_acc = test_acc
                torch.save(flow_model.state_dict(), os.path.join(config.hfm_dir, 'best_model.pth'))
                print(f"Best Model Saved! Acc: {best_test_acc:.4f}")
                best_epoch = epoch

            flow_model.train()

        total_loss = 0.0

        is_dynamic_cocoop = config.model_name in ['cocoop', 'cocoop_meru']

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{config.epochs}", leave=True)

        for batch in pbar:
            img_feats_euc, labels = batch
            img_feats_euc = img_feats_euc.float().to(device)
            labels = labels.to(device)

            with torch.no_grad():
                if is_adapter_series:
                    x_adapt = feat_model.adapter(img_feats_euc)
                    img_feats_euc = feat_model.ratio * x_adapt + (1 - feat_model.ratio) * img_feats_euc

                img_hyper_space = feat_model.project_to_hyper(img_feats_euc, modality='image').detach()

                x0 = restore_time_dim(img_hyper_space, k=k_value)

                if is_dynamic_cocoop:

                    prompts = feat_model.prompt_learner(img_feats_euc.float())  # (n_cls, n_tkn, ctx_dim)
                    B, N_cls, N_ctx, Dim = prompts.shape
                    tokenized_prompts =  feat_model.tokenized_prompts
                    prompts_flat = prompts.reshape(B * N_cls, N_ctx, Dim)
                    class_features =  feat_model.text_encoder(prompts_flat, tokenized_prompts, B)
                    all_text_ambient =  feat_model.project_to_hyper(class_features, modality='text')
                    all_text_ambient = restore_time_dim(all_text_ambient, k=k_value)

                    x1 = all_text_ambient[torch.arange(B, device=device), labels] # -> [B, Dim+1]

                else:
                    x1 = all_text_ambient[labels]


                sample_out = consistency_matcher.sample_xt_and_xtt(x0, x1)

                xt = sample_out["xt"]
                xtt = sample_out["xtt"]
                t = sample_out["t"]
                dt = sample_out["dt"]

            vt_pred_ambient = flow_model(xt, t)
            vt_pred_tangent = L.project_u(xt, vt_pred_ambient, k=k_value)

            xt_next_pred = L.expmap(xt, dt * vt_pred_tangent, k=k_value)
            xt_next_pred = consistency_matcher.project(xt_next_pred)

            loss_dist = (L.dist(xt_next_pred, xtt, k=k_value) ** 2).mean()

            loss_contra = compute_hyperbolic_infonce_loss(
                xt_pred=xt_next_pred,
                labels=labels,
                all_text_prototypes=all_text_ambient,
                k_value=k_value,
                temperature=1.0
            )

            lambda_contra = 0.1
            loss = loss_dist + lambda_contra * loss_contra

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            cur_step += 1
            if cur_step < warmup_steps:
                lr_scale = float(cur_step) / float(warmup_steps)
                for param_group in optimizer.param_groups:
                    param_group['lr'] = config.lr * lr_scale
            else:
                scheduler.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f"[Epoch {epoch+1}/{config.epochs}] H-CFM Loss: {avg_loss:.8f}")

    print(f"Training Finished. Best Acc: {best_test_acc:.4f}. Best Epoch: {best_epoch}")
    torch.save(flow_model.state_dict(), os.path.join(config.hfm_dir, 'final_model.pth'))

if __name__ == '__main__':
    main()
