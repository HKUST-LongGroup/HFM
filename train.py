import torch
import torchvision.transforms as transforms
import clip
from datasets import build_dataset
from datasets.utils import build_data_loader
from models.model_factory import build_model
from torch.optim.lr_scheduler import _LRScheduler

from utils import *
from run_utils import *
import os
from loralib.utils import *

import torch
import torch.nn.functional as F

from utils import *

from loralib.utils import mark_only_lora_as_trainable, apply_lora, get_lora_parameters, lora_state_dict, save_lora, load_lora
from loralib import layers as lora_layers


class _BaseWarmupScheduler(_LRScheduler):

    def __init__(
        self,
        optimizer,
        successor,
        warmup_epoch,
        last_epoch=-1,
        verbose=False
    ):
        self.successor = successor
        self.warmup_epoch = warmup_epoch
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        raise NotImplementedError

    def step(self, epoch=None):
        if self.last_epoch >= self.warmup_epoch:
            self.successor.step(epoch)
            self._last_lr = self.successor.get_last_lr()
        else:
            super().step(epoch)

class ConstantWarmupScheduler(_BaseWarmupScheduler):

    def __init__(
        self,
        optimizer,
        successor,
        warmup_epoch,
        cons_lr,
        last_epoch=-1,
        verbose=False
    ):
        self.cons_lr = cons_lr
        super().__init__(
            optimizer, successor, warmup_epoch, last_epoch, verbose
        )

    def get_lr(self):
        if self.last_epoch >= self.warmup_epoch:
            return self.successor.get_last_lr()
        return [self.cons_lr for _ in self.base_lrs]


def evaluate(args, clip_model, loader, dataset):
    clip_model.eval()
    acc = 0.
    tot_samples = 0
    with torch.no_grad():
        for i, (images, target) in enumerate(loader):
            images, target = images.cuda(), target.cuda()
            output_dict = clip_model(images, target)
            logits = output_dict["logits"]
            acc += cls_acc(logits, target) * len(logits)
            tot_samples += len(logits)

    acc /= tot_samples

    return acc




def run_coop(args, clip_model, dataset, train_loader, val_loader, test_loader):
    """
    改为基于 200 Epoch 的训练循环
    """
    model_name = args.model_name
    print(f"[{model_name}] Setup phase...")

    if args.eval_only:
        print(f"Running in EVAL-ONLY mode ({model_name}).")

        checkpoint_path = os.path.join(args.save_path, f'best_model_{model_name}.pth')
        if not os.path.exists(checkpoint_path):
            print(f"Best model not found at {checkpoint_path}, trying final model...")
            checkpoint_path = os.path.join(args.save_path, f'final_model_{model_name}.pth')

        if os.path.exists(checkpoint_path):
            print(f"Loading checkpoint from: {checkpoint_path}")
            state_dict = torch.load(checkpoint_path, map_location=clip_model.device)

            if 'prompt_learner' in state_dict:
                print("Detected dictionary format checkpoint.")
                clip_model.prompt_learner.load_state_dict(state_dict['prompt_learner'], strict=True)

                if hasattr(clip_model, 'curv') and 'curv' in state_dict:
                    clip_model.curv.data = state_dict['curv']
                    print(f"Loaded curv: {clip_model.curv.exp().item():.4f}")

                if hasattr(clip_model, 'visual_alpha') and 'visual_alpha' in state_dict:
                    clip_model.visual_alpha.data = state_dict['visual_alpha']
                    print("Loaded visual_alpha")

                if hasattr(clip_model, 'textual_alpha') and 'textual_alpha' in state_dict:
                    clip_model.textual_alpha.data = state_dict['textual_alpha']
                    print("Loaded textual_alpha")

                print(f"Weights (Prompt + Geometry) loaded successfully.")

            else:
                print("Detected legacy format checkpoint (Prompt Learner only).")
                try:
                    msg = clip_model.prompt_learner.load_state_dict(state_dict, strict=True)
                    print(f"Weights loaded successfully: {msg}")
                except RuntimeError as e:
                    print(f"Error loading weights: {e}")
                    return

        else:
            raise FileNotFoundError(f"No alignment checkpoint in {args.save_path}")

        acc_test = evaluate(args, clip_model, test_loader, dataset)
        print(f"**** {args.dataset} Test accuracy ({model_name}): {acc_test:.2f}. ****\n")
        return

    print(f"Running {model_name} training loop (Epoch-based)...")

    trainable_params = []
    for name, param in clip_model.named_parameters():
        if "prompt_learner" in name:
            param.requires_grad = True
            trainable_params.append(param)
        else:
            param.requires_grad = False

    if 'meru' in args.model_name:
        print("Adding Meru geometry parameters (curv, alpha) to optimizer...")
        if hasattr(clip_model, 'curv'):
            clip_model.curv.requires_grad = True
            trainable_params.append(clip_model.curv)
        if hasattr(clip_model, 'visual_alpha'):
            clip_model.visual_alpha.requires_grad = True
            trainable_params.append(clip_model.visual_alpha)
        if hasattr(clip_model, 'textual_alpha'):
            clip_model.textual_alpha.requires_grad = True
            trainable_params.append(clip_model.textual_alpha)

    print(f"Number of trainable tensors: {len(trainable_params)}")

    max_epochs = args.max_epochs  # 固定为 200 Epoch

    steps_per_epoch = len(train_loader)
    total_steps = max_epochs * steps_per_epoch

    print(f"Total Epochs: {max_epochs}")
    print(f"Steps per Epoch: {steps_per_epoch}")
    print(f"Total Steps: {total_steps}")

    optimizer = torch.optim.SGD(
            trainable_params,
            lr=0.002,
            momentum=0.9,
            weight_decay=5e-4,
            dampening=0,
            nesterov=False,
        )

    scheduler_cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max_epochs
    )

    scheduler = ConstantWarmupScheduler(
        optimizer,
        successor=scheduler_cosine,
        warmup_epoch=1,    # 前 1 个 epoch 是预热
        cons_lr=1e-5       # 预热期间学习率固定为 1e-5
    )


    best_acc_val = -1.
    scaler = torch.cuda.amp.GradScaler()

    for epoch in range(max_epochs):
        clip_model.train()
        acc_train = 0
        tot_samples = 0
        loss_epoch = 0.

        current_lr = scheduler.get_last_lr()[0]

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{max_epochs}", leave=False)

        for i, (images, targets) in enumerate(pbar):
            images, targets = images.cuda(), targets.cuda()

            output_dict = clip_model(images, targets)
            loss = output_dict["loss"]
            logits = output_dict['logits']

            acc_batch = cls_acc(logits, targets)
            acc_train += acc_batch * targets.shape[0]
            loss_epoch += loss.item() * targets.shape[0]
            tot_samples += targets.shape[0]

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()


            pbar.set_postfix({"Loss": f"{loss.item():.4f}", "LR": f"{current_lr:.6f}"})

        scheduler.step()

        if tot_samples > 0:
            acc_train /= tot_samples
            loss_epoch /= tot_samples
            if hasattr(clip_model, 'curv'):
                print(f'Epoch: {epoch+1}/{max_epochs} | LR: {current_lr:.6f} | Train Acc: {acc_train:.4f} | Loss: {loss_epoch:.4f} | Curv: {output_dict["logging"]["curv"]:.4f}')
            else:
                print(f'Epoch: {epoch+1}/{max_epochs} | LR: {current_lr:.6f} | Train Acc: {acc_train:.4f} | Loss: {loss_epoch:.4f} ')

        if val_loader is not None:
            acc_val = evaluate(args, clip_model, val_loader, dataset)
            print(f"**** Val accuracy: {acc_val:.2f}. ****\n")

            if acc_val > best_acc_val:
                best_acc_val = acc_val
                if args.save_path:
                    if not os.path.exists(args.save_path):
                        os.makedirs(args.save_path, exist_ok=True)

                    save_path = os.path.join(args.save_path, f'best_model_{model_name}.pth')

                    state_dict_to_save = {
                        'prompt_learner': clip_model.prompt_learner.state_dict()
                    }
                    if hasattr(clip_model, 'curv'):
                        state_dict_to_save['curv'] = clip_model.curv.data
                    if hasattr(clip_model, 'visual_alpha'):
                        state_dict_to_save['visual_alpha'] = clip_model.visual_alpha.data
                    if hasattr(clip_model, 'textual_alpha'):
                        state_dict_to_save['textual_alpha'] = clip_model.textual_alpha.data

                    torch.save(state_dict_to_save, save_path)

    print("Testing final model...")
    acc_test = evaluate(args, clip_model, test_loader, dataset)
    print(f"**** Final Test accuracy ({model_name}): {acc_test:.2f}. ****\n")

    if args.save_path:
        save_path = os.path.join(args.save_path, f'final_model_{model_name}.pth')
        state_dict_to_save = {
            'prompt_learner': clip_model.prompt_learner.state_dict()
        }
        if hasattr(clip_model, 'curv'):
            state_dict_to_save['curv'] = clip_model.curv.data
        if hasattr(clip_model, 'visual_alpha'):
            state_dict_to_save['visual_alpha'] = clip_model.visual_alpha.data
        if hasattr(clip_model, 'textual_alpha'):
            state_dict_to_save['textual_alpha'] = clip_model.textual_alpha.data

        torch.save(state_dict_to_save, save_path)



def run_adapter(args, clip_model, dataset, train_loader, val_loader, test_loader):
    """
    专门用于 CLIP-Adapter + MERU 的训练循环 (Epoch-based)
    训练目标: Adapter Layers + Hyperbolic Geometry Params
    """
    model_name = args.model_name
    print(f"[{model_name}] Setup phase...")

    if args.eval_only:
        print(f"Running in EVAL-ONLY mode ({model_name}).")

        checkpoint_path = os.path.join(args.save_path, f'best_model_{model_name}.pth')
        if not os.path.exists(checkpoint_path):
            checkpoint_path = os.path.join(args.save_path, f'final_model_{model_name}.pth')

        if os.path.exists(checkpoint_path):
            print(f"Loading checkpoint from: {checkpoint_path}")
            state_dict = torch.load(checkpoint_path, map_location=clip_model.device)

            if 'adapter' in state_dict:
                clip_model.adapter.load_state_dict(state_dict['adapter'], strict=True)
                print("Loaded Adapter weights.")
            else:
                print("Error: 'adapter' key not found in checkpoint.")

            if 'curv' in state_dict and hasattr(clip_model, 'curv'):
                clip_model.curv.data = state_dict['curv']
                print(f"Loaded curvature: {clip_model.curv.exp().item():.4f}")

            if 'visual_alpha' in state_dict and hasattr(clip_model, 'visual_alpha'):
                clip_model.visual_alpha.data = state_dict['visual_alpha']

            if 'textual_alpha' in state_dict and hasattr(clip_model, 'textual_alpha'):
                clip_model.textual_alpha.data = state_dict['textual_alpha']

            print(f"Weights loaded successfully.")
        else:
            raise FileNotFoundError(f"No alignment checkpoint in {args.save_path}")

        acc_test = evaluate(args, clip_model, test_loader, dataset)
        print(f"**** {args.dataset} Test accuracy ({model_name}): {acc_test:.2f}. ****\n")
        return

    print(f"Running {model_name} training loop (Epoch-based)...")

    for param in clip_model.clip.parameters():
        param.requires_grad = False

    trainable_params = []

    print("Unfreezing Adapter...")
    for name, param in clip_model.adapter.named_parameters():
        param.requires_grad = True
        trainable_params.append(param)

    if hasattr(clip_model, 'curv'):
        clip_model.curv.requires_grad = True
        trainable_params.append(clip_model.curv)
        print(f" - Added curv (init: {clip_model.curv.item():.4f})")

    if hasattr(clip_model, 'visual_alpha'):
        clip_model.visual_alpha.requires_grad = True
        trainable_params.append(clip_model.visual_alpha)

    if hasattr(clip_model, 'textual_alpha'):
        clip_model.textual_alpha.requires_grad = True
        trainable_params.append(clip_model.textual_alpha)

    print(f"Total trainable tensors: {len(trainable_params)}")
    if len(trainable_params) == 0:
        raise ValueError("Error: No trainable parameters found! Adapter might be frozen.")

    max_epochs = args.max_epochs  # 固定为 200 Epoch

    steps_per_epoch = len(train_loader)
    total_steps = max_epochs * steps_per_epoch

    print(f"Total Epochs: {max_epochs}")
    print(f"Steps per Epoch: {steps_per_epoch}")
    print(f"Total Steps: {total_steps}")

    optimizer = torch.optim.SGD(
            trainable_params,
            lr=0.002,
            momentum=0.9,
            weight_decay=5e-4,
            dampening=0,
            nesterov=False,
        )

    scheduler_cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max_epochs
    )

    scheduler = ConstantWarmupScheduler(
        optimizer,
        successor=scheduler_cosine,
        warmup_epoch=1,    # 前 1 个 epoch 是预热
        cons_lr=1e-5       # 预热期间学习率固定为 1e-5
    )


    best_acc_val = -1.
    scaler = torch.cuda.amp.GradScaler()

    for epoch in range(max_epochs):
        clip_model.train()
        acc_train = 0
        tot_samples = 0
        loss_epoch = 0.

        current_lr = scheduler.get_last_lr()[0]

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{max_epochs}", leave=False)

        for i, (images, targets) in enumerate(pbar):
            images, targets = images.cuda(), targets.cuda()

            output_dict = clip_model(images, targets)
            loss = output_dict["loss"]
            logits = output_dict['logits']

            acc_batch = cls_acc(logits, targets)
            acc_train += acc_batch * targets.shape[0]
            loss_epoch += loss.item() * targets.shape[0]
            tot_samples += targets.shape[0]

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()


            pbar.set_postfix({"Loss": f"{loss.item():.4f}", "LR": f"{current_lr:.6f}"})

        scheduler.step()


        if tot_samples > 0:
            acc_train /= tot_samples
            loss_epoch /= tot_samples

            if hasattr(clip_model, 'curv'):
                print(f'Epoch: {epoch+1}/{max_epochs} | LR: {current_lr:.6f} | Train Acc: {acc_train:.4f} | Loss: {loss_epoch:.4f} | Curv: {output_dict["logging"]["curv"]:.4f}')
            else:
                print(f'Epoch: {epoch+1}/{max_epochs} | LR: {current_lr:.6f} | Train Acc: {acc_train:.4f} | Loss: {loss_epoch:.4f} ')

        if val_loader is not None:
            acc_val = evaluate(args, clip_model, val_loader, dataset)
            print(f"**** Val accuracy: {acc_val:.2f}. ****\n")

            if acc_val > best_acc_val:
                best_acc_val = acc_val
                if args.save_path:
                    if not os.path.exists(args.save_path):
                        os.makedirs(args.save_path, exist_ok=True)

                    save_path = os.path.join(args.save_path, f'best_model_{model_name}.pth')

                    state_dict_to_save = {
                        'adapter': clip_model.adapter.state_dict(),
                    }
                    if hasattr(clip_model, 'curv'):
                        state_dict_to_save['curv'] = clip_model.curv.data
                    if hasattr(clip_model, 'visual_alpha'):
                        state_dict_to_save['visual_alpha'] = clip_model.visual_alpha.data
                    if hasattr(clip_model, 'textual_alpha'):
                        state_dict_to_save['textual_alpha'] = clip_model.textual_alpha.data

                    torch.save(state_dict_to_save, save_path)

    print("Testing final model...")
    acc_test = evaluate(args, clip_model, test_loader, dataset)
    print(f"**** Final Test accuracy ({model_name}): {acc_test:.2f}. ****\n")

    if args.save_path:
        save_path = os.path.join(args.save_path, f'final_model_{model_name}.pth')
        state_dict_to_save = {
            'adapter': clip_model.adapter.state_dict(),
        }
        if hasattr(clip_model, 'curv'):
            state_dict_to_save['curv'] = clip_model.curv.data
        if hasattr(clip_model, 'visual_alpha'):
            state_dict_to_save['visual_alpha'] = clip_model.visual_alpha.data
        if hasattr(clip_model, 'textual_alpha'):
            state_dict_to_save['textual_alpha'] = clip_model.textual_alpha.data
        torch.save(state_dict_to_save, save_path)

def run_lora(args, clip_model, dataset, train_loader, val_loader, test_loader):

    VALIDATION = True

    list_lora_layers = apply_lora(args, clip_model.clip)
    clip_model = clip_model.cuda()

    if args.eval_only:
        checkpoint_path = os.path.join(args.save_path, 'best_model_lora_only.pth')
        state_dict = torch.load(checkpoint_path, map_location=clip_model.device)
        clip_model.load_state_dict(state_dict, strict=False)
        if args.model_name == 'meru':
            print("curv", clip_model.curv.exp().detach())
        print(len(dataset.test))
        acc_test = evaluate(args, clip_model, test_loader, dataset)
        print("**** {} Test accuracy: {:.2f}. ****\n".format(args.dataset, acc_test))
        return

    mark_only_lora_as_trainable(clip_model.clip)
    total_iters = args.n_iters * args.shots

    trainable_params = get_lora_parameters(clip_model.clip)
    if args.model_name == 'meru':
        print("Adding Meru geometry parameters (curv, alpha) to optimizer...")

        if hasattr(clip_model, 'curv'):
            clip_model.curv.requires_grad = True
            trainable_params.append(clip_model.curv)
            print(f" - Added curv (init: {clip_model.curv.item():.4f})")

        if hasattr(clip_model, 'visual_alpha'):
            clip_model.visual_alpha.requires_grad = True
            trainable_params.append(clip_model.visual_alpha)
            print(" - Added visual_alpha")

        if hasattr(clip_model, 'textual_alpha'):
            clip_model.textual_alpha.requires_grad = True
            trainable_params.append(clip_model.textual_alpha)
            print(" - Added textual_alpha")


    optimizer = torch.optim.AdamW(trainable_params, weight_decay=1e-2, betas=(0.9, 0.999), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total_iters, eta_min=1e-6)

    best_acc_val, best_acc_test, best_acc_train = -1., 0., 0.
    best_epoch_val = 0

    scaler = torch.cuda.amp.GradScaler()
    count_iters = 0
    finish = False
    while count_iters < total_iters:
        clip_model.train()
        acc_train = 0
        tot_samples = 0
        loss_epoch = 0.
        curv = 0.
        for i, (images, targets) in enumerate(tqdm(train_loader)):

            images, targets = images.cuda(), targets.cuda()
            output_dict = clip_model(images, targets)
            loss = output_dict["loss"]
            logits = output_dict['logits']
            if args.model_name == 'meru':
                curv = output_dict["logging"]["curv"]
            acc_train += cls_acc(logits, targets) * targets.shape[0]
            loss_epoch += loss.item() * targets.shape[0]
            tot_samples += targets.shape[0]
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)

            scaler.update()
            scheduler.step()

            count_iters += 1

            if count_iters == total_iters:
                break

        if count_iters < total_iters:
            acc_train /= tot_samples
            loss_epoch /= tot_samples
            current_lr = scheduler.get_last_lr()[0]
            if args.model_name == 'meru':
                print('Iter: {} LR: {:.6f}, Acc: {:.4f}, Loss: {:.4f}, Curv: {:.4f}'.format(count_iters, current_lr, acc_train, loss_epoch, curv))
            else:
                print('Iter: {} LR: {:.6f}, Acc: {:.4f}, Loss: {:.4f}'.format(count_iters, current_lr, acc_train, loss_epoch))


        if VALIDATION:
            clip_model.eval()
            acc_val = evaluate(args, clip_model, val_loader, dataset)
            print("**** Val accuracy: {:.2f}. ****\n".format(acc_val))

            if acc_val > best_acc_val:
                best_acc_val = acc_val

                if args.save_path != None:

                    if not os.path.exists(args.save_path):
                        os.makedirs(args.save_path, exist_ok=True)
                    save_path = os.path.join(args.save_path, 'best_model_lora_only.pth')
                    trainable_weights = lora_state_dict(clip_model, bias='all') # save lora and bias
                    if args.model_name == 'meru':
                        trainable_weights['curv'] = clip_model.state_dict()['curv']
                        trainable_weights['visual_alpha'] = clip_model.state_dict()['visual_alpha']
                        trainable_weights['textual_alpha'] = clip_model.state_dict()['textual_alpha']
                    torch.save(trainable_weights, save_path)

            elif acc_val == best_acc_val and acc_train > best_acc_train:

                if args.save_path != None:

                    if not os.path.exists(args.save_path):
                        os.makedirs(args.save_path, exist_ok=True)
                    save_path = os.path.join(args.save_path, 'best_model_lora_only.pth')
                    trainable_weights = lora_state_dict(clip_model, bias='all') # save lora and bias
                    if args.model_name == 'meru':
                        trainable_weights['curv'] = clip_model.state_dict()['curv']
                        trainable_weights['visual_alpha'] = clip_model.state_dict()['visual_alpha']
                        trainable_weights['textual_alpha'] = clip_model.state_dict()['textual_alpha']
                    torch.save(trainable_weights, save_path)


    acc_test = evaluate(args, clip_model, test_loader, dataset)
    print("**** Final-model test accuracy: {:.2f}. ****\n".format(acc_test))

    if args.save_path != None:

        if not os.path.exists(args.save_path):
            os.makedirs(args.save_path, exist_ok=True)
        save_path = os.path.join(args.save_path, 'final_model_lora_only.pth')
        trainable_weights = lora_state_dict(clip_model, bias='all') # save lora and bias
        if args.model_name == 'meru':
            trainable_weights['curv'] = clip_model.state_dict()['curv']
            trainable_weights['visual_alpha'] = clip_model.state_dict()['visual_alpha']
            trainable_weights['textual_alpha'] = clip_model.state_dict()['textual_alpha']
        torch.save(trainable_weights, save_path)

    return



def main():

    args = get_arguments()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.device = device
    set_random_seed(args.seed)
    os.makedirs(args.save_path, exist_ok=True)
    import json
    with open(os.path.join(args.save_path, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    print("Preparing dataset.")

    _, preprocess = clip.load(args.backbone)
    dataset = build_dataset(args.dataset, args.root_path, args.shots, preprocess)
    model = build_model(args, dataset.classnames, dataset.template[0]).cuda()

    if args.dataset == 'imagenet':
        if args.model_name in ['cocoop', 'cocoop_meru']:
            val_loader = torch.utils.data.DataLoader(dataset.val, batch_size=32, num_workers=args.num_workers, shuffle=False, pin_memory=True)
            test_loader = torch.utils.data.DataLoader(dataset.test, batch_size=32, num_workers=args.num_workers, shuffle=False, pin_memory=True)
        else:
            val_loader = torch.utils.data.DataLoader(dataset.val, batch_size=256, num_workers=args.num_workers, shuffle=False, pin_memory=True)
            test_loader = torch.utils.data.DataLoader(dataset.test, batch_size=256, num_workers=args.num_workers, shuffle=False, pin_memory=True)

    else:

        if args.model_name in ['cocoop', 'cocoop_meru']:
            val_loader = build_data_loader(data_source=dataset.val, batch_size=64, is_train=False, tfm=preprocess, shuffle=False,  num_workers=args.num_workers)
            test_loader = build_data_loader(data_source=dataset.test, batch_size=64, is_train=False, tfm=preprocess, shuffle=False,  num_workers=args.num_workers)
        else:
            val_loader = build_data_loader(data_source=dataset.val, batch_size=256, is_train=False, tfm=preprocess, shuffle=False,  num_workers=args.num_workers)
            test_loader = build_data_loader(data_source=dataset.test, batch_size=256, is_train=False, tfm=preprocess, shuffle=False,  num_workers=args.num_workers)
    train_loader = None
    if not args.eval_only:
        train_tranform = transforms.Compose([
            transforms.RandomResizedCrop(size=224, scale=(0.08, 1), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711))
        ])

        if args.dataset == 'imagenet':
            train_loader = torch.utils.data.DataLoader(dataset.train_x, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=True, pin_memory=True)
        else:
            train_loader = build_data_loader(data_source=dataset.train_x, batch_size=args.batch_size, tfm=train_tranform, is_train=True, shuffle=True, num_workers=args.num_workers)

    if args.model_name in ['coop', 'cocoop', 'coop_meru', 'cocoop_meru']:
        run_coop(args, clip_model=model, dataset=dataset, train_loader=train_loader, test_loader=test_loader, val_loader=val_loader)
    elif args.model_name in ['clipadapter', 'clipadapter_meru']:
        run_adapter(args, clip_model=model, dataset=dataset, train_loader=train_loader, test_loader=test_loader, val_loader=val_loader)
    else:
        run_lora(args, clip_model=model, dataset=dataset, train_loader=train_loader, test_loader=test_loader, val_loader=val_loader)

if __name__ == '__main__':
    main()

