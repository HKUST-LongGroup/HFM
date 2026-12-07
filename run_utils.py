
import random
import argparse
import numpy as np
import torch





def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def get_arguments():

    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', default=1, type=int)
    parser.add_argument('--root_path', type=str, default='')
    parser.add_argument('--dataset', type=str, default='dtd')
    parser.add_argument('--shots', default=16, type=int)
    parser.add_argument('--backbone', default='ViT-B/16', type=str)
    parser.add_argument('--lr', default=2e-4, type=float)
    parser.add_argument('--n_iters', default=500, type=int)
    parser.add_argument('--epochs', default=500, type=int)
    parser.add_argument('--batch_size', default=32, type=int)
    parser.add_argument('--position', type=str, default='all', choices=['bottom', 'mid', 'up', 'half-up', 'half-bottom', 'all', 'top3'], help='where to put the LoRA modules')
    parser.add_argument('--encoder', type=str, choices=['text', 'vision', 'both'], default='both')
    parser.add_argument('--params', metavar='N', type=str, nargs='+', default=['q', 'k', 'v'], help='list of attention matrices where putting a LoRA')
    parser.add_argument('--r', default=2, type=int, help='the rank of the low-rank matrices')
    parser.add_argument('--alpha', default=1, type=int, help='scaling (see LoRA paper)')
    parser.add_argument('--dropout_rate', default=0.25, type=float, help='dropout rate applied before the LoRA module')

    parser.add_argument('--save_path', default=None, help='path to save the lora modules after training, not saved if None')
    parser.add_argument('--filename', default='lora_weights', help='file name to save the lora weights (.pt extension will be added)')

    parser.add_argument('--eval_only', default=False, action='store_true', help='only evaluate the LoRA modules (save_path should not be None)')


    parser.add_argument("--curv_init", help="curv_init", type=float, default=1.0)
    parser.add_argument("--learn_curv", help="learn curv", default=True)
    parser.add_argument("--entail_weight", help="entail_weight", type=float, default=0.1)
    parser.add_argument("--stepsize", help="step size", type=float, default=0.1)
    parser.add_argument("--hfm_name", help="hyperbolic flow matching name", type=str, default='hfm')
    parser.add_argument("--embed_dim", help="embedding dimension of clip", type=int, default=512)
    parser.add_argument('--model_name', default='meru', choices=['meru', 'coop_meru', 'cocoop_meru', 'clipadapter_meru'])



    parser.add_argument("--max_epochs", help="max epochs", type=int, default=200)
    parser.add_argument('--num_workers', default=8, type=int)
    parser.add_argument('--blocks', default=24, type=int)
    parser.add_argument('--warmup_epochs', default=1, type=int)
    parser.add_argument('--checkpoint_root', default='./checkpoints')
    parser.add_argument('--cache_root', default='./data/features')
    parser.add_argument('--max_steps', default=10, type=int)
    args = parser.parse_args()
    if not args.save_path:
        parser.error('--save_path is required (alignment checkpoint directory)')
    if not 0 < args.stepsize < 1:
        parser.error('--stepsize must be between 0 and 1')
    if min(args.shots, args.batch_size, args.epochs, args.n_iters, args.max_epochs, args.max_steps, args.blocks) < 1:
        parser.error('shots, batch size, training lengths, max_steps and blocks must be positive')
    if args.warmup_epochs < 0 or args.num_workers < 0:
        parser.error('warmup_epochs and num_workers must be nonnegative')

    return args



