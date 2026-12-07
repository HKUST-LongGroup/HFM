import datetime
import torch
import json
import os
import random
import sys
import numpy as np
class SimpleLogger:
    """一个简单的日志记录器，同时打印到控制台和文件。"""
    def __init__(self, log_path='training.log'):
        self.terminal = sys.stdout
        self.log_file = open(log_path, "a")  # 使用 'a' 模式追加

    def write(self, message):
        self.terminal.write(message)
        self.log_file.write(message)

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()

def set_seed(seed):
    """
    Sets the seed for various random number generators to ensure reproducibility.
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)  # Numpy module.
    random.seed(seed)  # Python random module.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

class DefaultConfig:
    def __init__(self):
        self.epochs = 600
        self.warmup_epochs = 1
        self.batch_size = 32
        self.lr = 2e-4
        self.weight_decay = 0.01
        self.optimizer = 'adamw'
        self.seed = 1

        self.clip_type = "ViT-B/16"
        self.dataset = 'dtd'
        self.shots = 16
        self.num_interpolation = 0  #
        self.target_prompt = 'a photo of a {}.' #"a photo of a {}." #coop: using coop's embedding, "a photo of {}", "This is an {}"
        self.blocks = 24
        self.target_scale = True # True: scale the magnitude of the target to [0.5,1.5]

        self.device = 'cuda' if torch.cuda.is_available() else "cpu"

        self.mixup = "none" # where to perform the mixup: None, images, features
        self.time_sample="continuous"

        self.model_name = "meru"
        self.root_path = "./data/few-shot-learning-dataset"
        self.dataset = "food101"
        self.backbone = "ViT-B/16"
        self.ckpt_path = None
        self.stepsize = 0.05
        self.hfm_name = "hyper_geodesic"
        self.hfm_dir =  ""

    def save(self, file_path=None):
        """将配置保存到JSON文件"""
        if file_path is None:
            os.makedirs(self.hfm_dir, exist_ok=True)
            file_path = os.path.join(self.hfm_dir, 'config.json')

        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(self.__dict__, f, indent=4)
        print(f"Config saved to {file_path}")

    @classmethod
    def from_json(cls, file_path):
        """从JSON文件加载配置"""
        with open(file_path, 'r', encoding='utf-8') as f:
            attrs = json.load(f)

        config = cls()
        config.__dict__.update(attrs)

        print(f"Config loaded from {file_path}")
        return config
    def __str__(self):
        """
        返回一个格式化好的字符串，用于打印类的所有配置。
        """
        settings = "\n".join([f"{key}: {value}" for key, value in self.__dict__.items()])
        return f"===== Config Settings =====\n{settings}\n==========================="
