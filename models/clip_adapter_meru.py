import torch
import torch.nn as nn
import torch.nn.functional as F
import clip
import math
import models.lorentz as L  # 确保你有这个模块


CUSTOM_TEMPLATES = {
    'oxford_pets': 'a photo of a {}, a type of pet.',
    'oxford_flowers': 'a photo of a {}, a type of flower.',
    'fgvc': 'a photo of a {}, a type of aircraft.',
    'dtd': '{} texture.',
    'eurosat': 'a centered satellite photo of {}.',
    'stanford_cars': 'a photo of a {}.',
    'food101': 'a photo of {}, a type of food.',
    'sun397': 'a photo of a {}.',
    'caltech101': 'a photo of a {}.',
    'ucf101': 'a photo of a person doing {}.',
    'imagenet': 'a photo of a {}.',
}


class Adapter(nn.Module):
    def __init__(self, c_in, reduction=4):
        super(Adapter, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(c_in, c_in // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(c_in // reduction, c_in, bias=False),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.fc(x)
        return x

class CLIPAdapter_MERU(nn.Module):
    def __init__(self, config, classnames=None, prompt_template=None):
        super().__init__()
        # 1. 加载 CLIP Backbone
        self.clip, self.preprocess = clip.load(config.backbone)
        self.device = self.clip.logit_scale.device

        # 2. 冻结 CLIP 参数
        for param in self.clip.parameters():
            param.requires_grad = False

        self.dataset = config.dataset
        # 3. 初始化 Prompt (Fixed Template)
        self.class_tokens = self.construct_prompt(classnames=classnames, template=prompt_template)

        # 4. 初始化 Adapter
        # Adapter 用于微调 CLIP 输出的欧氏空间特征
        self.adapter = Adapter(self.clip.visual.output_dim, 4).float()
        self.ratio = 0.2 # Residual ratio (可作为 config 参数)

        # 5. 初始化 MERU 组件 (Geometry Parameters)
        self.curv = nn.Parameter(
            torch.tensor(config.curv_init).log(), requires_grad=config.learn_curv
        )
        self._curv_minmax = {
            "max": math.log(config.curv_init * 10),
            "min": math.log(config.curv_init / 10),
        }

        # Scaling factors for projection
        # 使用 0.5 初始化有助于训练稳定性
        self.visual_alpha = nn.Parameter(torch.tensor(config.embed_dim**-0.5).log() * 0.5)
        self.textual_alpha = nn.Parameter(torch.tensor(config.embed_dim**-0.5).log() * 1.0)

        self.entail_weight = config.entail_weight

    def construct_prompt(self, classnames, template):
        temp = CUSTOM_TEMPLATES[self.dataset]
        prompts = [temp.format(classname.replace('_', ' ')) for classname in classnames]
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            class_prompt_tokens = clip.tokenize(prompts).cuda()
        return class_prompt_tokens

    def project_to_hyper(self, feats=None, modality='image'):
        """
        [MERU Component]
        将欧氏空间特征投影到双曲空间 (Lorentz Model)
        """
        if modality == 'image':
            scaling_factor = self.visual_alpha.exp()
        else:
            scaling_factor = self.textual_alpha.exp()

        feats = feats * scaling_factor

        # 投影必须在 FP32 下进行以保证数值稳定性
        with torch.autocast(self.device.type, dtype=torch.float32):
            feats = L.exp_map0(feats, self.curv.exp())

        return feats

    def forward(self, images, targets):
        # 1. 更新/截断几何参数
        self.curv.data = torch.clamp(self.curv.data, **self._curv_minmax)
        _curv = self.curv.exp()

        self.visual_alpha.data = torch.clamp(self.visual_alpha.data, max=0.0)
        self.textual_alpha.data = torch.clamp(self.textual_alpha.data, max=0.0)

        # 2. 提取特征 & 应用 Adapter
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            # A. Image Features
            image_feats_raw = self.clip.encode_image(images)

            # --- CLIP-Adapter Logic ---
            # 应用 Adapter 进行残差连接
            x_adapt = self.adapter(image_feats_raw)
            image_feats = self.ratio * x_adapt + (1 - self.ratio) * image_feats_raw

            image_feats_lor = self.project_to_hyper(image_feats, modality='image')
            # 归一化 (为了让 MERU 的 alpha 参数完全控制模长，通常先归一化到单位球)
            image_feats = image_feats / image_feats.norm(dim=-1, keepdim=True)
            # --------------------------

            # B. Text Features
            text_feats = self.clip.encode_text(self.class_tokens.to(self.device))
            text_feats_lor = self.project_to_hyper(text_feats, modality='text')

        with torch.autocast(self.device.type, dtype=torch.float32):
            # 4. 计算 Logits (Negative Hyperbolic Distance)
            # MERU 使用 -dist 作为相似度
            dist = L.pairwise_dist(image_feats_lor, text_feats_lor, _curv)
            logits = -dist * self.clip.logit_scale.exp()

            # 5. 计算 Losses
            # A. Contrastive Loss
            contrastive_loss = F.cross_entropy(logits, targets)

            # B. Entailment Loss (Hyperbolic Cone Entailment)
            # 选择与 Ground Truth 对应的文本特征
            couple_text_feats = text_feats_lor[targets]

            # 计算是否在蕴含锥内
            _angle = L.oxy_angle(couple_text_feats, image_feats_lor, _curv)
            _aperture = L.half_aperture(couple_text_feats, _curv)

            # ReLU(_angle - _aperture): 如果角度超出孔径，产生惩罚
            entailment_loss = torch.clamp(_angle - _aperture, min=0).mean()

            loss = contrastive_loss
            if self.entail_weight > 0:
                loss = loss + self.entail_weight * entailment_loss

        return {
            "loss": loss,
            "logging": {
                "contrastive_loss": contrastive_loss.item(),
                "entailment_loss": entailment_loss.item(),
                "curv": _curv.item(),
            },
            "logits": logits
        }
