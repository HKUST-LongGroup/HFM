import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
import clip
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer
import models.lorentz as L
import math
from einops import pack, repeat, rearrange

_tokenizer = _Tokenizer()

class TextEncoder(nn.Module):
    """
    与 CoOp 相同，接受 Embedding 输入
    """
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts, image_len):

        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)
        x = rearrange(x, '(b c) n d -> b c n d', b=image_len)  # (batch_size, n_cls, 77, dim)

        x = x[:,torch.arange(x.shape[1]), tokenized_prompts.argmax(dim=-1),:] @ self.text_projection  # (batch_size, n_cls, dim)

        return x

class PromptLearner(nn.Module):
    """
    CoCoOp 的核心：Context 依赖于 Image Features
    """
    def __init__(self, config, classnames, clip_model):
        super().__init__()
        self.n_cls = len(classnames)
        vis_dim = clip_model.visual.output_dim
        prompt_prefix = "a photo of a"
        self.n_ctx = len(prompt_prefix.split(" "))

        self.meta_net = nn.Sequential(OrderedDict([
            ("linear1", nn.Linear(vis_dim, vis_dim // 16)),
            ("relu", nn.ReLU(inplace=True)),
            ("linear2", nn.Linear(vis_dim // 16, vis_dim))
        ]))

        self.ctx = nn.Parameter(torch.randn(self.n_ctx, vis_dim))
        classnames = [name.replace("_", " ") for name in classnames]
        prompts = [prompt_prefix + " " + name + "." for name in classnames]

        self.tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts]).to('cuda')
        with torch.no_grad():
            embedding = clip_model.token_embedding(self.tokenized_prompts).float()

        # These token vectors will be saved when in save_model(),
        self.register_buffer("token_prefix", embedding[:, :1, :])  # SOS
        self.register_buffer("token_suffix", embedding[:, 1 + self.n_ctx :, :])  # CLS, EOS



    def forward(self, im_features):

        bias = self.meta_net(im_features)  # (batch, ctx_dim)
        bias = repeat(bias, 'b d -> b n d', n=self.n_ctx) # (batch, n_ctx, ctx_dim)
        ctx = repeat(self.ctx, 'n d -> b n d', b=im_features.size(0))  # (batch, n_ctx, ctx_dim)
        ctx_shifted = ctx + bias           # (batch, n_ctx, ctx_dim)
        ctx_shifted = repeat(ctx_shifted, 'b n d -> b c n d', c=self.n_cls)  # (batch, n_cls, n_ctx, ctx_dim)

        prefix = repeat(self.token_prefix, 'c 1 d -> b c 1 d', b=im_features.size(0))  # (batch, n_cls, 1, ctx_dim)
        suffix = repeat(self.token_suffix, 'c s d -> b c s d', b=im_features.size(0))  # (batch, n_cls, s, ctx_dim)

        prompts, _ = pack([prefix, ctx_shifted, suffix], 'b c * d')


        return prompts # (batch_size, n_cls, 77, ctx_dim)


class COCOOP_MERU(nn.Module):
    def __init__(self, config, classnames=None, prompt_template=None):
        super().__init__()
        # 1. 加载 CLIP
                # 设备管理
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.clip, self.preprocess = clip.load(config.backbone, device='cpu')

        # 2. 冻结 CLIP 参数
        for param in self.clip.parameters():
            param.requires_grad = False

        self.clip.to(self.device)
        # 3. 初始化 CoCoOp Prompt Learner
        self.prompt_learner = PromptLearner(config, classnames, self.clip)
        self.text_encoder = TextEncoder(self.clip)

        self.logit_scale = self.clip.logit_scale

        self.prompt_learner = self.prompt_learner.float()
        self.prompt_learner.to(self.device)
        self.text_encoder.to(self.device)
        self.image_encoder = self.clip.visual
        # Tokenized prompts (用于 Text Encoder 找 EOT 位置)
        # 需要将其放到 device 上
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts.to(self.device)

        self.curv = nn.Parameter(
            torch.tensor(config.curv_init).log(), requires_grad=config.learn_curv
        )
        self._curv_minmax = {
            "max": math.log(config.curv_init * 10),
            "min": math.log(config.curv_init / 10),
        }
        self.visual_alpha = nn.Parameter(torch.tensor(config.embed_dim**-0.5).log() * 0.5)
        self.textual_alpha = nn.Parameter(torch.tensor(config.embed_dim**-0.5).log() * 1.0)
        self.entail_weight = config.entail_weight

    def project_to_hyper(self, feats=None, modality='image'):
        if modality == 'image':
            scaling_factor = self.visual_alpha.exp()
        else:
            scaling_factor = self.textual_alpha.exp()
        feats = feats * scaling_factor
        with torch.autocast(self.device.type, dtype=torch.float32):
            feats = L.exp_map0(feats, self.curv.exp())

            return feats

    def forward(self, images, targets):
        # 1. 钳制并获取曲率
        self.curv.data = torch.clamp(self.curv.data, **self._curv_minmax)
        _curv = self.curv.exp()

        # 2. 图像编码 (Image Encoding)
        # 使用 Mixed Precision 提取特征
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            image_feats = self.image_encoder(images) # [Batch, Dim]

        image_feats_lor = self.project_to_hyper(image_feats.float(), modality='image') # [Batch, Dim]

        # 3. 动态 Prompt 生成 (CoCoOp)
        # prompt_learner 根据图像特征生成 Context
        # 注意：这里传入的是原始的欧氏空间图像特征
        prompts = self.prompt_learner(image_feats.float())
        tokenized_prompts = self.tokenized_prompts

        # 4. 文本编码 (Text Encoding)
        # 将 Batch 和 Class 维度展平以通过 Transformer 加速并行
        prompts_flat = rearrange(prompts, 'b c n d -> (b c) n d')

        # TextEncoder 内部会处理位置编码和 Transformer，并 Reshape 回 [Batch, N_cls, Dim]
        text_feats = self.text_encoder(prompts_flat, tokenized_prompts, images.size(0))

        # 投影到双曲空间
        text_feats_lor = self.project_to_hyper(text_feats.float(), modality='text') # [Batch, N_cls, Dim]

        # 5. 计算 Logits (Negative Hyperbolic Distance)
        # 我们需要计算每张图片 i 与其对应的所有类别文本特征 text[i, :] 之间的距离
        # image_feats_lor: [B, D] -> [B, 1, D]
        # text_feats_lor:  [B, N_cls, D]
        # dists: [B, N_cls]

        # 利用广播机制计算距离
        dists = L.dist(image_feats_lor.unsqueeze(1), text_feats_lor, k=_curv)

        # MERU 逻辑: Logits = -Distance * Scale
        logits = -dists * self.logit_scale.exp()

        # 6. 计算损失
        # A. 对比损失 (Contrastive Loss / Cross Entropy)
        loss_contrastive = F.cross_entropy(logits, targets)

        # B. 蕴含损失 (Hyperbolic Entailment Loss)
        # 提取 Ground Truth 对应的文本特征用于计算蕴含关系
        # batch_indices: [0, 1, ..., B-1]
        batch_indices = torch.arange(images.size(0), device=images.device)
        target_text_feats = text_feats_lor[batch_indices, targets] # [Batch, Dim]

        # 计算角度 (Angle) 和 孔径 (Aperture)
        # 逻辑：图像特征应当包含在文本特征定义的双曲锥 (Cone) 内部
        _angle = L.oxy_angle(target_text_feats, image_feats_lor, _curv)
        _aperture = L.half_aperture(target_text_feats, _curv)

        # 如果角度超出孔径，产生惩罚
        loss_entailment = torch.clamp(_angle - _aperture, min=0).mean()

        # 总损失
        loss = loss_contrastive
        if self.entail_weight > 0:
            loss = loss + self.entail_weight * loss_entailment

        return {
            "loss": loss,
            "logits": logits,
            "logging": {
                "contrastive_loss": loss_contrastive.item(),
                "entailment_loss": loss_entailment.item(),
                "curv": _curv.item()
            }
        }
