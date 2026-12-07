import torch
import torch.nn as nn
import torch.nn.functional as F
import clip
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer
import models.lorentz as L # 保留你的 import
import math

_tokenizer = _Tokenizer()

class TextEncoder(nn.Module):
    """
    修改版的 TextEncoder，用于接受 Embedding 形式的输入 (Prompts)，
    而不是原始的 Token ID。
    """
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts):
        # prompts shape: [batch_size, n_ctx, dim]
        # 加上位置编码
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)

        # x.shape = [batch_size, n_ctx, transformer.width]
        # 从 EOT (End of Text) token 位置提取特征
        # tokenized_prompts.argmax(dim=-1) 找到的是 eot_token 的索引
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection

        return x

class PromptLearner(nn.Module):
    """
    CoOp 的核心模块：学习 Context Vectors (ctx)
    """
    def __init__(self, config, classnames, clip_model):
        super().__init__()
        n_cls = len(classnames)
        n_ctx = 16
        dtype = clip_model.dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]


        ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype,device=config.device)
        nn.init.normal_(ctx_vectors, std=0.02)
        prompt_prefix = " ".join(["X"] * n_ctx)

        self.ctx = nn.Parameter(ctx_vectors)  # 这是一个可学习的参数！

        # 准备类别名称的 Embedding (这部分是固定的)
        classnames = [name.replace("_", " ") for name in classnames]
        name_lens = [len(_tokenizer.encode(name)) for name in classnames]
        prompts = [prompt_prefix + " " + name + "." for name in classnames]

        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts])
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)

        # 注册 buffer，不参与梯度更新
        self.register_buffer("token_prefix", embedding[:, :1, :])  # SOS
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx :, :])  # CLS, EOS

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized_prompts
        self.name_lens = name_lens

    def forward(self):
        ctx = self.ctx
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)

        prefix = self.token_prefix
        suffix = self.token_suffix

        # 拼接 Prompt: [SOS] + [CTX] + [CLASS] + [EOS]
        prompts = torch.cat(
                [
                    prefix,  # (n_cls, 1, dim)
                    ctx,     # (n_cls, n_ctx, dim)
                    suffix,  # (n_cls, *, dim)
                ],
                dim=1,
            )


        return prompts

class COOP_MERU(nn.Module):
    def __init__(self, config, classnames=None, prompt_template=None):
        super().__init__()
        # 1. 加载 CLIP 模型
        # 注意：先加载到 CPU，防止初始化时显存溢出，最后统一 to(device)
        self.clip, self.preprocess = clip.load(config.backbone, device='cpu')

        # 2. 冻结整个 CLIP 模型参数
        for param in self.clip.parameters():
            param.requires_grad = False

        # 3. 初始化 CoOp 模块
        # 注意：config 需要包含 N_CTX 等参数，如果没有，PromptLearner 会使用默认值
        self.prompt_learner = PromptLearner(config, classnames, self.clip)
        self.text_encoder = TextEncoder(self.clip)

        self.logit_scale = self.clip.logit_scale

        # 设备管理
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.clip.to(self.device)
        self.prompt_learner.to(self.device)
        self.text_encoder.to(self.device)
        self.image_encoder = self.clip.visual

        # 你的 PromptLearner 中的 class_tokens 实际上现在是动态生成的
        # 为了兼容你原来的 self.class_tokens 引用，我们可以存一个 dummy 或者直接在 forward 里调用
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
        prompts = self.prompt_learner()

        self.curv.data = torch.clamp(self.curv.data, **self._curv_minmax)
        _curv = self.curv.exp()

        # Clamp scaling factors such that they do not up-scale the feature norms.
        # Once `exp(scale) = 1`, they can simply be removed during inference.
        self.visual_alpha.data = torch.clamp(self.visual_alpha.data, max=0.0)
        self.textual_alpha.data = torch.clamp(self.textual_alpha.data, max=0.0)

        # shape: (batch_size, embed_dim)
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            image_feats = self.image_encoder(images)
            text_feats =  self.text_encoder(prompts, self.tokenized_prompts)

        text_feats_lor = self.project_to_hyper(text_feats, modality='text')
        image_feats_lor = self.project_to_hyper(image_feats, modality='image')

        with torch.autocast(self.device.type, dtype=torch.float32):
            # Compute logits for contrastive loss.
            logits = -L.pairwise_dist(image_feats_lor, text_feats_lor, _curv) * self.clip.logit_scale.exp()
            batch_size = image_feats.shape[0]

            contrastive_loss = nn.functional.cross_entropy(logits, targets)


            couple_text_feats = text_feats_lor[targets]
            # # Hyperbolic entailment loss: text should entail matching image.
            _angle = L.oxy_angle(couple_text_feats, image_feats_lor, _curv)
            _aperture = L.half_aperture(couple_text_feats, _curv)
            entailment_loss = torch.clamp(_angle - _aperture, min=0).mean()

            loss = contrastive_loss
            if self.entail_weight > 0:
                loss = loss + self.entail_weight * entailment_loss

        return {
            "loss": loss,
            "logging": {
                "contrastive_loss": contrastive_loss,
                "entailment_loss": entailment_loss,
                "curv": _curv,
            },
            "logits": logits
        }
