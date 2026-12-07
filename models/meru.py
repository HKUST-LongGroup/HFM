import torch
import clip
import math
import models.lorentz as L
import torch.nn as nn
from loralib.utils import *

class Meru(nn.Module):

    def __init__(self, config, classnames=None, prompt_template=None):
        super().__init__()
        self.clip, self.preprocess = clip.load(config.backbone)
        self.device = self.clip.logit_scale.device
        # freeze clip's parameters


        self.class_tokens=self.construct_prompt(classnames=classnames, template=prompt_template)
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


    def construct_prompt(self, classnames, template):
        prompts = [template.format(classname.replace('_', ' ')) for classname in classnames]
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            class_prompt_tokens = clip.tokenize(prompts).cuda()
        return class_prompt_tokens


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
        self.curv.data = torch.clamp(self.curv.data, **self._curv_minmax)
        _curv = self.curv.exp()

        # Clamp scaling factors such that they do not up-scale the feature norms.
        # Once `exp(scale) = 1`, they can simply be removed during inference.
        self.visual_alpha.data = torch.clamp(self.visual_alpha.data, max=0.0)
        self.textual_alpha.data = torch.clamp(self.textual_alpha.data, max=0.0)

        # shape: (batch_size, embed_dim)
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            image_feats = self.clip.encode_image(images)
            text_feats = self.clip.encode_text(self.class_tokens.to(self.device))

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

