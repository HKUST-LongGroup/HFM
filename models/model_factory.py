"""Hyperbolic adaptation models used by the HFM training pipeline."""
from models.meru import Meru
from models.coop_meru import COOP_MERU
from models.cocoop_meru import COCOOP_MERU
from models.clip_adapter_meru import CLIPAdapter_MERU

def build_model(config, classnames, template):
    models = {'meru': Meru, 'coop_meru': COOP_MERU,
              'cocoop_meru': COCOOP_MERU, 'clipadapter_meru': CLIPAdapter_MERU}
    return models[config.model_name](config, classnames, template)
