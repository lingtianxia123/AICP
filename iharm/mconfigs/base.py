from iharm.model.base import AICP_param
from iharm.model.base import AdaIntNet, SepLutNet
BMCONFIGS = {

########################
###### ViT-based #######
########################
    'ViT_aicp_param': {
        'model': AICP_param,
        'params': {'backbone_type': 'ViT',
                   'input_normalization': {'mean': [0, 0, 0], 'std': [1, 1, 1]},
                   'linear_num': 9,
                   'clamp': True, 'color_space': 'RGB', 'use_attn': False
                   },
        'data': {'color_space': 'RGB'}
    },
    'ViT_adaint': {
        'model': AdaIntNet,
        'params': {'backbone_type': 'ViT',
                   'input_normalization': {'mean': [0, 0, 0], 'std': [1, 1, 1]},
                   'linear_num': 9,
                   'clamp': True, 'color_space': 'RGB', 'use_attn': False
                   },
        'data': {'color_space': 'RGB'}
    },

    'ViT_seplut': {
        'model': SepLutNet,
        'params': {'backbone_type': 'ViT',
                   'input_normalization': {'mean': [0, 0, 0], 'std': [1, 1, 1]},
                   'linear_num': 9,
                   'clamp': True, 'color_space': 'RGB', 'use_attn': False
                   },
        'data': {'color_space': 'RGB'}
    },
}