from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLModel, Qwen2_5_VLConfig, Qwen2_5_VLPreTrainedModel
import torch.nn as nn
import torch
from typing import Any, Callable, Optional, Union

class ConnectorQwen2_5_VLModel(Qwen2_5_VLModel):
    def __init__(self, config: Qwen2_5_VLConfig):
        super().__init__(config)
        self.connector = nn.Sequential(
            nn.Linear(config.vision_config.out_hidden_size * 3, config.vision_config.out_hidden_size),
            nn.GELU(),
            nn.Linear(config.vision_config.out_hidden_size, config.vision_config.out_hidden_size)
        )
        self.language_model.connector = self.connector
        self.hs_list = []
        self.config = config

        self.post_init()
        

    def get_image_features(self, pixel_values: torch.FloatTensor, image_grid_thw: Optional[torch.LongTensor] = None):
        """
        Encodes images into continuous embeddings that can be forwarded to the language model.

        Args:
            pixel_values (`torch.FloatTensor` of shape `(batch_size, num_channels, image_size, image_size)`):
                The tensors corresponding to the input images.
            image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`, *optional*):
                The temporal, height and width of feature shape of each image in LLM.
        """
        pixel_values = pixel_values.type(self.visual.dtype)

        def hook_fn(module, inp, out):
            self.hs_list.append(out)

        handles = [blk.register_forward_hook(hook_fn) for blk in self.visual.blocks]
        
        image_embeds = self.visual(pixel_values, grid_thw=image_grid_thw)

        for blk in handles:
            blk.remove()

        assert len(self.hs_list) == 32

        device = image_embeds.device
        self.hs_list = [hidden_state.to(device = device) for hidden_state in self.hs_list]
        hidden = torch.stack(self.hs_list, dim=0)
        # print(hidden.shape)
        # print(image_embeds.shape)
        g1 = hidden[0:16, :, :]
        g2 = hidden[16:32, :, :]
        image_features_1 = g1.mean(dim=0)
        image_features_2 = g2.mean(dim=0)

        image_features_1 = image_features_1.cuda()
        image_features_2 = image_features_2.cuda()

        image_features_1 = self.visual.merger(image_features_1)
        image_features_2 = self.visual.merger(image_features_2)

        window_index, _ = self.visual.get_window_index(image_grid_thw)
        reverse_indices = torch.argsort(window_index)
        image_features_1 = image_features_1[reverse_indices, :]
        image_features_2 = image_features_2[reverse_indices, :]

        # device = next(self.connector.parameters()).device
        image_embeds = torch.cat([image_embeds, image_features_1, image_features_2], dim=-1)
        image_embeds = self.connector(image_embeds)

        split_sizes = (image_grid_thw.prod(-1) // self.visual.spatial_merge_size**2).tolist()
        image_embeds = torch.split(image_embeds, split_sizes)

        self.hs_list.clear()
        
        return image_embeds
    

class ConnectorQwen2_5_VLForConditionalGeneration(Qwen2_5_VLForConditionalGeneration):
    def __init__(self, config):
        super().__init__(config)
        self.model = ConnectorQwen2_5_VLModel(config)

        self.post_init()

    @property
    def connector(self):
        return self.model.connector