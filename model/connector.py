import torch

def connect(image_features, image_forward_outs):
    hidden = torch.stack(image_forward_outs.hidden_states, dim=0) 
    g1 = hidden[0:16, :, 1:, :]
    g2 = hidden[16:32, :, 1:, :]
    image_features_1 = g1.mean(dim=0)
    image_features_2 = g2.mean(dim=0)