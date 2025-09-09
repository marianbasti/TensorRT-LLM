import nemo.collections.asr.models as nemo_asr
from omegaconf import OmegaConf
import torch

model = nemo_asr.EncDecMultiTaskModel.from_pretrained("nvidia/canary-1b-v2")
model.freeze()

print("--- Inspecting encoder_decoder_proj layer ---")
if hasattr(model, 'encoder_decoder_proj'):
    proj_layer = model.encoder_decoder_proj
    print(f"Type: {type(proj_layer)}")
    print(f"String representation: {proj_layer}")
    
    if isinstance(proj_layer, torch.nn.Linear):
        print(f"In features: {proj_layer.in_features}")
        print(f"Out features: {proj_layer.out_features}")
else:
    print("Model does not have an 'encoder_decoder_proj' attribute.")
print("--- End of inspection ---")
