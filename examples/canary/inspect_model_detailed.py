import nemo.collections.asr.models as nemo_asr
from omegaconf import OmegaConf
import torch

model = nemo_asr.EncDecMultiTaskModel.from_pretrained("nvidia/canary-1b-v2")
model.freeze()

print("--- Model Configuration ---")
print("Model config keys:", list(model.cfg.keys()))

# Print encoder configuration
print("\n--- Encoder Configuration ---")
if hasattr(model, 'encoder') and hasattr(model.encoder, 'cfg'):
    print("Encoder config:", model.encoder.cfg)
    if hasattr(model.encoder.cfg, 'd_model'):
        print(f"d_model (hidden size): {model.encoder.cfg.d_model}")
    if hasattr(model.encoder.cfg, 'feat_in'):
        print(f"feat_in (input features): {model.encoder.cfg.feat_in}")

# Print decoder configuration
print("\n--- Decoder Configuration ---")
if hasattr(model, 'transf_decoder') and hasattr(model.transf_decoder, 'cfg'):
    print("Decoder config:", model.transf_decoder.cfg)
    if hasattr(model.transf_decoder.cfg, 'config_dict'):
        config_dict = model.transf_decoder.cfg.config_dict
        if 'hidden_size' in config_dict:
            print(f"hidden_size: {config_dict['hidden_size']}")
        if 'num_attention_heads' in config_dict:
            print(f"num_attention_heads: {config_dict['num_attention_heads']}")

# Print model defaults
print("\n--- Model Defaults ---")
if hasattr(model.cfg, 'model_defaults'):
    print("Model defaults:", model.cfg.model_defaults)
    if hasattr(model.cfg.model_defaults, 'asr_enc_hidden'):
        print(f"asr_enc_hidden: {model.cfg.model_defaults.asr_enc_hidden}")

# Print encoder_decoder_proj layer details
print("\n--- Inspecting encoder_decoder_proj layer ---")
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