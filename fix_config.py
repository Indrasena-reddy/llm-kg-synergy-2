from pathlib import Path

import yaml

config_file = Path("configs/config.yaml")
with open(config_file, "r") as f:
    config = yaml.safe_load(f)

# Update models to use working ones
config["models"]["text_encoder"]["name"] = "sentence-transformers/all-MiniLM-L6-v2"
config["models"]["medical_llm"]["name"] = "distilgpt2"
config["models"]["embeddings"]["dimension"] = 384
config["fusion"]["hidden_dim"] = 384

# Disable W&B
config["logging"]["wandb"]["enabled"] = False

with open(config_file, "w") as f:
    yaml.dump(config, f, default_flow_style=False)

print("✅ Updated config with working models")
print("✅ Set embedding dimension to 384")
print("✅ Disabled W&B logging")
