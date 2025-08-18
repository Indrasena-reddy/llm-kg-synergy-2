# Create fix_fusion_config.py
from pathlib import Path

import yaml

config_file = Path("configs/config.yaml")
with open(config_file, "r") as f:
    config = yaml.safe_load(f)

# Update fusion dimensions to match our embedding model
config["fusion"]["hidden_dim"] = 384
config["models"]["embeddings"]["dimension"] = 384

with open(config_file, "w") as f:
    yaml.dump(config, f, default_flow_style=False)

print("✅ Updated config dimensions to 384")
