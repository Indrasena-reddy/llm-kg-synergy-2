# Create check_config.py
import sys
from pathlib import Path

sys.path.append(str(Path("src")))

from utils.config import config

print("=== Configuration Structure ===")
print(f"Model config attributes: {dir(config.model)}")
print(f"Fusion config attributes: {dir(config.fusion)}")
print()
print("=== Current Values ===")
print(f"Model text encoder: {config.model.text_encoder_name}")
print(f"Model embedding dim: {config.model.embedding_dim}")
print(f"Fusion hidden dim: {config.fusion.hidden_dim}")
