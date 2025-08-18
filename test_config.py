import sys
from pathlib import Path

sys.path.append(str(Path("src")))

try:
    from utils.config import config

    print("✅ Configuration loaded successfully")
    print(f"Text encoder: {config.model.text_encoder_name}")
    print(f"Data path: {config.data.pubmed_path}")
    print(f"Fusion layers: {config.fusion.num_fusion_layers}")
except Exception as e:
    print(f"❌ Error loading config: {e}")
    import traceback

    traceback.print_exc()
