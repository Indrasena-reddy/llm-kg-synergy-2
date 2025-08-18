# Create test_dimension_fix_corrected.py
import sys
from pathlib import Path

sys.path.append(str(Path("src")))

import torch

from fusion.knowledge_fusion import DeepKnowledgeFusionModule
from retrieval.text_retrieval import MedicalTextEmbedder
from utils.config import config

print("Testing dimension compatibility...")

# Check config - using correct attribute names
print(f"Config embedding dim: {config.model.embedding_dim}")
print(f"Config fusion dim: {config.fusion.hidden_dim}")
print(f"Text encoder model: {config.model.text_encoder_name}")

# Test embedder
embedder = MedicalTextEmbedder()
text_emb = embedder.encode_texts(["test text"])
print(f"Actual embedding dim: {text_emb.shape[1]}")

# Check if dimensions match
expected_dim = config.model.embedding_dim
actual_dim = text_emb.shape[1]

if expected_dim != actual_dim:
    print(f"❌ DIMENSION MISMATCH!")
    print(f"   Expected: {expected_dim}")
    print(f"   Actual: {actual_dim}")
    print(f"   This is causing the error!")
else:
    print(f"✅ Dimensions match: {actual_dim}")

# Test fusion module
try:
    fusion_module = DeepKnowledgeFusionModule()
    test_text = torch.randn(1, 5, actual_dim)
    test_kg = torch.randn(1, 3, actual_dim)

    output = fusion_module(test_text, test_kg)
    print(f"✅ Fusion successful: {output.fused_representation.shape}")
    print("✅ System working!")
except Exception as e:
    print(f"❌ Fusion still failing: {e}")
    print("Need to fix the dimension mismatch!")
