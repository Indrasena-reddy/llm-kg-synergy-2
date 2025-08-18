# Create test_dimension_fix.py
import sys
from pathlib import Path

sys.path.append(str(Path("src")))

import torch

from fusion.knowledge_fusion import DeepKnowledgeFusionModule
from retrieval.text_retrieval import MedicalTextEmbedder
from utils.config import config

print("Testing dimension compatibility...")

# Check config
print(f"Config embedding dim: {config.model.embeddings.dimension}")
print(f"Config fusion dim: {config.fusion.hidden_dim}")

# Test embedder
embedder = MedicalTextEmbedder()
text_emb = embedder.encode_texts(["test text"])
print(f"Actual embedding dim: {text_emb.shape[1]}")

# Test fusion module
fusion_module = DeepKnowledgeFusionModule()
test_text = torch.randn(1, 5, text_emb.shape[1])
test_kg = torch.randn(1, 3, text_emb.shape[1])

try:
    output = fusion_module(test_text, test_kg)
    print(f"✅ Fusion successful: {output.fused_representation.shape}")
    print("✅ Dimension fix working!")
except Exception as e:
    print(f"❌ Still failing: {e}")
