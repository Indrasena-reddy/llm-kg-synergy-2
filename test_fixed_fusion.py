# Create test_fixed_fusion.py
import sys
from pathlib import Path

sys.path.append(str(Path("src")))

import torch

from fusion.knowledge_fusion_fixed import KnowledgeFusionPipeline

print("Testing fixed fusion module...")

try:
    # Initialize pipeline
    pipeline = KnowledgeFusionPipeline()
    print("✅ Pipeline initialized")

    # Create test embeddings
    text_embeddings = torch.randn(1, 5, 384)  # 384 to match our config
    kg_embeddings = torch.randn(1, 3, 384)

    # Test fusion
    fusion_output = pipeline.fuse_knowledge(text_embeddings, kg_embeddings)

    print(f"✅ Fusion successful!")
    print(f"   Output shape: {fusion_output.fused_representation.shape}")
    print(
        f"   Fusion quality: {fusion_output.fusion_scores.get('fusion_quality', 0):.3f}"
    )
    print(
        f"   Similarity: {fusion_output.fusion_scores.get('text_kg_similarity', 0):.3f}"
    )

except Exception as e:
    print(f"❌ Still failing: {e}")
    import traceback

    traceback.print_exc()
