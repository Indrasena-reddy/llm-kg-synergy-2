import sys
from pathlib import Path

sys.path.append(str(Path("src")))

try:
    import torch

    from fusion.knowledge_fusion import KnowledgeFusionPipeline

    print("Testing fusion pipeline...")

    # Initialize pipeline
    pipeline = KnowledgeFusionPipeline()
    print("✅ Pipeline initialized")

    # Create dummy embeddings
    text_embeddings = torch.randn(1, 10, 768)
    kg_embeddings = torch.randn(1, 5, 768)

    # Test fusion
    fusion_output = pipeline.fuse_knowledge(text_embeddings, kg_embeddings)

    print(f"✅ Fusion output shape: {fusion_output.fused_representation.shape}")
    print(f"✅ Fusion scores: {fusion_output.fusion_scores}")
    print(f"✅ Attention weights keys: {list(fusion_output.attention_weights.keys())}")

    print("✅ Fusion pipeline working!")

except Exception as e:
    print(f"❌ Error: {e}")
    import traceback

    traceback.print_exc()
