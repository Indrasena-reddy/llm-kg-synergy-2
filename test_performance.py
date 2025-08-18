#!/usr/bin/env python3
"""
Test system performance and fusion quality
"""

import sys
import time
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).parent / "src"))

from fusion.knowledge_fusion import KnowledgeFusionPipeline


def test_fusion_performance():
    """Test fusion module performance"""
    print("🔬 Testing Knowledge Fusion Performance")
    print("=" * 40)

    pipeline = KnowledgeFusionPipeline()

    # Test different sizes
    test_cases = [
        (1, 5, 3),  # Small: 1 batch, 5 text tokens, 3 KG entities
        (2, 10, 5),  # Medium: 2 batches, 10 text tokens, 5 KG entities
        (1, 20, 10),  # Large: 1 batch, 20 text tokens, 10 KG entities
    ]

    for batch_size, text_seq, kg_entities in test_cases:
        print(f"\nTesting: Batch={batch_size}, Text={text_seq}, KG={kg_entities}")

        # Create test embeddings
        text_emb = torch.randn(batch_size, text_seq, 768)
        kg_emb = torch.randn(batch_size, kg_entities, 768)

        # Time the fusion
        start_time = time.time()
        fusion_output = pipeline.fuse_knowledge(text_emb, kg_emb)
        end_time = time.time()

        # Results
        quality = fusion_output.fusion_scores.get("fusion_quality", 0)
        duration = (end_time - start_time) * 1000  # Convert to ms

        print(f"  ✅ Quality: {quality:.3f}")
        print(f"  ⏱️  Time: {duration:.1f}ms")
        print(f"  📊 Output shape: {fusion_output.fused_representation.shape}")


if __name__ == "__main__":
    test_fusion_performance()
