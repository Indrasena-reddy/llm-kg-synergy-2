import sys
from pathlib import Path

sys.path.append(str(Path("src")))

try:
    import torch
    import torch.nn as nn

    from fusion.knowledge_fusion import (
        BiDirectionalFusionBlock,
        CrossAttentionLayer,
        DeepKnowledgeFusionModule,
        PositionalEncoding,
    )

    print("Testing fusion components...")

    # Test positional encoding
    pos_enc = PositionalEncoding(768)
    x = torch.randn(10, 5, 768)  # seq_len, batch, d_model
    x_pos = pos_enc(x)
    print(f"✅ Positional encoding: {x.shape} -> {x_pos.shape}")

    # Test cross attention
    cross_attn = CrossAttentionLayer(768, 8)
    text_emb = torch.randn(2, 10, 768)  # batch, seq_len, d_model
    kg_emb = torch.randn(2, 5, 768)  # batch, num_entities, d_model

    enhanced_text, enhanced_kg, attn_weights = cross_attn(text_emb, kg_emb)
    print(f"✅ Cross attention: text {text_emb.shape} -> {enhanced_text.shape}")
    print(f"✅ Cross attention: kg {kg_emb.shape} -> {enhanced_kg.shape}")

    # Test fusion block
    fusion_block = BiDirectionalFusionBlock(768, 8)
    enhanced_text, enhanced_kg, fused_repr, attn_weights = fusion_block(
        text_emb, kg_emb
    )
    print(f"✅ Fusion block: fused shape {fused_repr.shape}")

    # Test deep fusion module
    fusion_module = DeepKnowledgeFusionModule(
        d_model=768, num_heads=8, num_fusion_layers=2, dropout=0.1
    )

    fusion_output = fusion_module(text_emb, kg_emb)
    print(f"✅ Deep fusion: output shape {fusion_output.fused_representation.shape}")
    print(
        f"✅ Fusion quality: {fusion_output.fusion_scores.get('fusion_quality', 0):.3f}"
    )

    print("✅ All fusion components working!")

except Exception as e:
    print(f"❌ Error: {e}")
    import traceback

    traceback.print_exc()
