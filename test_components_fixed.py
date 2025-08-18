# Create test_components_fixed.py
import sys
from pathlib import Path

sys.path.append(str(Path("src")))


def test_embedding_model():
    print("Testing embedding model...")
    try:
        from retrieval.text_retrieval import MedicalTextEmbedder

        embedder = MedicalTextEmbedder("sentence-transformers/all-MiniLM-L6-v2")
        embeddings = embedder.encode_texts(["test text"])
        print(f"✅ Embeddings shape: {embeddings.shape}")
        return True
    except Exception as e:
        print(f"❌ Embedding error: {e}")
        return False


def test_fusion_module():
    print("Testing fusion module...")
    try:
        import torch

        from fusion.knowledge_fusion import DeepKnowledgeFusionModule

        # Use the correct dimensions
        fusion_module = DeepKnowledgeFusionModule(
            d_model=384,  # Match our embedding model
            num_heads=8,
            num_fusion_layers=2,
            dropout=0.1,
        )

        text_embeddings = torch.randn(1, 10, 384)
        kg_embeddings = torch.randn(1, 5, 384)

        output = fusion_module(text_embeddings, kg_embeddings)
        print(f"✅ Fusion output shape: {output.fused_representation.shape}")
        return True
    except Exception as e:
        print(f"❌ Fusion error: {e}")
        import traceback

        traceback.print_exc()
        return False


def test_medical_llm():
    print("Testing medical LLM...")
    try:
        from models.medical_llm import KnowledgeEnhancedBioLLM

        llm = KnowledgeEnhancedBioLLM(
            model_name="distilgpt2",
            fusion_dim=384,
            integration_method="attention_fusion",
        )

        # Test basic forward pass
        import torch

        input_ids = torch.randint(0, 1000, (1, 10))
        outputs = llm(input_ids=input_ids)
        print(f"✅ LLM output shape: {outputs['logits'].shape}")
        return True
    except Exception as e:
        print(f"❌ LLM error: {e}")
        import traceback

        traceback.print_exc()
        return False


if __name__ == "__main__":
    tests = [test_embedding_model, test_fusion_module, test_medical_llm]
    results = []

    for test in tests:
        results.append(test())
        print()

    passed = sum(results)
    print(f"Tests passed: {passed}/{len(tests)}")

    if passed == len(tests):
        print("✅ All components working - ready to test main script")
    else:
        print("❌ Some components failed - check errors above")
