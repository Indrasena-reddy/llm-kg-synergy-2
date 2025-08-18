import sys
from pathlib import Path

sys.path.append(str(Path("src")))

try:
    import torch

    from retrieval.kg_retrieval import KGEntity, MedicalEntityExtractor
    from retrieval.text_retrieval import MedicalTextEmbedder, RetrievalResult

    # Test text embedder with small model
    print("Testing text embedder...")
    embedder = MedicalTextEmbedder("sentence-transformers/all-MiniLM-L6-v2")

    # Test embedding
    texts = ["diabetes treatment", "insulin therapy"]
    embeddings = embedder.encode_texts(texts)
    print(f"✅ Embeddings shape: {embeddings.shape}")

    # Test retrieval result structure
    result = RetrievalResult(
        document_id="test123",
        content="Test content about diabetes",
        score=0.85,
        metadata={"title": "Test"},
    )
    print(f"✅ Retrieval result: {result.score}")

    # Test KG entity structure
    entity = KGEntity(
        id="test:123",
        label="Test Entity",
        description="Test description",
        ontology="TEST",
        score=0.9,
        aliases=["alias1"],
    )
    print(f"✅ KG entity: {entity.label}")

    print("✅ Retrieval modules working")

except Exception as e:
    print(f"❌ Error: {e}")
    import traceback

    traceback.print_exc()
