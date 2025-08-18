#!/usr/bin/env python3
"""
Installation test script for Medical KG-LLM Fusion project
Tests core functionality and dependencies
"""

import sys
import traceback
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))


def test_imports():
    """Test core imports"""
    print("🔍 Testing imports...")

    try:
        # Core dependencies
        import numpy as np
        import pandas as pd
        import torch
        import transformers

        print(f"✅ PyTorch {torch.__version__}")
        print(f"✅ Transformers {transformers.__version__}")
        print(f"✅ NumPy {np.__version__}")
        print(f"✅ Pandas {pd.__version__}")

        # Project modules
        from utils.config import config
        from utils.logging_setup import setup_logging

        print("✅ Configuration module")
        print("✅ Logging module")

        from data_processing.bioportal_processor import BioPortalProcessor
        from data_processing.pubmed_processor import PubMedProcessor

        print("✅ Data processing modules")

        from retrieval.kg_retrieval import KGRetriever
        from retrieval.text_retrieval import ChromaDBRetriever

        print("✅ Retrieval modules")

        from fusion.knowledge_fusion import KnowledgeFusionPipeline

        print("✅ Knowledge fusion module")

        from models.medical_llm import MedicalLLMPipeline

        print("✅ Medical LLM module")

        return True

    except Exception as e:
        print(f"❌ Import error: {e}")
        traceback.print_exc()
        return False


def test_configuration():
    """Test configuration loading"""
    print("\n🔧 Testing configuration...")

    try:
        from utils.config import config

        print(f"✅ Data path: {config.data.pubmed_path}")
        print(f"✅ Model: {config.model.text_encoder_name}")
        print(f"✅ Fusion layers: {config.fusion.num_fusion_layers}")

        return True

    except Exception as e:
        print(f"❌ Configuration error: {e}")
        return False


def test_torch_functionality():
    """Test PyTorch functionality"""
    print("\n🔥 Testing PyTorch functionality...")

    try:
        import torch
        import torch.nn as nn

        # Test basic operations
        x = torch.randn(2, 3, 768)
        y = torch.randn(2, 5, 768)

        # Test attention
        attention = nn.MultiheadAttention(768, 8, batch_first=True)
        output, weights = attention(x, y, y)

        print(f"✅ Tensor operations: {x.shape} -> {output.shape}")
        print(
            f"✅ Device: {torch.device('cuda' if torch.cuda.is_available() else 'cpu')}"
        )

        return True

    except Exception as e:
        print(f"❌ PyTorch error: {e}")
        return False


def test_fusion_module():
    """Test knowledge fusion module"""
    print("\n🔬 Testing knowledge fusion module...")

    try:
        import torch

        from fusion.knowledge_fusion import DeepKnowledgeFusionModule

        # Initialize fusion module
        fusion_module = DeepKnowledgeFusionModule(
            d_model=768, num_heads=8, num_fusion_layers=2, dropout=0.1
        )

        # Test forward pass
        text_embeddings = torch.randn(1, 10, 768)
        kg_embeddings = torch.randn(1, 5, 768)

        output = fusion_module(text_embeddings, kg_embeddings)

        print(f"✅ Fusion module initialized")
        print(
            f"✅ Forward pass: {text_embeddings.shape} + {kg_embeddings.shape} -> {output.fused_representation.shape}"
        )
        print(f"✅ Fusion quality: {output.fusion_scores.get('fusion_quality', 0):.3f}")

        return True

    except Exception as e:
        print(f"❌ Fusion module error: {e}")
        traceback.print_exc()
        return False


def test_embedding_functionality():
    """Test text embedding functionality"""
    print("\n📝 Testing embedding functionality...")

    try:
        from retrieval.text_retrieval import MedicalTextEmbedder

        # Test with a small model for speed
        embedder = MedicalTextEmbedder(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        # Test embedding
        texts = ["diabetes treatment", "insulin therapy"]
        embeddings = embedder.encode_texts(texts)

        print(f"✅ Text embeddings: {len(texts)} texts -> {embeddings.shape}")
        print(f"✅ Embedding dimension: {embeddings.shape[1]}")

        return True

    except Exception as e:
        print(f"❌ Embedding error: {e}")
        print("ℹ️  This might be due to missing models - run setup_environment.py first")
        return False


def test_data_structures():
    """Test data structure classes"""
    print("\n📊 Testing data structures...")

    try:
        from data_processing.bioportal_processor import OntologyEntity
        from data_processing.pubmed_processor import PubMedAbstract
        from retrieval.text_retrieval import RetrievalResult

        # Test PubMed abstract
        abstract = PubMedAbstract(
            pmid="12345",
            title="Test Abstract",
            abstract="This is a test abstract about diabetes.",
            authors=["Author A", "Author B"],
            journal="Test Journal",
            publication_date="2024-01-01",
            mesh_terms=["Diabetes", "Treatment"],
            keywords=["diabetes", "medicine"],
        )

        # Test ontology entity
        entity = OntologyEntity(
            id="SNOMED:123456",
            prefLabel="Diabetes Mellitus",
            synonyms=["diabetes", "DM"],
            definition="A metabolic disorder characterized by high blood glucose.",
            parents=["SNOMED:654321"],
            children=["SNOMED:789012"],
            ontology="SNOMED_CT",
        )

        # Test retrieval result
        result = RetrievalResult(
            document_id="pmid_12345",
            content="Retrieved content about diabetes",
            score=0.85,
            metadata={"title": "Test Document"},
        )

        print(f"✅ PubMed abstract: {abstract.pmid}")
        print(f"✅ Ontology entity: {entity.prefLabel}")
        print(f"✅ Retrieval result: {result.score}")

        return True

    except Exception as e:
        print(f"❌ Data structure error: {e}")
        return False


def test_directory_structure():
    """Test directory structure"""
    print("\n📁 Testing directory structure...")

    try:
        base_path = Path(__file__).parent.parent

        required_dirs = ["src", "configs", "data", "notebooks", "tests", "scripts"]

        missing_dirs = []
        for dir_name in required_dirs:
            dir_path = base_path / dir_name
            if dir_path.exists():
                print(f"✅ {dir_name}/")
            else:
                print(f"❌ {dir_name}/ (missing)")
                missing_dirs.append(dir_name)

        if missing_dirs:
            print(f"⚠️  Missing directories: {missing_dirs}")
            return False

        return True

    except Exception as e:
        print(f"❌ Directory structure error: {e}")
        return False


def main():
    """Run all tests"""
    print("🧪 Medical KG-LLM Fusion - Installation Test")
    print("=" * 50)

    tests = [
        ("Directory Structure", test_directory_structure),
        ("Imports", test_imports),
        ("Configuration", test_configuration),
        ("PyTorch Functionality", test_torch_functionality),
        ("Data Structures", test_data_structures),
        ("Knowledge Fusion Module", test_fusion_module),
        ("Embedding Functionality", test_embedding_functionality),
    ]

    results = []

    for test_name, test_func in tests:
        print(f"\n{test_name}")
        print("-" * 30)

        try:
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            print(f"❌ {test_name} failed with exception: {e}")
            results.append((test_name, False))

    # Summary
    print("\n" + "=" * 50)
    print("📋 TEST SUMMARY")
    print("=" * 50)

    passed = 0
    total = len(results)

    for test_name, success in results:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{status} {test_name}")
        if success:
            passed += 1

    print(f"\nResult: {passed}/{total} tests passed")

    if passed == total:
        print("🎉 All tests passed! Installation is working correctly.")
        print("\nNext steps:")
        print("1. Add your PubMed data to data/pubmed/abstracts/")
        print("2. Update API keys in .env file")
        print("3. Run: python main.py --mode demo")
    else:
        print("⚠️  Some tests failed. Please check the errors above.")
        print("\nCommon solutions:")
        print("1. Run: pip install -r requirements.txt")
        print("2. Run: python scripts/setup_environment.py")
        print("3. Check your Python version (requires 3.8+)")

        return 1

    return 0


if __name__ == "__main__":
    exit(main())
