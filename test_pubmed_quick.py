import sys
from pathlib import Path

sys.path.append(str(Path("src")))

try:
    from data_processing.pubmed_processor import PubMedAbstract

    # Test creating an abstract
    abstract = PubMedAbstract(
        pmid="test123",
        title="Test Title",
        abstract="Test content",
        authors=["Author A"],
        journal="Test Journal",
        publication_date="2024-01-01",
        mesh_terms=["Term1"],
        keywords=["keyword1"],
    )

    print(f"✅ PubMed processor working! PMID: {abstract.pmid}")

except Exception as e:
    print(f"❌ Real error: {e}")
    import traceback

    traceback.print_exc()
