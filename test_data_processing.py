import sys
from pathlib import Path

sys.path.append(str(Path("src")))

try:
    from data_processing.bioportal_processor import BioPortalProcessor, OntologyEntity
    from data_processing.pubmed_processor import PubMedAbstract, PubMedProcessor

    # Test PubMed structures
    abstract = PubMedAbstract(
        pmid="test123",
        title="Test Title",
        abstract="Test abstract content",
        authors=["Author A"],
        journal="Test Journal",
        publication_date="2024-01-01",
        mesh_terms=["Term1"],
        keywords=["keyword1"],
    )
    print(f"✅ PubMed abstract created: {abstract.pmid}")

    # Test BioPortal structures
    entity = OntologyEntity(
        id="test:123",
        prefLabel="Test Entity",
        synonyms=["synonym1"],
        definition="Test definition",
        parents=[],
        children=[],
        ontology="TEST",
    )
    print(f"✅ Ontology entity created: {entity.prefLabel}")

    print("✅ Data processing modules working")

except Exception as e:
    print(f"❌ Error: {e}")
    import traceback

    traceback.print_exc()
