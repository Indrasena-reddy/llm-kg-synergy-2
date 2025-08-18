# Create fix_kg_data.py
import json
from pathlib import Path

# Check what files we actually have
bioportal_dir = Path("data/bioportal")
processed_dir = Path("data/processed")

print("Checking data files...")
print(f"BioPortal dir exists: {bioportal_dir.exists()}")
print(f"Processed dir exists: {processed_dir.exists()}")

if bioportal_dir.exists():
    print(f"BioPortal contents: {list(bioportal_dir.iterdir())}")

if processed_dir.exists():
    print(f"Processed contents: {list(processed_dir.iterdir())}")

# Check if we have the unified index
unified_index_file = processed_dir / "unified_kg_index.json"
if unified_index_file.exists():
    print("✅ Unified KG index exists")

    # Load and check the index
    with open(unified_index_file, "r") as f:
        index = json.load(f)
    print(f"✅ Index contains {len(index.get('entities', {}))} entities")

    # Check ontology directories and create the expected files
    for ontology in ["SNOMEDCT", "RXNORM", "HP"]:
        ontology_dir = bioportal_dir / ontology.lower()
        ontology_dir.mkdir(exist_ok=True)

        expected_file = (
            processed_dir / "bioportal" / f"{ontology.lower()}_entities.json"
        )
        expected_file.parent.mkdir(parents=True, exist_ok=True)

        # Extract entities for this ontology from unified index
        entities = []
        for entity_id, entity_data in index.get("entities", {}).items():
            if entity_data.get("ontology") == ontology:
                entities.append(entity_data)

        # Save the entities file
        with open(expected_file, "w") as f:
            json.dump(entities, f, indent=2)

        print(f"✅ Created {expected_file} with {len(entities)} entities")

else:
    print("❌ No unified KG index found - need to generate sample data first")
    print("Run: python scripts/generate_sample_data.py")
