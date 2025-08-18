import sys
from pathlib import Path

sys.path.append(str(Path("src")))

try:
    from data_processing.pubmed_processor import PubMedProcessor

    print("✅ Importing PubMed processor...")

    processor = PubMedProcessor()
    print("✅ PubMed processor initialized")
    print(f"Data path: {processor.data_path}")
    print(f"Max articles: {processor.max_articles}")

except Exception as e:
    print(f"❌ Error: {e}")
    import traceback

    traceback.print_exc()
