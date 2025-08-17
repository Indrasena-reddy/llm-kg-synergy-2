import sys
from pathlib import Path

sys.path.append(str(Path("src")))

try:
    from utils.config import config
    from utils.logging_setup import setup_logging
    print("✅ Basic imports working")
    print(f"✅ Config loaded: {config.data.pubmed_path}")
    setup_logging()
    print("✅ Logging setup complete")
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()