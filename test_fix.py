import sys
from pathlib import Path

sys.path.append(str(Path("src")))

try:
    # Test the import fix
    import torch.nn.functional as F

    print("✅ F import working")

    # Test sacremoses
    import sacremoses

    print("✅ sacremoses installed")

    # Test medical LLM imports
    from models.medical_llm import KnowledgeEnhancedBioLLM

    print("✅ Medical LLM imports working")

    print("🎉 All fixes successful!")

except Exception as e:
    print(f"❌ Error: {e}")
    import traceback

    traceback.print_exc()
