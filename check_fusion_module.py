# Create check_fusion_module.py
import sys
from pathlib import Path

sys.path.append(str(Path("src")))

# Check if the file exists and has content
fusion_file = Path("src/fusion/knowledge_fusion.py")
if not fusion_file.exists():
    print("❌ Fusion module file doesn't exist!")
else:
    print(f"✅ Fusion module file exists: {fusion_file}")

    # Check file size
    size = fusion_file.stat().st_size
    print(f"File size: {size} bytes")

    if size < 1000:
        print("❌ File seems too small - might be incomplete")
    else:
        print("✅ File size looks reasonable")

    # Check for key classes and methods
    content = fusion_file.read_text()

    checks = [
        ("DeepKnowledgeFusionModule class", "class DeepKnowledgeFusionModule"),
        ("forward method", "def forward("),
        ("__init__ method", "def __init__("),
        ("KnowledgeFusionPipeline class", "class KnowledgeFusionPipeline"),
    ]

    for name, pattern in checks:
        if pattern in content:
            print(f"✅ Found {name}")
        else:
            print(f"❌ Missing {name}")
