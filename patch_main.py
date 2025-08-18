# Create a quick patch file
import sys
from pathlib import Path

# Read the main.py file
main_file = Path("main.py")
content = main_file.read_text()

# Replace the import
old_import = "from fusion.knowledge_fusion import KnowledgeFusionPipeline"
new_import = "from fusion.knowledge_fusion_fixed import KnowledgeFusionPipeline"

if old_import in content:
    content = content.replace(old_import, new_import)
    main_file.write_text(content)
    print("✅ Updated main.py to use fixed fusion module")
else:
    print("❌ Could not find import to replace")
