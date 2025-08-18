# Create fix_fusion_dimensions.py
import sys
from pathlib import Path

sys.path.append(str(Path("src")))

# Read the fusion module file
fusion_path = Path("src/fusion/knowledge_fusion.py")
content = fusion_path.read_text()

# Fix the hardcoded 768 dimension in the fusion module
old_projection_lines = [
    "        self.text_projection = nn.Linear(768, self.d_model)  # Assuming BioBERT embeddings",
    "        self.kg_projection = nn.Linear(768, self.d_model)  # Same dim as text embeddings",
]

new_projection_lines = [
    "        # Dynamic projection based on input embedding dimension",
    "        # Will be set when we know the actual input dimension",
    "        self.text_projection = None",
    "        self.kg_projection = None",
]

# Replace the projection initialization
for old_line in old_projection_lines:
    if old_line in content:
        content = content.replace(old_line, "")

# Add the new initialization after the __init__ method
init_end = '        self.logger.info(f"Initialized DeepKnowledgeFusionModule with {self.num_fusion_layers} layers")'

if init_end in content:
    new_init = """        self.logger.info(f"Initialized DeepKnowledgeFusionModule with {self.num_fusion_layers} layers")
        
        # Initialize projections with default dimensions (will be updated dynamically)
        self.text_projection = nn.Linear(384, self.d_model)  # Default to 384
        self.kg_projection = nn.Linear(384, self.d_model)"""

    content = content.replace(init_end, new_init)

# Also add a method to dynamically adjust projections
forward_method_start = "    def forward("

if forward_method_start in content:
    # Find the forward method and add dynamic projection adjustment
    lines = content.split("\n")
    new_lines = []
    in_forward = False
    added_dynamic_check = False

    for line in lines:
        new_lines.append(line)

        if forward_method_start in line:
            in_forward = True

        # Add dynamic projection adjustment right after the docstring in forward method
        if in_forward and '"""' in line and not added_dynamic_check:
            new_lines.extend(
                [
                    "        # Dynamically adjust projection layers if input dimensions don't match",
                    "        text_input_dim = text_embeddings.shape[-1]",
                    "        kg_input_dim = kg_entity_embeddings.shape[-1]",
                    "        ",
                    "        if self.text_projection.in_features != text_input_dim:",
                    "            self.text_projection = nn.Linear(text_input_dim, self.d_model).to(text_embeddings.device)",
                    "        ",
                    "        if self.kg_projection.in_features != kg_input_dim:",
                    "            self.kg_projection = nn.Linear(kg_input_dim, self.d_model).to(kg_entity_embeddings.device)",
                    "",
                ]
            )
            added_dynamic_check = True

    content = "\n".join(new_lines)

# Write the fixed content back
fusion_path.write_text(content)
print("✅ Fixed fusion module dimension handling")
