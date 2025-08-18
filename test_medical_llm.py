import sys
from pathlib import Path

sys.path.append(str(Path("src")))

try:
    import torch

    from models.medical_llm import KnowledgeEnhancedBioLLM

    print("Testing medical LLM (this may take a few minutes)...")

    # Use a small model for testing
    import os

    os.environ["TRANSFORMERS_CACHE"] = "models/cache"

    # Test with a small model instead of BioGPT
    llm = KnowledgeEnhancedBioLLM(
        model_name="distilgpt2",  # Small model for testing
        integration_method="attention_fusion",
    )
    print("✅ Medical LLM initialized")

    # Test basic functionality
    input_text = "Diabetes is a metabolic disorder"
    inputs = llm.tokenizer(
        input_text, return_tensors="pt", max_length=50, truncation=True
    )

    # Test forward pass without knowledge
    outputs = llm(input_ids=inputs["input_ids"])
    print(f"✅ Forward pass: logits shape {outputs['logits'].shape}")

    # Test with dummy fused knowledge
    fused_knowledge = torch.randn(1, 768)
    outputs_with_knowledge = llm(
        input_ids=inputs["input_ids"], fused_knowledge=fused_knowledge
    )
    print(
        f"✅ Knowledge-enhanced forward pass: logits shape {outputs_with_knowledge['logits'].shape}"
    )

    print("✅ Medical LLM working!")

except Exception as e:
    print(f"❌ Error: {e}")
    import traceback

    traceback.print_exc()
