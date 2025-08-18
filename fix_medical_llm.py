# Create fix_medical_llm.py
import sys
from pathlib import Path

sys.path.append(str(Path("src")))

# Read the medical_llm.py file
medical_llm_path = Path("src/models/medical_llm.py")
content = medical_llm_path.read_text()

# Fix the lm_head attribute issue
old_line = "            logits = self.base_model.lm_head(enhanced_hidden_states)"
new_line = """            # Generate logits from enhanced hidden states - handle different model types
            if hasattr(self.base_model, 'lm_head'):
                logits = self.base_model.lm_head(enhanced_hidden_states)
            elif hasattr(self.base_model, 'head'):
                logits = self.base_model.head(enhanced_hidden_states)
            else:
                # For models without explicit head, use the last layer
                logits = enhanced_hidden_states @ self.base_model.get_output_embeddings().weight.T"""

if old_line in content:
    content = content.replace(old_line, new_line)
    medical_llm_path.write_text(content)
    print("✅ Fixed medical LLM lm_head issue")
else:
    print("⚠️ lm_head fix not needed or already applied")

# Also fix the vocab_size issue
old_vocab_line = "                loss_fct = nn.CrossEntropyLoss()\n                loss = loss_fct(shift_logits.view(-1, self.vocab_size), shift_labels.view(-1))"
new_vocab_line = """                loss_fct = nn.CrossEntropyLoss()
                vocab_size = logits.size(-1)
                loss = loss_fct(shift_logits.view(-1, vocab_size), shift_labels.view(-1))"""

if old_vocab_line in content:
    content = content.replace(old_vocab_line, new_vocab_line)
    medical_llm_path.write_text(content)
    print("✅ Fixed vocab_size issue")

print("Medical LLM fixes applied")
