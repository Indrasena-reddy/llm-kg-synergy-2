"""
Medical LLM module enhanced with fused knowledge
Integrates knowledge-enhanced representations into biomedical language models
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoModel,
    AutoModelForCausalLM,
    AutoTokenizer,
    BioGptForCausalLM,
    BioGptTokenizer,
    GenerationConfig,
)

from fusion.knowledge_fusion import FusionOutput
from utils.config import config
from utils.logging_setup import LoggerMixin


class KnowledgeEnhancedBioLLM(nn.Module, LoggerMixin):
    """
    Knowledge-enhanced biomedical language model
    Integrates fused text-KG representations into generation
    """

    def __init__(
        self,
        model_name: str = None,
        fusion_dim: int = None,
        integration_method: str = "attention_fusion",
    ):
        super().__init__()

        self.model_name = model_name or config.model.medical_llm_name
        self.fusion_dim = fusion_dim or config.fusion.hidden_dim
        self.integration_method = integration_method

        # Load tokenizer and base model
        self._load_base_model()

        # Knowledge integration components
        self._setup_knowledge_integration()

        self.logger.info(f"Initialized KnowledgeEnhancedBioLLM with {self.model_name}")

    def _load_base_model(self):
        """Load the base biomedical language model"""
        try:
            if "biogpt" in self.model_name.lower():
                self.tokenizer = BioGptTokenizer.from_pretrained(self.model_name)
                self.base_model = BioGptForCausalLM.from_pretrained(self.model_name)
            else:
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self.base_model = AutoModelForCausalLM.from_pretrained(self.model_name)

            # Add special tokens if needed
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            self.hidden_size = self.base_model.config.hidden_size
            self.vocab_size = self.base_model.config.vocab_size

        except Exception as e:
            self.logger.error(f"Error loading base model: {e}")
            raise

    def _setup_knowledge_integration(self):
        """Setup components for knowledge integration"""

        if self.integration_method == "attention_fusion":
            # Cross-attention between LLM hidden states and fused knowledge
            self.knowledge_attention = nn.MultiheadAttention(
                embed_dim=self.hidden_size, num_heads=8, dropout=0.1, batch_first=True
            )

            # Project fused knowledge to LLM hidden dimension
            self.knowledge_projection = nn.Sequential(
                nn.Linear(self.fusion_dim, self.hidden_size),
                nn.LayerNorm(self.hidden_size),
                nn.ReLU(),
                nn.Dropout(0.1),
            )

            # Gate for controlling knowledge integration
            self.knowledge_gate = nn.Sequential(
                nn.Linear(self.hidden_size * 2, self.hidden_size), nn.Sigmoid()
            )

        elif self.integration_method == "prefix_fusion":
            # Prefix-based knowledge integration
            self.knowledge_prefix_projection = nn.Sequential(
                nn.Linear(self.fusion_dim, self.hidden_size * 10),  # 10 prefix tokens
                nn.LayerNorm(self.hidden_size * 10),
                nn.ReLU(),
            )
            self.prefix_length = 10

        elif self.integration_method == "adapter_fusion":
            # Adapter-based integration
            self.adapter_down = nn.Linear(self.hidden_size, 256)
            self.adapter_up = nn.Linear(256, self.hidden_size)
            self.knowledge_adapter_projection = nn.Linear(self.fusion_dim, 256)
            self.adapter_gate = nn.Sequential(
                nn.Linear(self.fusion_dim, 1), nn.Sigmoid()
            )

        # Layer normalization
        self.output_norm = nn.LayerNorm(self.hidden_size)

    def integrate_knowledge_attention_fusion(
        self,
        hidden_states: torch.Tensor,
        fused_knowledge: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Integrate knowledge using attention fusion"""

        # Project fused knowledge to hidden dimension
        projected_knowledge = self.knowledge_projection(fused_knowledge)

        # Expand knowledge to match sequence length
        batch_size, seq_len, hidden_dim = hidden_states.shape
        knowledge_expanded = projected_knowledge.unsqueeze(1).expand(-1, seq_len, -1)

        # Cross-attention between hidden states and knowledge
        enhanced_states, _ = self.knowledge_attention(
            query=hidden_states,
            key=knowledge_expanded,
            value=knowledge_expanded,
            key_padding_mask=None,
        )

        # Gating mechanism
        gate_input = torch.cat([hidden_states, enhanced_states], dim=-1)
        gate_weights = self.knowledge_gate(gate_input)

        # Apply gate
        integrated_states = (
            gate_weights * enhanced_states + (1 - gate_weights) * hidden_states
        )

        return self.output_norm(integrated_states)

    def integrate_knowledge_prefix_fusion(
        self, input_ids: torch.Tensor, fused_knowledge: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Integrate knowledge using prefix fusion"""

        batch_size = input_ids.shape[0]

        # Generate knowledge prefix embeddings
        prefix_embeddings = self.knowledge_prefix_projection(fused_knowledge)
        prefix_embeddings = prefix_embeddings.view(
            batch_size, self.prefix_length, self.hidden_size
        )

        # Create prefix input ids (using pad token)
        prefix_ids = torch.full(
            (batch_size, self.prefix_length),
            self.tokenizer.pad_token_id,
            device=input_ids.device,
        )

        # Concatenate prefix with original input
        extended_input_ids = torch.cat([prefix_ids, input_ids], dim=1)

        return extended_input_ids, prefix_embeddings

    def integrate_knowledge_adapter_fusion(
        self, hidden_states: torch.Tensor, fused_knowledge: torch.Tensor
    ) -> torch.Tensor:
        """Integrate knowledge using adapter fusion"""

        # Adapter down projection
        adapter_input = self.adapter_down(hidden_states)

        # Knowledge integration in adapter space
        knowledge_adapter = self.knowledge_adapter_projection(fused_knowledge)
        knowledge_gate = self.adapter_gate(fused_knowledge)

        # Expand knowledge to sequence length
        seq_len = hidden_states.shape[1]
        knowledge_expanded = knowledge_adapter.unsqueeze(1).expand(-1, seq_len, -1)
        gate_expanded = knowledge_gate.unsqueeze(1).expand(-1, seq_len, -1)

        # Apply gated knowledge integration
        adapter_enhanced = adapter_input + gate_expanded * knowledge_expanded

        # Adapter up projection
        adapter_output = self.adapter_up(adapter_enhanced)

        # Residual connection
        return hidden_states + adapter_output

    def forward(
        self,
        input_ids: torch.Tensor,
        fused_knowledge: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass with knowledge integration

        Args:
            input_ids: Input token IDs
            fused_knowledge: Fused knowledge representations
            attention_mask: Attention mask
            labels: Target labels for training

        Returns:
            Dictionary with logits, loss, and additional outputs
        """

        if fused_knowledge is None:
            # Standard forward pass without knowledge
            outputs = self.base_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                **kwargs,
            )
            return {
                "logits": outputs.logits,
                "loss": outputs.loss if labels is not None else None,
                "hidden_states": (
                    outputs.hidden_states if hasattr(outputs, "hidden_states") else None
                ),
            }

        # Knowledge-enhanced forward pass
        if self.integration_method == "prefix_fusion":
            # Modify inputs for prefix fusion
            extended_input_ids, prefix_embeddings = (
                self.integrate_knowledge_prefix_fusion(input_ids, fused_knowledge)
            )

            # Get embeddings
            inputs_embeds = self.base_model.get_input_embeddings()(extended_input_ids)

            # Replace prefix embeddings
            inputs_embeds[:, : self.prefix_length, :] = prefix_embeddings

            # Extend attention mask
            if attention_mask is not None:
                prefix_mask = torch.ones(
                    (attention_mask.shape[0], self.prefix_length),
                    device=attention_mask.device,
                )
                attention_mask = torch.cat([prefix_mask, attention_mask], dim=1)

            # Forward pass with modified embeddings
            outputs = self.base_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                labels=(
                    labels
                    if labels is None
                    else torch.cat(
                        [
                            torch.full(
                                (labels.shape[0], self.prefix_length),
                                -100,
                                device=labels.device,
                            ),
                            labels,
                        ],
                        dim=1,
                    )
                ),
                **kwargs,
            )

            return {
                "logits": outputs.logits[
                    :, self.prefix_length :, :
                ],  # Remove prefix logits
                "loss": outputs.loss,
                "prefix_length": self.prefix_length,
            }

        else:
            # Get base model outputs
            outputs = self.base_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                **kwargs,
            )

            # Extract hidden states
            hidden_states = outputs.hidden_states[-1]  # Last layer

            # Apply knowledge integration
            if self.integration_method == "attention_fusion":
                enhanced_hidden_states = self.integrate_knowledge_attention_fusion(
                    hidden_states, fused_knowledge, attention_mask
                )
            elif self.integration_method == "adapter_fusion":
                enhanced_hidden_states = self.integrate_knowledge_adapter_fusion(
                    hidden_states, fused_knowledge
                )
            else:
                enhanced_hidden_states = hidden_states

            # Generate logits from enhanced hidden states
            # Generate logits from enhanced hidden states - handle different model types
            if hasattr(self.base_model, 'lm_head'):
                logits = self.base_model.lm_head(enhanced_hidden_states)
            elif hasattr(self.base_model, 'head'):
                logits = self.base_model.head(enhanced_hidden_states)
            else:
                # For models without explicit head, use the last layer
                logits = enhanced_hidden_states @ self.base_model.get_output_embeddings().weight.T

            # Calculate loss if labels provided
            loss = None
            if labels is not None:
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                loss_fct = nn.CrossEntropyLoss()
                loss = loss_fct(
                    shift_logits.view(-1, self.vocab_size), shift_labels.view(-1)
                )

            return {
                "logits": logits,
                "loss": loss,
                "enhanced_hidden_states": enhanced_hidden_states,
                "knowledge_integration_method": self.integration_method,
            }

    def generate_with_knowledge(
        self,
        input_text: str,
        fused_knowledge: Optional[torch.Tensor] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        do_sample: bool = True,
        **kwargs,
    ) -> str:
        """
        Generate text with knowledge enhancement

        Args:
            input_text: Input prompt text
            fused_knowledge: Fused knowledge representations
            max_new_tokens: Maximum new tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling parameter
            do_sample: Whether to use sampling

        Returns:
            Generated text
        """
        # Tokenize input
        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        )

        input_ids = inputs["input_ids"].to(next(self.parameters()).device)
        attention_mask = inputs["attention_mask"].to(next(self.parameters()).device)

        # Move fused knowledge to same device
        if fused_knowledge is not None:
            fused_knowledge = fused_knowledge.to(next(self.parameters()).device)

        # Generation configuration
        generation_config = GenerationConfig(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=do_sample,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            **kwargs,
        )

        # Generate with knowledge integration
        self.eval()
        with torch.no_grad():
            if (
                self.integration_method == "prefix_fusion"
                and fused_knowledge is not None
            ):
                # For prefix fusion, we need custom generation
                generated_ids = self._generate_with_prefix(
                    input_ids, attention_mask, fused_knowledge, generation_config
                )
            else:
                # Standard generation with knowledge integration in forward pass
                generated_ids = self._generate_with_knowledge_integration(
                    input_ids, attention_mask, fused_knowledge, generation_config
                )

        # Decode generated text
        if generated_ids.shape[0] > 1:
            generated_ids = generated_ids[0]  # Take first sequence if batch

        # Remove input tokens from output
        new_tokens = generated_ids[input_ids.shape[1] :]
        generated_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)

        return generated_text.strip()

    def _generate_with_prefix(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        fused_knowledge: torch.Tensor,
        generation_config: GenerationConfig,
    ) -> torch.Tensor:
        """Generate text with prefix-based knowledge integration"""

        # Prepare extended inputs with knowledge prefix
        extended_input_ids, prefix_embeddings = self.integrate_knowledge_prefix_fusion(
            input_ids, fused_knowledge
        )

        # Extend attention mask
        prefix_mask = torch.ones(
            (attention_mask.shape[0], self.prefix_length), device=attention_mask.device
        )
        extended_attention_mask = torch.cat([prefix_mask, attention_mask], dim=1)

        # Get input embeddings
        inputs_embeds = self.base_model.get_input_embeddings()(extended_input_ids)
        inputs_embeds[:, : self.prefix_length, :] = prefix_embeddings

        # Generate using the base model's generate method with embeddings
        generated_ids = self.base_model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=extended_attention_mask,
            generation_config=generation_config,
            use_cache=True,
        )

        # Remove prefix tokens from output
        return generated_ids[:, self.prefix_length :]

    def _generate_with_knowledge_integration(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        fused_knowledge: Optional[torch.Tensor],
        generation_config: GenerationConfig,
    ) -> torch.Tensor:
        """Generate text with attention or adapter-based knowledge integration"""

        # Custom generation loop for knowledge integration
        batch_size = input_ids.shape[0]
        max_length = input_ids.shape[1] + generation_config.max_new_tokens

        # Initialize with input
        generated_ids = input_ids.clone()
        past_key_values = None

        for step in range(generation_config.max_new_tokens):
            # Forward pass with knowledge integration
            outputs = self.forward(
                input_ids=(
                    generated_ids if past_key_values is None else generated_ids[:, -1:]
                ),
                fused_knowledge=fused_knowledge,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=True,
            )

            # Get next token logits
            next_token_logits = outputs["logits"][:, -1, :]

            # Apply temperature
            if generation_config.temperature != 1.0:
                next_token_logits = next_token_logits / generation_config.temperature

            # Apply top-p sampling
            if generation_config.do_sample and generation_config.top_p < 1.0:
                next_token_logits = self._top_p_filtering(
                    next_token_logits, generation_config.top_p
                )

            # Sample next token
            if generation_config.do_sample:
                next_tokens = torch.multinomial(
                    F.softmax(next_token_logits, dim=-1), num_samples=1
                )
            else:
                next_tokens = torch.argmax(next_token_logits, dim=-1, keepdim=True)

            # Append to generated sequence
            generated_ids = torch.cat([generated_ids, next_tokens], dim=-1)

            # Update attention mask
            attention_mask = torch.cat(
                [
                    attention_mask,
                    torch.ones((batch_size, 1), device=attention_mask.device),
                ],
                dim=-1,
            )

            # Check for EOS token
            if next_tokens.item() == generation_config.eos_token_id:
                break

            # Update past key values if available
            if "past_key_values" in outputs:
                past_key_values = outputs["past_key_values"]

        return generated_ids

    def _top_p_filtering(self, logits: torch.Tensor, top_p: float) -> torch.Tensor:
        """Apply top-p (nucleus) filtering to logits"""
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        # Remove tokens with cumulative probability above the threshold
        sorted_indices_to_remove = cumulative_probs > top_p
        # Shift the indices to the right to keep also the first token above the threshold
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0

        # Scatter sorted tensors to original indexing
        indices_to_remove = sorted_indices_to_remove.scatter(
            1, sorted_indices, sorted_indices_to_remove
        )
        logits[indices_to_remove] = float("-inf")

        return logits


class MedicalQAModel(nn.Module, LoggerMixin):
    """
    Specialized medical QA model using knowledge-enhanced LLM
    """

    def __init__(self, base_llm: KnowledgeEnhancedBioLLM):
        super().__init__()
        self.base_llm = base_llm

        # QA-specific components
        self.qa_head = nn.Sequential(
            nn.Linear(base_llm.hidden_size, base_llm.hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(base_llm.hidden_size, 2),  # Start and end positions
        )

        # Answer confidence head
        self.confidence_head = nn.Sequential(
            nn.Linear(base_llm.hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        fused_knowledge: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        start_positions: Optional[torch.Tensor] = None,
        end_positions: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass for QA task"""

        # Get enhanced representations
        llm_outputs = self.base_llm(
            input_ids=input_ids,
            fused_knowledge=fused_knowledge,
            attention_mask=attention_mask,
        )

        # Extract hidden states
        if "enhanced_hidden_states" in llm_outputs:
            hidden_states = llm_outputs["enhanced_hidden_states"]
        else:
            # Fallback to base model hidden states
            base_outputs = self.base_llm.base_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
            )
            hidden_states = base_outputs.hidden_states[-1]

        # QA predictions
        qa_logits = self.qa_head(hidden_states)
        start_logits = qa_logits[:, :, 0]
        end_logits = qa_logits[:, :, 1]

        # Confidence prediction
        pooled_output = torch.mean(hidden_states, dim=1)
        confidence = self.confidence_head(pooled_output)

        # Calculate loss if targets provided
        total_loss = None
        if start_positions is not None and end_positions is not None:
            loss_fct = nn.CrossEntropyLoss()
            start_loss = loss_fct(start_logits, start_positions)
            end_loss = loss_fct(end_logits, end_positions)
            total_loss = (start_loss + end_loss) / 2

        return {
            "start_logits": start_logits,
            "end_logits": end_logits,
            "confidence": confidence,
            "loss": total_loss,
            "hidden_states": hidden_states,
        }

    def extract_answer(
        self,
        input_ids: torch.Tensor,
        start_logits: torch.Tensor,
        end_logits: torch.Tensor,
        tokenizer,
        max_answer_length: int = 30,
    ) -> List[str]:
        """Extract answer text from logits"""

        answers = []

        for i in range(input_ids.shape[0]):
            # Get most likely start and end positions
            start_idx = torch.argmax(start_logits[i]).item()
            end_idx = torch.argmax(end_logits[i]).item()

            # Ensure valid span
            if end_idx < start_idx:
                end_idx = start_idx

            # Limit answer length
            if end_idx - start_idx > max_answer_length:
                end_idx = start_idx + max_answer_length

            # Extract answer tokens
            answer_tokens = input_ids[i][start_idx : end_idx + 1]
            answer_text = tokenizer.decode(answer_tokens, skip_special_tokens=True)

            answers.append(answer_text.strip())

        return answers


class MedicalLLMPipeline(LoggerMixin):
    """
    Complete pipeline for medical LLM with knowledge enhancement
    """

    def __init__(self, integration_method: str = "attention_fusion"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Initialize knowledge-enhanced LLM
        self.model = KnowledgeEnhancedBioLLM(integration_method=integration_method)
        self.model.to(self.device)

        # Initialize QA model
        self.qa_model = MedicalQAModel(self.model)
        self.qa_model.to(self.device)

        self.logger.info(f"Initialized MedicalLLMPipeline with {integration_method}")

    def generate_response(
        self,
        query: str,
        fused_knowledge: Optional[torch.Tensor] = None,
        task_type: str = "generation",
        **generation_kwargs,
    ) -> Dict[str, Any]:
        """
        Generate response for medical query

        Args:
            query: Input medical query
            fused_knowledge: Fused knowledge representation
            task_type: Type of task ('generation' or 'qa')

        Returns:
            Dictionary with response and metadata
        """

        if task_type == "generation":
            # Text generation
            response_text = self.model.generate_with_knowledge(
                input_text=query, fused_knowledge=fused_knowledge, **generation_kwargs
            )

            return {
                "response": response_text,
                "task_type": task_type,
                "has_knowledge": fused_knowledge is not None,
            }

        elif task_type == "qa":
            # Question answering
            inputs = self.model.tokenizer(
                query,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            )

            input_ids = inputs["input_ids"].to(self.device)
            attention_mask = inputs["attention_mask"].to(self.device)

            # Forward pass
            self.qa_model.eval()
            with torch.no_grad():
                outputs = self.qa_model(
                    input_ids=input_ids,
                    fused_knowledge=fused_knowledge,
                    attention_mask=attention_mask,
                )

            # Extract answer
            answers = self.qa_model.extract_answer(
                input_ids=input_ids,
                start_logits=outputs["start_logits"],
                end_logits=outputs["end_logits"],
                tokenizer=self.model.tokenizer,
            )

            confidence = outputs["confidence"].item()

            return {
                "response": answers[0] if answers else "",
                "confidence": confidence,
                "task_type": task_type,
                "has_knowledge": fused_knowledge is not None,
            }

        else:
            raise ValueError(f"Unsupported task_type: {task_type}")

    def save_model(self, path: str) -> None:
        """Save the model"""
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "qa_model_state_dict": self.qa_model.state_dict(),
                "integration_method": self.model.integration_method,
            },
            path,
        )
        self.logger.info(f"Saved model to {path}")

    def load_model(self, path: str) -> None:
        """Load the model"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.qa_model.load_state_dict(checkpoint["qa_model_state_dict"])
        self.logger.info(f"Loaded model from {path}")
