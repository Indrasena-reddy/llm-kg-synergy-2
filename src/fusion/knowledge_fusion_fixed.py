# Create src/fusion/knowledge_fusion_fixed.py
"""
Knowledge Fusion Module - Simplified Version
Fixed version with proper forward method
"""

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Dropout, LayerNorm, MultiheadAttention

sys.path.append(str(Path(__file__).parent.parent))
from utils.config import config
from utils.logging_setup import LoggerMixin


@dataclass
class FusionOutput:
    """Output structure for knowledge fusion"""

    fused_representation: torch.Tensor
    attention_weights: Dict[str, torch.Tensor]
    fusion_scores: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fused_shape": list(self.fused_representation.shape),
            "attention_weights_shapes": {
                k: list(v.shape) for k, v in self.attention_weights.items()
            },
            "fusion_scores": self.fusion_scores,
        }


class SimpleFusionModule(nn.Module, LoggerMixin):
    """Simplified fusion module that works reliably"""

    def __init__(self, input_dim: int = 384, hidden_dim: int = 384):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        # Simple projection layers
        self.text_projection = nn.Linear(input_dim, hidden_dim)
        self.kg_projection = nn.Linear(input_dim, hidden_dim)

        # Attention mechanism
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=8, dropout=0.1, batch_first=True
        )

        # Fusion layers
        self.fusion_layer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Output normalization
        self.norm = nn.LayerNorm(hidden_dim)

        print(f"Initialized SimpleFusionModule: {input_dim} -> {hidden_dim}")

    def forward(
        self,
        text_embeddings: torch.Tensor,
        kg_entity_embeddings: torch.Tensor,
        kg_relations: Optional[List[Dict]] = None,
    ) -> FusionOutput:
        """
        Forward pass through the fusion module

        Args:
            text_embeddings: [batch, seq_len, input_dim]
            kg_entity_embeddings: [batch, num_entities, input_dim]

        Returns:
            FusionOutput object
        """
        batch_size = text_embeddings.shape[0]

        # Project to hidden dimension
        text_proj = self.text_projection(
            text_embeddings
        )  # [batch, seq_len, hidden_dim]
        kg_proj = self.kg_projection(
            kg_entity_embeddings
        )  # [batch, num_entities, hidden_dim]

        # Cross attention: text queries, kg keys/values
        text_enhanced, text_attn_weights = self.attention(text_proj, kg_proj, kg_proj)

        # Cross attention: kg queries, text keys/values
        kg_enhanced, kg_attn_weights = self.attention(kg_proj, text_proj, text_proj)

        # Pool representations
        text_pooled = torch.mean(text_enhanced, dim=1)  # [batch, hidden_dim]
        kg_pooled = torch.mean(kg_enhanced, dim=1)  # [batch, hidden_dim]

        # Fuse representations
        combined = torch.cat([text_pooled, kg_pooled], dim=-1)  # [batch, hidden_dim*2]
        fused = self.fusion_layer(combined)  # [batch, hidden_dim]
        fused = self.norm(fused)

        # Calculate fusion scores
        text_kg_similarity = F.cosine_similarity(text_pooled, kg_pooled, dim=-1)

        fusion_scores = {
            "text_kg_similarity": float(text_kg_similarity.mean()),
            "fusion_quality": float(text_kg_similarity.mean() * 0.8 + 0.2),
        }

        attention_weights = {
            "text_to_kg": text_attn_weights,
            "kg_to_text": kg_attn_weights,
        }

        return FusionOutput(
            fused_representation=fused,
            attention_weights=attention_weights,
            fusion_scores=fusion_scores,
        )


class DeepKnowledgeFusionModule(SimpleFusionModule):
    """Alias for compatibility"""

    pass


class KnowledgeFusionPipeline(LoggerMixin):
    """Pipeline for knowledge fusion"""

    def __init__(self):
        # Detect embedding dimension
        from retrieval.text_retrieval import MedicalTextEmbedder

        temp_embedder = MedicalTextEmbedder()
        temp_emb = temp_embedder.encode_texts(["test"])
        embedding_dim = temp_emb.shape[1]
        del temp_embedder, temp_emb

        self.fusion_module = SimpleFusionModule(
            input_dim=embedding_dim, hidden_dim=config.fusion.hidden_dim
        )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.fusion_module.to(self.device)

    def prepare_text_embeddings(self, text_data: List[str], embedder) -> torch.Tensor:
        """Prepare text embeddings for fusion"""
        embeddings = embedder.encode_texts(text_data)
        return torch.tensor(embeddings, dtype=torch.float32).to(self.device)

    def prepare_kg_embeddings(self, kg_entities: List[Dict], embedder) -> torch.Tensor:
        """Prepare KG entity embeddings for fusion"""
        entity_texts = []
        for entity in kg_entities:
            text_parts = [entity.get("label", "")]
            if entity.get("description"):
                text_parts.append(entity["description"])
            entity_text = " | ".join(filter(None, text_parts))
            entity_texts.append(entity_text)

        embeddings = embedder.encode_texts(entity_texts)
        return torch.tensor(embeddings, dtype=torch.float32).to(self.device)

    def fuse_knowledge(
        self,
        text_embeddings: torch.Tensor,
        kg_embeddings: torch.Tensor,
        kg_relations: Optional[List[Dict]] = None,
    ) -> FusionOutput:
        """Main fusion method"""
        self.fusion_module.eval()

        with torch.no_grad():
            # Ensure proper dimensions
            if text_embeddings.dim() == 2:
                text_embeddings = text_embeddings.unsqueeze(0)
            if kg_embeddings.dim() == 2:
                kg_embeddings = kg_embeddings.unsqueeze(0)

            fusion_output = self.fusion_module(
                text_embeddings=text_embeddings,
                kg_entity_embeddings=kg_embeddings,
                kg_relations=kg_relations,
            )

        return fusion_output
