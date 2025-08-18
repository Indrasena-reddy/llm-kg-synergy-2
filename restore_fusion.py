# Create restore_fusion.py
import sys
from pathlib import Path

sys.path.append(str(Path("src")))

# Let's restore the original fusion module and make a clean fix
fusion_file = Path("src/fusion/knowledge_fusion.py")

# Read the artifacts content again - we'll recreate it properly
fusion_content = '''"""
Knowledge Fusion Module - Core Contribution of the Thesis
Advanced fusion of textual and structured knowledge using deep cross-attention mechanisms
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import MultiheadAttention, LayerNorm, Dropout
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
import math

from utils.logging_setup import LoggerMixin
from utils.config import config

@dataclass
class FusionOutput:
    """Output structure for knowledge fusion"""
    fused_representation: torch.Tensor
    attention_weights: Dict[str, torch.Tensor]
    fusion_scores: Dict[str, float]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'fused_shape': list(self.fused_representation.shape),
            'attention_weights_shapes': {k: list(v.shape) for k, v in self.attention_weights.items()},
            'fusion_scores': self.fusion_scores
        }

class PositionalEncoding(nn.Module):
    """Positional encoding for sequence data"""
    
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:x.size(0), :]

class CrossAttentionLayer(nn.Module):
    """Cross-attention layer for text-KG interaction"""
    
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        
        # Cross-attention: Text queries, KG keys/values
        self.text_to_kg_attention = MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Cross-attention: KG queries, Text keys/values
        self.kg_to_text_attention = MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Self-attention for each modality
        self.text_self_attention = MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        self.kg_self_attention = MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Layer normalization
        self.norm_text_1 = LayerNorm(d_model)
        self.norm_text_2 = LayerNorm(d_model)
        self.norm_kg_1 = LayerNorm(d_model)
        self.norm_kg_2 = LayerNorm(d_model)
        
        # Feed-forward networks
        self.text_ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout)
        )
        
        self.kg_ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout)
        )
        
        self.dropout = Dropout(dropout)
    
    def forward(
        self, 
        text_embeddings: torch.Tensor, 
        kg_embeddings: torch.Tensor,
        text_mask: Optional[torch.Tensor] = None,
        kg_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass through cross-attention layer
        """
        attention_weights = {}
        
        # Self-attention for text
        text_self_attn, text_self_weights = self.text_self_attention(
            text_embeddings, text_embeddings, text_embeddings,
            key_padding_mask=text_mask
        )
        text_embeddings = self.norm_text_1(text_embeddings + self.dropout(text_self_attn))
        attention_weights['text_self'] = text_self_weights
        
        # Self-attention for KG
        kg_self_attn, kg_self_weights = self.kg_self_attention(
            kg_embeddings, kg_embeddings, kg_embeddings,
            key_padding_mask=kg_mask
        )
        kg_embeddings = self.norm_kg_1(kg_embeddings + self.dropout(kg_self_attn))
        attention_weights['kg_self'] = kg_self_weights
        
        # Cross-attention: Text -> KG
        text_to_kg_attn, text_to_kg_weights = self.text_to_kg_attention(
            text_embeddings, kg_embeddings, kg_embeddings,
            key_padding_mask=kg_mask
        )
        enhanced_text = text_embeddings + self.dropout(text_to_kg_attn)
        attention_weights['text_to_kg'] = text_to_kg_weights
        
        # Cross-attention: KG -> Text
        kg_to_text_attn, kg_to_text_weights = self.kg_to_text_attention(
            kg_embeddings, text_embeddings, text_embeddings,
            key_padding_mask=text_mask
        )
        enhanced_kg = kg_embeddings + self.dropout(kg_to_text_attn)
        attention_weights['kg_to_text'] = kg_to_text_weights
        
        # Layer normalization
        enhanced_text = self.norm_text_2(enhanced_text)
        enhanced_kg = self.norm_kg_2(enhanced_kg)
        
        # Feed-forward networks
        text_ffn_output = self.text_ffn(enhanced_text)
        enhanced_text = enhanced_text + self.dropout(text_ffn_output)
        
        kg_ffn_output = self.kg_ffn(enhanced_kg)
        enhanced_kg = enhanced_kg + self.dropout(kg_ffn_output)
        
        return enhanced_text, enhanced_kg, attention_weights

class DeepKnowledgeFusionModule(nn.Module, LoggerMixin):
    """
    Deep Knowledge Fusion Module - Main contribution of the thesis
    """
    
    def __init__(
        self,
        d_model: int = 384,  # Updated default
        num_heads: int = 8,
        num_fusion_layers: int = 3,
        dropout: float = 0.1,
        input_dim: int = 384,  # New parameter for input dimension
        max_text_length: int = 512,
        max_kg_entities: int = 50
    ):
        super().__init__()
        
        # Configuration
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_fusion_layers = num_fusion_layers
        self.dropout = dropout
        self.input_dim = input_dim
        
        # Text encoder components
        self.text_positional_encoding = PositionalEncoding(self.d_model, max_text_length)
        self.text_projection = nn.Linear(self.input_dim, self.d_model)  # Updated
        
        # KG encoder components
        self.kg_projection = nn.Linear(self.input_dim, self.d_model)  # Updated
        self.kg_positional_encoding = PositionalEncoding(self.d_model, max_kg_entities)
        
        # Cross attention layers
        self.fusion_layers = nn.ModuleList([
            CrossAttentionLayer(self.d_model, self.num_heads, self.dropout)
            for _ in range(self.num_fusion_layers)
        ])
        
        # Final fusion layers
        self.final_text_projection = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.ReLU(),
            nn.Dropout(self.dropout)
        )
        
        self.final_kg_projection = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.ReLU(),
            nn.Dropout(self.dropout)
        )
        
        # Unified representation head
        self.unified_head = nn.Sequential(
            nn.Linear(self.d_model, self.d_model * 2),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.d_model * 2, self.d_model),
            nn.LayerNorm(self.d_model)
        )
        
        self.logger.info(f"Initialized DeepKnowledgeFusionModule with {self.num_fusion_layers} layers, input_dim={self.input_dim}")
    
    def forward(
        self,
        text_embeddings: torch.Tensor,
        kg_entity_embeddings: torch.Tensor,
        kg_relations: Optional[List[Dict]] = None,
        text_attention_mask: Optional[torch.Tensor] = None,
        kg_attention_mask: Optional[torch.Tensor] = None
    ) -> FusionOutput:
        """Forward pass through the deep knowledge fusion module"""
        
        # Project to fusion dimension
        text_projected = self.text_projection(text_embeddings)
        kg_projected = self.kg_projection(kg_entity_embeddings)
        
        # Add positional encodings
        text_with_pos = self.text_positional_encoding(text_projected.transpose(0, 1)).transpose(0, 1)
        kg_with_pos = self.kg_positional_encoding(kg_projected.transpose(0, 1)).transpose(0, 1)
        
        # Apply fusion layers sequentially
        current_text = text_with_pos
        current_kg = kg_with_pos
        all_attention_weights = {}
        
        for i, fusion_layer in enumerate(self.fusion_layers):
            current_text, current_kg, attention_weights = fusion_layer(
                current_text, current_kg, text_attention_mask, kg_attention_mask
            )
            
            # Store attention weights for each layer
            for key, value in attention_weights.items():
                all_attention_weights[f'layer_{i}_{key}'] = value
        
        # Final projections
        final_text = self.final_text_projection(current_text)
        final_kg = self.final_kg_projection(current_kg)
        
        # Create final unified representation
        text_pooled = torch.mean(final_text, dim=1)
        kg_pooled = torch.mean(final_kg, dim=1)
        
        # Combine for final fused representation
        combined_repr = (text_pooled + kg_pooled) / 2
        unified_representation = self.unified_head(combined_repr)
        
        # Calculate fusion scores
        text_kg_similarity = F.cosine_similarity(text_pooled, kg_pooled, dim=-1)
        text_norm = torch.norm(text_pooled, dim=-1)
        kg_norm = torch.norm(kg_pooled, dim=-1)
        text_contribution = text_norm / (text_norm + kg_norm)
        kg_contribution = 1 - text_contribution
        
        fusion_scores = {
            'text_kg_similarity': float(text_kg_similarity.mean()),
            'text_contribution': float(text_contribution.mean()),
            'kg_contribution': float(kg_contribution.mean()),
            'fusion_quality': float(text_kg_similarity.mean() * 0.7 + (1 - abs(text_contribution.mean() - 0.5)) * 0.3)
        }
        
        return FusionOutput(
            fused_representation=unified_representation,
            attention_weights=all_attention_weights,
            fusion_scores=fusion_scores
        )

class KnowledgeFusionPipeline(LoggerMixin):
    """Complete pipeline for knowledge fusion"""
    
    def __init__(self, input_dim: int = 384):
        self.fusion_module = DeepKnowledgeFusionModule(input_dim=input_dim)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.fusion_module.to(self.device)
        
    def prepare_text_embeddings(self, text_data: List[str], embedder) -> torch.Tensor:
        """Prepare text embeddings for fusion"""
        embeddings = embedder.encode_texts(text_data)
        return torch.tensor(embeddings, dtype=torch.float32).to(self.device)
    
    def prepare_kg_embeddings(self, kg_entities: List[Dict], embedder) -> torch.Tensor:
        """Prepare KG entity embeddings for fusion"""
        entity_texts = []
        for entity in kg_entities:
            text_parts = [entity.get('label', '')]
            if entity.get('description'):
                text_parts.append(entity['description'])
            entity_text = " | ".join(filter(None, text_parts))
            entity_texts.append(entity_text)
        
        embeddings = embedder.encode_texts(entity_texts)
        return torch.tensor(embeddings, dtype=torch.float32).to(self.device)
    
    def fuse_knowledge(
        self,
        text_embeddings: torch.Tensor,
        kg_embeddings: torch.Tensor,
        kg_relations: Optional[List[Dict]] = None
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
                kg_relations=kg_relations
            )
        
        return fusion_output
'''

# Write the clean fusion module
fusion_file.write_text(fusion_content)
print("✅ Restored and fixed fusion module with correct dimensions")
