"""
Configuration management utilities for Medical KG-LLM Fusion system
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


@dataclass
class DataConfig:
    """Data configuration settings"""
    pubmed_path: str = "data/pubmed/abstracts/"
    max_articles: int = 10000
    batch_size: int = 100
    bioportal_ontologies: list = field(
        default_factory=lambda: ["SNOMED_CT", "RxNorm", "HPO"]
    )
    processed_path: str = "data/processed/"


@dataclass
class ModelConfig:
    """Model configuration settings"""
    text_encoder_name: str = "dmis-lab/biobert-v1.1"
    medical_llm_name: str = "microsoft/BioGPT-Large"
    max_length: int = 512
    embedding_dim: int = 768
    batch_size: int = 16
    cache_dir: str = "models/cache/"


@dataclass
class RAGConfig:
    """RAG system configuration"""
    text_top_k: int = 10
    kg_max_hops: int = 2
    similarity_threshold: float = 0.7
    vector_store_type: str = "chromadb"
    persist_directory: str = "data/vector_store/"


@dataclass
class FusionConfig:
    """Knowledge fusion configuration"""
    fusion_type: str = "cross_attention"
    hidden_dim: int = 768
    num_attention_heads: int = 8
    num_fusion_layers: int = 3
    dropout: float = 0.1
    learning_rate: float = 2e-5


@dataclass
class SystemConfig:
    """System-level configuration"""
    device: str = "auto"
    num_workers: int = 4
    seed: int = 42
    log_level: str = "INFO"
    output_dir: str = "outputs/"


class ConfigManager:
    """Central configuration manager"""

    def __init__(self, config_path: Optional[str] = None):
        self.config_path = config_path or "configs/config.yaml"
        self.config = self._load_config()

        # Initialize configuration objects
        self.data = self._create_data_config()
        self.model = self._create_model_config()
        self.rag = self._create_rag_config()
        self.fusion = self._create_fusion_config()
        self.system = self._create_system_config()

    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file"""
        try:
            with open(self.config_path, 'r') as f:
                config = yaml.safe_load(f)
            return config
        except FileNotFoundError:
            print(f"Config file not found: {self.config_path}")
            return {}
        except yaml.YAMLError as e:
            print(f"Error parsing config file: {e}")
            return {}

    def _create_data_config(self) -> DataConfig:
        """Create data configuration object"""
        data_cfg = self.config.get('data', {})
        pubmed_cfg = data_cfg.get('pubmed', {})
        bioportal_cfg = data_cfg.get('bioportal', {})
        processed_cfg = data_cfg.get('processed', {})
        ontologies = [
            ont['name'] for ont in bioportal_cfg.get('ontologies', [])
        ]
        return DataConfig(
            pubmed_path=pubmed_cfg.get(
                'abstracts_path', "data/pubmed/abstracts/"
            ),
            max_articles=pubmed_cfg.get('max_articles', 10000),
            batch_size=pubmed_cfg.get('batch_size', 100),
            bioportal_ontologies=ontologies,
            processed_path=processed_cfg.get(
                'output_path', "data/processed/"
            )
        )

    def _create_model_config(self) -> ModelConfig:
        """Create model configuration object"""
        models = self.config.get('models', {})
        text_enc = models.get('text_encoder', {})
        med_llm = models.get('medical_llm', {})
        embed_cfg = models.get('embeddings', {})
        return ModelConfig(
            text_encoder_name=text_enc.get(
                'name', "dmis-lab/biobert-v1.1"
            ),
            medical_llm_name=med_llm.get(
                'name', "microsoft/BioGPT-Large"
            ),
            max_length=text_enc.get('max_length', 512),
            embedding_dim=embed_cfg.get('dimension', 768),
            batch_size=text_enc.get('batch_size', 16),
            cache_dir=text_enc.get('cache_dir', "models/cache/")
        )

    def _create_rag_config(self) -> RAGConfig:
        """Create RAG configuration object"""
        rag_cfg = self.config.get('rag', {})
        text_ret = rag_cfg.get('text_retrieval', {})
        kg_ret = rag_cfg.get('kg_retrieval', {})
        vector_store = rag_cfg.get('vector_store', {})
        return RAGConfig(
            text_top_k=text_ret.get('top_k', 10),
            kg_max_hops=kg_ret.get('max_hops', 2),
            similarity_threshold=text_ret.get(
                'similarity_threshold', 0.7
            ),
            vector_store_type=vector_store.get('type', "chromadb"),
            persist_directory=vector_store.get(
                'persist_directory', "data/vector_store/"
            )
        )

    def _create_fusion_config(self) -> FusionConfig:
        """Create fusion configuration object"""
        fusion_cfg = self.config.get('fusion', {})
        arch_cfg = fusion_cfg.get('architecture', {})
        train_cfg = fusion_cfg.get('training', {})
        return FusionConfig(
            fusion_type=arch_cfg.get('fusion_type', "cross_attention"),
            hidden_dim=arch_cfg.get('hidden_dim', 768),
            num_attention_heads=arch_cfg.get('num_attention_heads', 8),
            num_fusion_layers=arch_cfg.get('num_fusion_layers', 3),
            dropout=arch_cfg.get('dropout', 0.1),
            learning_rate=train_cfg.get('learning_rate', 2e-5)
        )

    def _create_system_config(self) -> SystemConfig:
        """Create system configuration object"""
        sys_cfg = self.config.get('system', {})
        log_cfg = self.config.get('logging', {})
        train_cfg = self.config.get('training', {})
        return SystemConfig(
            device=sys_cfg.get('device', 'auto'),
            num_workers=sys_cfg.get('num_workers', 4),
            seed=sys_cfg.get('seed', 42),
            log_level=log_cfg.get('level', 'INFO'),
            output_dir=train_cfg.get('output_dir', 'outputs/')
        )

    def get_bioportal_api_key(self) -> Optional[str]:
        """Get BioPortal API key from environment"""
        return os.getenv('BIOPORTAL_API_KEY')

    def get_wandb_config(self) -> Dict[str, Any]:
        """Get Weights & Biases configuration"""
        wandb_cfg = self.config.get('logging', {}).get('wandb', {})
        return {
            'enabled': wandb_cfg.get('enabled', False),
            'project': wandb_cfg.get(
                'project', 'medical-kg-llm-fusion'
            ),
            'entity': os.getenv('WANDB_ENTITY'),
            'api_key': os.getenv('WANDB_API_KEY')
        }

    def update_config(self, section: str, key: str, value: Any) -> None:
        """Update configuration value"""
        if section not in self.config:
            self.config[section] = {}
        self.config[section][key] = value

    def save_config(self, path: Optional[str] = None) -> None:
        """Save current configuration to file"""
        save_path = path or self.config_path
        with open(save_path, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False)

    def validate_paths(self) -> bool:
        """Validate that all required paths exist"""
        paths_to_check = [
            self.data.pubmed_path,
            self.data.processed_path,
            self.model.cache_dir,
            self.rag.persist_directory,
            self.system.output_dir
        ]
        all_valid = True
        for path in paths_to_check:
            if not Path(path).exists():
                print(f"Warning: Path does not exist: {path}")
                all_valid = False
        return all_valid


# Global configuration instance
config = ConfigManager()
