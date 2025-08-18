#!/usr/bin/env python3
"""
Setup script for the Medical KG-LLM Fusion Thesis Project
This script initializes the environment and downloads necessary models/data
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import requests
import yaml
from tqdm import tqdm


def create_directories(base_path: Path) -> None:
    """Create necessary directory structure"""
    directories = [
        "data/pubmed/abstracts",
        "data/bioportal/snomed_ct",
        "data/bioportal/rxnorm",
        "data/bioportal/hpo",
        "data/processed/embeddings",
        "data/processed/kg_index",
        "data/vector_store",
        "models/cache",
        "outputs",
        "logs",
        "cache",
    ]

    for directory in directories:
        dir_path = base_path / directory
        dir_path.mkdir(parents=True, exist_ok=True)
        print(f"✓ Created directory: {directory}")


def install_spacy_models() -> None:
    """Install required spaCy models"""
    models = ["en_core_web_sm", "en_core_sci_sm"]  # Scientific/biomedical model

    for model in models:
        try:
            subprocess.run(
                [sys.executable, "-m", "spacy", "download", model], check=True
            )
            print(f"✓ Installed spaCy model: {model}")
        except subprocess.CalledProcessError:
            print(f"⚠ Failed to install spaCy model: {model}")


def download_biobert_model() -> None:
    """Download and cache BioBERT model"""
    try:
        from transformers import AutoModel, AutoTokenizer

        model_name = "dmis-lab/biobert-v1.1"
        print(f"Downloading {model_name}...")

        # This will download and cache the model
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name)

        print(f"✓ Downloaded and cached: {model_name}")

    except ImportError:
        print("⚠ transformers not installed. Run pip install -r requirements.txt first")
    except Exception as e:
        print(f"⚠ Failed to download BioBERT: {e}")


def setup_bioportal_config() -> None:
    """Setup BioPortal API configuration"""
    config_path = Path("configs/bioportal_config.yaml")

    config = {
        "bioportal": {
            "api_url": "https://data.bioontology.org",
            "api_key": "YOUR_API_KEY_HERE",  # User needs to replace this
            "ontologies": {
                "SNOMEDCT": {
                    "acronym": "SNOMEDCT",
                    "name": "SNOMED Clinical Terms",
                    "description": "Clinical terminology",
                },
                "RXNORM": {
                    "acronym": "RXNORM",
                    "name": "RxNorm",
                    "description": "Drug terminology",
                },
                "HP": {
                    "acronym": "HP",
                    "name": "Human Phenotype Ontology",
                    "description": "Human phenotypes",
                },
            },
        }
    }

    with open(config_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False)

    print(f"✓ Created BioPortal config at: {config_path}")
    print("⚠ Please update the API key in the config file")


def create_env_file() -> None:
    """Create .env file template"""
    env_content = """# Environment Variables for Medical KG-LLM Fusion

# BioPortal API
BIOPORTAL_API_KEY=your_api_key_here

# Weights & Biases (optional)
WANDB_API_KEY=your_wandb_key_here
WANDB_ENTITY=your_username

# HuggingFace (optional, for private models)
HUGGINGFACE_TOKEN=your_hf_token_here

# CUDA settings (if using GPU)
CUDA_VISIBLE_DEVICES=0

# System settings
PYTHONPATH=./src
TOKENIZERS_PARALLELISM=false
"""

    env_path = Path(".env")
    if not env_path.exists():
        with open(env_path, "w") as f:
            f.write(env_content)
        print("✓ Created .env file template")
        print("⚠ Please update the API keys in .env file")
    else:
        print("✓ .env file already exists")


def validate_installation() -> None:
    """Validate that key packages are installed correctly"""
    required_packages = [
        "torch",
        "transformers",
        "chromadb",
        "spacy",
        "pandas",
        "numpy",
    ]

    print("\nValidating installation...")
    for package in required_packages:
        try:
            __import__(package)
            print(f"✓ {package}")
        except ImportError:
            print(f"✗ {package} - not installed")


def main():
    parser = argparse.ArgumentParser(
        description="Setup Medical KG-LLM Fusion Environment"
    )
    parser.add_argument(
        "--skip-models", action="store_true", help="Skip downloading models"
    )
    parser.add_argument(
        "--skip-spacy", action="store_true", help="Skip spaCy model installation"
    )

    args = parser.parse_args()

    print("🔧 Setting up Medical KG-LLM Fusion Environment...")
    print("=" * 50)

    # Get project root
    project_root = Path.cwd()

    # Create directory structure
    print("\n📁 Creating directories...")
    create_directories(project_root)

    # Create configuration files
    print("\n⚙️ Setting up configuration...")
    setup_bioportal_config()
    create_env_file()

    # Install spaCy models
    if not args.skip_spacy:
        print("\n📦 Installing spaCy models...")
        install_spacy_models()

    # Download models
    if not args.skip_models:
        print("\n🤖 Downloading AI models...")
        download_biobert_model()

    # Validate installation
    validate_installation()

    print("\n" + "=" * 50)
    print("✅ Setup complete!")
    print("\n📋 Next steps:")
    print("1. Update API keys in .env and configs/bioportal_config.yaml")
    print("2. Add your PubMed abstracts to data/pubmed/abstracts/")
    print("3. Run 'python main.py --help' to see available commands")
    print("4. Check notebooks/ for data exploration examples")


if __name__ == "__main__":
    main()
