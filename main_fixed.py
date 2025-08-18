#!/usr/bin/env python3
"""
Fixed main execution script with compatibility improvements
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

import torch

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from data_processing.bioportal_processor import BioPortalProcessor
from data_processing.pubmed_processor import PubMedProcessor
from fusion.knowledge_fusion import KnowledgeFusionPipeline

sys.path.append(str(Path(__file__).parent / "src" / "models"))
from medical_llm_fixed import MedicalLLMPipeline

from retrieval.kg_retrieval import KGRetriever
from retrieval.text_retrieval import ChromaDBRetriever, MedicalTextEmbedder
from utils.config import config
from utils.logging_setup import setup_logging


class MedicalKGLLMSystem:
    """Main system class with fixes"""

    def __init__(self):
        # Setup logging
        setup_logging(
            log_level=config.system.log_level,
            enable_wandb=False,  # Disable W&B for now
            wandb_config={},
        )

        # Initialize components
        self.text_retriever = None
        self.kg_retriever = None
        self.fusion_pipeline = None
        self.llm_pipeline = None

        print("🔬 Medical KG-LLM Fusion System Initialized (Fixed Version)")

    def setup_retrieval_systems(self):
        """Setup RAG retrieval systems"""
        print("\n🔍 Setting up retrieval systems...")

        # Text retrieval
        self.text_retriever = ChromaDBRetriever()

        # KG retrieval
        self.kg_retriever = KGRetriever()

        print("✅ Retrieval systems ready")

    def setup_fusion_system(self):
        """Setup knowledge fusion system"""
        print("\n🔬 Setting up knowledge fusion system...")

        self.fusion_pipeline = KnowledgeFusionPipeline()

        print("✅ Knowledge fusion system ready")

    def setup_llm_system(self, integration_method="attention_fusion"):
        """Setup LLM system"""
        print(f"\n🤖 Setting up LLM system with {integration_method}...")

        self.llm_pipeline = MedicalLLMPipeline(integration_method=integration_method)

        print("✅ LLM system ready")

    def demonstrate_simple_fusion(self, query: str) -> Dict[str, Any]:
        """Demonstrate simple knowledge fusion"""
        print(f"\n🔬 Demonstrating simple fusion for: '{query}'")

        if not self.fusion_pipeline:
            self.setup_fusion_system()

        # Create simple dummy embeddings for testing
        text_embeddings = torch.randn(1, 3, 768)
        kg_embeddings = torch.randn(1, 2, 768)

        # Perform fusion
        fusion_output = self.fusion_pipeline.fuse_knowledge(
            text_embeddings=text_embeddings, kg_embeddings=kg_embeddings
        )

        print(
            f"✅ Fusion completed with quality score: {fusion_output.fusion_scores.get('fusion_quality', 0):.3f}"
        )

        return {
            "query": query,
            "fusion_quality": fusion_output.fusion_scores.get("fusion_quality", 0),
            "fused_representation": fusion_output.fused_representation,
        }

    def demonstrate_enhanced_generation(self, query: str) -> Dict[str, Any]:
        """Demonstrate knowledge-enhanced text generation"""
        print(f"\n🤖 Demonstrating enhanced generation for: '{query}'")

        if not self.llm_pipeline:
            self.setup_llm_system()

        # Get fusion results
        fusion_results = self.demonstrate_simple_fusion(query)
        fused_knowledge = fusion_results.get("fused_representation")

        # Generate baseline response (without knowledge)
        print("📝 Generating baseline response...")
        baseline_response = self.llm_pipeline.generate_response(
            query=query, fused_knowledge=None, max_new_tokens=50
        )

        # Generate enhanced response (with knowledge)
        print("🔬 Generating knowledge-enhanced response...")
        enhanced_response = self.llm_pipeline.generate_response(
            query=query, fused_knowledge=fused_knowledge, max_new_tokens=50
        )

        print("✅ Enhanced generation completed")

        return {
            "query": query,
            "baseline_response": baseline_response,
            "enhanced_response": enhanced_response,
            "fusion_quality": fusion_results.get("fusion_quality", 0),
        }

    def run_simple_demo(self, query: str = None):
        """Run simplified demonstration"""
        if not query:
            query = "What is diabetes?"

        print("🚀 Starting Simple Medical KG-LLM Fusion Demo")
        print("=" * 60)

        try:
            # Setup systems
            self.setup_fusion_system()
            self.setup_llm_system()

            # Run demo
            results = self.demonstrate_enhanced_generation(query)

            # Print results
            print("\n" + "=" * 60)
            print("📋 DEMO RESULTS")
            print("=" * 60)
            print(f"Query: {results['query']}")
            print(f"Fusion Quality: {results['fusion_quality']:.3f}")
            print(f"Baseline Response: {results['baseline_response']['response']}")
            print(f"Enhanced Response: {results['enhanced_response']['response']}")
            print("✅ Demo completed successfully!")

        except Exception as e:
            print(f"❌ Demo failed: {e}")
            import traceback

            traceback.print_exc()


def main():
    parser = argparse.ArgumentParser(description="Medical KG-LLM Fusion System (Fixed)")
    parser.add_argument(
        "--query", type=str, default="What is diabetes?", help="Query for demonstration"
    )

    args = parser.parse_args()

    # Initialize system
    system = MedicalKGLLMSystem()

    # Run simple demo
    system.run_simple_demo(args.query)

    print("\n🎉 System execution completed!")


if __name__ == "__main__":
    main()
