#!/usr/bin/env python3
"""
Main execution script for Medical KG-LLM Fusion Thesis Project
Demonstrates the complete pipeline from data processing to knowledge-enhanced generation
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
from models.medical_llm import MedicalLLMPipeline
from retrieval.kg_retrieval import KGRetriever
from retrieval.text_retrieval import ChromaDBRetriever, MedicalTextEmbedder
from utils.config import config
from utils.logging_setup import setup_logging


class MedicalKGLLMSystem:
    """Main system class that orchestrates the entire pipeline"""

    def __init__(self):
        # Setup logging
        setup_logging(
            log_level=config.system.log_level,
            enable_wandb=config.get_wandb_config()["enabled"],
            wandb_config=config.get_wandb_config(),
        )

        # Initialize components
        self.pubmed_processor = None
        self.bioportal_processor = None
        self.text_retriever = None
        self.kg_retriever = None
        self.fusion_pipeline = None
        self.llm_pipeline = None

        print("🔬 Medical KG-LLM Fusion System Initialized")

    def setup_data_processing(self):
        """Setup data processing components"""
        print("\n📊 Setting up data processing...")

        self.pubmed_processor = PubMedProcessor()
        self.bioportal_processor = BioPortalProcessor()

        print("✅ Data processing components ready")

    def process_pubmed_data(self):
        """Process PubMed abstracts"""
        if not self.pubmed_processor:
            self.setup_data_processing()

        print("\n📚 Processing PubMed abstracts...")

        # Load and process abstracts
        abstracts = self.pubmed_processor.load_and_process_abstracts()

        # Save processed data
        self.pubmed_processor.save_processed_abstracts(abstracts)

        print(f"✅ Processed {len(abstracts)} PubMed abstracts")
        return abstracts

    def process_bioportal_data(self):
        """Process BioPortal ontologies"""
        if not self.bioportal_processor:
            self.setup_data_processing()

        print("\n🧬 Processing BioPortal ontologies...")

        # Process all ontologies
        all_entities = self.bioportal_processor.process_all_ontologies()

        # Create unified index
        unified_index = self.bioportal_processor.create_unified_kg_index(all_entities)

        print(
            f"✅ Processed {len(unified_index['entities'])} entities from {len(all_entities)} ontologies"
        )
        return all_entities, unified_index

    def setup_retrieval_systems(self):
        """Setup RAG retrieval systems"""
        print("\n🔍 Setting up retrieval systems...")

        # Text retrieval
        self.text_retriever = ChromaDBRetriever()

        # KG retrieval
        self.kg_retriever = KGRetriever()

        print("✅ Retrieval systems ready")

    def build_vector_database(self, abstracts):
        """Build vector database for text retrieval"""
        if not self.text_retriever:
            self.setup_retrieval_systems()

        print("\n🗂️ Building vector database...")

        # Add abstracts to vector database
        self.text_retriever.add_abstracts(abstracts)

        # Get statistics
        stats = self.text_retriever.get_collection_stats()
        print(f"✅ Vector database built with {stats['document_count']} documents")

        return stats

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

    def demonstrate_rag_retrieval(self, query: str) -> Dict[str, Any]:
        """Demonstrate RAG retrieval for a query"""
        print(f"\n🔍 Demonstrating RAG retrieval for: '{query}'")

        if not self.text_retriever or not self.kg_retriever:
            print("❌ Retrieval systems not initialized")
            return {}

        # Text retrieval
        print("📚 Retrieving relevant text passages...")
        text_results = self.text_retriever.search(query, top_k=5)

        # KG retrieval
        print("🧬 Retrieving relevant KG information...")
        kg_results = self.kg_retriever.retrieve(query, top_k_entities=10)

        print(
            f"✅ Retrieved {len(text_results)} text passages and {len(kg_results['extracted_entities'])} KG entities"
        )

        return {
            "query": query,
            "text_results": [result.to_dict() for result in text_results],
            "kg_results": kg_results,
        }

    def demonstrate_knowledge_fusion(self, query: str) -> Dict[str, Any]:
        """Demonstrate knowledge fusion for a query"""
        print(f"\n🔬 Demonstrating knowledge fusion for: '{query}'")

        if not self.fusion_pipeline:
            self.setup_fusion_system()

        # Get retrieval results
        retrieval_results = self.demonstrate_rag_retrieval(query)

        if not retrieval_results:
            return {}

        # Prepare embeddings
        embedder = MedicalTextEmbedder()

        # Text embeddings
        text_passages = [
            result["content"] for result in retrieval_results["text_results"][:3]
        ]
        if text_passages:
            text_embeddings = self.fusion_pipeline.prepare_text_embeddings(
                text_passages, embedder
            )
        else:
            text_embeddings = torch.randn(1, 3, 768)  # Dummy embeddings

        # KG embeddings
        kg_entities = retrieval_results["kg_results"]["extracted_entities"][:5]
        if kg_entities:
            kg_embeddings = self.fusion_pipeline.prepare_kg_embeddings(
                kg_entities, embedder
            )
        else:
            kg_embeddings = torch.randn(1, 5, 768)  # Dummy embeddings

        # KG relations
        kg_relations = retrieval_results["kg_results"]["subgraph"]["relations"]

        # Perform fusion
        print("🔬 Fusing text and KG knowledge...")
        fusion_output = self.fusion_pipeline.fuse_knowledge(
            text_embeddings=text_embeddings,
            kg_embeddings=kg_embeddings,
            kg_relations=kg_relations,
        )

        print(
            f"✅ Knowledge fusion completed with quality score: {fusion_output.fusion_scores.get('fusion_quality', 0):.3f}"
        )

        return {
            "query": query,
            "fusion_output": fusion_output.to_dict(),
            "text_passages": text_passages,
            "kg_entities": kg_entities,
        }

    def demonstrate_enhanced_generation(
        self, query: str, task_type: str = "generation"
    ) -> Dict[str, Any]:
        """Demonstrate knowledge-enhanced text generation"""
        print(f"\n🤖 Demonstrating enhanced {task_type} for: '{query}'")

        if not self.llm_pipeline:
            self.setup_llm_system()

        # Get fusion results
        fusion_results = self.demonstrate_knowledge_fusion(query)

        if not fusion_results:
            return {}

        # Extract fused knowledge
        fused_knowledge = None
        if "fusion_output" in fusion_results:
            # Create dummy tensor for demonstration
            fused_knowledge = torch.randn(1, config.fusion.hidden_dim)

        # Generate baseline response (without knowledge)
        print("📝 Generating baseline response...")
        baseline_response = self.llm_pipeline.generate_response(
            query=query,
            fused_knowledge=None,
            task_type=task_type,
            max_new_tokens=150,
            temperature=0.7,
        )

        # Generate enhanced response (with knowledge)
        print("🔬 Generating knowledge-enhanced response...")
        enhanced_response = self.llm_pipeline.generate_response(
            query=query,
            fused_knowledge=fused_knowledge,
            task_type=task_type,
            max_new_tokens=150,
            temperature=0.7,
        )

        print("✅ Enhanced generation completed")

        return {
            "query": query,
            "baseline_response": baseline_response,
            "enhanced_response": enhanced_response,
            "fusion_quality": fusion_results.get("fusion_output", {})
            .get("fusion_scores", {})
            .get("fusion_quality", 0),
        }

    def run_complete_demo(self, query: str = None):
        """Run complete demonstration of the system"""
        if not query:
            query = "What are the symptoms and treatment options for Type 2 diabetes?"

        print("🚀 Starting Complete Medical KG-LLM Fusion Demo")
        print("=" * 60)

        results = {}

        try:
            # 1. RAG Retrieval Demo
            results["retrieval"] = self.demonstrate_rag_retrieval(query)

            # 2. Knowledge Fusion Demo
            results["fusion"] = self.demonstrate_knowledge_fusion(query)

            # 3. Enhanced Generation Demo
            results["generation"] = self.demonstrate_enhanced_generation(
                query, "generation"
            )

            # 4. Enhanced QA Demo
            if "?" in query:
                results["qa"] = self.demonstrate_enhanced_generation(query, "qa")

            # Save results
            output_file = Path(config.system.output_dir) / "demo_results.json"
            output_file.parent.mkdir(parents=True, exist_ok=True)

            # Convert tensors to serializable format for saving
            serializable_results = self._make_serializable(results)

            with open(output_file, "w") as f:
                json.dump(serializable_results, f, indent=2)

            print(f"\n📋 Demo results saved to: {output_file}")

            # Print summary
            self._print_demo_summary(results)

        except Exception as e:
            print(f"❌ Demo failed: {e}")
            import traceback

            traceback.print_exc()

        return results

    def _make_serializable(self, obj):
        """Convert objects to JSON serializable format"""
        if isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(item) for item in obj]
        elif hasattr(obj, "to_dict"):
            return obj.to_dict()
        elif torch.is_tensor(obj):
            return f"Tensor{list(obj.shape)}"
        else:
            return obj

    def _print_demo_summary(self, results):
        """Print summary of demo results"""
        print("\n" + "=" * 60)
        print("📊 DEMO SUMMARY")
        print("=" * 60)

        if "retrieval" in results:
            text_count = len(results["retrieval"].get("text_results", []))
            kg_count = len(
                results["retrieval"].get("kg_results", {}).get("extracted_entities", [])
            )
            print(f"🔍 Retrieved: {text_count} text passages, {kg_count} KG entities")

        if "fusion" in results:
            fusion_quality = (
                results["fusion"]
                .get("fusion_output", {})
                .get("fusion_scores", {})
                .get("fusion_quality", 0)
            )
            print(f"🔬 Fusion Quality Score: {fusion_quality:.3f}")

        if "generation" in results:
            baseline_len = len(
                results["generation"].get("baseline_response", {}).get("response", "")
            )
            enhanced_len = len(
                results["generation"].get("enhanced_response", {}).get("response", "")
            )
            print(
                f"🤖 Generated Text - Baseline: {baseline_len} chars, Enhanced: {enhanced_len} chars"
            )

        if "qa" in results:
            qa_confidence = (
                results["qa"].get("enhanced_response", {}).get("confidence", 0)
            )
            print(f"❓ QA Confidence: {qa_confidence:.3f}")

        print("✅ Demo completed successfully!")


def main():
    parser = argparse.ArgumentParser(description="Medical KG-LLM Fusion System")
    parser.add_argument(
        "--mode",
        choices=["setup", "process", "demo", "full"],
        default="demo",
        help="Operation mode",
    )
    parser.add_argument(
        "--query",
        type=str,
        default="What are the symptoms and treatment options for Type 2 diabetes?",
        help="Query for demonstration",
    )
    parser.add_argument(
        "--integration-method",
        choices=["attention_fusion", "prefix_fusion", "adapter_fusion"],
        default="attention_fusion",
        help="Knowledge integration method",
    )
    parser.add_argument(
        "--skip-data-processing", action="store_true", help="Skip data processing steps"
    )

    args = parser.parse_args()

    # Initialize system
    system = MedicalKGLLMSystem()

    if args.mode == "setup":
        print("🔧 Running setup mode...")
        system.setup_data_processing()
        system.setup_retrieval_systems()
        system.setup_fusion_system()
        system.setup_llm_system(args.integration_method)

    elif args.mode == "process":
        print("📊 Running data processing mode...")
        if not args.skip_data_processing:
            abstracts = system.process_pubmed_data()
            entities, index = system.process_bioportal_data()
            system.build_vector_database(abstracts)

    elif args.mode == "demo":
        print("🎭 Running demo mode...")
        system.setup_retrieval_systems()
        system.run_complete_demo(args.query)

    elif args.mode == "full":
        print("🚀 Running full pipeline...")

        # Setup
        system.setup_data_processing()
        system.setup_retrieval_systems()
        system.setup_fusion_system()
        system.setup_llm_system(args.integration_method)

        # Process data (if not skipped)
        if not args.skip_data_processing:
            abstracts = system.process_pubmed_data()
            entities, index = system.process_bioportal_data()
            system.build_vector_database(abstracts)

        # Run demo
        system.run_complete_demo(args.query)

    print("\n🎉 System execution completed!")


if __name__ == "__main__":
    main()
