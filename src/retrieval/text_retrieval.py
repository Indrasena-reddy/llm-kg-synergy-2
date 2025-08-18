"""
Text retrieval module for RAG system
Handles embedding, indexing, and retrieval of PubMed abstracts
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import chromadb
import faiss
import numpy as np
import torch
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# Add src to path if not already there
src_path = Path(__file__).parent.parent
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from data_processing.pubmed_processor import PubMedAbstract
from utils.config import config
from utils.logging_setup import LoggerMixin


@dataclass
class RetrievalResult:
    """Structure for retrieval results"""

    document_id: str
    content: str
    score: float
    metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "document_id": self.document_id,
            "content": self.content,
            "score": self.score,
            "metadata": self.metadata,
        }


class MedicalTextEmbedder(LoggerMixin):
    """Medical text embedding using BioBERT or similar models"""

    def __init__(self, model_name: str = None):
        self.model_name = model_name or config.model.text_encoder_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.logger.info(f"Loading embedding model: {self.model_name}")
        self.model = SentenceTransformer(self.model_name)
        self.model.to(self.device)

        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        self.logger.info(f"Embedding dimension: {self.embedding_dim}")

    def encode_texts(self, texts: List[str], batch_size: int = None) -> np.ndarray:
        """
        Encode texts into embeddings

        Args:
            texts: List of texts to encode
            batch_size: Batch size for encoding

        Returns:
            Numpy array of embeddings
        """
        batch_size = batch_size or config.model.batch_size

        self.logger.info(f"Encoding {len(texts)} texts with batch size {batch_size}")

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        return embeddings

    def encode_single_text(self, text: str) -> np.ndarray:
        """Encode a single text"""
        return self.model.encode(
            [text], convert_to_numpy=True, normalize_embeddings=True
        )[0]


class ChromaDBRetriever(LoggerMixin):
    """ChromaDB-based text retrieval system"""

    def __init__(self, persist_directory: str = None, collection_name: str = None):
        self.persist_directory = persist_directory or config.rag.persist_directory
        self.collection_name = collection_name or "medical_abstracts"

        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=self.persist_directory,
            settings=Settings(anonymized_telemetry=False, allow_reset=True),
        )

        # Initialize embedder
        self.embedder = MedicalTextEmbedder()

        # Get or create collection
        try:
            self.collection = self.client.get_collection(
                name=self.collection_name,
                embedding_function=None,  # We'll handle embeddings manually
            )
            self.logger.info(f"Loaded existing collection: {self.collection_name}")
        except:
            self.collection = self.client.create_collection(
                name=self.collection_name, embedding_function=None
            )
            self.logger.info(f"Created new collection: {self.collection_name}")

    def add_abstracts(
        self, abstracts: List[PubMedAbstract], batch_size: int = 100
    ) -> None:
        """
        Add PubMed abstracts to the vector database

        Args:
            abstracts: List of PubMedAbstract objects
            batch_size: Batch size for processing
        """
        self.logger.info(f"Adding {len(abstracts)} abstracts to collection")

        # Prepare documents for embedding
        documents = []
        metadatas = []
        ids = []

        for abstract in tqdm(abstracts, desc="Preparing documents"):
            # Combine title and abstract for embedding
            full_text = f"{abstract.title}\n\n{abstract.abstract}"
            documents.append(full_text)

            # Prepare metadata
            metadata = {
                "pmid": abstract.pmid,
                "title": abstract.title,
                "journal": abstract.journal,
                "publication_date": abstract.publication_date,
                "mesh_terms": json.dumps(abstract.mesh_terms),
                "authors": json.dumps(abstract.authors),
                "text_length": len(full_text),
            }
            metadatas.append(metadata)
            ids.append(f"pmid_{abstract.pmid}")

        # Generate embeddings in batches
        for i in tqdm(range(0, len(documents), batch_size), desc="Adding to ChromaDB"):
            batch_docs = documents[i : i + batch_size]
            batch_meta = metadatas[i : i + batch_size]
            batch_ids = ids[i : i + batch_size]

            # Generate embeddings
            embeddings = self.embedder.encode_texts(batch_docs)

            # Add to collection
            self.collection.add(
                documents=batch_docs,
                metadatas=batch_meta,
                ids=batch_ids,
                embeddings=embeddings.tolist(),
            )

        self.logger.info(f"Successfully added {len(abstracts)} abstracts to ChromaDB")

    def search(
        self, query: str, top_k: int = None, where: Dict = None
    ) -> List[RetrievalResult]:
        """
        Search for relevant documents

        Args:
            query: Search query
            top_k: Number of results to return
            where: Optional filter conditions

        Returns:
            List of RetrievalResult objects
        """
        top_k = top_k or config.rag.text_top_k

        # Generate query embedding
        query_embedding = self.embedder.encode_single_text(query)

        # Search in ChromaDB
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        # Convert to RetrievalResult objects
        retrieval_results = []

        if results["documents"] and results["documents"][0]:
            documents = results["documents"][0]
            metadatas = results["metadatas"][0]
            distances = results["distances"][0]

            for doc, meta, distance in zip(documents, metadatas, distances):
                # Convert distance to similarity score
                score = 1.0 - distance

                retrieval_results.append(
                    RetrievalResult(
                        document_id=meta.get("pmid", ""),
                        content=doc,
                        score=score,
                        metadata=meta,
                    )
                )

        return retrieval_results

    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the collection"""
        count = self.collection.count()

        return {
            "document_count": count,
            "collection_name": self.collection_name,
            "embedding_dimension": self.embedder.embedding_dim,
        }


class FAISSRetriever(LoggerMixin):
    """FAISS-based retrieval system for faster similarity search"""

    def __init__(self, index_path: str = None):
        self.index_path = Path(index_path or config.data.processed_path) / "faiss_index"
        self.index_path.mkdir(parents=True, exist_ok=True)

        self.embedder = MedicalTextEmbedder()
        self.index = None
        self.documents = []
        self.metadatas = []

    def build_index(self, abstracts: List[PubMedAbstract]) -> None:
        """
        Build FAISS index from abstracts

        Args:
            abstracts: List of PubMedAbstract objects
        """
        self.logger.info(f"Building FAISS index from {len(abstracts)} abstracts")

        # Prepare documents
        documents = []
        metadatas = []

        for abstract in tqdm(abstracts, desc="Preparing documents"):
            full_text = f"{abstract.title}\n\n{abstract.abstract}"
            documents.append(full_text)

            metadata = {
                "pmid": abstract.pmid,
                "title": abstract.title,
                "journal": abstract.journal,
                "publication_date": abstract.publication_date,
                "mesh_terms": abstract.mesh_terms,
                "authors": abstract.authors,
            }
            metadatas.append(metadata)

        # Generate embeddings
        embeddings = self.embedder.encode_texts(documents)

        # Build FAISS index
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity

        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings)

        # Add to index
        self.index.add(embeddings)

        # Store documents and metadata
        self.documents = documents
        self.metadatas = metadatas

        # Save index and metadata
        self._save_index()

        self.logger.info(f"Built FAISS index with {self.index.ntotal} documents")

    def _save_index(self) -> None:
        """Save FAISS index and metadata"""
        # Save FAISS index
        index_file = self.index_path / "index.faiss"
        faiss.write_index(self.index, str(index_file))

        # Save documents and metadata
        docs_file = self.index_path / "documents.json"
        with open(docs_file, "w", encoding="utf-8") as f:
            json.dump(
                {"documents": self.documents, "metadatas": self.metadatas},
                f,
                indent=2,
                ensure_ascii=False,
            )

        self.logger.info(f"Saved FAISS index to {self.index_path}")

    def load_index(self) -> bool:
        """
        Load FAISS index from disk

        Returns:
            True if successful, False otherwise
        """
        try:
            index_file = self.index_path / "index.faiss"
            docs_file = self.index_path / "documents.json"

            if not index_file.exists() or not docs_file.exists():
                return False

            # Load FAISS index
            self.index = faiss.read_index(str(index_file))

            # Load documents and metadata
            with open(docs_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                self.documents = data["documents"]
                self.metadatas = data["metadatas"]

            self.logger.info(f"Loaded FAISS index with {self.index.ntotal} documents")
            return True

        except Exception as e:
            self.logger.error(f"Error loading FAISS index: {e}")
            return False

    def search(self, query: str, top_k: int = None) -> List[RetrievalResult]:
        """
        Search using FAISS index

        Args:
            query: Search query
            top_k: Number of results to return

        Returns:
            List of RetrievalResult objects
        """
        if self.index is None:
            raise ValueError("Index not built or loaded")

        top_k = top_k or config.rag.text_top_k

        # Generate query embedding
        query_embedding = self.embedder.encode_single_text(query)
        query_embedding = query_embedding.reshape(1, -1)

        # Normalize for cosine similarity
        faiss.normalize_L2(query_embedding)

        # Search
        scores, indices = self.index.search(query_embedding, top_k)

        # Convert to RetrievalResult objects
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1:  # Valid index
                results.append(
                    RetrievalResult(
                        document_id=self.metadatas[idx].get("pmid", str(idx)),
                        content=self.documents[idx],
                        score=float(score),
                        metadata=self.metadatas[idx],
                    )
                )

        return results


class HybridRetriever(LoggerMixin):
    """Hybrid retrieval system combining multiple retrieval methods"""

    def __init__(self):
        self.chroma_retriever = ChromaDBRetriever()
        self.faiss_retriever = FAISSRetriever()

    def search(
        self, query: str, top_k: int = None, use_reranking: bool = True
    ) -> List[RetrievalResult]:
        """
        Hybrid search combining multiple retrieval methods

        Args:
            query: Search query
            top_k: Number of results to return
            use_reranking: Whether to rerank results

        Returns:
            List of RetrievalResult objects
        """
        top_k = top_k or config.rag.text_top_k

        # Get results from both retrievers
        chroma_results = self.chroma_retriever.search(query, top_k * 2)

        if self.faiss_retriever.index is not None:
            faiss_results = self.faiss_retriever.search(query, top_k * 2)
        else:
            faiss_results = []

        # Combine and deduplicate results
        all_results = {}

        # Add ChromaDB results
        for result in chroma_results:
            doc_id = result.document_id
            if doc_id not in all_results or result.score > all_results[doc_id].score:
                all_results[doc_id] = result

        # Add FAISS results
        for result in faiss_results:
            doc_id = result.document_id
            if doc_id not in all_results:
                all_results[doc_id] = result
            else:
                # Average the scores
                existing_score = all_results[doc_id].score
                all_results[doc_id].score = (existing_score + result.score) / 2

        # Sort by score and return top_k
        combined_results = list(all_results.values())
        combined_results.sort(key=lambda x: x.score, reverse=True)

        return combined_results[:top_k]
