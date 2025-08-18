"""
Knowledge Graph retrieval module for RAG system
Handles entity extraction, KG traversal, and subgraph retrieval
"""

import json
import re
import sys
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import networkx as nx
import numpy as np
import spacy
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Add src to path if not already there
src_path = Path(__file__).parent.parent
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from data_processing.bioportal_processor import BioPortalProcessor, OntologyEntity
from utils.config import config
from utils.logging_setup import LoggerMixin


@dataclass
class KGEntity:
    """Structure for KG entity in retrieval context"""

    id: str
    label: str
    description: str
    ontology: str
    score: float
    aliases: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "description": self.description,
            "ontology": self.ontology,
            "score": self.score,
            "aliases": self.aliases,
        }


@dataclass
class KGSubgraph:
    """Structure for retrieved KG subgraph"""

    entities: Dict[str, KGEntity]
    relations: List[Dict[str, str]]
    center_entities: List[str]
    relevance_score: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entities": {k: v.to_dict() for k, v in self.entities.items()},
            "relations": self.relations,
            "center_entities": self.center_entities,
            "relevance_score": self.relevance_score,
        }


class MedicalEntityExtractor(LoggerMixin):
    """Extract medical entities from text using NER and ontology matching"""

    def __init__(self):
        # Load spaCy model
        try:
            self.nlp = spacy.load("en_core_sci_sm")
        except OSError:
            self.logger.warning(
                "Scientific spaCy model not found, using standard model"
            )
            self.nlp = spacy.load("en_core_web_sm")

        # Load unified KG index
        self.kg_index = self._load_kg_index()

        # Initialize entity embeddings for similarity matching
        self.embedder = SentenceTransformer(config.model.text_encoder_name)
        self._build_entity_embeddings()

    def _load_kg_index(self) -> Dict[str, Any]:
        """Load the unified knowledge graph index"""
        index_file = Path(config.data.processed_path) / "unified_kg_index.json"

        if not index_file.exists():
            self.logger.warning(
                "Unified KG index not found. Run data processing first."
            )
            return {}

        try:
            with open(index_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            self.logger.error(f"Error loading KG index: {e}")
            return {}

    def _build_entity_embeddings(self) -> None:
        """Build embeddings for entity matching"""
        if not self.kg_index or "entities" not in self.kg_index:
            self.entity_embeddings = {}
            self.entity_labels = []
            return

        self.logger.info("Building entity embeddings for similarity matching")

        # Prepare entity texts for embedding
        entity_texts = []
        entity_ids = []

        for entity_id, entity_data in self.kg_index["entities"].items():
            # Combine label, synonyms, and definition
            text_parts = [entity_data.get("prefLabel", "")]

            if entity_data.get("definition"):
                text_parts.append(entity_data["definition"])

            synonyms = entity_data.get("synonyms", [])
            if synonyms:
                text_parts.extend(synonyms[:3])  # Limit synonyms

            entity_text = " | ".join(filter(None, text_parts))
            entity_texts.append(entity_text)
            entity_ids.append(entity_id)

        # Generate embeddings
        if entity_texts:
            embeddings = self.embedder.encode(entity_texts, convert_to_numpy=True)
            self.entity_embeddings = dict(zip(entity_ids, embeddings))
            self.entity_labels = entity_texts
        else:
            self.entity_embeddings = {}
            self.entity_labels = []

    def extract_entities_ner(self, text: str) -> List[Dict[str, Any]]:
        """Extract entities using NER"""
        doc = self.nlp(text)

        entities = []
        for ent in doc.ents:
            # Focus on medical/scientific entity types
            if ent.label_ in [
                "DISEASE",
                "CHEMICAL",
                "GENE_OR_GENE_PRODUCT",
                "ANATOMICAL_SYSTEM",
                "ORGAN",
                "TISSUE",
                "CELL",
                "CELLULAR_COMPONENT",
                "ORGANISM",
            ]:
                entities.append(
                    {
                        "text": ent.text,
                        "label": ent.label_,
                        "start": ent.start_char,
                        "end": ent.end_char,
                        "confidence": 1.0,  # spaCy doesn't provide confidence scores
                    }
                )

        return entities

    def extract_entities_ontology_matching(
        self, text: str, threshold: float = 0.7
    ) -> List[KGEntity]:
        """Extract entities by matching against ontology"""
        if not self.kg_index:
            return []

        # Tokenize text into potential entity mentions
        mentions = self._extract_mentions(text)

        matched_entities = []

        for mention in mentions:
            # Try exact label matching first
            mention_lower = mention.lower()

            # Check label mappings
            if mention_lower in self.kg_index.get("label_to_id", {}):
                entity_id = self.kg_index["label_to_id"][mention_lower]
                entity_data = self.kg_index["entities"][entity_id]

                entity = KGEntity(
                    id=entity_id,
                    label=entity_data.get("prefLabel", ""),
                    description=entity_data.get("definition", ""),
                    ontology=entity_data.get("ontology", ""),
                    score=1.0,
                    aliases=entity_data.get("synonyms", []),
                )
                matched_entities.append(entity)
                continue

            # Check synonym mappings
            if mention_lower in self.kg_index.get("synonym_to_id", {}):
                entity_ids = self.kg_index["synonym_to_id"][mention_lower]
                for entity_id in entity_ids:
                    entity_data = self.kg_index["entities"][entity_id]

                    entity = KGEntity(
                        id=entity_id,
                        label=entity_data.get("prefLabel", ""),
                        description=entity_data.get("definition", ""),
                        ontology=entity_data.get("ontology", ""),
                        score=0.9,  # Slightly lower for synonym matches
                        aliases=entity_data.get("synonyms", []),
                    )
                    matched_entities.append(entity)

            # Try similarity matching for partial matches
            if self.entity_embeddings:
                similar_entities = self._find_similar_entities(mention, threshold)
                matched_entities.extend(similar_entities)

        # Remove duplicates and sort by score
        unique_entities = {}
        for entity in matched_entities:
            if (
                entity.id not in unique_entities
                or entity.score > unique_entities[entity.id].score
            ):
                unique_entities[entity.id] = entity

        return sorted(unique_entities.values(), key=lambda x: x.score, reverse=True)

    def _extract_mentions(self, text: str) -> List[str]:
        """Extract potential entity mentions from text"""
        # Use spaCy for tokenization and basic mention extraction
        doc = self.nlp(text)

        mentions = []

        # Extract noun phrases as potential mentions
        for chunk in doc.noun_chunks:
            mention = chunk.text.strip()
            if (
                len(mention) > 2 and len(mention.split()) <= 4
            ):  # Reasonable mention length
                mentions.append(mention)

        # Extract named entities
        for ent in doc.ents:
            mentions.append(ent.text.strip())

        # Extract multi-word terms using patterns
        # Medical terms often follow specific patterns
        medical_patterns = [
            r"\b[A-Z][a-z]+ [a-z]+ [a-z]+\b",  # Three-word medical terms
            r"\b[A-Z][a-z]+[- ][a-z]+\b",  # Hyphenated or two-word terms
            r"\b[a-z]+-[a-z]+\b",  # Hyphenated terms
        ]

        for pattern in medical_patterns:
            matches = re.finditer(pattern, text)
            for match in matches:
                mention = match.group().strip()
                if len(mention) > 2:
                    mentions.append(mention)

        # Remove duplicates while preserving order
        seen = set()
        unique_mentions = []
        for mention in mentions:
            mention_clean = mention.lower().strip()
            if mention_clean not in seen and len(mention_clean) > 2:
                seen.add(mention_clean)
                unique_mentions.append(mention)

        return unique_mentions

    def _find_similar_entities(
        self, mention: str, threshold: float = 0.7
    ) -> List[KGEntity]:
        """Find entities similar to the mention using embeddings"""
        if not self.entity_embeddings:
            return []

        # Encode the mention
        mention_embedding = self.embedder.encode([mention], convert_to_numpy=True)[0]

        # Calculate similarities
        similarities = []
        entity_ids = list(self.entity_embeddings.keys())
        entity_embeddings_matrix = np.array(
            [self.entity_embeddings[eid] for eid in entity_ids]
        )

        # Calculate cosine similarities
        similarities = cosine_similarity([mention_embedding], entity_embeddings_matrix)[
            0
        ]

        # Find entities above threshold
        similar_entities = []
        for i, similarity in enumerate(similarities):
            if similarity >= threshold:
                entity_id = entity_ids[i]
                entity_data = self.kg_index["entities"][entity_id]

                entity = KGEntity(
                    id=entity_id,
                    label=entity_data.get("prefLabel", ""),
                    description=entity_data.get("definition", ""),
                    ontology=entity_data.get("ontology", ""),
                    score=float(similarity),
                    aliases=entity_data.get("synonyms", []),
                )
                similar_entities.append(entity)

        return similar_entities

    def extract_entities(self, text: str) -> List[KGEntity]:
        """
        Extract entities using both NER and ontology matching

        Args:
            text: Input text

        Returns:
            List of KGEntity objects
        """
        # Extract using ontology matching (primary method)
        ontology_entities = self.extract_entities_ontology_matching(text)

        # Extract using NER for additional coverage
        ner_entities = self.extract_entities_ner(text)

        # Convert NER entities to KGEntity format and try to map to ontology
        for ner_entity in ner_entities:
            # Try to find this NER entity in our ontology
            mention = ner_entity["text"]
            matched = self.extract_entities_ontology_matching(mention, threshold=0.6)

            if not matched:
                # Create a temporary entity for unmapped NER entities
                temp_entity = KGEntity(
                    id=f"ner_{mention.lower().replace(' ', '_')}",
                    label=mention,
                    description=f"NER detected {ner_entity['label']}",
                    ontology="NER",
                    score=0.5,  # Lower score for unmapped entities
                    aliases=[],
                )
                ontology_entities.append(temp_entity)

        # Remove duplicates and sort by score
        unique_entities = {}
        for entity in ontology_entities:
            if (
                entity.id not in unique_entities
                or entity.score > unique_entities[entity.id].score
            ):
                unique_entities[entity.id] = entity

        return sorted(unique_entities.values(), key=lambda x: x.score, reverse=True)


class KGSubgraphRetriever(LoggerMixin):
    """Retrieve relevant subgraphs from knowledge graph"""

    def __init__(self):
        self.entity_extractor = MedicalEntityExtractor()
        self.bioportal_processor = BioPortalProcessor()

        # Load or build the knowledge graph
        self.kg_graph = self._build_kg_graph()

    def _build_kg_graph(self) -> nx.DiGraph:
        """Build NetworkX graph from processed ontologies"""
        graph = nx.DiGraph()

        # Load entities from each ontology
        ontologies = ["SNOMEDCT", "RXNORM", "HP"]

        for ontology in ontologies:
            try:
                entities = self.bioportal_processor.load_entities(ontology)

                # Add nodes
                for entity in entities:
                    graph.add_node(
                        entity.id,
                        label=entity.prefLabel,
                        definition=entity.definition,
                        ontology=entity.ontology,
                        synonyms=entity.synonyms,
                    )

                # Add edges
                for entity in entities:
                    for parent in entity.parents:
                        if parent in graph.nodes:
                            graph.add_edge(entity.id, parent, relation="subClassOf")

                    for child in entity.children:
                        if child in graph.nodes:
                            graph.add_edge(child, entity.id, relation="subClassOf")

                self.logger.info(f"Added {len(entities)} entities from {ontology}")

            except Exception as e:
                self.logger.error(f"Error loading {ontology}: {e}")

        self.logger.info(
            f"Built KG graph with {len(graph.nodes)} nodes and {len(graph.edges)} edges"
        )
        return graph

    def get_entity_neighborhood(
        self, entity_id: str, max_hops: int = None
    ) -> Dict[str, Any]:
        """
        Get the neighborhood of an entity in the KG

        Args:
            entity_id: Entity identifier
            max_hops: Maximum number of hops to explore

        Returns:
            Dictionary containing neighborhood information
        """
        max_hops = max_hops or config.rag.kg_max_hops

        if entity_id not in self.kg_graph.nodes:
            return {"entities": {}, "relations": []}

        # BFS to get neighborhood
        visited = set()
        queue = deque([(entity_id, 0)])
        neighborhood_entities = {}
        neighborhood_relations = []

        while queue:
            current_id, depth = queue.popleft()

            if current_id in visited or depth > max_hops:
                continue

            visited.add(current_id)

            # Add current entity
            if current_id in self.kg_graph.nodes:
                node_data = self.kg_graph.nodes[current_id]
                neighborhood_entities[current_id] = {
                    "id": current_id,
                    "label": node_data.get("label", ""),
                    "definition": node_data.get("definition", ""),
                    "ontology": node_data.get("ontology", ""),
                    "synonyms": node_data.get("synonyms", []),
                }

            # Add neighbors
            if depth < max_hops:
                # Get predecessors (parents)
                for parent in self.kg_graph.predecessors(current_id):
                    if parent not in visited:
                        queue.append((parent, depth + 1))
                        neighborhood_relations.append(
                            {
                                "subject": current_id,
                                "predicate": "subClassOf",
                                "object": parent,
                            }
                        )

                # Get successors (children)
                for child in self.kg_graph.successors(current_id):
                    if child not in visited:
                        queue.append((child, depth + 1))
                        neighborhood_relations.append(
                            {
                                "subject": child,
                                "predicate": "subClassOf",
                                "object": current_id,
                            }
                        )

        return {"entities": neighborhood_entities, "relations": neighborhood_relations}

    def retrieve_subgraph(self, query: str, max_entities: int = None) -> KGSubgraph:
        """
        Retrieve relevant subgraph for a query

        Args:
            query: Query text
            max_entities: Maximum number of entities in subgraph

        Returns:
            KGSubgraph object
        """
        max_entities = max_entities or 20

        # Extract entities from query
        extracted_entities = self.entity_extractor.extract_entities(query)

        if not extracted_entities:
            # Return empty subgraph if no entities found
            return KGSubgraph(
                entities={}, relations=[], center_entities=[], relevance_score=0.0
            )

        # Get neighborhoods for extracted entities
        all_entities = {}
        all_relations = []
        center_entity_ids = []

        for entity in extracted_entities[:5]:  # Limit to top 5 extracted entities
            if entity.id in self.kg_graph.nodes:
                center_entity_ids.append(entity.id)
                neighborhood = self.get_entity_neighborhood(entity.id)

                # Merge entities
                all_entities.update(neighborhood["entities"])
                all_relations.extend(neighborhood["relations"])

        # Convert entities to KGEntity objects
        kg_entities = {}
        for entity_id, entity_data in all_entities.items():
            # Calculate relevance score based on distance from center entities
            relevance_score = self._calculate_entity_relevance(
                entity_id, center_entity_ids
            )

            kg_entities[entity_id] = KGEntity(
                id=entity_id,
                label=entity_data.get("label", ""),
                description=entity_data.get("definition", ""),
                ontology=entity_data.get("ontology", ""),
                score=relevance_score,
                aliases=entity_data.get("synonyms", []),
            )

        # Sort entities by relevance and limit
        sorted_entities = sorted(
            kg_entities.values(), key=lambda x: x.score, reverse=True
        )
        top_entities = {e.id: e for e in sorted_entities[:max_entities]}

        # Filter relations to only include entities in the subgraph
        filtered_relations = []
        entity_ids = set(top_entities.keys())
        for relation in all_relations:
            if relation["subject"] in entity_ids and relation["object"] in entity_ids:
                filtered_relations.append(relation)

        # Calculate overall relevance score
        overall_relevance = (
            np.mean([e.score for e in extracted_entities])
            if extracted_entities
            else 0.0
        )

        return KGSubgraph(
            entities=top_entities,
            relations=filtered_relations,
            center_entities=center_entity_ids,
            relevance_score=overall_relevance,
        )

    def _calculate_entity_relevance(
        self, entity_id: str, center_entities: List[str]
    ) -> float:
        """Calculate relevance score for an entity based on its distance from center entities"""
        if entity_id in center_entities:
            return 1.0

        min_distance = float("inf")

        for center_id in center_entities:
            if center_id in self.kg_graph.nodes and entity_id in self.kg_graph.nodes:
                try:
                    distance = nx.shortest_path_length(
                        self.kg_graph, center_id, entity_id
                    )
                    min_distance = min(min_distance, distance)
                except nx.NetworkXNoPath:
                    continue

        if min_distance == float("inf"):
            return 0.1  # Very low relevance for disconnected entities

        # Decay relevance with distance
        return max(0.1, 1.0 - (min_distance - 1) * 0.3)


class KGRetriever(LoggerMixin):
    """Main KG retrieval interface"""

    def __init__(self):
        self.entity_extractor = MedicalEntityExtractor()
        self.subgraph_retriever = KGSubgraphRetriever()

    def retrieve(
        self, query: str, top_k_entities: int = 10, max_subgraph_entities: int = 20
    ) -> Dict[str, Any]:
        """
        Retrieve relevant KG information for a query

        Args:
            query: Query text
            top_k_entities: Number of top entities to return
            max_subgraph_entities: Maximum entities in subgraph

        Returns:
            Dictionary with entities and subgraph
        """
        self.logger.info(f"Retrieving KG information for query: {query[:100]}...")

        # Extract entities
        entities = self.entity_extractor.extract_entities(query)
        top_entities = entities[:top_k_entities]

        # Retrieve subgraph
        subgraph = self.subgraph_retriever.retrieve_subgraph(
            query, max_subgraph_entities
        )

        return {
            "extracted_entities": [e.to_dict() for e in top_entities],
            "subgraph": subgraph.to_dict(),
            "query": query,
        }
