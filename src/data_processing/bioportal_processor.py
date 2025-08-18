"""
BioPortal ontologies processing module
Handles downloading, processing, and structuring of biomedical ontologies
"""

import json
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import quote

import networkx as nx
import pandas as pd
import requests
import yaml
from tqdm import tqdm

# Add src to path if not already there
src_path = Path(__file__).parent.parent
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from utils.config import config
from utils.logging_setup import LoggerMixin


@dataclass
class OntologyEntity:
    """Structure for an ontology entity"""

    id: str
    prefLabel: str
    synonyms: List[str]
    definition: str
    parents: List[str]
    children: List[str]
    ontology: str

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "id": self.id,
            "prefLabel": self.prefLabel,
            "synonyms": self.synonyms,
            "definition": self.definition,
            "parents": self.parents,
            "children": self.children,
            "ontology": self.ontology,
        }


@dataclass
class OntologyRelation:
    """Structure for ontology relations"""

    subject: str
    predicate: str
    object: str
    ontology: str

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "subject": self.subject,
            "predicate": self.predicate,
            "object": self.object,
            "ontology": self.ontology,
        }


class BioPortalProcessor(LoggerMixin):
    """Processor for BioPortal ontologies"""

    def __init__(self, api_key: str = None):
        self.api_key = api_key or config.get_bioportal_api_key()
        self.base_url = "https://data.bioontology.org"
        self.session = requests.Session()

        if self.api_key:
            self.session.params.update({"apikey": self.api_key})
        else:
            self.logger.warning(
                "No BioPortal API key provided. Some features may not work."
            )

        # Rate limiting
        self.request_delay = 0.1  # 100ms between requests
        self.last_request_time = 0

        # Ontology configurations
        self.ontology_configs = {
            "SNOMEDCT": {
                "name": "SNOMED Clinical Terms",
                "acronym": "SNOMEDCT",
                "max_entities": 5000,  # Limit for thesis scope
            },
            "RXNORM": {"name": "RxNorm", "acronym": "RXNORM", "max_entities": 3000},
            "HP": {
                "name": "Human Phenotype Ontology",
                "acronym": "HP",
                "max_entities": 2000,
            },
        }

    def _rate_limit(self) -> None:
        """Apply rate limiting to API requests"""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time

        if time_since_last < self.request_delay:
            time.sleep(self.request_delay - time_since_last)

        self.last_request_time = time.time()

    def _make_request(self, url: str, params: Dict = None) -> Optional[Dict]:
        """Make rate-limited API request"""
        self._rate_limit()

        try:
            response = self.session.get(url, params=params, timeout=30)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            self.logger.error(f"API request failed: {e}")
            return None

    def get_ontology_info(self, ontology_acronym: str) -> Optional[Dict]:
        """Get basic information about an ontology"""
        url = f"{self.base_url}/ontologies/{ontology_acronym}"
        return self._make_request(url)

    def get_ontology_classes(
        self, ontology_acronym: str, page: int = 1, page_size: int = 50
    ) -> Optional[Dict]:
        """Get classes from an ontology with pagination"""
        url = f"{self.base_url}/ontologies/{ontology_acronym}/classes"
        params = {
            "page": page,
            "pagesize": page_size,
            "include": "prefLabel,synonym,definition,parents,children",
        }
        return self._make_request(url, params)

    def get_entity_details(
        self, ontology_acronym: str, entity_id: str
    ) -> Optional[Dict]:
        """Get detailed information about a specific entity"""
        encoded_id = quote(entity_id, safe="")
        url = f"{self.base_url}/ontologies/{ontology_acronym}/classes/{encoded_id}"
        params = {"include": "prefLabel,synonym,definition,parents,children,properties"}
        return self._make_request(url, params)

    def search_entities(
        self, query: str, ontology_acronym: str = None, exact_match: bool = False
    ) -> Optional[Dict]:
        """Search for entities across ontologies"""
        url = f"{self.base_url}/search"
        params = {
            "q": query,
            "require_exact_match": str(exact_match).lower(),
            "include": "prefLabel,synonym,definition",
        }

        if ontology_acronym:
            params["ontologies"] = ontology_acronym

        return self._make_request(url, params)

    def extract_entities_from_ontology(
        self, ontology_acronym: str
    ) -> List[OntologyEntity]:
        """
        Extract entities from a specific ontology

        Args:
            ontology_acronym: Ontology identifier (e.g., 'SNOMEDCT', 'RXNORM', 'HP')

        Returns:
            List of OntologyEntity objects
        """
        self.logger.info(f"Extracting entities from {ontology_acronym}")

        entities = []
        page = 1
        max_entities = self.ontology_configs.get(ontology_acronym, {}).get(
            "max_entities", 1000
        )

        with tqdm(desc=f"Loading {ontology_acronym} entities") as pbar:
            while len(entities) < max_entities:
                data = self.get_ontology_classes(
                    ontology_acronym, page=page, page_size=50
                )

                if not data or "collection" not in data:
                    break

                classes = data["collection"]
                if not classes:
                    break

                for class_data in classes:
                    entity = self._parse_entity_data(class_data, ontology_acronym)
                    if entity:
                        entities.append(entity)
                        pbar.update(1)

                        if len(entities) >= max_entities:
                            break

                page += 1

                # Check if we've reached the last page
                if not data.get("nextPage"):
                    break

        self.logger.info(f"Extracted {len(entities)} entities from {ontology_acronym}")
        return entities

    def _parse_entity_data(
        self, class_data: Dict, ontology_acronym: str
    ) -> Optional[OntologyEntity]:
        """Parse entity data from API response"""
        try:
            entity_id = class_data.get("@id", "")
            pref_label = class_data.get("prefLabel", "")

            if not entity_id or not pref_label:
                return None

            # Extract synonyms
            synonyms = []
            if "synonym" in class_data:
                synonym_data = class_data["synonym"]
                if isinstance(synonym_data, list):
                    synonyms = synonym_data
                elif isinstance(synonym_data, str):
                    synonyms = [synonym_data]

            # Extract definition
            definition = ""
            if "definition" in class_data:
                def_data = class_data["definition"]
                if isinstance(def_data, list) and def_data:
                    definition = def_data[0]
                elif isinstance(def_data, str):
                    definition = def_data

            # Extract parent and child relationships
            parents = []
            children = []

            if "parents" in class_data:
                parents = [
                    p.get("@id", "") for p in class_data["parents"] if "@id" in p
                ]

            if "children" in class_data:
                children = [
                    c.get("@id", "") for c in class_data["children"] if "@id" in c
                ]

            return OntologyEntity(
                id=entity_id,
                prefLabel=pref_label,
                synonyms=synonyms,
                definition=definition,
                parents=parents,
                children=children,
                ontology=ontology_acronym,
            )

        except Exception as e:
            self.logger.error(f"Error parsing entity data: {e}")
            return None

    def build_ontology_graph(self, entities: List[OntologyEntity]) -> nx.DiGraph:
        """
        Build a NetworkX graph from ontology entities

        Args:
            entities: List of OntologyEntity objects

        Returns:
            NetworkX directed graph
        """
        graph = nx.DiGraph()

        # Add nodes
        for entity in entities:
            graph.add_node(
                entity.id,
                prefLabel=entity.prefLabel,
                synonyms=entity.synonyms,
                definition=entity.definition,
                ontology=entity.ontology,
            )

        # Add edges for parent-child relationships
        for entity in entities:
            for parent in entity.parents:
                if parent in graph.nodes:
                    graph.add_edge(parent, entity.id, relation="parent_of")

            for child in entity.children:
                if child in graph.nodes:
                    graph.add_edge(entity.id, child, relation="parent_of")

        self.logger.info(
            f"Built graph with {len(graph.nodes)} nodes and {len(graph.edges)} edges"
        )
        return graph

    def extract_entity_relations(
        self, entities: List[OntologyEntity]
    ) -> List[OntologyRelation]:
        """Extract relations between entities"""
        relations = []

        for entity in entities:
            # Parent-child relations
            for parent in entity.parents:
                relations.append(
                    OntologyRelation(
                        subject=entity.id,
                        predicate="subClassOf",
                        object=parent,
                        ontology=entity.ontology,
                    )
                )

            for child in entity.children:
                relations.append(
                    OntologyRelation(
                        subject=child,
                        predicate="subClassOf",
                        object=entity.id,
                        ontology=entity.ontology,
                    )
                )

        return relations

    def find_entities_by_text(
        self, text: str, ontologies: List[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Find ontology entities mentioned in text

        Args:
            text: Input text to analyze
            ontologies: List of ontology acronyms to search in

        Returns:
            List of matching entities with scores
        """
        if ontologies is None:
            ontologies = list(self.ontology_configs.keys())

        matches = []

        for ontology in ontologies:
            # Search for exact matches first
            exact_results = self.search_entities(text, ontology, exact_match=True)
            if exact_results and "collection" in exact_results:
                for result in exact_results["collection"]:
                    matches.append(
                        {
                            "entity_id": result.get("@id"),
                            "prefLabel": result.get("prefLabel"),
                            "ontology": ontology,
                            "match_type": "exact",
                            "score": 1.0,
                        }
                    )

            # Search for partial matches
            partial_results = self.search_entities(text, ontology, exact_match=False)
            if partial_results and "collection" in partial_results:
                for result in partial_results["collection"]:
                    # Skip if already found as exact match
                    if not any(m["entity_id"] == result.get("@id") for m in matches):
                        matches.append(
                            {
                                "entity_id": result.get("@id"),
                                "prefLabel": result.get("prefLabel"),
                                "ontology": ontology,
                                "match_type": "partial",
                                "score": 0.7,  # Lower score for partial matches
                            }
                        )

        return matches

    def get_entity_neighborhood(
        self, entity_id: str, ontology_acronym: str, max_hops: int = 2
    ) -> Dict[str, Any]:
        """
        Get the neighborhood of an entity in the ontology graph

        Args:
            entity_id: Entity identifier
            ontology_acronym: Ontology acronym
            max_hops: Maximum number of hops to explore

        Returns:
            Dictionary containing the neighborhood information
        """
        neighborhood = {"center": entity_id, "entities": {}, "relations": []}

        # Get the center entity details
        center_entity = self.get_entity_details(ontology_acronym, entity_id)
        if center_entity:
            neighborhood["entities"][entity_id] = center_entity

        # BFS to explore neighborhood
        visited = {entity_id}
        queue = [(entity_id, 0)]

        while queue:
            current_id, depth = queue.pop(0)

            if depth >= max_hops:
                continue

            # Get current entity details if not already fetched
            if current_id not in neighborhood["entities"]:
                entity_details = self.get_entity_details(ontology_acronym, current_id)
                if entity_details:
                    neighborhood["entities"][current_id] = entity_details

            current_entity = neighborhood["entities"].get(current_id)
            if not current_entity:
                continue

            # Add parents
            if "parents" in current_entity:
                for parent in current_entity["parents"]:
                    parent_id = parent.get("@id")
                    if parent_id and parent_id not in visited:
                        visited.add(parent_id)
                        queue.append((parent_id, depth + 1))
                        neighborhood["relations"].append(
                            {
                                "subject": current_id,
                                "predicate": "subClassOf",
                                "object": parent_id,
                            }
                        )

            # Add children
            if "children" in current_entity:
                for child in current_entity["children"]:
                    child_id = child.get("@id")
                    if child_id and child_id not in visited:
                        visited.add(child_id)
                        queue.append((child_id, depth + 1))
                        neighborhood["relations"].append(
                            {
                                "subject": child_id,
                                "predicate": "subClassOf",
                                "object": current_id,
                            }
                        )

        return neighborhood

    def process_all_ontologies(self) -> Dict[str, List[OntologyEntity]]:
        """
        Process all configured ontologies

        Returns:
            Dictionary mapping ontology names to their entities
        """
        all_entities = {}

        for ontology_acronym in self.ontology_configs.keys():
            self.logger.info(f"Processing ontology: {ontology_acronym}")

            try:
                entities = self.extract_entities_from_ontology(ontology_acronym)
                all_entities[ontology_acronym] = entities

                # Save entities to file
                self.save_entities(entities, ontology_acronym)

            except Exception as e:
                self.logger.error(f"Error processing {ontology_acronym}: {e}")
                all_entities[ontology_acronym] = []

        return all_entities

    def save_entities(
        self, entities: List[OntologyEntity], ontology_acronym: str
    ) -> None:
        """
        Save entities to JSON file

        Args:
            entities: List of OntologyEntity objects
            ontology_acronym: Ontology identifier
        """
        output_dir = Path(config.data.processed_path) / "bioportal"
        output_dir.mkdir(parents=True, exist_ok=True)

        output_file = output_dir / f"{ontology_acronym.lower()}_entities.json"

        entities_data = [entity.to_dict() for entity in entities]

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(entities_data, f, indent=2, ensure_ascii=False)

        self.logger.info(
            f"Saved {len(entities)} entities from {ontology_acronym} to {output_file}"
        )

    def load_entities(self, ontology_acronym: str) -> List[OntologyEntity]:
        """
        Load entities from saved JSON file

        Args:
            ontology_acronym: Ontology identifier

        Returns:
            List of OntologyEntity objects
        """
        input_file = (
            Path(config.data.processed_path)
            / "bioportal"
            / f"{ontology_acronym.lower()}_entities.json"
        )

        if not input_file.exists():
            self.logger.warning(f"No saved entities found for {ontology_acronym}")
            return []

        try:
            with open(input_file, "r", encoding="utf-8") as f:
                entities_data = json.load(f)

            entities = []
            for data in entities_data:
                entity = OntologyEntity(**data)
                entities.append(entity)

            self.logger.info(f"Loaded {len(entities)} entities from {input_file}")
            return entities

        except Exception as e:
            self.logger.error(f"Error loading entities from {input_file}: {e}")
            return []

    def create_unified_kg_index(
        self, all_entities: Dict[str, List[OntologyEntity]]
    ) -> Dict[str, Any]:
        """
        Create a unified knowledge graph index from all ontologies

        Args:
            all_entities: Dictionary of ontology entities

        Returns:
            Unified knowledge graph index
        """
        unified_index = {
            "entities": {},
            "label_to_id": {},
            "synonym_to_id": defaultdict(list),
            "ontology_stats": {},
        }

        for ontology, entities in all_entities.items():
            entity_count = 0

            for entity in entities:
                # Add to entities index
                unified_index["entities"][entity.id] = entity.to_dict()

                # Add label mapping
                if entity.prefLabel:
                    unified_index["label_to_id"][entity.prefLabel.lower()] = entity.id

                # Add synonym mappings
                for synonym in entity.synonyms:
                    if synonym:
                        unified_index["synonym_to_id"][synonym.lower()].append(
                            entity.id
                        )

                entity_count += 1

            unified_index["ontology_stats"][ontology] = {
                "entity_count": entity_count,
                "config": self.ontology_configs.get(ontology, {}),
            }

        # Save unified index
        index_file = Path(config.data.processed_path) / "unified_kg_index.json"
        with open(index_file, "w", encoding="utf-8") as f:
            # Convert defaultdict to regular dict for JSON serialization
            unified_index["synonym_to_id"] = dict(unified_index["synonym_to_id"])
            json.dump(unified_index, f, indent=2, ensure_ascii=False)

        self.logger.info(
            f"Created unified KG index with {len(unified_index['entities'])} entities"
        )
        return unified_index

    def create_entity_embeddings_mapping(
        self, entities: List[OntologyEntity]
    ) -> Dict[str, str]:
        """
        Create mapping for entity embeddings

        Args:
            entities: List of OntologyEntity objects

        Returns:
            Dictionary mapping entity IDs to text for embedding
        """
        embeddings_mapping = {}

        for entity in entities:
            # Combine label, definition, and synonyms for embedding
            text_parts = [entity.prefLabel]

            if entity.definition:
                text_parts.append(entity.definition)

            if entity.synonyms:
                text_parts.extend(entity.synonyms[:3])  # Limit synonyms

            embeddings_mapping[entity.id] = " | ".join(text_parts)

        return embeddings_mapping
