"""
PubMed abstracts processing module
Handles loading, preprocessing, and structuring of medical literature abstracts
"""

import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import spacy
from tqdm import tqdm

# Add src to path if not already there
src_path = Path(__file__).parent.parent
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from utils.config import config
from utils.logging_setup import LoggerMixin


@dataclass
class PubMedAbstract:
    """Structure for a PubMed abstract"""

    pmid: str
    title: str
    abstract: str
    authors: List[str]
    journal: str
    publication_date: str
    mesh_terms: List[str]
    keywords: List[str]
    doi: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "pmid": self.pmid,
            "title": self.title,
            "abstract": self.abstract,
            "authors": self.authors,
            "journal": self.journal,
            "publication_date": self.publication_date,
            "mesh_terms": self.mesh_terms,
            "keywords": self.keywords,
            "doi": self.doi,
        }


class PubMedProcessor(LoggerMixin):
    """Processor for PubMed abstracts data"""

    def __init__(self, data_path: str = None):
        self.data_path = Path(data_path or config.data.pubmed_path)
        self.max_articles = config.data.max_articles
        self.batch_size = config.data.batch_size

        # Load spaCy model for biomedical text processing
        try:
            self.nlp = spacy.load("en_core_sci_sm")
        except OSError:
            self.logger.warning(
                "Scientific spaCy model not found, using standard model"
            )
            self.nlp = spacy.load("en_core_web_sm")

        # Add custom components for medical text
        self._setup_nlp_pipeline()

    def _setup_nlp_pipeline(self) -> None:
        """Setup spaCy pipeline for medical text processing"""
        # Add sentence segmentation rules for medical text
        if "sentencizer" not in self.nlp.pipe_names:
            self.nlp.add_pipe("sentencizer")

    def load_abstracts_from_xml(self, xml_file: Path) -> List[PubMedAbstract]:
        """
        Load abstracts from PubMed XML format

        Args:
            xml_file: Path to XML file

        Returns:
            List of PubMedAbstract objects
        """
        abstracts = []

        try:
            tree = ET.parse(xml_file)
            root = tree.getroot()

            for article in root.findall(".//PubmedArticle"):
                abstract_data = self._parse_xml_article(article)
                if abstract_data:
                    abstracts.append(abstract_data)

        except ET.ParseError as e:
            self.logger.error(f"Error parsing XML file {xml_file}: {e}")

        return abstracts

    def _parse_xml_article(self, article_elem) -> Optional[PubMedAbstract]:
        """Parse a single article from XML element"""
        try:
            # Extract PMID
            pmid_elem = article_elem.find(".//PMID")
            pmid = pmid_elem.text if pmid_elem is not None else ""

            # Extract title
            title_elem = article_elem.find(".//ArticleTitle")
            title = title_elem.text if title_elem is not None else ""

            # Extract abstract
            abstract_elem = article_elem.find(".//Abstract/AbstractText")
            abstract = abstract_elem.text if abstract_elem is not None else ""

            # Skip if no abstract
            if not abstract.strip():
                return None

            # Extract authors
            authors = []
            author_elems = article_elem.findall(".//Author")
            for author in author_elems:
                last_name = author.find("LastName")
                first_name = author.find("ForeName")
                if last_name is not None and first_name is not None:
                    authors.append(f"{first_name.text} {last_name.text}")

            # Extract journal
            journal_elem = article_elem.find(".//Journal/Title")
            journal = journal_elem.text if journal_elem is not None else ""

            # Extract publication date
            pub_date = self._extract_publication_date(article_elem)

            # Extract MeSH terms
            mesh_terms = []
            mesh_elems = article_elem.findall(".//MeshHeading/DescriptorName")
            for mesh in mesh_elems:
                if mesh.text:
                    mesh_terms.append(mesh.text)

            # Extract keywords
            keywords = []
            keyword_elems = article_elem.findall(".//Keyword")
            for keyword in keyword_elems:
                if keyword.text:
                    keywords.append(keyword.text)

            # Extract DOI
            doi = None
            doi_elem = article_elem.find('.//ArticleId[@IdType="doi"]')
            if doi_elem is not None:
                doi = doi_elem.text

            return PubMedAbstract(
                pmid=pmid,
                title=title,
                abstract=abstract,
                authors=authors,
                journal=journal,
                publication_date=pub_date,
                mesh_terms=mesh_terms,
                keywords=keywords,
                doi=doi,
            )

        except Exception as e:
            self.logger.error(f"Error parsing article: {e}")
            return None

    def _extract_publication_date(self, article_elem) -> str:
        """Extract publication date from article element"""
        try:
            # Try PubDate first
            pub_date = article_elem.find(".//PubDate")
            if pub_date is not None:
                year = pub_date.find("Year")
                month = pub_date.find("Month")
                day = pub_date.find("Day")

                date_parts = []
                if year is not None:
                    date_parts.append(year.text)
                if month is not None:
                    date_parts.append(month.text)
                if day is not None:
                    date_parts.append(day.text)

                return "-".join(date_parts)

            # Try ArticleDate as fallback
            article_date = article_elem.find(".//ArticleDate")
            if article_date is not None:
                year = article_date.find("Year")
                month = article_date.find("Month")
                day = article_date.find("Day")

                if all(x is not None for x in [year, month, day]):
                    return f"{year.text}-{month.text.zfill(2)}-{day.text.zfill(2)}"

            return ""
        except:
            return ""

    def load_abstracts_from_json(self, json_file: Path) -> List[PubMedAbstract]:
        """
        Load abstracts from JSON format

        Args:
            json_file: Path to JSON file

        Returns:
            List of PubMedAbstract objects
        """
        abstracts = []

        try:
            with open(json_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            if isinstance(data, list):
                for item in data:
                    abstract = self._parse_json_abstract(item)
                    if abstract:
                        abstracts.append(abstract)
            elif isinstance(data, dict) and "abstracts" in data:
                for item in data["abstracts"]:
                    abstract = self._parse_json_abstract(item)
                    if abstract:
                        abstracts.append(abstract)

        except json.JSONDecodeError as e:
            self.logger.error(f"Error parsing JSON file {json_file}: {e}")

        return abstracts

    def _parse_json_abstract(self, data: Dict[str, Any]) -> Optional[PubMedAbstract]:
        """Parse abstract from JSON data"""
        try:
            return PubMedAbstract(
                pmid=str(data.get("pmid", "")),
                title=data.get("title", ""),
                abstract=data.get("abstract", ""),
                authors=data.get("authors", []),
                journal=data.get("journal", ""),
                publication_date=data.get("publication_date", ""),
                mesh_terms=data.get("mesh_terms", []),
                keywords=data.get("keywords", []),
                doi=data.get("doi"),
            )
        except Exception as e:
            self.logger.error(f"Error parsing JSON abstract: {e}")
            return None

    def preprocess_text(self, text: str) -> str:
        """
        Preprocess medical text

        Args:
            text: Raw text

        Returns:
            Preprocessed text
        """
        # Remove extra whitespace
        text = re.sub(r"\s+", " ", text).strip()

        # Remove or replace special characters
        text = re.sub(r"[^\w\s\-.,;:()\[\]\/]", "", text)

        # Normalize medical abbreviations
        text = self._normalize_medical_abbreviations(text)

        return text

    def _normalize_medical_abbreviations(self, text: str) -> str:
        """Normalize common medical abbreviations"""
        # Common medical abbreviations mapping
        abbreviations = {
            r"\bpt\b": "patient",
            r"\bpts\b": "patients",
            r"\bdx\b": "diagnosis",
            r"\btx\b": "treatment",
            r"\bhx\b": "history",
            r"\bw/\b": "with",
            r"\bw/o\b": "without",
            r"\bs/p\b": "status post",
        }

        for abbrev, full_form in abbreviations.items():
            text = re.sub(abbrev, full_form, text, flags=re.IGNORECASE)

        return text

    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        """
        Extract biomedical entities from text

        Args:
            text: Input text

        Returns:
            Dictionary of entity types and their mentions
        """
        doc = self.nlp(text)

        entities = defaultdict(list)

        for ent in doc.ents:
            entities[ent.label_].append(ent.text)

        return dict(entities)

    def load_and_process_abstracts(self) -> List[PubMedAbstract]:
        """
        Load and process all abstracts from the data directory

        Returns:
            List of processed PubMedAbstract objects
        """
        self.logger.info(f"Loading abstracts from {self.data_path}")

        all_abstracts = []
        file_count = 0

        # Find all XML and JSON files
        xml_files = list(self.data_path.glob("*.xml"))
        json_files = list(self.data_path.glob("*.json"))

        # Process XML files
        for xml_file in tqdm(xml_files, desc="Processing XML files"):
            abstracts = self.load_abstracts_from_xml(xml_file)
            all_abstracts.extend(abstracts)
            file_count += 1

            if len(all_abstracts) >= self.max_articles:
                break

        # Process JSON files if needed
        if len(all_abstracts) < self.max_articles:
            for json_file in tqdm(json_files, desc="Processing JSON files"):
                abstracts = self.load_abstracts_from_json(json_file)
                all_abstracts.extend(abstracts)
                file_count += 1

                if len(all_abstracts) >= self.max_articles:
                    break

        # Limit to max_articles
        all_abstracts = all_abstracts[: self.max_articles]

        self.logger.info(
            f"Loaded {len(all_abstracts)} abstracts from {file_count} files"
        )

        # Preprocess abstracts
        self.logger.info("Preprocessing abstracts...")
        for abstract in tqdm(all_abstracts, desc="Preprocessing"):
            abstract.title = self.preprocess_text(abstract.title)
            abstract.abstract = self.preprocess_text(abstract.abstract)

        return all_abstracts

    def save_processed_abstracts(
        self, abstracts: List[PubMedAbstract], output_file: str = None
    ) -> None:
        """
        Save processed abstracts to JSON file

        Args:
            abstracts: List of PubMedAbstract objects
            output_file: Output file path
        """
        if output_file is None:
            output_file = config.data.processed_path + "pubmed_abstracts.json"

        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Convert to dictionaries
        abstracts_data = [abstract.to_dict() for abstract in abstracts]

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(abstracts_data, f, indent=2, ensure_ascii=False)

        self.logger.info(f"Saved {len(abstracts)} processed abstracts to {output_path}")

    def create_dataframe(self, abstracts: List[PubMedAbstract]) -> pd.DataFrame:
        """
        Create pandas DataFrame from abstracts

        Args:
            abstracts: List of PubMedAbstract objects

        Returns:
            pandas DataFrame
        """
        data = [abstract.to_dict() for abstract in abstracts]
        df = pd.DataFrame(data)

        # Add computed columns
        df["text_length"] = df["abstract"].str.len()
        df["title_length"] = df["title"].str.len()
        df["num_authors"] = df["authors"].apply(len)
        df["num_mesh_terms"] = df["mesh_terms"].apply(len)

        return df
