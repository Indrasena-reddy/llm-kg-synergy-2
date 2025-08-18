#!/usr/bin/env python3
"""
PubMed Abstracts Downloader for Medical KG-LLM Fusion Project
Downloads abstracts using NCBI E-utilities API
"""

import json
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import requests


class PubMedDownloader:
    """Download PubMed abstracts using E-utilities API"""

    def __init__(self, email: str, tool_name: str = "medical-kg-llm-fusion"):
        """
        Initialize downloader

        Args:
            email: Your email (required by NCBI)
            tool_name: Name of your tool/project
        """
        self.email = email
        self.tool_name = tool_name
        self.base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

        # Rate limiting (NCBI allows 3 requests per second)
        self.request_delay = 0.34  # Slightly more than 1/3 second

    def search_pubmed(self, query: str, max_results: int = 10000) -> List[str]:
        """
        Search PubMed and get PMIDs

        Args:
            query: Search query
            max_results: Maximum number of results

        Returns:
            List of PMIDs
        """
        print(f"🔍 Searching PubMed for: {query}")
        print(f"📊 Requesting up to {max_results} results...")

        search_url = f"{self.base_url}/esearch.fcgi"

        params = {
            "db": "pubmed",
            "term": query,
            "retmax": max_results,
            "retmode": "json",
            "email": self.email,
            "tool": self.tool_name,
        }

        try:
            response = requests.get(search_url, params=params)
            response.raise_for_status()

            data = response.json()
            pmids = data["esearchresult"]["idlist"]

            print(f"✅ Found {len(pmids)} articles")
            return pmids

        except Exception as e:
            print(f"❌ Search failed: {e}")
            return []

    def fetch_abstracts(
        self, pmids: List[str], batch_size: int = 200
    ) -> List[Dict[str, Any]]:
        """
        Fetch full abstracts for given PMIDs

        Args:
            pmids: List of PubMed IDs
            batch_size: Number of abstracts to fetch per request

        Returns:
            List of abstract dictionaries
        """
        print(f"📚 Fetching abstracts for {len(pmids)} articles...")

        abstracts = []
        total_batches = (len(pmids) + batch_size - 1) // batch_size

        for i in range(0, len(pmids), batch_size):
            batch_pmids = pmids[i : i + batch_size]
            batch_num = (i // batch_size) + 1

            print(
                f"📦 Processing batch {batch_num}/{total_batches} ({len(batch_pmids)} articles)..."
            )

            # Fetch batch
            batch_abstracts = self._fetch_batch(batch_pmids)
            abstracts.extend(batch_abstracts)

            print(
                f"✅ Batch {batch_num} completed ({len(batch_abstracts)} abstracts retrieved)"
            )

            # Rate limiting
            if i + batch_size < len(pmids):
                time.sleep(self.request_delay)

        print(f"🎉 Total abstracts retrieved: {len(abstracts)}")
        return abstracts

    def _fetch_batch(self, pmids: List[str]) -> List[Dict[str, Any]]:
        """Fetch a batch of abstracts"""
        fetch_url = f"{self.base_url}/efetch.fcgi"

        params = {
            "db": "pubmed",
            "id": ",".join(pmids),
            "retmode": "xml",
            "email": self.email,
            "tool": self.tool_name,
        }

        try:
            response = requests.get(fetch_url, params=params)
            response.raise_for_status()

            # Parse XML
            root = ET.fromstring(response.content)
            abstracts = []

            for article in root.findall(".//PubmedArticle"):
                abstract_data = self._parse_article(article)
                if abstract_data:
                    abstracts.append(abstract_data)

            return abstracts

        except Exception as e:
            print(f"❌ Batch fetch failed: {e}")
            return []

    def _parse_article(self, article) -> Dict[str, Any]:
        """Parse a single article from XML"""
        try:
            # Extract PMID
            pmid_elem = article.find(".//PMID")
            pmid = pmid_elem.text if pmid_elem is not None else ""

            # Extract title
            title_elem = article.find(".//ArticleTitle")
            title = title_elem.text if title_elem is not None else ""

            # Extract abstract
            abstract_elem = article.find(".//Abstract/AbstractText")
            abstract = abstract_elem.text if abstract_elem is not None else ""

            # Skip if no abstract
            if not abstract or len(abstract.strip()) < 50:
                return None

            # Extract authors
            authors = []
            author_elems = article.findall(".//Author")
            for author in author_elems[:5]:  # Limit to first 5 authors
                last_name = author.find("LastName")
                first_name = author.find("ForeName")
                if last_name is not None and first_name is not None:
                    authors.append(f"{first_name.text} {last_name.text}")

            # Extract journal
            journal_elem = article.find(".//Journal/Title")
            journal = journal_elem.text if journal_elem is not None else ""

            # Extract publication date
            pub_date = self._extract_pub_date(article)

            # Extract MeSH terms
            mesh_terms = []
            mesh_elems = article.findall(".//MeshHeading/DescriptorName")
            for mesh in mesh_elems[:10]:  # Limit to first 10
                if mesh.text:
                    mesh_terms.append(mesh.text)

            # Extract keywords
            keywords = []
            keyword_elems = article.findall(".//Keyword")
            for keyword in keyword_elems[:10]:  # Limit to first 10
                if keyword.text:
                    keywords.append(keyword.text)

            return {
                "pmid": pmid,
                "title": title,
                "abstract": abstract,
                "authors": authors,
                "journal": journal,
                "publication_date": pub_date,
                "mesh_terms": mesh_terms,
                "keywords": keywords,
                "doi": self._extract_doi(article),
            }

        except Exception as e:
            print(f"⚠️ Error parsing article: {e}")
            return None

    def _extract_pub_date(self, article) -> str:
        """Extract publication date"""
        try:
            pub_date = article.find(".//PubDate")
            if pub_date is not None:
                year = pub_date.find("Year")
                month = pub_date.find("Month")
                day = pub_date.find("Day")

                date_parts = []
                if year is not None:
                    date_parts.append(year.text)
                if month is not None:
                    date_parts.append(month.text.zfill(2))
                if day is not None:
                    date_parts.append(day.text.zfill(2))

                return "-".join(date_parts)
        except:
            pass
        return ""

    def _extract_doi(self, article) -> str:
        """Extract DOI if available"""
        try:
            doi_elem = article.find('.//ArticleId[@IdType="doi"]')
            return doi_elem.text if doi_elem is not None else ""
        except:
            return ""

    def save_abstracts(self, abstracts: List[Dict[str, Any]], output_file: str):
        """Save abstracts to JSON file"""
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Add metadata
        data = {
            "metadata": {
                "total_abstracts": len(abstracts),
                "download_date": datetime.now().isoformat(),
                "source": "PubMed E-utilities",
                "tool": self.tool_name,
            },
            "abstracts": abstracts,
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        print(f"💾 Abstracts saved to: {output_path}")
        print(f"📊 File size: {output_path.stat().st_size / (1024*1024):.1f} MB")


def main():
    """Main download function"""

    # IMPORTANT: Replace with your email
    YOUR_EMAIL = input("Enter your email address (required by NCBI): ").strip()

    if not YOUR_EMAIL or "@" not in YOUR_EMAIL:
        print("❌ Valid email address required by NCBI guidelines")
        sys.exit(1)

    # Medical search queries (you can modify these)
    medical_queries = [
        # Core medical topics
        "diabetes mellitus[MeSH Terms] AND (treatment OR therapy)",
        "hypertension[MeSH Terms] AND (management OR treatment)",
        "cardiovascular disease[MeSH Terms] AND (prevention OR treatment)",
        "cancer[MeSH Terms] AND (therapy OR treatment)",
        "obesity[MeSH Terms] AND (treatment OR management)",
        # Add more specific topics
        "insulin resistance[MeSH Terms]",
        "metabolic syndrome[MeSH Terms]",
        "chronic kidney disease[MeSH Terms]",
        "heart failure[MeSH Terms]",
        "stroke[MeSH Terms]",
    ]

    # Initialize downloader
    downloader = PubMedDownloader(email=YOUR_EMAIL)

    print("🏥 PubMed Medical Abstracts Downloader")
    print("=" * 50)
    print(f"📧 Using email: {YOUR_EMAIL}")
    print(f"🎯 Target: ~10,000 abstracts")
    print("=" * 50)

    all_abstracts = []
    target_count = 10000

    for i, query in enumerate(medical_queries, 1):
        if len(all_abstracts) >= target_count:
            break

        remaining = target_count - len(all_abstracts)
        batch_size = min(2000, remaining)  # Get up to 2000 per query

        print(f"\n[Query {i}/{len(medical_queries)}] {query}")
        print(f"📊 Need {remaining} more abstracts, requesting {batch_size}")

        # Search PubMed
        pmids = downloader.search_pubmed(query, max_results=batch_size)

        if not pmids:
            print("⚠️ No results found, skipping...")
            continue

        # Fetch abstracts
        abstracts = downloader.fetch_abstracts(pmids)

        # Filter duplicates (by PMID)
        existing_pmids = {abs_data["pmid"] for abs_data in all_abstracts}
        new_abstracts = [
            abs_data for abs_data in abstracts if abs_data["pmid"] not in existing_pmids
        ]

        all_abstracts.extend(new_abstracts)

        print(f"✅ Added {len(new_abstracts)} new abstracts")
        print(f"📊 Total abstracts: {len(all_abstracts)}")

        # Save progress
        if len(all_abstracts) % 1000 == 0 or i == len(medical_queries):
            progress_file = (
                f"data/pubmed/abstracts/progress_{len(all_abstracts)}_abstracts.json"
            )
            downloader.save_abstracts(all_abstracts, progress_file)
            print(f"💾 Progress saved: {len(all_abstracts)} abstracts")

    # Final save
    final_file = "data/pubmed/abstracts/pubmed_abstracts_final.json"
    downloader.save_abstracts(all_abstracts, final_file)

    print("\n" + "=" * 50)
    print("🎉 DOWNLOAD COMPLETED!")
    print("=" * 50)
    print(f"📊 Total abstracts downloaded: {len(all_abstracts)}")
    print(f"💾 Saved to: {final_file}")
    print(f"🎯 Target achieved: {len(all_abstracts) >= target_count}")


if __name__ == "__main__":
    main()
