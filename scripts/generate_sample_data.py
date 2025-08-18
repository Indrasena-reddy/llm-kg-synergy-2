#!/usr/bin/env python3
"""
Generate sample data for testing the Medical KG-LLM Fusion system
Creates synthetic PubMed abstracts and simplified ontology data
"""

import json
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List


def generate_sample_pubmed_abstracts(num_abstracts: int = 50) -> List[Dict]:
    """Generate sample PubMed abstracts for testing"""

    # Medical topics and templates
    topics = {
        "diabetes": {
            "titles": [
                "Glucose metabolism in Type 2 diabetes patients",
                "Insulin resistance mechanisms in diabetes mellitus",
                "Metformin efficacy in diabetic treatment",
                "Cardiovascular complications in diabetes",
                "Dietary interventions for diabetes management",
            ],
            "abstracts": [
                "This study investigates glucose metabolism patterns in patients with Type 2 diabetes. We analyzed blood glucose levels in {n} patients over {months} months. Results show significant improvements with medication adherence. The study demonstrates the importance of regular monitoring and lifestyle modifications.",
                "Insulin resistance is a key factor in diabetes development. Our research examined {n} subjects with varying degrees of insulin sensitivity. We found that early intervention can prevent progression to overt diabetes. These findings support current treatment guidelines.",
                "Metformin remains the first-line treatment for Type 2 diabetes. This clinical trial evaluated its effectiveness in {n} patients. Participants showed average HbA1c reduction of {reduction}%. The medication was well-tolerated with minimal side effects.",
            ],
            "mesh_terms": [
                "Diabetes Mellitus",
                "Insulin Resistance",
                "Glucose",
                "Metformin",
                "Blood Sugar",
            ],
            "keywords": ["diabetes", "insulin", "glucose", "treatment", "metabolism"],
        },
        "hypertension": {
            "titles": [
                "Blood pressure management in elderly patients",
                "ACE inhibitors in hypertension treatment",
                "Lifestyle modifications for blood pressure control",
                "Cardiovascular risk in hypertensive patients",
                "Antihypertensive medication adherence study",
            ],
            "abstracts": [
                "Hypertension affects millions worldwide and requires comprehensive management. This study examined {n} patients with elevated blood pressure. Treatment protocols included medication and lifestyle changes. Results demonstrate significant improvement in cardiovascular outcomes.",
                "ACE inhibitors are commonly prescribed for hypertension. Our analysis of {n} patients shows effectiveness in reducing systolic pressure by average {reduction} mmHg. Patient compliance was high with few adverse effects reported.",
                "Non-pharmacological interventions play crucial role in blood pressure management. We studied {n} participants implementing dietary changes and exercise. Mean blood pressure reduction was {reduction} mmHg after {months} months.",
            ],
            "mesh_terms": [
                "Hypertension",
                "Blood Pressure",
                "ACE Inhibitors",
                "Cardiovascular",
                "Antihypertensive",
            ],
            "keywords": [
                "hypertension",
                "blood pressure",
                "cardiovascular",
                "ACE inhibitor",
                "treatment",
            ],
        },
        "cancer": {
            "titles": [
                "Chemotherapy protocols in breast cancer treatment",
                "Immunotherapy advances in oncology",
                "Early detection strategies for colorectal cancer",
                "Radiation therapy optimization in lung cancer",
                "Targeted therapy in personalized cancer medicine",
            ],
            "abstracts": [
                "Cancer treatment has evolved significantly with new therapeutic approaches. This study evaluated {n} patients receiving novel treatment protocols. Response rates improved by {reduction}% compared to standard care. These findings support personalized medicine approaches.",
                "Immunotherapy represents a breakthrough in cancer treatment. Our clinical trial included {n} patients with various cancer types. Overall survival improved significantly with manageable side effects. Further research is warranted.",
                "Early detection remains crucial for cancer prognosis. We screened {n} individuals using advanced diagnostic methods. Detection rates increased by {reduction}% with our protocol. Cost-effectiveness analysis supports widespread implementation.",
            ],
            "mesh_terms": [
                "Neoplasms",
                "Chemotherapy",
                "Immunotherapy",
                "Oncology",
                "Cancer Treatment",
            ],
            "keywords": [
                "cancer",
                "oncology",
                "chemotherapy",
                "immunotherapy",
                "treatment",
            ],
        },
    }

    authors = [
        "Smith, J.A.",
        "Johnson, M.K.",
        "Williams, S.R.",
        "Brown, D.L.",
        "Davis, A.M.",
        "Miller, R.T.",
        "Wilson, K.J.",
        "Moore, L.S.",
        "Taylor, P.H.",
        "Anderson, C.R.",
        "Thomas, M.W.",
        "Jackson, N.E.",
        "White, B.G.",
        "Harris, J.L.",
        "Martin, S.K.",
    ]

    journals = [
        "Journal of Medical Research",
        "Clinical Medicine Today",
        "Biomedical Studies",
        "Healthcare Research Quarterly",
        "Medical Science Journal",
        "Clinical Investigations",
        "Journal of Healthcare",
        "Medical Research Letters",
        "Clinical Studies Review",
    ]

    abstracts = []

    for i in range(num_abstracts):
        topic = random.choice(list(topics.keys()))
        topic_data = topics[topic]

        # Generate random data
        pmid = f"3{random.randint(1000000, 9999999)}"  # Fake PMID starting with 3
        title = random.choice(topic_data["titles"])

        # Generate abstract with random numbers
        abstract_template = random.choice(topic_data["abstracts"])
        abstract = abstract_template.format(
            n=random.randint(50, 500),
            months=random.randint(6, 24),
            reduction=round(random.uniform(10, 30), 1),
        )

        # Random authors (1-5)
        num_authors = random.randint(1, 5)
        selected_authors = random.sample(authors, num_authors)

        # Random date in last 5 years
        start_date = datetime.now() - timedelta(days=5 * 365)
        random_date = start_date + timedelta(days=random.randint(0, 5 * 365))

        abstract_data = {
            "pmid": pmid,
            "title": title,
            "abstract": abstract,
            "authors": selected_authors,
            "journal": random.choice(journals),
            "publication_date": random_date.strftime("%Y-%m-%d"),
            "mesh_terms": topic_data["mesh_terms"][
                : random.randint(2, len(topic_data["mesh_terms"]))
            ],
            "keywords": topic_data["keywords"][
                : random.randint(2, len(topic_data["keywords"]))
            ],
            "doi": f"10.1000/sample.{pmid}",
        }

        abstracts.append(abstract_data)

    return abstracts


def generate_sample_ontology_entities(
    ontology: str, num_entities: int = 30
) -> List[Dict]:
    """Generate sample ontology entities"""

    entities_data = {
        "SNOMED_CT": {
            "entities": [
                (
                    "73211009",
                    "Diabetes mellitus",
                    "A group of metabolic disorders characterized by high blood sugar",
                    ["diabetes", "DM"],
                ),
                (
                    "44054006",
                    "Type 2 diabetes mellitus",
                    "Non-insulin-dependent diabetes mellitus",
                    ["type 2 diabetes", "NIDDM"],
                ),
                (
                    "46635009",
                    "Type 1 diabetes mellitus",
                    "Insulin-dependent diabetes mellitus",
                    ["type 1 diabetes", "IDDM"],
                ),
                (
                    "38341003",
                    "Hypertensive disorder",
                    "Persistent high arterial blood pressure",
                    ["hypertension", "high blood pressure"],
                ),
                (
                    "397598008",
                    "Essential hypertension",
                    "Primary hypertension with no known cause",
                    ["primary hypertension"],
                ),
                (
                    "363346000",
                    "Malignant neoplastic disease",
                    "Cancer or malignant tumor",
                    ["cancer", "malignancy"],
                ),
                (
                    "254837009",
                    "Breast carcinoma",
                    "Malignant neoplasm of breast",
                    ["breast cancer"],
                ),
                (
                    "93761005",
                    "Primary malignant neoplasm of lung",
                    "Lung cancer",
                    ["lung cancer"],
                ),
                (
                    "413839001",
                    "Chronic kidney disease",
                    "Progressive loss of kidney function",
                    ["CKD", "chronic renal disease"],
                ),
                (
                    "22298006",
                    "Myocardial infarction",
                    "Heart attack",
                    ["MI", "heart attack"],
                ),
                (
                    "49601007",
                    "Disorder of cardiovascular system",
                    "Cardiovascular disease",
                    ["CVD", "heart disease"],
                ),
                ("271737000", "Anemia", "Deficiency of red blood cells", ["anaemia"]),
                (
                    "195967001",
                    "Asthma",
                    "Chronic respiratory condition",
                    ["bronchial asthma"],
                ),
                (
                    "40930008",
                    "Hypothyroidism",
                    "Underactive thyroid",
                    ["underactive thyroid"],
                ),
                (
                    "34486009",
                    "Hyperthyroidism",
                    "Overactive thyroid",
                    ["overactive thyroid"],
                ),
                ("2776000", "Delirium", "Acute confusional state", ["acute confusion"]),
            ]
        },
        "RXNORM": {
            "entities": [
                (
                    "6809",
                    "Metformin",
                    "Antidiabetic medication",
                    ["metformin hydrochloride"],
                ),
                (
                    "253182",
                    "Metformin 500 MG",
                    "Metformin 500mg tablet",
                    ["metformin 500mg"],
                ),
                (
                    "860975",
                    "Metformin 850 MG",
                    "Metformin 850mg tablet",
                    ["metformin 850mg"],
                ),
                (
                    "1551",
                    "Aspirin",
                    "Antiplatelet and analgesic",
                    ["acetylsalicylic acid", "ASA"],
                ),
                ("318272", "Aspirin 81 MG", "Low-dose aspirin", ["baby aspirin"]),
                ("1998", "Atenolol", "Beta-blocker for hypertension", ["tenormin"]),
                ("197361", "Atenolol 50 MG", "Atenolol 50mg tablet", ["atenolol 50mg"]),
                ("29046", "Lisinopril", "ACE inhibitor", ["prinivil", "zestril"]),
                (
                    "314077",
                    "Lisinopril 10 MG",
                    "Lisinopril 10mg tablet",
                    ["lisinopril 10mg"],
                ),
                ("2670", "Simvastatin", "Statin for cholesterol", ["zocor"]),
                (
                    "312961",
                    "Simvastatin 20 MG",
                    "Simvastatin 20mg tablet",
                    ["simvastatin 20mg"],
                ),
                (
                    "4493",
                    "Levothyroxine",
                    "Thyroid hormone replacement",
                    ["synthroid", "levoxyl"],
                ),
                (
                    "966245",
                    "Levothyroxine 50 MCG",
                    "Levothyroxine 50mcg tablet",
                    ["levothyroxine 50mcg"],
                ),
                ("2551", "Furosemide", "Loop diuretic", ["lasix"]),
                (
                    "310429",
                    "Furosemide 40 MG",
                    "Furosemide 40mg tablet",
                    ["furosemide 40mg"],
                ),
            ]
        },
        "HPO": {
            "entities": [
                ("HP:0000819", "Diabetes mellitus", "Diabetes mellitus", ["diabetes"]),
                (
                    "HP:0000822",
                    "Hypertension",
                    "High blood pressure",
                    ["high blood pressure"],
                ),
                (
                    "HP:0002664",
                    "Neoplasm",
                    "An abnormal mass of tissue",
                    ["tumor", "cancer"],
                ),
                ("HP:0001297", "Stroke", "Cerebrovascular accident", ["CVA"]),
                (
                    "HP:0001626",
                    "Abnormality of the cardiovascular system",
                    "Cardiovascular abnormality",
                    ["heart problem"],
                ),
                (
                    "HP:0002086",
                    "Abnormality of the respiratory system",
                    "Respiratory abnormality",
                    ["breathing problem"],
                ),
                (
                    "HP:0000118",
                    "Phenotypic abnormality",
                    "A phenotypic abnormality",
                    ["abnormal phenotype"],
                ),
                (
                    "HP:0001507",
                    "Growth abnormality",
                    "Abnormal growth",
                    ["growth problem"],
                ),
                (
                    "HP:0000478",
                    "Abnormality of the eye",
                    "Eye abnormality",
                    ["eye problem"],
                ),
                (
                    "HP:0000598",
                    "Abnormality of the ear",
                    "Ear abnormality",
                    ["ear problem"],
                ),
                (
                    "HP:0000152",
                    "Abnormality of head or neck",
                    "Head or neck abnormality",
                    ["head/neck problem"],
                ),
                (
                    "HP:0001574",
                    "Abnormality of the integument",
                    "Skin abnormality",
                    ["skin problem"],
                ),
                (
                    "HP:0000707",
                    "Abnormality of the nervous system",
                    "Nervous system abnormality",
                    ["neurological problem"],
                ),
                (
                    "HP:0000769",
                    "Abnormality of the breast",
                    "Breast abnormality",
                    ["breast problem"],
                ),
                (
                    "HP:0001197",
                    "Abnormality of prenatal development",
                    "Prenatal abnormality",
                    ["prenatal problem"],
                ),
            ]
        },
    }

    if ontology not in entities_data:
        return []

    base_entities = entities_data[ontology]["entities"]
    entities = []

    # Use all base entities and generate some variations
    for i in range(min(num_entities, len(base_entities))):
        entity_id, label, definition, synonyms = base_entities[i]

        # Generate some parent/child relationships
        parents = []
        children = []

        if i > 0:  # Add parent relationship
            parent_id = base_entities[i - 1][0]
            if ontology == "SNOMED_CT":
                parents.append(f"http://snomed.info/id/{parent_id}")
            elif ontology == "RXNORM":
                parents.append(
                    f"http://purl.bioontology.org/ontology/RXNORM/{parent_id}"
                )
            elif ontology == "HPO":
                parents.append(
                    f"http://purl.obolibrary.org/obo/{parent_id.replace(':', '_')}"
                )

        if i < len(base_entities) - 1:  # Add child relationship
            child_id = base_entities[i + 1][0]
            if ontology == "SNOMED_CT":
                children.append(f"http://snomed.info/id/{child_id}")
            elif ontology == "RXNORM":
                children.append(
                    f"http://purl.bioontology.org/ontology/RXNORM/{child_id}"
                )
            elif ontology == "HPO":
                children.append(
                    f"http://purl.obolibrary.org/obo/{child_id.replace(':', '_')}"
                )

        # Create full entity ID
        if ontology == "SNOMED_CT":
            full_id = f"http://snomed.info/id/{entity_id}"
        elif ontology == "RXNORM":
            full_id = f"http://purl.bioontology.org/ontology/RXNORM/{entity_id}"
        elif ontology == "HPO":
            full_id = f"http://purl.obolibrary.org/obo/{entity_id.replace(':', '_')}"

        entity = {
            "id": full_id,
            "prefLabel": label,
            "synonyms": synonyms,
            "definition": definition,
            "parents": parents,
            "children": children,
            "ontology": ontology,
        }

        entities.append(entity)

    return entities


def main():
    """Generate sample data for testing"""
    print("🎲 Generating sample data for Medical KG-LLM Fusion system...")

    # Get project root
    project_root = Path(__file__).parent.parent

    # Create data directories
    pubmed_dir = project_root / "data" / "pubmed" / "abstracts"
    bioportal_dir = project_root / "data" / "bioportal"
    processed_dir = project_root / "data" / "processed"

    pubmed_dir.mkdir(parents=True, exist_ok=True)
    bioportal_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Generate PubMed abstracts
    print("\n📚 Generating sample PubMed abstracts...")
    abstracts = generate_sample_pubmed_abstracts(50)

    pubmed_file = pubmed_dir / "sample_abstracts.json"
    with open(pubmed_file, "w", encoding="utf-8") as f:
        json.dump(abstracts, f, indent=2, ensure_ascii=False)

    print(f"✅ Generated {len(abstracts)} abstracts -> {pubmed_file}")

    # Generate ontology entities
    ontologies = ["SNOMED_CT", "RXNORM", "HPO"]
    entity_counts = [30, 15, 15]

    all_entities = {}

    for ontology, count in zip(ontologies, entity_counts):
        print(f"\n🧬 Generating sample {ontology} entities...")

        entities = generate_sample_ontology_entities(ontology, count)
        all_entities[ontology] = entities

        # Save individual ontology file
        ontology_dir = bioportal_dir / ontology.lower()
        ontology_dir.mkdir(exist_ok=True)

        ontology_file = ontology_dir / f"{ontology.lower()}_entities.json"
        with open(ontology_file, "w", encoding="utf-8") as f:
            json.dump(entities, f, indent=2, ensure_ascii=False)

        print(f"✅ Generated {len(entities)} entities -> {ontology_file}")

    # Create unified index
    print("\n🔗 Creating unified knowledge graph index...")

    unified_index = {
        "entities": {},
        "label_to_id": {},
        "synonym_to_id": {},
        "ontology_stats": {},
    }

    for ontology, entities in all_entities.items():
        entity_count = 0

        for entity in entities:
            # Add to entities index
            unified_index["entities"][entity["id"]] = entity

            # Add label mapping
            if entity["prefLabel"]:
                unified_index["label_to_id"][entity["prefLabel"].lower()] = entity["id"]

            # Add synonym mappings
            for synonym in entity["synonyms"]:
                if synonym:
                    if synonym.lower() not in unified_index["synonym_to_id"]:
                        unified_index["synonym_to_id"][synonym.lower()] = []
                    unified_index["synonym_to_id"][synonym.lower()].append(entity["id"])

            entity_count += 1

        unified_index["ontology_stats"][ontology] = {
            "entity_count": entity_count,
            "sample_data": True,
        }

    # Save unified index
    index_file = processed_dir / "unified_kg_index.json"
    with open(index_file, "w", encoding="utf-8") as f:
        json.dump(unified_index, f, indent=2, ensure_ascii=False)

    print(
        f"✅ Created unified index with {len(unified_index['entities'])} entities -> {index_file}"
    )

    # Generate sample query examples
    print("\n💭 Generating sample queries...")

    sample_queries = [
        "What are the symptoms of Type 2 diabetes?",
        "How does metformin work for diabetes treatment?",
        "What are the side effects of aspirin?",
        "How is hypertension diagnosed and treated?",
        "What lifestyle changes help manage diabetes?",
        "What are the cardiovascular risks of diabetes?",
        "How do ACE inhibitors work for blood pressure?",
        "What are the early signs of kidney disease?",
        "How is thyroid dysfunction treated?",
        "What are the complications of untreated hypertension?",
    ]

    queries_file = project_root / "sample_queries.json"
    with open(queries_file, "w", encoding="utf-8") as f:
        json.dump(sample_queries, f, indent=2)

    print(f"✅ Generated {len(sample_queries)} sample queries -> {queries_file}")

    # Summary
    print("\n" + "=" * 60)
    print("📋 SAMPLE DATA GENERATION SUMMARY")
    print("=" * 60)
    print(f"📚 PubMed Abstracts: {len(abstracts)} abstracts")
    print(
        f"🧬 Ontology Entities: {sum(len(entities) for entities in all_entities.values())} total"
    )

    for ontology, entities in all_entities.items():
        print(f"   - {ontology}: {len(entities)} entities")

    print(f"🔗 Unified Index: {len(unified_index['entities'])} entities")
    print(f"💭 Sample Queries: {len(sample_queries)} queries")

    print("\n✅ Sample data generation completed!")
    print("\nNext steps:")
    print("1. Run: python scripts/test_installation.py")
    print("2. Run: python main.py --mode demo")
    print("3. Try custom queries: python main.py --mode demo --query 'your question'")


if __name__ == "__main__":
    main()
