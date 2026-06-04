from neo4j import GraphDatabase
import json
import os

URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
USER = os.getenv("NEO4J_USER", "neo4j")
PASSWORD = os.getenv("NEO4J_PASSWORD", "password123")

# Load corpus
with open("/app/app/data/corpus.json") as f:
    corpus = json.load(f)

driver = GraphDatabase.driver(URI, auth=(USER, PASSWORD))

def create_graph(tx):
    tx.run("CREATE CONSTRAINT IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE")
    for doc in corpus:
        tx.run(
            "MERGE (d:Document {id: $id}) SET d.title = $title, d.text = $text",
            id=doc["id"], title=doc["title"], text=doc["text"]
        )
    # Add a few topics for graph traversal demo
    topics = {
        "AI": ["doc1", "doc2"],
        "search": ["doc3", "doc4", "doc6", "doc10"],
        "graph": ["doc5"],
        "docker": ["doc8"]
    }
    for topic, doc_ids in topics.items():
        tx.run("MERGE (t:Topic {name: $name})", name=topic)
        for doc_id in doc_ids:
            tx.run("""
                MATCH (t:Topic {name: $topic})
                MATCH (d:Document {id: $doc_id})
                MERGE (d)-[:HAS_TOPIC]->(t)
            """, topic=topic, doc_id=doc_id)

with driver.session() as session:
    session.execute_write(create_graph)

driver.close()
print("Neo4j initialization complete.")
