import os
import re
import sys
from pathlib import Path
from os import environ

# cSpell:ignore dotenv
from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI

from langchain_neo4j.graph_transformers.llm import LLMGraphTransformer
from langchain_neo4j import Neo4jGraph, GraphCypherQAChain
from langchain_core.prompts import PromptTemplate

import certifi
# certifi provides a reliable, cross-platform CA bundle.
if sys.platform == "win32":
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
# ------------------------------------------------
# STEP 1: Load environment variables
# ------------------------------------------------

load_dotenv()

OPENAI_API_KEY = environ.get("OPENAI_API_KEY")

neo4jURI = environ.get("NEO4J_URI")
neo4jUsername = environ.get("NEO4J_USERNAME")
neo4jPassword = environ.get("NEO4J_PASSWORD")
neo4jDatabase = environ.get("NEO4J_DATABASE")


# ------------------------------------------------
# STEP 2: Configure text splitter
# ------------------------------------------------

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)


# ------------------------------------------------
# STEP 3: Load document
# ------------------------------------------------

raw_doc_path = Path("company_notes.txt")

loader = TextLoader(
    str(raw_doc_path),
    encoding="utf8"
)

docs = loader.load()

chunks = text_splitter.split_documents(docs)

print(f"Loaded {len(docs)} document(s)")
print(f"Created {len(chunks)} chunks")

for i, chunk in enumerate(chunks):
    print(f"\nChunk {i+1}:")
    print(chunk.page_content)


# ------------------------------------------------
# STEP 4: Initialize LLM
# ------------------------------------------------

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
    api_key=OPENAI_API_KEY
)


# ------------------------------------------------
# STEP 5: Initialize Graph Transformer
# ------------------------------------------------

transformer = LLMGraphTransformer(
    llm=llm
)


# ------------------------------------------------
# STEP 6: Convert text into graph documents
# ------------------------------------------------

graph_documents = transformer.convert_to_graph_documents(
    chunks
)

print("\n========== EXTRACTED GRAPH ==========")

for i, graph_doc in enumerate(graph_documents):

    print(f"\nGraph Document {i+1}")

    print("\nNodes:")

    for node in graph_doc.nodes:
        print(
            f"ID: {node.id}, "
            f"Type: {node.type}, "
            f"Properties: {node.properties}"
        )

    print("\nRelationships:")

    for relationship in graph_doc.relationships:
        print(
            f"{relationship.source.id} "
            f"--[{relationship.type}]--> "
            f"{relationship.target.id}"
        )


# ------------------------------------------------
# STEP 7: Connect to Neo4j
# ------------------------------------------------

graph = Neo4jGraph(
    url=neo4jURI,
    username=neo4jUsername,
    password=neo4jPassword,
    database=neo4jDatabase
)

print("\nConnected to Neo4j successfully")


# ------------------------------------------------
# STEP 8: Store graph documents
# ------------------------------------------------

graph.add_graph_documents(
    graph_documents,
    baseEntityLabel=True,
    include_source=True
)

print("\nGraph documents stored successfully")


# ------------------------------------------------
# STEP 9: Refresh schema
# ------------------------------------------------

graph.refresh_schema()

print("\n========== GRAPH SCHEMA ==========")

print(graph.schema)


# ------------------------------------------------
# STEP 10: Verify nodes in database
# ------------------------------------------------

node_count = graph.query(
    "MATCH (n) RETURN count(n) AS count"
)

relationship_count = graph.query(
    "MATCH ()-[r]->() RETURN count(r) AS count"
)

print("\n========== DATABASE STATUS ==========")

print("Total Nodes:", node_count[0]["count"])

print(
    "Total Relationships:",
    relationship_count[0]["count"]
)

#------------------------------------------------
# STEP 11: PROMPT TEMPLATE FOR CYHER QA
#------------------------------------------------
CYPHER_GENERATION_TEMPLATE = """
You are an expert Neo4j Cypher query generator.

Your task is to convert user questions into accurate Cypher queries.

Graph Schema:
{schema}

IMPORTANT RULES:

1. Use only node labels, properties, and relationships
   available in the graph schema.

2. Neo4j string matching is case-sensitive.
   Always use toLower() for comparing entity names.

3. For example, if the user asks:
   "What does tesla produce?"

   Generate:

   MATCH (c:Company)-[:PRODUCES]->(p)
   WHERE toLower(c.id) = toLower('Tesla')
   RETURN p.id AS product

4. When asking about an entity, retrieve its
   relationships and connected nodes.

5. Never invent relationships that are not present
   in the provided graph schema.

6. Return only the Cypher query.
   Do not include explanations or Markdown formatting.

User Question:
{question}

Cypher Query:
"""

CYPHER_GENERATION_PROMPT = PromptTemplate(
    input_variables=["schema", "question"],
    template=CYPHER_GENERATION_TEMPLATE
)


# ------------------------------------------------
# STEP 12: Initialize Cypher QA Chain
# ------------------------------------------------

cypher_chain = GraphCypherQAChain.from_llm(
    llm=llm,
    graph=graph,
    cypher_prompt=CYPHER_GENERATION_PROMPT,
    verbose=True,
    return_intermediate_steps=True,
    allow_dangerous_requests=True
)


# ------------------------------------------------
# STEP 13: Interactive Question Answering
# ------------------------------------------------

print("\nNeo4j KG-RAG Ready!")
print("Type 'exit' to quit.")

while True:

    question = input("\nAsk Neo4j: ").strip()

    if question.lower() in {"exit", "quit"}:
        break

    if not question:
        continue

    try:

        response = cypher_chain.invoke({
            "query": question
        })

        print("\n========== ANSWER ==========")

        print(response["result"])

        print("\n========== DEBUG INFORMATION ==========")

        for step in response.get("intermediate_steps", []):
            print(step)

    except Exception as exc:

        print(f"Error: {exc}")