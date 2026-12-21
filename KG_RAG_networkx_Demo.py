from pathlib import Path
from os import environ

from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain_neo4j.graph_transformers.llm import LLMGraphTransformer

import networkx as nx


# ------------------------------------------------
# STEP 1: Load environment variables
# ------------------------------------------------

load_dotenv()

OPENAI_API_KEY = environ.get("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY is missing from the .env file")


# ------------------------------------------------
# STEP 2: Configure text splitter
# ------------------------------------------------

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)


# ------------------------------------------------
# STEP 3: Load text document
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


# ------------------------------------------------
# STEP 4: Initialize OpenAI LLM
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


# ------------------------------------------------
# STEP 7: Create NetworkX knowledge graph
# ------------------------------------------------

nx_graph = nx.MultiDiGraph()

for graph_doc in graph_documents:

    source_meta = (
        graph_doc.source.metadata
        if graph_doc.source
        else {}
    )

    # Add nodes
    for node in graph_doc.nodes:

        nx_graph.add_node(
            node.id,
            **{
                **(node.properties or {}),
                "label": node.type
            }
        )

    # Add relationships
    for relationship in graph_doc.relationships:

        src = relationship.source.id
        tgt = relationship.target.id

        if src not in nx_graph:
            nx_graph.add_node(
                src,
                label=relationship.source.type
            )

        if tgt not in nx_graph:
            nx_graph.add_node(
                tgt,
                label=relationship.target.type
            )

        nx_graph.add_edge(
            src,
            tgt,
            relation=relationship.type,
            source=str(source_meta.get("source", "")),
            **{
                k: v
                for k, v in (relationship.properties or {}).items()
                if k not in {"relation", "source"}
            }
        )


# ------------------------------------------------
# STEP 8: Print graph information
# ------------------------------------------------

print("\n========== NETWORKX GRAPH ==========")

print("Total Nodes:", nx_graph.number_of_nodes())
print("Total Edges:", nx_graph.number_of_edges())

for u, v, data in nx_graph.edges(data=True):

    print(
        f"{u} --[{data.get('relation')}]--> {v}"
    )


# ------------------------------------------------
# STEP 9: Save graph locally
# ------------------------------------------------

nx.write_graphml(
    nx_graph,
    "company_graph.graphml"
)

print("\nGraph saved as company_graph.graphml")


# ------------------------------------------------
# STEP 10: Case-insensitive entity search
# ------------------------------------------------

def find_matching_nodes(question, graph):

    question_lower = question.casefold()

    matching_nodes = []

    for node in graph.nodes():

        node_name = str(node).casefold()

        # Case-insensitive matching
        if node_name in question_lower:
            matching_nodes.append(node)

    return matching_nodes


# ------------------------------------------------
# STEP 11: Retrieve knowledge graph context
# ------------------------------------------------

def retrieve_graph_context(question, graph):

    matching_nodes = find_matching_nodes(
        question,
        graph
    )

    context = []

    # If no entity is mentioned, search all graph facts.
    # This is appropriate for our small example graph.
    if not matching_nodes:
        matching_nodes = list(graph.nodes())

    for node in matching_nodes:

        node_type = graph.nodes[node].get(
            "label",
            "Entity"
        )

        context.append(
            f"{node} is a {node_type}"
        )

        # Retrieve outgoing relationships
        for _, target, data in graph.out_edges(
            node,
            data=True
        ):

            relation = data.get(
                "relation",
                "RELATED_TO"
            )

            context.append(
                f"{node} --[{relation}]--> {target}"
            )

        # Retrieve incoming relationships
        for source, _, data in graph.in_edges(
            node,
            data=True
        ):

            relation = data.get(
                "relation",
                "RELATED_TO"
            )

            context.append(
                f"{source} --[{relation}]--> {node}"
            )

    # Remove duplicate facts
    context = list(dict.fromkeys(context))

    return "\n".join(context)


# ------------------------------------------------
# STEP 12: Generate answer using OpenAI
# ------------------------------------------------

def answer_question(question):

    graph_context = retrieve_graph_context(
        question,
        nx_graph
    )

    print("\n========== RETRIEVED CONTEXT ==========")
    print(graph_context)

    prompt = f"""
You are a Knowledge Graph Question Answering assistant.

Answer the user's question using only the facts
provided in the knowledge graph context and source text.

Rules:
1. Treat entity names case-insensitively.
2. Do not invent information.
3. Use only information supported by the source text.
4. If the answer is not available, respond:
   "I don't know based on the provided information."
5. Keep the answer clear and concise.
6. Knowledge graph relationships may contain extraction
   errors, so do not treat unsupported relationships as facts.

Knowledge Graph Context:
{graph_context}

Original Source Text:
{chr(10).join(doc.page_content for doc in docs)}

User Question:
{question}

Answer:
"""

    response = llm.invoke(prompt)

    return response.content


# ------------------------------------------------
# STEP 13: Interactive question-answering loop
# ------------------------------------------------

print("\n========== KG-RAG READY ==========")

print("Ask questions about your document.")
print("Type 'exit' to quit.")

while True:

    question = input("\nAsk Question: ").strip()

    if question.casefold() in {"exit", "quit"}:
        print("Exiting KG-RAG application.")
        break

    if not question:
        continue

    try:

        answer = answer_question(question)

        print("\n========== ANSWER ==========")
        print(answer)

    except Exception as exc:

        print(f"Error answering question: {exc}")
