import os
from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()
uri = os.environ["NEO4J_URI"]
driver = GraphDatabase.driver(uri, auth=(os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"]))
driver.verify_connectivity()
print("Connected OK")
driver.close()