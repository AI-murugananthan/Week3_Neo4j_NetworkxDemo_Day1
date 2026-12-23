import os
import re
import sys
from pathlib import Path
from typing import List
from dotenv import load_dotenv
from neo4j import GraphDatabase
import certifi
# certifi provides a reliable, cross-platform CA bundle.
if sys.platform == "win32":
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())

load_dotenv()
uri = os.environ["NEO4J_URI"]
driver = GraphDatabase.driver(uri, auth=(os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"]))
driver.verify_connectivity()
print("Connected OK")
driver.close()