
import os
from pathlib import Path

from dotenv import load_dotenv
from langsmith import Client

# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Load .env
load_dotenv(PROJECT_ROOT / ".env")

# Check environment variables without displaying API key
tracing = os.getenv("LANGSMITH_TRACING")
api_key = os.getenv("LANGSMITH_API_KEY")
project = os.getenv("LANGSMITH_PROJECT")

print("Tracing enabled:", tracing)
print("API key loaded:", bool(api_key))
print("Project:", project)

assert tracing == "true"
assert api_key
assert project == "animal-explorer"

# Test connection and authentication
client = Client()

try:
    projects = list(client.list_projects(limit=1))
    print("\nLangSmith connection successful!")
    print("Authentication successful!")
except Exception as error:
    print("\nLangSmith connection failed.")
    print("Error type:", type(error).__name__)
    raise
