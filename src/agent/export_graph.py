
from pathlib import Path
from src.agent.graph import app

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_PATH = PROJECT_ROOT / "results" / "langgraph_workflow.png"
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

graph_image = app.get_graph().draw_mermaid_png()

OUTPUT_PATH.write_bytes(graph_image)

print("Workflow diagram saved successfully!")
print("Location:", OUTPUT_PATH)
