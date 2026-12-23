# Animal Explorer

An AI-powered animal classification and knowledge retrieval system that combines deep learning, vector databases, and agent-based workflows to generate evidence-supported animal reports.

## Project Overview

Animal Explorer is an AI-powered application that classifies animal images using a fine-tuned ResNet18 model and generates informative reports through a Retrieval-Augmented Generation (RAG) workflow orchestrated with LangGraph.

The system supports 10 animal categories:

- Butterfly
- Cat
- Chicken
- Cow
- Dog
- Elephant
- Horse
- Sheep
- Spider
- Squirrel

## Key Features

- Image classification using a trained ResNet18 model.
- Confidence-based prediction validation.
- Animal knowledge retrieval using ChromaDB.
- Semantic search with Sentence Transformers.
- Evidence validation before report generation.
- Conditional workflow orchestration with LangGraph.
- Execution tracing and monitoring with LangSmith.
- Automated animal report generation.
- Retrieval and end-to-end evaluation.

## System Architecture

The workflow consists of five main stages:

1. **Image Classification:** Predicts the animal category and calculates confidence.
2. **Confidence Check:** Evaluates whether the prediction meets the confidence threshold.
3. **Knowledge Retrieval:** Retrieves relevant animal information from ChromaDB.
4. **Evidence Validation:** Checks whether sufficient and relevant evidence is available.
5. **Report Generation:** Generates an informative report based on validated evidence.

If classification confidence is below the configured threshold (0.70), the workflow stops. Report generation is also prevented when sufficient evidence cannot be retrieved.

### LangGraph Workflow

![LangGraph Workflow](results/langgraph_workflow.png)

## Technologies

- Python 3.13
- PyTorch
- Torchvision
- ResNet18
- ChromaDB
- Sentence Transformers
- LangGraph
- LangSmith
- Pandas
- Scikit-learn
- Matplotlib

## Project Structure

```text
animal-explorer/
â”‚
â”œâ”€â”€ dataset/
â”‚   â”œâ”€â”€ images/                  # Download separately
â”‚   â”œâ”€â”€ split_info.csv
â”‚   â””â”€â”€ split_summary.json
â”‚
â”œâ”€â”€ knowledge_base/
â”‚   â””â”€â”€ animal_explorer_knowledge_base.txt
â”‚
â”œâ”€â”€ models/
â”‚   â””â”€â”€ best_resnet18.pth       # Download separately
â”‚
â”œâ”€â”€ results/
â”‚   â”œâ”€â”€ reports/
â”‚   â”œâ”€â”€ classification_report.csv
â”‚   â”œâ”€â”€ confusion_matrix.png
â”‚   â”œâ”€â”€ training_curves.png
â”‚   â”œâ”€â”€ training_history.json
â”‚   â”œâ”€â”€ test_metrics.json
â”‚   â”œâ”€â”€ retrieval_evaluation.csv
â”‚   â”œâ”€â”€ retrieval_evaluation.json
â”‚   â”œâ”€â”€ end_to_end_evaluation.csv
â”‚   â”œâ”€â”€ end_to_end_evaluation.json
â”‚   â””â”€â”€ langgraph_workflow.png
â”‚
â”œâ”€â”€ src/
â”‚   â”œâ”€â”€ agent/
â”‚   â”œâ”€â”€ build_vector_db.py
â”‚   â”œâ”€â”€ data_loader.py
â”‚   â”œâ”€â”€ evaluate.py
â”‚   â”œâ”€â”€ evaluate_retrieval.py
â”‚   â”œâ”€â”€ model.py
â”‚   â”œâ”€â”€ prepare_dataset.py
â”‚   â”œâ”€â”€ retrieve.py
â”‚   â””â”€â”€ train.py
â”‚
â”œâ”€â”€ .env.example
â”œâ”€â”€ .gitignore
â”œâ”€â”€ README.md
â””â”€â”€ requirements.txt
```

## Installation

### Requirements

- Python 3.13.7
- pip 26.3.1
- NVIDIA GPU with compatible CUDA support (optional)

The project was developed and tested using Python 3.13.7 and CUDA-enabled PyTorch 2.11.0.

### 1. Clone the Repository

```bash
git clone https://github.com/iclal12/animal-explorer.git
cd animal-explorer
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

**Note:** The original development environment used CUDA-enabled PyTorch. For systems without a compatible NVIDIA GPU, install the appropriate PyTorch version for your hardware.

### 4. Download the Dataset

The animal image dataset is hosted on Google Drive.

[Download Animal Explorer Dataset (ZIP)](https://drive.google.com/file/d/1vs3XJeRLfRLpHRW6rwSam5L0aRt5aWHI/view?usp=sharing)

After downloading:

1. Extract `animal-explorer-dataset.zip`.
2. Place the extracted `images` folder inside the project's `dataset/` directory.
3. Verify that the animal category folders are located under `dataset/images/`.

The expected structure is:

```text
dataset/
â”œâ”€â”€ images/
â”‚   â”œâ”€â”€ Butterfly/
â”‚   â”œâ”€â”€ Cat/
â”‚   â”œâ”€â”€ Chicken/
â”‚   â”œâ”€â”€ Cow/
â”‚   â”œâ”€â”€ Dog/
â”‚   â”œâ”€â”€ Elephant/
â”‚   â”œâ”€â”€ Horse/
â”‚   â”œâ”€â”€ Sheep/
â”‚   â”œâ”€â”€ Spider/
â”‚   â””â”€â”€ Squirrel/
â”œâ”€â”€ split_info.csv
â””â”€â”€ split_summary.json
```

The dataset metadata files are already included in the repository.

### 5. Download the Trained Model

The trained ResNet18 checkpoint is available in GitHub Releases.

[Download best_resnet18.pth (v1.0.0)](https://github.com/iclal12/animal-explorer/releases/tag/v1.0.0)

After downloading, place the checkpoint in:

```text
models/best_resnet18.pth
```

### 6. Configure Environment Variables

Create your local `.env` file from the example:

```powershell
Copy-Item .env.example .env
```

Add your own LangSmith API key to `.env`:

```env
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT=animal-explorer
LANGSMITH_ENDPOINT=https://aws.api.smith.langchain.com
```

LangSmith tracing requires a valid API key.

**Security:** Never commit your actual `.env` file or API key to GitHub.

## Running the Project

### 1. Build the Vector Database

```bash
python -m src.build_vector_db
```

This creates the ChromaDB vector database using the animal knowledge base.

### 2. Evaluate the Retrieval System

```bash
python -m src.evaluate_retrieval
```

### 3. Run the LangGraph Workflow

```bash
python -m src.agent.test_graph
```

### 4. Generate Animal Reports

```bash
python -m src.agent.generate_reports
```

### 5. Run End-to-End Evaluation

```bash
python -m src.agent.evaluate_end_to_end
```

### 6. Evaluate the Classification Model

```bash
python -m src.evaluate
```

## Evaluation Results

### Retrieval Evaluation

The retrieval system was evaluated using 20 queries covering habitat and diet information across all 10 animal categories.

| Metric | Top-3 | Top-5 |
|---|---:|---:|
| Hit Rate | 1.00 | 1.00 |
| Recall | 1.00 | 1.00 |
| MRR | 1.00 | 1.00 |
| Precision | 0.3333 | 0.2000 |

The expected relevant document was ranked first for all 20 queries.

### End-to-End Evaluation

The complete LangGraph workflow was evaluated using 30 test images, with 3 images selected per animal category using random seed 42.

| Metric | Result |
|---|---:|
| Test Images | 30 |
| Predictions | 30 |
| Classification Accuracy | 96.67% |
| Confidence Coverage | 96.67% |
| Accepted Prediction Accuracy | 100% |
| Generated Reports | 29 |
| Errors | 0 |
| Mean Runtime | 0.135 seconds |

One low-confidence misclassification was rejected by the confidence mechanism, preventing report generation for that image.

**Note:** These end-to-end results are based on a 30-image evaluation sample. They should not be confused with the full test-set classification evaluation.

Additional evaluation outputs, including confusion matrices, training curves, and detailed CSV and JSON results, are available in the `results/` directory.

## Sample Reports

Five sample animal reports are included:

- [Butterfly Report](results/reports/butterfly_report.txt)
- [Cat Report](results/reports/cat_report.txt)
- [Dog Report](results/reports/dog_report.txt)
- [Elephant Report](results/reports/elephant_report.txt)
- [Horse Report](results/reports/horse_report.txt)

## LangSmith Monitoring

LangSmith is integrated into the project for workflow tracing and monitoring.

The project includes three tested scenarios:

1. Successful classification and report generation.
2. Low-confidence classification, where the workflow stops.
3. Insufficient evidence, where report generation is prevented.

## Future Improvements

- Interactive Streamlit user interface.
- Expanded animal knowledge base.
- Larger-scale evaluation.
- Improved handling of uncertain classifications.
- Additional animal categories.

## License

No license has been specified for this project yet.
