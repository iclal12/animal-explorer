\# Animal Explorer



An AI-powered animal classification and knowledge retrieval system that combines deep learning, vector databases, and agent-based workflows to generate evidence-supported animal reports.



\## Project Overview



Animal Explorer classifies animal images using a fine-tuned ResNet18 model and generates informative reports using a retrieval-augmented workflow built with LangGraph.



The system supports 10 animal categories:



\- Butterfly

\- Cat

\- Chicken

\- Cow

\- Dog

\- Elephant

\- Horse

\- Sheep

\- Spider

\- Squirrel



\## Key Features



\- Image classification with a trained ResNet18 model.

\- Confidence-based decision mechanism.

\- Animal knowledge retrieval using ChromaDB.

\- Semantic search with Sentence Transformers.

\- Evidence validation before report generation.

\- Conditional workflow orchestration with LangGraph.

\- Execution tracing and monitoring with LangSmith.

\- Automated animal report generation.

\- Retrieval and end-to-end evaluation.



\## System Architecture



The workflow follows these steps:



1\. Image Classification

2\. Confidence Check

3\. Knowledge Retrieval

4\. Evidence Validation

5\. Report Generation



If the classification confidence is below the configured threshold (0.70), the workflow stops. If sufficient evidence cannot be retrieved, report generation is also prevented.



!\[LangGraph Workflow](results/langgraph\_workflow.png)



\## Technologies



\- Python

\- PyTorch

\- Torchvision

\- ResNet18

\- ChromaDB

\- Sentence Transformers

\- LangGraph

\- LangSmith

\- Pandas

\- Scikit-learn

\- Matplotlib



\## Project Structure



```text

animal-explorer/

├── dataset/

│   ├── split\_info.csv

│   └── split\_summary.json

├── knowledge\_base/

│   └── animal\_explorer\_knowledge\_base.txt

├── models/

│   └── best\_resnet18.pth

├── results/

│   ├── reports/

│   ├── confusion\_matrix.png

│   ├── classification\_report.csv

│   ├── training\_curves.png

│   ├── training\_history.json

│   ├── retrieval\_evaluation.csv

│   ├── retrieval\_evaluation.json

│   ├── end\_to\_end\_evaluation.csv

│   ├── end\_to\_end\_evaluation.json

│   └── langgraph\_workflow.png

├── src/

│   ├── agent/

│   ├── build\_vector\_db.py

│   ├── data\_loader.py

│   ├── evaluate.py

│   ├── evaluate\_retrieval.py

│   ├── model.py

│   ├── prepare\_dataset.py

│   ├── retrieve.py

│   └── train.py

├── .env.example

├── .gitignore

└── requirements.txt

```



\## Installation



\### Requirements



\- Python 3.13.7

\- pip 26.3.1

\- NVIDIA GPU with compatible CUDA support (optional)



The project was developed and tested using Python 3.13.7 and CUDA-enabled PyTorch 2.11.0.



\### 1. Clone the repository



```bash

git clone YOUR\_GITHUB\_REPOSITORY\_URL

cd animal-explorer

```



\### 2. Create a virtual environment



```bash

python -m venv .venv

```



Activate it on Windows:



```powershell

.venv\\Scripts\\Activate.ps1

```



\### 3. Install dependencies



```bash

pip install -r requirements.txt

```



\*\*Note:\*\* The original development environment used CUDA-enabled PyTorch. For systems without a compatible NVIDIA GPU, install the appropriate PyTorch version for your hardware.



\### 4. Configure environment variables



```powershell

Copy-Item .env.example .env

```



Add your own LangSmith API key to `.env`:



```env

LANGSMITH\_TRACING=true

LANGSMITH\_API\_KEY=your\_langsmith\_api\_key

LANGSMITH\_PROJECT=animal-explorer

LANGSMITH\_ENDPOINT=https://aws.api.smith.langchain.com

```



Never commit your actual `.env` file or API key.



\## Dataset and Model



The dataset images and trained model checkpoint are not included in the Git repository because of their size.



\- Dataset: Place the animal image folders under `dataset/images/`.

\- Dataset metadata: `dataset/split\_info.csv` and `dataset/split\_summary.json` are included.

\- Model checkpoint: Place `best\_resnet18.pth` under `models/`.



The model and dataset download instructions will be added here.



\## Running the Project



\### Build the vector database



```bash

python -m src.build\_vector\_db

```



\### Evaluate the retrieval system



```bash

python -m src.evaluate\_retrieval

```



\### Run the LangGraph workflow



```bash

python -m src.agent.test\_graph

```



\### Generate animal reports



```bash

python -m src.agent.generate\_reports

```



\### Run end-to-end evaluation



```bash

python -m src.agent.evaluate\_end\_to\_end

```



\### Evaluate the classification model



```bash

python -m src.evaluate

```



\## Evaluation Results



\### Retrieval Evaluation



The retrieval system was evaluated using 20 queries covering habitat and diet information across all 10 animal categories.



| Metric | Top-3 | Top-5 |

|---|---:|---:|

| Hit Rate | 1.00 | 1.00 |

| Recall | 1.00 | 1.00 |

| MRR | 1.00 | 1.00 |

| Precision | 0.3333 | 0.2000 |



\### End-to-End Evaluation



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



\*\*Note:\*\* These end-to-end results are based on a 30-image evaluation sample and should not be confused with the full test-set classification evaluation.



\## Sample Reports



Five sample animal reports are available:



\- \[Butterfly Report](results/reports/butterfly\_report.txt)

\- \[Cat Report](results/reports/cat\_report.txt)

\- \[Dog Report](results/reports/dog\_report.txt)

\- \[Elephant Report](results/reports/elephant\_report.txt)

\- \[Horse Report](results/reports/horse\_report.txt)



\## LangSmith Monitoring



LangSmith is used to trace and monitor workflow execution.



The project includes successful execution, low-confidence classification, and insufficient-evidence scenarios.



\## Future Improvements



\- Interactive Streamlit interface.

\- Expanded animal knowledge base.

\- Larger-scale evaluation.

\- Improved handling of uncertain classifications.



\## License



Add the appropriate

