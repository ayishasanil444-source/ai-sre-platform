# AI SRE & DevOps Incident Resolution Platform

An AI-powered Site Reliability Engineering platform that combines Machine Learning, Large Language Models (LLMs), and Agentic AI to detect system anomalies, investigate incidents, and generate evidence-based Root Cause Analysis (RCA) reports.

**Built with Python, FastAPI, PyTorch, PatchTST, LangGraph, CrewAI, RAG, React, Docker, Kubernetes, and more.**

[GitHub Repository](https://github.com/ayishasanil444-source/ai-sre-platform)

---

## Project Overview

The AI SRE & DevOps Incident Resolution Platform aims to automate key parts of the incident management and investigation lifecycle.

Traditional monitoring systems can identify abnormal system behaviour, but investigating incidents and identifying potential root causes often requires significant manual effort.

This project combines machine learning-based anomaly detection with LLM-powered investigation workflows to help identify unusual system behaviour, collect supporting evidence, investigate incidents, and produce structured RCA reports.

The platform integrates:

- Machine learning-based anomaly detection.
- Deep learning and time-series Transformer models.
- LLM-powered incident investigation.
- Multi-agent orchestration.
- Retrieval-Augmented Generation (RAG).
- Evidence-based Root Cause Analysis.
- Monitoring and observability.
- Containerisation and Kubernetes deployment.

## Key Features

### 1. Machine Learning-Based Anomaly Detection
- Isolation Forest-based anomaly detection.
- Statistical anomaly detection.
- POT and SPOT threshold-based anomaly detection.
- Machine-specific models and thresholds.
- Historical and neighbouring observation analysis.
- Automated incident generation.

### 2. Time-Series Deep Learning
- Implemented PatchTST using PyTorch and Hugging Face Transformers.
- Evaluated time-series anomaly detection performance.
- Compared Transformer-based detection against Isolation Forest.
- Used the Server Machine Dataset (SMD).

### 3. LLM-Powered Incident Investigation
- Integrated OpenAI API and Ollama.
- Used LangChain for LLM application integration.
- Implemented LangGraph-based multi-step investigation workflows.
- Generated evidence-based RCA reports.
- Validated investigation outputs.

### 4. Agentic AI and MCP
- Implemented specialised AI agents using CrewAI.
- Developed agent orchestration workflows.
- Implemented Model Context Protocol (MCP) server integration.
- Added investigation output validation.

### 5. Retrieval-Augmented Generation
- Implemented RAG-based investigation context retrieval.
- Integrated Qdrant vector database.
- Used embeddings and semantic retrieval to support incident investigations.

### 6. Interactive Monitoring Dashboard
- React-based frontend.
- Incident monitoring and management.
- Incident details and investigation workspace.
- RCA reports and historical incident information.
- Agent workflow visibility.

### 7. AI Evaluation and Observability
- DeepEval for evaluating LLM-generated investigation outputs.
- Langfuse for LLM tracing and observability.
- Prometheus for metrics collection.
- Grafana for monitoring dashboards.

### 8. DevOps and Deployment
- Docker containerisation.
- Docker Compose for local multi-service deployment.
- Kubernetes deployments and services.
- GitHub Actions CI workflow.
- AWS cloud deployment: planned.

---

## System Architecture

```mermaid
flowchart TD
    A[System Metrics / SMD Dataset] --> B[Data Processing]
    B --> C[Anomaly Detection]
    C --> D[Incident Generation]
    D --> E[LangGraph Investigation Workflow]

    E --> F[Evidence Preparation]
    F --> G[RAG and Qdrant]
    F --> H[LLM Investigation]

    H --> I[OpenAI / Ollama]
    I --> J[CrewAI Agents]
    J --> K[MCP Tool Integration]

    G --> L[Root Cause Analysis]
    K --> L
    L --> M[Report Validation]

    M --> N[FastAPI Backend]
    N --> O[React Dashboard]

    N --> P[Prometheus]
    P --> Q[Grafana]
    N --> R[Langfuse]
    M --> S[DeepEval]
```

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Backend | FastAPI, Pydantic, SQLAlchemy |
| Database | PostgreSQL |
| Machine Learning | Scikit-learn, NumPy, Pandas, SciPy |
| Deep Learning | PyTorch, Hugging Face Transformers |
| Time-Series Model | PatchTST |
| LLMs | OpenAI API, Ollama |
| LLM Frameworks | LangChain, LangGraph |
| Agentic AI | CrewAI |
| Tool Integration | Model Context Protocol (MCP) |
| RAG | Qdrant, Sentence Transformers |
| AI Evaluation | DeepEval |
| LLM Observability | Langfuse |
| Frontend | React, TypeScript, CSS3, Tailwind CSS, Vite, Recharts |
| Monitoring | Prometheus, Grafana |
| Containerisation | Docker, Docker Compose |
| Orchestration | Kubernetes |
| CI/CD | GitHub Actions |
| Cloud | AWS – deployment planned |

---

## Machine Learning Dataset

**Server Machine Dataset (SMD)**

The project uses the Server Machine Dataset from the OmniAnomaly research repository.

Dataset components:
- Training data
- Testing data
- Test labels
- Interpretation labels

The implementation supports machine-specific anomaly detection across 28 machine datasets.

## Model Evaluation

PatchTST was evaluated against Isolation Forest on SMD Machine 1-1.

| Evaluation Metric | PatchTST | Isolation Forest |
|---|---:|---:|
| F1 Score | 0.5952 | 0.3440 |
| ROC-AUC | 0.9301 | 0.7653 |

PatchTST achieved better results on this evaluated machine.

**Important limitation:** These results are specific to Machine 1-1. Cross-machine generalisation was limited, so these results should not be interpreted as proof of better performance across all machines.

### POT Evaluation

- Best macro point F1: 0.2154 at q = 0.005.
- Best macro event F1: 0.6476 at q = 0.001.

---

## LLM Evaluation

The project uses DeepEval and Ollama for evaluating generated investigation outputs.

| Metric | Result |
|---|---:|
| Faithfulness | 1.00 |
| RCA Evidence Quality | 0.90 |
| Completeness | 1.00 |
| Traceability | 0.75 |
| Uncertainty | 1.00 |
| Deterministic RCA checks | 6/6 passed |

Evaluation limitations:
- Evaluation was performed on one sample.
- Answer Relevancy and GEval timed out.
- OpenAI evaluation encountered an HTTP 429 error due to API credits.

Refer to `PHASE_6_EVALUATION_REPORT.md` for further details.

---

## Project Structure

```text
ai-sre-platform/
│
├── backend/
│   ├── main.py
│   ├── rca.py
│   ├── investigation_graph.py
│   ├── llm_rca.py
│   ├── rag.py
│   └── ...
│
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── services/
│   │   └── App.tsx
│   ├── Dockerfile
│   ├── nginx.conf
│   └── package.json
│
├── ml/
│
├── phase4/
│   ├── crew_orchestrator.py
│   ├── mcp_server.py
│   └── ...
│
├── evaluation/
│
├── monitoring/
│   └── prometheus/
│
├── k8s/
│   ├── backend-deployment.yaml
│   ├── backend-service.yaml
│   ├── frontend-deployment.yaml
│   ├── frontend-service.yaml
│   └── configmap.yaml
│
├── tests/
│
├── data/
│
├── scripts/
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── requirements-prod.txt
├── .env.example
├── .github/
│   └── workflows/
│       └── ci.yml
│
└── PHASE_6_EVALUATION_REPORT.md
```

*The structure above highlights major project components; some files and directories are omitted for readability.*

---

## Getting Started

### Prerequisites

- macOS, Linux, or Windows with WSL.
- Python 3.13.
- Node.js and npm.
- Docker Desktop or Docker Engine.
- Git.

### 1. Clone the Repository

```bash
git clone https://github.com/ayishasanil444-source/ai-sre-platform.git

cd ai-sre-platform
```

### 2. Create a Python Environment

```bash
python3.13 -m venv .venv-py313
```

Activate it on macOS/Linux:

```bash
source .venv-py313/bin/activate
```

### 3. Install Python Dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements-prod.txt -r requirements.txt
```

### 4. Configure Environment Variables

Create your local environment file:

```bash
cp .env.example .env
```

Update `.env` with your own credentials and configuration.

**Never commit `.env` or publish API keys, passwords, or secret values.**

### 5. Run the Application with Docker Compose

```bash
docker compose up --build -d
```

Check running containers:

```bash
docker compose ps
```

Stop the application:

```bash
docker compose down
```

Check the actual `docker-compose.yml` configuration for service-specific ports and requirements.

### 6. Run Automated Tests

Activate the Python 3.13 environment and run:

```bash
python -m pytest --import-mode=importlib -q
```

Latest verified local result:

**72 passed, 14 warnings.**

---

## Kubernetes Deployment

The project includes Kubernetes manifests under the `k8s/` directory.

Namespace:

```bash
kubectl create namespace ai-sre
```

Apply the configuration:

```bash
kubectl apply -f k8s/
```

Check deployments and pods:

```bash
kubectl get deployments,services,pods -n ai-sre
```

For local frontend access through port forwarding:

```bash
kubectl port-forward -n ai-sre svc/ai-sre-frontend 8081:80
```

Open:

```text
http://localhost:8081
```

Check the backend through the frontend proxy:

```text
http://localhost:8081/api/health
```

**Note:** The current Kubernetes ConfigMap uses Docker Desktop networking (`host.docker.internal`) for PostgreSQL and Qdrant. Adapt the configuration and secret management before deploying to another Kubernetes environment or AWS.

---

## CI/CD

GitHub Actions workflow:

`.github/workflows/ci.yml`

The workflow is configured to:
- Run on pushes to `main`.
- Run on pull requests to `main`.
- Set up Python 3.13.
- Install application and test dependencies.
- Execute the automated test suite.

The workflow is committed, but its remote GitHub Actions execution still needs verification.

---

## Monitoring and Observability

The platform integrates:

**Prometheus**
- Backend metrics collection.
- API request metrics.
- Incident and investigation metrics.

**Grafana**
- Monitoring dashboards.
- API and incident visualisation.
- Investigation metrics.

**Langfuse**
- LLM tracing.
- Investigation observability.

**DeepEval**
- Evaluation of generated RCA outputs.

---

## Current Project Status

| Phase | Status |
|---|---|
| Phase 1 – ML Anomaly Detection and RCA | Completed |
| Phase 2 – LangGraph Investigation Workflow | Completed |
| Phase 3 – Transformers and PatchTST | Completed |
| Phase 4 – CrewAI and MCP | Completed |
| Phase 5 – React Dashboard | Completed |
| Phase 6 – LLM Evaluation | Completed with limitations |
| Phase 7 – Docker, Monitoring and Kubernetes | Implemented and locally verified |
| Phase 8 – Security and CI/CD | Local configuration completed; remote CI verification pending |
| AWS Cloud Deployment | Planned |

### Future Work

- Deploy the application to AWS.
- Configure secure cloud infrastructure and secret management.
- Verify GitHub Actions in the remote repository.
- Complete cloud deployment testing.
- Capture application and infrastructure screenshots.
- Improve evaluation coverage using additional test samples.
- Evaluate anomaly detection generalisation across machine datasets.

---

## Learning Outcomes

This project provided hands-on experience in:

- Machine learning and time-series anomaly detection.
- Deep learning and Transformer-based models.
- LLM application development.
- Agentic AI and multi-step orchestration.
- Retrieval-Augmented Generation.
- Backend API development.
- Frontend integration.
- AI evaluation and observability.
- Docker and Kubernetes.
- Automated testing and CI/CD.

---

## Author

**Ayisha S Anil**

Aspiring AI/ML Engineer | GenAI Engineer

- GitHub: [ayishasanil444-source](https://github.com/ayishasanil444-source)
- Project Repository: [AI SRE & DevOps Incident Resolution Platform](https://github.com/ayishasanil444-source/ai-sre-platform)

---

*This project is continuously evolving. Cloud deployment and additional evaluation work are planned.*
