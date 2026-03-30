# REFLEXTION3D

**REFLEXTION3D** is a proof-of-concept (PoC) framework for the semantic and computational processing of 3D point clouds in architectural surveying.

The project implements a **Human-in-the-Loop paradigm**, integrating Large Language Models (LLMs) with deterministic processing pipelines to bridge the gap between natural language queries and executable workflows in point cloud analysis.
This repository accompanies the scientific contribution:

**“Reflexion3D: a Human-in-the-Loop Semantic Framework for Computational Processing of Point Clouds”**
Valeria Cera (Università degli Studi di Napoli Federico II)
Riccardo Tavolare (Politecnico di Bari)

---
## Conceptual Framework
REFLEXTION3D is structured around a multi-layer architecture:

* **Language Layer**
  Natural language understanding via local LLM (Ollama)

* **Knowledge Layer**
  Domain ontology of workflows defined in YAML 

* **Execution Layer**
  Deterministic CLI generation and execution through CloudCompare

* **Optimization Layer**
  Iterative parameter refinement using Reflexion-based reasoning loops

* **Normative Layer**
  Automated evaluation of results against sector standards

This architecture enables reproducible, interpretable, and semantically-driven processing of 3D survey data.

---
## System Architecture

The system is implemented as a modular Python pipeline:

* **Intent Parsing**
  LLM-based classification and parameter extraction

* **Workflow Definition & Validation**
  YAML-driven ontology and parameter validation

* **CLI Builder**
  Deterministic translation into CloudCompare commands

* **Execution Engine**
  Subprocess-based execution with logging and output tracking

* **Optimization Module**
  Reflexion-based iterative parameter tuning

* **Evaluation Module**
  Scientific interpretation of results against norms

* **Report Generator**
  Automatic generation of structured technical reports

* **Main Application Interface**
  Interactive pipeline orchestration (Gradio UI)

---
## Configuration

System configuration is defined in:

* CloudCompare executable path
* Output directory
* LLM model and endpoint (Ollama)

---
## Requirements

* Python 3.10+
* CloudCompare (CLI accessible)
* Ollama (local LLM runtime)

Python dependencies:
* pydantic
* gradio
* plotly
* python-docx
* numpy
* laspy
* pyransac3d (optional)
* scikit-learn (optional)

---
## Usage

1. Configure paths in `config.yaml`
2. Launch the application:

```bash
python app.py
```

3. Access the interface at:

```
http://localhost:7860
```

4. Submit a natural language query (Italian or English), for example:

```
Extract vertical walls from the point cloud and remove noise
```

---
## Limitations

* Proof-of-concept stage
* Dependent on CloudCompare CLI capabilities
* Performance tied to LLM quality and prompt design
* Limited generalization beyond defined workflow ontology

---
## License

This project is released for research and academic purposes.
For reuse or extension, please cite the associated publication: 
Reflexion3D: a Human-in-the-Loop Semantic Framework for Computational Processing of Point Clouds 

---

## Authors

Valeria Cera (Università degli Studi di Napoli Federico II)

Riccardo Tavolare (Politecnico di Bari)
