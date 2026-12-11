# Multimodal Document Summarization Using Large Language Models

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini-2.5%20Pro-4285F4)
![PaddleOCR](https://img.shields.io/badge/PaddleOCR-Document%20AI-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-green)

**Academic Research Project | National Economics University**

**Author:** Doan Thi Kim Ngan

**Research Areas:** Applied AI, Multimodal AI, Natural Language Processing, Document Intelligence, Large Language Models

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1rZqaFRhmg-LDrqrqmliC-hQXgMZzc99c?usp=sharing)

## 1. Project Overview

This project investigates and develops an intelligent document summarization system that integrates deep document parsing with large language models to process complex multimodal documents.

Traditional text-based summarization approaches often overlook important information embedded in tables, figures, mathematical equations, and document layouts. This project addresses these limitations by combining PaddleOCR, hybrid chunking, and Gemini 2.5 Pro within an end-to-end document processing pipeline.

The proposed system transforms heterogeneous document components into structured representations before generating abstractive summaries with customizable output languages and summarization ratios.

### Key Features

- Layout-aware document analysis and optical character recognition.
- Structured extraction of text, tables, figures, and mathematical equations.
- Table conversion into Markdown representations.
- Mathematical formula recognition and LaTeX conversion.
- Image extraction and contextual placeholder integration.
- Hybrid chunking for long-document processing.
- LLM-powered Map-Reduce summarization.
- Customizable English and Vietnamese summaries.
- Interactive document summarization interface using Streamlit.
- Quantitative evaluation of summarization quality and processing throughput.

## 2. Research Objectives

The primary objective is to investigate the effectiveness of integrating structured multimodal document representations with large language models for document summarization.

The specific research objectives are to:

- Design an end-to-end multimodal document processing pipeline.
- Preserve structural and contextual information during document extraction.
- Investigate hybrid chunking strategies for long-document summarization.
- Integrate Gemini 2.5 Pro for abstractive summarization.
- Compare text-only and multimodal processing configurations.
- Evaluate summarization quality and computational performance.
- Develop an interactive prototype supporting customizable summarization.

## 3. System Architecture

The proposed architecture integrates document understanding, information extraction, contextual representation, and LLM-based summarization.

```mermaid
flowchart TD
    A[Input Documents] --> B[Document Classification and Preprocessing]
    B --> C[PaddleOCR Layout Analysis]
    C --> D[Text Extraction]
    C --> E[Table Extraction]
    C --> F[Figure Extraction]
    C --> G[Formula Recognition]
    E --> H[Markdown Tables]
    F --> I[Image Placeholders]
    G --> J[LaTeX Equations]
    D --> K[Multimodal Content Integration]
    H --> K
    I --> K
    J --> K
    K --> L[Hybrid Chunking]
    L --> M[Gemini 2.5 Pro]
    M --> N[Map-Reduce Summarization]
    N --> O[Post-processing]
    O --> P[Streamlit Interface]
    O --> Q[Performance Evaluation]
```

### Document Processing Pipeline

| Stage | Component | Description |
|---|---|---|
| 1 | Document Input | Accept and preprocess source documents. |
| 2 | Layout Analysis | Identify document structures using PaddleOCR and PP-Structure. |
| 3 | Multimodal Extraction | Extract text, tables, figures, and mathematical formulas. |
| 4 | Content Integration | Combine text, Markdown tables, LaTeX equations, and image placeholders. |
| 5 | LLM Summarization | Apply hybrid chunking and Map-Reduce summarization using Gemini 2.5 Pro. |
| 6 | Output Processing | Generate customizable summaries and present results through Streamlit. |

## 4. Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Large Language Model | Google Gemini 2.5 Pro |
| Document Intelligence | PaddleOCR, PP-Structure, PP-StructureV3 |
| Table Recognition | SLANet |
| Formula Recognition | PP-FormulaNet_plus |
| Document Processing | PyMuPDF, Pillow |
| Text Processing | Hybrid Chunking, RecursiveCharacterTextSplitter |
| Summarization Strategy | Abstractive Summarization, Map-Reduce |
| LLM Integration | Google GenAI SDK |
| User Interface | Streamlit |
| Evaluation Metrics | METEOR, ROUGE-L, BERTScore-F1 |
| Research Dataset | OmniDocBench |
| Experimental Environment | Google Colab |

## 5. Research Methodology

### 5.1 Dataset

The experiments use document samples selected from **OmniDocBench**, a benchmark designed to evaluate document parsing across diverse document types and layouts.

The dataset provides challenging document structures containing:

- Text paragraphs and headings.
- Structured tables.
- Mathematical equations.
- Figures and illustrations.
- Complex document layouts.

Selected samples are processed through different system configurations to investigate summarization quality and processing efficiency.

### 5.2 Multimodal Document Parsing

PaddleOCR is used to identify document layout components and extract structured information.

The extracted components are transformed into representations suitable for LLM processing:

| Document Component | Representation |
|---|---|
| Text | Structured text |
| Tables | Markdown |
| Mathematical equations | LaTeX |
| Figures | Extracted images and contextual placeholders |
| Document layout | Reading-order-aware content |

This approach aims to reduce structural information loss during document preprocessing.

### 5.3 Hybrid Chunking

Long documents are divided into smaller segments using a combination of recursive text splitting and token-based segmentation.

The enhanced configurations use:

- Chunk size: 1,000 tokens.
- Chunk overlap: 80 tokens.
- Sentence and paragraph boundary awareness.
- Preservation of multimodal content markers.

### 5.4 LLM-Based Summarization

Gemini 2.5 Pro generates abstractive summaries from the processed document content.

The Map-Reduce strategy consists of two main stages:

- **Map:** Generate intermediate summaries for individual document chunks.
- **Reduce:** Consolidate intermediate summaries into a coherent final summary.

The system supports customizable output languages and summarization ratios.

### 5.5 Experimental Design

Three experimental configurations were evaluated to compare different document representations and processing strategies.

| Configuration | Scenario 1 | Scenario 2 | Scenario 3 |
|---|---|---|---|
| Document Parser | PaddleOCR | PaddleOCR | PaddleOCR |
| Text | Yes | Yes | Yes |
| Image Placeholders | No | Yes | Yes |
| Markdown Tables | No | No | Yes |
| LaTeX Equations | No | No | Yes |
| Chunk Size | 1,000 | 1,000 | 1,000 |
| Chunk Overlap | 0 | 80 | 80 |
| LLM | Gemini 2.5 Pro | Gemini 2.5 Pro | Gemini 2.5 Pro |
| Reasoning Configuration | Standard | Standard | Enhanced |
| Summary Ratio | 20% | 20% | 20% |
| Output Language | English | English | English |

**Scenario 1 — Text-Only Baseline**

Evaluates summarization using extracted text without multimodal representations or chunk overlap.

**Scenario 2 — Image-Aware Configuration**

Introduces contextual image placeholders and hybrid chunking to improve document context preservation.

**Scenario 3 — Full Multimodal Configuration**

Integrates text, Markdown tables, LaTeX equations, image placeholders, hybrid chunking, and an enhanced reasoning configuration.

## 6. Experimental Results

### 6.1 Summarization Quality

The system was evaluated using three complementary metrics:

- **METEOR:** Measures alignment between generated and reference summaries.
- **ROUGE-L:** Evaluates sequence-level overlap with reference summaries.
- **BERTScore-F1:** Measures contextual semantic similarity.

| Configuration | METEOR | ROUGE-L | BERTScore-F1 |
|---|---:|---:|---:|
| Scenario 1 — Text-Only | 21.4 | 20.8 | 82.26 |
| Scenario 2 — Image-Aware | 22.6 | 20.6 | 82.67 |
| **Scenario 3 — Full Multimodal** | **23.2** | **22.4** | **83.46** |

Higher values indicate better performance. Scores are presented using the scale reported in the research report.

### 6.2 Processing Performance

| Configuration | Throughput (pages/second) |
|---|---:|
| Scenario 1 | 0.0287 |
| Scenario 2 | 0.0389 |
| **Scenario 3** | **0.0394** |

### 6.3 Key Findings

Compared with the text-only baseline, the full multimodal configuration achieved:

- **8.41%** relative improvement in METEOR.
- **7.69%** relative improvement in ROUGE-L.
- **1.46%** relative improvement in BERTScore-F1.
- **37.28%** relative improvement in measured processing throughput.

Scenario 3 achieved the highest reported performance across all four evaluation metrics within the experimental setting.

These findings suggest that integrating structured multimodal representations with improved chunking and reasoning configurations can enhance document summarization performance.

However, because multiple configuration parameters were changed simultaneously, the experiments do not isolate the individual contribution of each component.

The reported results are based on selected OmniDocBench samples and should not be interpreted as full-benchmark performance or state-of-the-art results.

## 7. Application Interface

The Streamlit prototype provides an interactive interface for document summarization.

### User Workflow

1. Upload source documents.
2. Select the desired output language.
3. Configure the summarization ratio.
4. Execute the document processing pipeline.
5. Review the generated summary.
6. Download the summarization results.

The interface demonstrates the practical integration of document intelligence and large language models into a user-facing AI application.

## 8. How to Run on Google Colab

### Step 1 — Open the Notebook

Access the project notebook:

[Open Multimodal Document Summarization Notebook](https://colab.research.google.com/drive/1rZqaFRhmg-LDrqrqmliC-hQXgMZzc99c?usp=sharing)

### Step 2 — Configure the Runtime

Open the notebook in Google Colab and select an appropriate runtime.

A GPU runtime may be used to accelerate supported document processing operations.

### Step 3 — Install Dependencies

Execute the dependency installation cells provided in the notebook.

The main dependencies include PaddleOCR, PyMuPDF, Pillow, Google GenAI, and the evaluation libraries used in the experiments.

### Step 4 — Configure Gemini API Access

Obtain a Gemini API key from [Google AI Studio](https://aistudio.google.com/).

Store the API key securely using Google Colab Secrets or the credential configuration mechanism supported by the notebook.

Never commit API keys or other credentials to a public repository.

### Step 5 — Prepare Input Data

Upload a sample document or prepare the experimental dataset according to the notebook instructions.

### Step 6 — Execute the Pipeline

Run the notebook cells sequentially to perform:

- Document preprocessing.
- Layout analysis.
- Multimodal content extraction.
- Hybrid chunking.
- LLM-based summarization.
- Performance evaluation.

### Step 7 — Review Results

Inspect the generated summaries and evaluation outputs.

API availability, model access, usage quotas, and dependency versions may affect reproducibility.

## 9. Research Report

**Original Vietnamese Title:**

Nghiên cứu hệ thống tóm tắt tài liệu đa phương thức sử dụng mô hình ngôn ngữ lớn.

**English Title:**

Research on Multimodal Document Summarization Systems Using Large Language Models.

The complete academic report provides detailed documentation of:

- Research motivation and objectives.
- Literature review and theoretical foundations.
- Document intelligence and OCR techniques.
- Proposed system architecture.
- Hybrid chunking and summarization methodology.
- Experimental design and quantitative evaluation.
- Application interface.
- Research limitations and future development.

[Read the Full Research Report (PDF)](./Multimodal_AI_Research_Report.pdf)

## 10. Limitations

The current system is an academic research prototype and has several limitations:

- Dependence on external Gemini API availability and usage quotas.
- Processing latency and API costs for large-scale document workloads.
- Limited recognition accuracy for highly complex mathematical formulas.
- Challenges in processing handwritten documents and irregular table structures.
- Evaluation conducted on selected benchmark samples.
- Multiple experimental variables changed simultaneously.
- Image placeholders do not independently demonstrate semantic understanding of visual content.
- Limited production-level scalability and deployment validation.

The system integrates pretrained models rather than training a new foundation model from scratch.

## 11. Future Work

Potential research and engineering improvements include:

- Expanding evaluation to larger and more diverse document datasets.
- Conducting controlled ablation studies.
- Improving mathematical formula and complex table recognition.
- Introducing image captioning and deeper visual reasoning.
- Implementing caching and optimized request scheduling.
- Exploring locally deployed open-source language models.
- Evaluating factual consistency and hallucination risks.
- Improving inference efficiency and deployment scalability.

## 12. Author Contributions

**Doan Thi Kim Ngan**

National Economics University — Information Technology and Digital Transformation

Academic project activities include:

- Literature review on multimodal document understanding and LLM-based summarization.
- Research methodology and system architecture design.
- Integration of OCR, structured document parsing, and LLM components.
- Design of hybrid chunking and summarization configurations.
- Experimental comparison of three document processing scenarios.
- Quantitative evaluation and interpretation of experimental results.
- Development of a Streamlit research prototype.
- Technical documentation and academic research reporting.

## 13. Acknowledgements

This project builds upon existing research, pretrained models, datasets, and open-source technologies, including:

- PaddleOCR
- Google Gemini
- OmniDocBench
- Streamlit
- PyMuPDF

The project is intended for academic research, educational purposes, and applied AI portfolio demonstration.

## 14. Project Status

**Status:** Academic Research Prototype

**Focus:** Multimodal AI, Document Intelligence, LLM Integration, Applied AI Engineering, and Experimental Evaluation.

---

Developed as an academic research project by **Doan Thi Kim Ngan — National Economics University, Vietnam.**
