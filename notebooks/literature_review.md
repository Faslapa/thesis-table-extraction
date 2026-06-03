# Literature Review — Thesis: Intelligent Table Extraction Pipeline

## 1. Problem Area
PDF table extraction is a well-studied problem but existing solutions have two gaps:
- Extraction tools make errors but no system classifies what type of error occurred
- LLM correction is applied to all tables regardless of whether correction is needed

## 2. Table Extraction Tools

### 2.1 Rule-Based Extraction
- **Camelot** (Sharma, 2019): Detects tables using PDF line structures. Two modes: lattice (bordered tables) and stream (borderless). Known limitation: fails on image-based PDFs and merged cells.
- **pdfplumber** (Singer-Vine, 2020): Extracts tables based on character positioning. Better on borderless tables but struggles with multi-row headers.

### 2.2 Key Finding
No existing tool produces clean output on all PDF types. Errors are inevitable — the question is what to do about them.

## 3. Table Structure Recognition

### 3.1 Deep Learning Approaches
- **PubTables-1M** (Smock et al., 2021): Large-scale dataset for table detection and structure recognition. Shows that even state-of-the-art models achieve only ~90% accuracy on complex tables.
- **TableFormer** (Nassar et al., 2022): Transformer-based model for table structure recognition. Strong on scientific documents but requires training data.

### 3.2 Key Finding
Deep learning approaches require large labeled datasets and GPU resources. Not practical for a pipeline that needs to run on arbitrary PDFs without retraining.

## 4. LLM-Based Document Processing

### 4.1 Layout-Aware Models
- **LayoutLM** (Xu et al., 2020): Combines text and layout information for document understanding. Strong performance but requires fine-tuning on domain-specific data.
- **TAPAS** (Herzig et al., 2020): BERT-based model for table question answering. Shows LLMs can reason over tabular data effectively.

### 4.2 GPT-4 for Structured Data
Recent work shows GPT-4 can fix structured data errors when given precise instructions. Key insight: prompt specificity directly affects correction quality.

### 4.3 Key Finding
Existing LLM approaches send all data to the model. No work addresses selective routing based on error type.

## 5. Error Classification in Extracted Data

### 5.1 Current State
Error detection in table extraction is largely manual or post-hoc. No automated system classifies extraction errors before correction.

### 5.2 Key Finding
This is the direct gap this thesis addresses.

## 6. Research Gap — What This Thesis Contributes

| Existing Work | This Thesis |
|---|---|
| Extract tables, accept errors | Extract + classify errors automatically |
| Send all tables to LLM | Route only broken tables to LLM |
| One generic correction prompt | Three error-specific prompts |
| No cost optimization | Measurable LLM call reduction |

## 7. Key Papers Referenced
1. Smock et al. (2021) — PubTables-1M
2. Nassar et al. (2022) — TableFormer
3. Xu et al. (2020) — LayoutLM
4. Herzig et al. (2020) — TAPAS
5. Camelot documentation (2019)
6. pdfplumber documentation (2020)
