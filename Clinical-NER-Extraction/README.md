# Clinical NER Extraction

> An end-to-end NLP application that extracts structured medical information from unstructured clinical documents using a pretrained biomedical NER model, document extraction utilities, post-processing, and a Flask web interface.

## Overview

Clinical notes and reports contain valuable information such as symptoms, diseases, procedures, laboratory values, medications, and medical history, but this information is usually stored as free text.

This project automates the extraction workflow:

**Clinical Document → Text Extraction → Preprocessing → Medical NER → Post-processing → Structured JSON → Flask Web App**

The application supports **PDF, DOCX, and TXT** clinical documents.

---

## Key Features

- 🧠 Biomedical Named Entity Recognition
- 📄 PDF text extraction with `pdfplumber`
- 📝 DOCX text extraction with `python-docx`
- 📃 TXT document processing
- 🧹 Clinical text preprocessing
- 🔎 Medical entity extraction
- 🧩 Entity post-processing and cleanup
- 🗂️ Structured JSON-style output
- 🌐 Flask web interface
- 🐳 Docker containerization
- 📓 Reproducible development notebooks
- 🔒 Raw clinical dataset excluded from the public repository

---

## Pipeline

```text
Clinical Document
       |
       v
Document Text Extraction
       |
       v
Text Preprocessing
       |
       v
Biomedical NER Model
       |
       v
Entity Post-processing
       |
       v
JSON Formatting
       |
       v
Flask Web Application
```

---

## Medical Entity Categories

The pipeline works with clinical entity categories such as:

| Category | Example |
|---|---|
| `Age` | 28-year-old |
| `Sex` | man |
| `History` | previously healthy |
| `Clinical_event` | presented |
| `Sign_symptom` | palpitations |
| `Duration` | 6-week |
| `Frequency` | 2–3 times per week |
| `Disease_disorder` | Ebstein's anomaly |
| `Biological_structure` | right ventricle |
| `Diagnostic_procedure` | echocardiography |
| `Therapeutic_procedure` | ablation |
| `Lab_value` | 120/80 mm Hg |
| `Medication` | aspirin |
| `Dosage` | 75 mg |
| `Coreference` | symptoms |

The exact entities returned depend on the input document and model predictions.

---

## Example

### Input

```text
A 28-year-old previously healthy man presented
with a 6-week history of palpitations.
```

### Extracted Information

```text
Age:
    28-year-old

History:
    previously healthy

Sex:
    man

Clinical_event:
    presented

Duration:
    6-week

Sign_symptom:
    palpitations
```

The extracted entities are subsequently cleaned, grouped, and formatted into a structured representation for display.

---

## Project Structure

```text
clinical-ner-extraction/
│
├── app/
│   ├── app.py
│   └── templates/
│       ├── index.html
│       └── result.html
│
├── data/
│   ├── raw/
│   │   └── MACCROBAT2018/
│   └── processed/
│
├── models/
│
├── notebooks/
│   ├── 01_Project_Setup.ipynb
│   ├── 02_Medical_NER.ipynb
│   └── 03_PDF_Reader.ipynb
│
├── src/
│   ├── __init__.py
│   ├── brat_parser.py
│   ├── config.py
│   ├── dataset_loader.py
│   ├── docx_reader.py
│   ├── json_formatter.py
│   ├── medical_ner.py
│   ├── pdf_reader.py
│   ├── post_processing.py
│   └── preprocessing.py
│
├── .gitignore
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## Technology Stack

### Programming
- Python

### NLP / Machine Learning
- Hugging Face Transformers
- Tokenizers
- spaCy
- scikit-learn
- NumPy
- pandas

### Document Processing
- pdfplumber
- python-docx

### Web
- Flask
- HTML

### Deployment
- Docker

### Development
- Anaconda
- Spyder
- Jupyter Notebook

---

## Dataset

The project was developed using the **MACCROBAT2018** clinical NER dataset containing clinical text and BRAT-style annotation files.

The local dataset contains:

- 200 `.txt` files
- 200 `.ann` files
- 400 files in total

Dataset layout:

```text
data/
└── raw/
    └── MACCROBAT2018/
        ├── *.txt
        └── *.ann
```

### Data Privacy

The raw clinical dataset is **not included in the public GitHub repository**.

It is excluded using `.gitignore` to avoid publishing clinical source data.

---

## Running Locally

### 1. Clone the repository

```bash
git clone https://github.com/akshaygund144/clinical-ner-extraction.git
cd clinical-ner-extraction
```

### 2. Create the Conda environment

```bash
conda create -n clinical_ner python=3.10
conda activate clinical_ner
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the Flask application

```bash
python app/app.py
```

### 5. Open the application

Go to:

```text
http://127.0.0.1:5000
```

Upload a supported clinical document and view the extracted medical information.

---

## Docker Deployment

The application can also be run as a Docker container.

### Build the image

Run from the project root:

```bash
docker build -t clinical-ner .
```

### Start the container

```bash
docker run -d -p 5000:5000 --name clinical-ner-app clinical-ner
```

### Verify the container

```bash
docker ps
```

Expected port mapping:

```text
0.0.0.0:5000 -> 5000/tcp
```

Then open:

```text
http://127.0.0.1:5000
```

### Stop the container

```bash
docker stop clinical-ner-app
```

### Remove the container

```bash
docker rm clinical-ner-app
```

---

## Notebooks

The repository contains notebooks documenting the development process.

### `01_Project_Setup.ipynb`

Initial project setup and data exploration.

### `02_Medical_NER.ipynb`

Medical NER development and entity extraction experiments.

### `03_PDF_Reader.ipynb`

PDF text extraction and integration with the processing pipeline.

---

## Application Workflow

The Flask application follows this flow:

1. User uploads a clinical document.
2. The application identifies the document type.
3. Text is extracted from the document.
4. Text is cleaned and preprocessed.
5. The medical NER model identifies entities.
6. Entities are post-processed.
7. Results are formatted into structured categories.
8. Extracted medical information is displayed in the web interface.

---

## Screenshots

Screenshots demonstrating the project will be added to this section.

Planned screenshots:

- Project structure
- Medical NER extraction
- Flask application
- Clinical document upload
- Extracted medical information
- Docker container execution
- Final NER results

---

## Limitations

- NER predictions depend on the underlying pretrained model.
- Some medical terms may be classified incorrectly.
- Tokenization can produce fragmented entities.
- Medical abbreviations and unusual formatting can affect extraction.
- Entity extraction quality depends on the input document.
- The current implementation is intended as a portfolio, research, and demonstration project.
- It is not a clinical decision-support system.
- Raw clinical data is not distributed with the repository.

---

## Future Improvements

Potential improvements include:

- Fine-tuning a biomedical transformer on domain-specific annotations
- Improving entity boundary detection
- Better handling of clinical abbreviations
- Improved fragmented-token post-processing
- Confidence-score filtering
- Medical entity normalization
- Mapping entities to medical ontologies
- Automated unit and integration testing
- REST API support
- CI/CD integration
- Cloud deployment
- Database persistence
- Improved entity visualization
- Production-grade monitoring and logging

---

## Disclaimer

This project is intended for **educational, research, portfolio, and demonstration purposes**.

The extracted information should **not** be considered medical advice or used as a substitute for professional clinical judgment.

---

⭐ If you find this project useful, consider starring the repository.
