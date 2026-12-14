# Low-Resource Neural Machine Translation for Bikol Dialect Variants

## Project Description

This project develops a neural machine translation system for low-resource Bikol dialect variants using the NLLB-200 multilingual model and LoRA fine-tuning.

The system focuses on translating environmental issue-related conversations between English, Viracnon, and Caramoranon.

## Project Objectives

1. Develop a cleaned and aligned multilingual parallel corpus.
2. Apply preprocessing and remove duplicate records.
3. Divide the dataset into 70% training, 15% validation, and 15% testing.
4. Fine-tune the NLLB-200 model using LoRA.
5. Evaluate translation performance using BLEU, chrF++, and TER.
6. Develop a translation API using FastAPI.
7. Provide a web interface for users.

## Supported Languages

- English
- Viracnon
- Caramoranon

## Technologies Used

- Python
- Google Colab
- NLLB-200
- Hugging Face Transformers
- PEFT / LoRA
- PyTorch
- FastAPI
- HTML, CSS, and JavaScript

## Project Methodology

1. Data Collection
2. Data Cleaning and Preprocessing
3. Dataset Splitting (70/15/15)
4. Model Selection using NLLB-200
5. LoRA Fine-Tuning
6. Model Evaluation
7. API Development
8. Web Interface Development

## Evaluation Metrics

- BLEU Score
- chrF++ Score
- Translation Edit Rate (TER)
- Inference Latency
- Linguistic Error Analysis

## Repository Contents

The complete repository should contain:

- `Ruelo_Zuniga (2).ipynb` – Complete project notebook
- `README.md` – Project documentation
- `train.py` – Model training script
- `main.py` – FastAPI application
- `data/` – Cleaned parallel corpus and dataset splits
- `results/` – Evaluation tables and latency results
- `requirements.txt` – Project dependencies
- `app/` – Web application files
- LoRA adapter – Fine-tuned model weights or a link to the hosted adapter

## How to Run

### Google Colab

1. Open the project notebook.
2. Select a GPU runtime if available.
3. Install the required dependencies.
4. Upload or connect the prepared dataset.
5. Run the notebook cells in the correct order.
6. Complete model training and evaluation.

### API and Web Application

After preparing the project files and dependencies:

1. Install the required packages.
2. Start the FastAPI application using Uvicorn.
3. Open the web interface.
4. Enter a sentence and select the source and target languages.
5. View the translated result.

## Project Authors

Ruelo and Zuniga

## Project Purpose

This project aims to support the preservation and accessibility of local Bikol dialect variants through machine translation technology.
