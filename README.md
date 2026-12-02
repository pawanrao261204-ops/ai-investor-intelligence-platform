# AI-Powered Investor Intelligence Platform
<img width="1905" height="887" alt="Screenshot 2026-09-06 164826" src="https://github.com/user-attachments/assets/d89229fd-861d-47e2-ad88-561d8124d897" />
<img width="1907" height="892" alt="Screenshot 2026-09-06 164952" src="https://github.com/user-attachments/assets/4a377622-0da3-447e-b6e5-5f107ca042f2" />

This repository contains the Python backend for an AI-powered Investor Intelligence Platform, including document ingestion, semantic search, and KPI extraction.

**Originally built on Azure (Azure OpenAI, Azure AI Search, Azure PostgreSQL), this project has been migrated to run fully locally** using [Ollama](https://ollama.com) (LLM + embeddings), [ChromaDB](https://www.trychroma.com/) (vector store), and local PostgreSQL — enabling offline development and testing with zero cloud costs.

## Prerequisites
* Python 3.12+
* UV Package Manager
* [Ollama](https://ollama.com/download) (for local LLM + embeddings)
* PostgreSQL (local install or Docker)

## Setup

### 1. Install UV
#### Windows
```bash
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```
#### macOS/Linux
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```
Verify installation:
```bash
uv --version
```
---
### 2. Create Virtual Environment
```bash
uv venv
```
---
### 3. Activate Virtual Environment
#### Windows
```bash
.venv\Scripts\activate
```
#### macOS/Linux
```bash
source .venv/bin/activate
```
---
### 4. Install Dependencies
```bash
uv pip install -r requirements.txt
uv pip install langchain-ollama chromadb ollama psycopg2-binary
```
---
### 5. Install and Configure Ollama
Download and install Ollama from [ollama.com](https://ollama.com/download), then pull the required models:
```bash
ollama pull nomic-embed-text
ollama pull phi3
```
---
### 6. Set Up PostgreSQL
Install PostgreSQL locally (or run via Docker) and create a database:
```sql
CREATE DATABASE investor;
```
---
### 7. Configure Environment Variables
Create a `.env` file with the following:
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_USER=postgres
POSTGRES_PASSWORD=<your_password>
POSTGRES_DATABASE=investor
POSTGRES_SSLMODE=disable

---
### 8. Run the Application
```bash
python app.py
```
The dashboard will be available at `http://localhost:8000`.
---
## Project Features
* Annual Report Upload & Processing
* KPI Extraction using a local LLM (Ollama)
* Local Vector Search via ChromaDB
* Semantic Search & Retrieval
* RAG-based Chatbot
* PostgreSQL KPI Storage
* Investor Insights Dashboard
* Production-Grade Modular Architecture
---
## Technology Stack
### Backend
* FastAPI
* Python 3.12

### AI Services
* Ollama (local LLM inference + embeddings)
* ChromaDB (local vector store)

### Database
* PostgreSQL (local)

### Package Management
* UV
---
## Notes
* Ensure Ollama is running locally (`ollama serve`) before starting the application.
* Verify PostgreSQL is running and accessible on the configured host/port.
* Store secrets in environment variables and never commit `.env` files to source control.
* This is a local development setup; for production deployment, consider containerizing Ollama and PostgreSQL alongside the application.

