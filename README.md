# CRM Intake Automation System

## Overview

CRM Intake Automation System is a local CRM automation project that extracts structured CRM entities from unstructured input and writes them into JSON-based CRM storage.

The system supports:
- meeting summary extraction;
- email application processing;
- document ingestion (`.pdf`, `.docx`, `.doc`);
- ticket-based human review workflow;
- duplicate detection and confidence scoring;
- reply draft generation and email sending.

Core stack:
- FastAPI backend (`server.py`)
- Web UI (`index.html`)
- Optional email worker (`email_worker.py`)
- Optional Gradio UI (`app.py`)

## Project Structure

```text
CRM Intake Automation System/
├── app.py
├── crm.py
├── document_processor.py
├── email_worker.py
├── server.py
├── index.html
├── loan_config.json
├── existing_companies.json
├── existing_contacts.json
├── previous_deals.json
├── previous_meetings.json
├── tickets.json
├── idempotency_keys.json
├── processed_emails.json
└── styles/
    ├── variables.css
    ├── base.css
    ├── components.css
    └── responsive.css
```

## What the System Can Do

### Data Extraction and CRM Sync
- Extract contacts, companies, and deals from free text.
- Normalize values (for example deal value parsing).
- Apply extracted entities into CRM JSON files.

### Ticket Workflow
- Create review tickets automatically or manually.
- Mark tickets as approved or rejected.
- Resolve duplicates before applying changes.
- Download tickets as JSON or CSV.

### Document Processing
- Accept uploads through API/UI.
- Parse text from:
  - PDF (`pypdf`)
  - DOCX (`python-docx`)
  - DOC (`textutil` on macOS)

### Email Automation
- Poll IMAP inbox for unseen emails.
- Send email content to `/extract-and-apply`.
- Avoid duplicate processing using message id persistence.

### Reply Automation
- Generate response drafts from ticket context.
- Edit draft in UI.
- Send final email via SMTP.

## Requirements

- Python 3.10+
- LLM provider key (OpenRouter or OpenAI)

Recommended packages:

```bash
pip install fastapi uvicorn pydantic openai rapidfuzz json-repair python-multipart pypdf python-docx gradio
```

## Quick Start

1. Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install fastapi uvicorn pydantic openai rapidfuzz json-repair python-multipart pypdf python-docx gradio
```

3. Set environment variables (OpenRouter example):

```bash
export OPENROUTER_API_KEY="YOUR_OPENROUTER_KEY"
export OPENAI_BASE_URL="https://openrouter.ai/api/v1"
export CRM_MODEL="openrouter/auto"
```

4. Run backend:

```bash
uvicorn server:app --host 127.0.0.1 --port 8000 --reload
```

5. Open UI:

```text
http://127.0.0.1:8000
```

## Short OpenRouter Key Setup

1. Open `https://openrouter.ai` and sign in.
2. Go to the API keys section (`https://openrouter.ai/keys`).
3. Create a new key and copy it.
4. Export it before starting the server:

```bash
export OPENROUTER_API_KEY="YOUR_OPENROUTER_KEY"
export OPENAI_BASE_URL="https://openrouter.ai/api/v1"
export CRM_MODEL="openrouter/auto"
```

If needed, add credits/billing in your OpenRouter account so requests can be processed.

## API Summary

### Service
- `GET /` — serves web interface
- `GET /health` — health check
- `GET /crm-state` — current CRM JSON state

### Extraction and Apply
- `POST /extract`
- `POST /apply`
- `POST /extract-and-apply`

### Documents
- `POST /documents/extract` (`multipart/form-data`)

### Tickets
- `POST /tickets`
- `GET /tickets`
- `DELETE /tickets/{ticket_id}`
- `GET /tickets/download?format=json|csv`
- `GET /tickets/{ticket_id}/download?format=json|csv`
- `POST /tickets/{ticket_id}/approve`
- `POST /tickets/{ticket_id}/reject`
- `POST /tickets/{ticket_id}/resolve-duplicates`
- `POST /tickets/{ticket_id}/apply`
- `POST /tickets/{ticket_id}/generate-reply`
- `POST /tickets/{ticket_id}/send-reply`

## Email Worker

Run:

```bash
python email_worker.py
```

Worker behavior:
- reads IMAP config from `loan_config.json`;
- fetches unseen emails;
- submits parsed content to backend;
- stores processed ids in `processed_emails.json`.

## Configuration (`loan_config.json`)

Minimal config example:

```json
{
  "source": "email",
  "dry_run": false,
  "poll_interval_seconds": 60,
  "imap": {
    "host": "imap.gmail.com",
    "port": 993,
    "username": "",
    "password": "",
    "mailbox": "INBOX"
  },
  "api": {
    "extract_apply_url": "http://localhost:8000/extract-and-apply"
  }
}
```

For reply sending, add `smtp` settings as well.

## Troubleshooting

### `Form data requires "python-multipart" to be installed`

```bash
python -m pip install python-multipart
```

### Missing import errors (`pypdf`, `docx`, `gradio`)

```bash
python -m pip install pypdf python-docx gradio
```

### LLM auth error
- Verify `OPENROUTER_API_KEY` or `OPENAI_API_KEY` is exported in the same terminal session where `uvicorn` runs.

### Worker cannot process emails
- Verify IMAP credentials.
- Check `processed_emails.json` for already handled message ids.

## Security Notes

- Never commit API keys, email passwords, or SMTP secrets.
- Prefer app passwords for email providers.
- Restrict CORS before production deployment.

