import csv
import io
import json
import logging
import re
import smtplib
import threading
from datetime import datetime, timezone
from email.message import EmailMessage
from email.utils import parseaddr
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from crm import (
    apply_actions,
    calculate_extraction_confidence,
    detect_duplicates,
    generate_freeform_text,
    load_companies,
    load_contacts,
    load_deals,
    load_meetings,
    process_meeting,
)
from document_processor import extract_text_from_document

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("crm-server")

app = FastAPI(title="Automated Data Filler Agent API")
BASE_DIR = Path(__file__).resolve().parent
TICKETS_PATH = BASE_DIR / "tickets.json"
IDEMPOTENCY_PATH = BASE_DIR / "idempotency_keys.json"
CONFIG_PATH = BASE_DIR / "loan_config.json"

FILE_LOCK = threading.Lock()
CONFIDENCE_THRESHOLD = 0.75

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/styles", StaticFiles(directory=BASE_DIR / "styles"), name="styles")


class ExtractRequest(BaseModel):
    meeting_text: str
    company_name: Optional[str] = "Unknown"
    contact_name: Optional[str] = "Unknown"


class ApplyRequest(BaseModel):
    gpt_json: Dict[str, Any]


class ExtractApplyRequest(BaseModel):
    application_text: str
    company_name: Optional[str] = "Unknown"
    contact_name: Optional[str] = "Unknown"
    source: Optional[str] = "email"
    message_id: Optional[str] = None
    idempotency_key: Optional[str] = None
    source_email: Optional[str] = None
    auto_apply: bool = False


class TicketCreateRequest(BaseModel):
    summary: Optional[str] = ""
    crm_data: Dict[str, Any]
    source: Optional[str] = "manual"
    deal_type: Optional[str] = None


class TicketReviewRequest(BaseModel):
    review_notes: Optional[str] = ""


class ResolveDuplicatesRequest(BaseModel):
    action: str  # merge | skip | create_new
    review_notes: Optional[str] = ""


class SendReplyRequest(BaseModel):
    approved_by: Optional[str] = "reviewer"
    reply_text: Optional[str] = None
    recipient_email: Optional[str] = None


class GenerateReplyRequest(BaseModel):
    instruction: Optional[str] = ""
    review_notes: Optional[str] = ""


@app.get("/")
async def root():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/health")
async def health():
    return {"status": "ok"}


def _load_json_file(path: Path, default_value):
    if not path.exists():
        return default_value
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except Exception:
        return default_value
    return payload


def _save_json_file(path: Path, payload) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def load_tickets() -> list[Dict[str, Any]]:
    payload = _load_json_file(TICKETS_PATH, [])
    return payload if isinstance(payload, list) else []


def save_tickets(tickets: list[Dict[str, Any]]) -> None:
    with FILE_LOCK:
        _save_json_file(TICKETS_PATH, tickets)


def load_idempotency_index() -> Dict[str, str]:
    payload = _load_json_file(IDEMPOTENCY_PATH, {})
    return payload if isinstance(payload, dict) else {}


def save_idempotency_index(index: Dict[str, str]) -> None:
    with FILE_LOCK:
        _save_json_file(IDEMPOTENCY_PATH, index)


def next_ticket_id(tickets: list[Dict[str, Any]]) -> str:
    max_num = 0
    for ticket in tickets:
        ticket_id = str(ticket.get("ticket_id", ""))
        if ticket_id.startswith("T-"):
            try:
                max_num = max(max_num, int(ticket_id.split("-")[1]))
            except Exception:
                pass
    return f"T-{max_num + 1:04d}"


def _first_dict_item(items: Any) -> Dict[str, Any]:
    if isinstance(items, list) and items and isinstance(items[0], dict):
        return items[0]
    return {}


def _normalize_phone(value: str) -> str:
    return re.sub(r"\D", "", str(value or ""))


def _extract_email(text: str) -> str:
    if not text:
        return ""
    _, addr = parseaddr(text)
    if "@" in addr:
        return addr.strip().lower()
    match = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text)
    return match.group(0).lower() if match else ""


def infer_deal_type(company_name: str, deal_name: str, summary_text: str) -> str:
    text = f"{deal_name} {summary_text}".lower()
    if "credit" in text:
        return "credit"
    if "loan" in text or "zaem" in text:
        return "loan"
    if "mortgage" in text:
        return "mortgage"
    if "leasing" in text or "lease" in text:
        return "leasing"
    if company_name:
        return "financing"
    return "unknown"


def build_short_summary(company_name: str, deal_type: str, timeline: str, next_steps: str) -> str:
    company = company_name or "The company"
    wants = deal_type if deal_type != "unknown" else "financing"
    sentence_1 = f"{company} requested {wants}."
    sentence_2 = f"Expected timeline: {timeline or 'not specified'}."
    sentence_3 = f"Next steps: {next_steps or 'to be confirmed'}."
    return f"{sentence_1} {sentence_2} {sentence_3}"


def normalize_ticket_shape(ticket: Dict[str, Any]) -> Dict[str, Any]:
    crm_data = ticket.get("crm_data", {}) if isinstance(ticket.get("crm_data", {}), dict) else {}
    contact = _first_dict_item(crm_data.get("contact", []))
    company = _first_dict_item(crm_data.get("company", []))
    deal = _first_dict_item(crm_data.get("deal", []))

    source_email = (
        ticket.get("source_email")
        or _extract_email(str(contact.get("email", "")))
        or _extract_email(str(ticket.get("summary", "")))
    )

    company_name = ticket.get("company_name") or company.get("name", "")
    timeline = ticket.get("timeline") or deal.get("timeline", "")
    next_steps = ticket.get("next_steps") or deal.get("next_steps", "")
    deal_type = ticket.get("deal_type") or infer_deal_type(
        company_name,
        str(deal.get("name", "")),
        str(ticket.get("summary", "")),
    )

    summary = build_short_summary(company_name, deal_type, timeline, str(next_steps))

    confidence = ticket.get("confidence", {}) if isinstance(ticket.get("confidence"), dict) else {}
    duplicates = ticket.get("duplicates", {}) if isinstance(ticket.get("duplicates"), dict) else {"companies": [], "contacts": []}

    normalized = {
        "ticket_id": ticket.get("ticket_id", ""),
        "created_at": ticket.get("created_at", ""),
        "source": ticket.get("source", "manual"),
        "source_email": source_email,
        "idempotency_key": ticket.get("idempotency_key"),
        "status": ticket.get("status", "pending_review"),
        "summary": summary,
        "raw_summary": ticket.get("raw_summary") or ticket.get("summary", ""),
        "company_name": company_name,
        "timeline": timeline,
        "next_steps": next_steps,
        "deal_type": deal_type,
        "confidence": {
            "overall": float(confidence.get("overall", 0.0) or 0.0),
            "contacts": float(confidence.get("contacts", 0.0) or 0.0),
            "companies": float(confidence.get("companies", 0.0) or 0.0),
            "deals": float(confidence.get("deals", 0.0) or 0.0),
        },
        "duplicates": {
            "companies": duplicates.get("companies", []),
            "contacts": duplicates.get("contacts", []),
        },
        "review_notes": ticket.get("review_notes", ""),
        "reply_draft": ticket.get("reply_draft", ""),
        "reply_status": ticket.get("reply_status", "not_generated"),
        "sent_at": ticket.get("sent_at"),
        "sent_by": ticket.get("sent_by"),
        "delivery_status": ticket.get("delivery_status"),
        "resolved_duplicates": ticket.get("resolved_duplicates", ""),
        "crm_data": {
            "contact": crm_data.get("contact", []),
            "company": crm_data.get("company", []),
            "deal": crm_data.get("deal", []),
            "ticket": {
                "ticket_id": ticket.get("ticket_id", ""),
                "created_at": ticket.get("created_at", ""),
                "source": ticket.get("source", "manual"),
                "summary": summary,
                "company_name": company_name,
                "timeline": timeline,
                "next_steps": next_steps,
                "deal_type": deal_type,
                "primary_contact": contact.get("name", ""),
                "source_email": source_email,
                "status": ticket.get("status", "pending_review"),
            },
        },
    }
    return normalized


def build_ticket_row(ticket: Dict[str, Any]) -> Dict[str, Any]:
    normalized = normalize_ticket_shape(ticket)
    return {
        "ticket_id": normalized.get("ticket_id", ""),
        "created_at": normalized.get("created_at", ""),
        "source": normalized.get("source", "manual"),
        "source_email": normalized.get("source_email", ""),
        "status": normalized.get("status", "pending_review"),
        "summary": normalized.get("summary", ""),
        "company_name": normalized.get("company_name", ""),
        "timeline": normalized.get("timeline", ""),
        "next_steps": normalized.get("next_steps", ""),
        "deal_type": normalized.get("deal_type", ""),
        "confidence_overall": normalized.get("confidence", {}).get("overall", 0.0),
        "reply_status": normalized.get("reply_status", "not_generated"),
    }


def ticket_csv_text(ticket: Dict[str, Any]) -> str:
    normalized = normalize_ticket_shape(ticket)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Section", "Data"])
    writer.writerow(["Ticket", json.dumps(build_ticket_row(normalized), ensure_ascii=False)])
    writer.writerow(["Contact", json.dumps(normalized["crm_data"].get("contact", []), ensure_ascii=False)])
    writer.writerow(["Company", json.dumps(normalized["crm_data"].get("company", []), ensure_ascii=False)])
    writer.writerow(["Deal", json.dumps(normalized["crm_data"].get("deal", []), ensure_ascii=False)])
    return output.getvalue()


def tickets_csv_text(tickets: list[Dict[str, Any]]) -> str:
    rows = [build_ticket_row(ticket) for ticket in tickets]
    output = io.StringIO()
    fieldnames = [
        "ticket_id",
        "created_at",
        "source",
        "source_email",
        "status",
        "summary",
        "company_name",
        "timeline",
        "next_steps",
        "deal_type",
        "confidence_overall",
        "reply_status",
    ]
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return output.getvalue()


def convert_frontend_payload_to_gpt(payload: Dict[str, Any]) -> Dict[str, Any]:
    out = {"contacts": [], "companies": [], "deals": [], "actions": []}
    contacts = payload.get("contact", [])
    companies = payload.get("company", [])
    deals = payload.get("deal", [])

    for i, company in enumerate(companies, start=1):
        out["companies"].append(
            {
                "temp_id": f"co{i}",
                "existing_id": company.get("existing_id"),
                "name": company.get("name", ""),
                "industry": company.get("industry", ""),
                "size": company.get("size", ""),
                "location": company.get("location", ""),
            }
        )

    for i, contact in enumerate(contacts, start=1):
        out["contacts"].append(
            {
                "temp_id": f"c{i}",
                "existing_id": contact.get("existing_id"),
                "name": contact.get("name", ""),
                "job_title": contact.get("job_title", ""),
                "email": contact.get("email", ""),
                "phone": contact.get("phone", ""),
                "decision_power": contact.get("decision_power", "Unknown"),
            }
        )

    for i, deal in enumerate(deals, start=1):
        competitors = deal.get("competitors", [])
        if isinstance(competitors, str):
            competitors = [x.strip() for x in competitors.split(",") if x.strip()]

        raw_value = deal.get("value")
        value = raw_value
        if isinstance(raw_value, str):
            cleaned = re.sub(r"[^\d.]", "", raw_value)
            if cleaned:
                try:
                    value = int(float(cleaned))
                except ValueError:
                    value = "Unknown"

        out["deals"].append(
            {
                "temp_id": f"d{i}",
                "existing_id": deal.get("existing_id"),
                "name": deal.get("name", ""),
                "value": value,
                "currency": deal.get("currency", ""),
                "stage": deal.get("stage", ""),
                "timeline": deal.get("timeline", ""),
                "next_steps": deal.get("next_steps", ""),
                "competitors": competitors,
            }
        )

    for entity_name, collection_name in (("contact", "contacts"), ("company", "companies"), ("deal", "deals")):
        for item in out[collection_name]:
            operation = "update" if item.get("existing_id") else "create"
            out["actions"].append(
                {
                    "entity": entity_name,
                    "operation": operation,
                    "target_temp_id": item["temp_id"],
                    "reason": "Imported from frontend",
                }
            )

    return out


def normalize_extracted_payload(extracted: Dict[str, Any]) -> list[str]:
    warnings = []
    for idx, deal in enumerate(extracted.get("deals", []), start=1):
        raw_value = deal.get("value")
        if raw_value is None or raw_value == "":
            warnings.append(f"deal[{idx}] missing value")
            continue

        if isinstance(raw_value, (int, float)):
            continue

        cleaned = re.sub(r"[^\d.]", "", str(raw_value).strip())
        if cleaned == "":
            deal["value"] = "Unknown"
            warnings.append(f"deal[{idx}] invalid value: {raw_value}")
            continue

        try:
            deal["value"] = int(float(cleaned))
        except ValueError:
            deal["value"] = "Unknown"
            warnings.append(f"deal[{idx}] parse failed: {raw_value}")
    return warnings


def _has_duplicates(duplicates: Dict[str, Any]) -> bool:
    return bool(duplicates.get("companies") or duplicates.get("contacts"))


def _ticket_to_gpt_payload(ticket: Dict[str, Any]) -> Dict[str, Any]:
    crm_data = ticket.get("crm_data", {}) if isinstance(ticket.get("crm_data"), dict) else {}
    return convert_frontend_payload_to_gpt(
        {
            "contact": crm_data.get("contact", []),
            "company": crm_data.get("company", []),
            "deal": crm_data.get("deal", []),
        }
    )


def _load_mail_config() -> Dict[str, str]:
    cfg = _load_json_file(CONFIG_PATH, {})
    if not isinstance(cfg, dict):
        raise RuntimeError("Invalid mail config")

    imap_cfg = cfg.get("imap", {}) if isinstance(cfg.get("imap"), dict) else {}
    smtp_cfg = cfg.get("smtp", {}) if isinstance(cfg.get("smtp"), dict) else {}

    username = smtp_cfg.get("username") or imap_cfg.get("username", "")
    password = smtp_cfg.get("password") or imap_cfg.get("password", "")
    smtp_host = smtp_cfg.get("host", "")
    smtp_port = int(smtp_cfg.get("port", 465))

    if not smtp_host:
        imap_host = str(imap_cfg.get("host", ""))
        if imap_host.startswith("imap."):
            smtp_host = "smtp." + imap_host[5:]
        else:
            smtp_host = imap_host

    if not (smtp_host and username and password):
        raise RuntimeError("SMTP settings are missing in loan_config.json")

    return {
        "host": smtp_host,
        "port": smtp_port,
        "username": username,
        "password": password,
        "from_name": smtp_cfg.get("from_name", "FinServe Support"),
    }


def _generate_reply_from_ticket(ticket: Dict[str, Any], user_instruction: str = "") -> str:
    normalized = normalize_ticket_shape(ticket)
    instruction = (user_instruction or "").strip()

    prompt = f"""
Draft a concise, polite acknowledgement email to a loan applicant.

Ticket summary:
{normalized.get('raw_summary', '')}

Company: {normalized.get('company_name', '')}
Deal type: {normalized.get('deal_type', '')}
Timeline: {normalized.get('timeline', '')}

Rules:
- Confirm we received the application.
- Say the team will review it and come back shortly.
- Do NOT promise approval.
- Keep 120-180 words.
- End with a professional signature block for FinServe.
- Dont leave any website information in the email.

Additional user instruction:
{instruction or 'No extra instruction provided.'}
"""

    system = "You write professional client-facing financial services emails."
    return generate_freeform_text(prompt, system_prompt=system, max_tokens=500).strip()


def _send_email(to_addr: str, subject: str, body: str):
    mail_cfg = _load_mail_config()

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = f"{mail_cfg['from_name']} <{mail_cfg['username']}>"
    msg["To"] = to_addr
    msg.set_content(body)

    with smtplib.SMTP_SSL(mail_cfg["host"], mail_cfg["port"]) as smtp:
        smtp.login(mail_cfg["username"], mail_cfg["password"])
        smtp.send_message(msg)


def _find_ticket(tickets: list[Dict[str, Any]], ticket_id: str):
    for index, ticket in enumerate(tickets):
        if ticket.get("ticket_id") == ticket_id:
            return index, ticket
    return None, None


def _prepare_ticket(
    extracted: Dict[str, Any],
    source: str,
    summary_text: str,
    source_email: str,
    idempotency_key: Optional[str],
) -> Dict[str, Any]:
    confidence = calculate_extraction_confidence(extracted)
    duplicates = detect_duplicates(extracted, load_companies(), load_contacts())

    status = "pending_review"
    if confidence.get("overall", 0.0) >= CONFIDENCE_THRESHOLD and not _has_duplicates(duplicates):
        status = "approved"

    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "source_email": source_email,
        "summary": summary_text,
        "raw_summary": summary_text,
        "status": status,
        "confidence": confidence,
        "duplicates": duplicates,
        "idempotency_key": idempotency_key,
        "review_notes": "",
        "reply_draft": "",
        "reply_status": "not_generated",
        "sent_at": None,
        "sent_by": None,
        "delivery_status": None,
        "resolved_duplicates": "",
        "crm_data": {
            "contact": extracted.get("contacts", []),
            "company": extracted.get("companies", []),
            "deal": extracted.get("deals", []),
        },
    }


@app.post("/extract")
async def extract(req: ExtractRequest):
    meeting_text = req.meeting_text.strip()
    if not meeting_text:
        raise HTTPException(status_code=400, detail="Meeting summary is empty")

    try:
        result = process_meeting(
            meeting_text,
            req.company_name or "Unknown",
            req.contact_name or "Unknown",
            load_companies(),
            load_contacts(),
            load_deals(),
            load_meetings(),
        )
    except Exception as exc:
        log.error("process_meeting failed: %s", exc)
        raise HTTPException(status_code=500, detail="LLM extraction failed")

    result["confidence"] = calculate_extraction_confidence(result)
    result["duplicates"] = detect_duplicates(result, load_companies(), load_contacts())
    return {"extracted": result}


@app.post("/apply")
async def apply(req: ApplyRequest):
    gpt_payload = convert_frontend_payload_to_gpt(req.gpt_json)

    try:
        temp_map = apply_actions(gpt_payload)
    except Exception as exc:
        log.error("apply_actions failed: %s", exc)
        raise HTTPException(status_code=500, detail="CRM update failed")

    return {
        "mapping": temp_map,
        "crm_state": {
            "companies": load_companies(),
            "contacts": load_contacts(),
            "deals": load_deals(),
            "meetings": load_meetings(),
        },
    }
@app.get("/crm-state")
async def crm_state():
    return {
        "companies": load_companies(),
        "contacts": load_contacts(),
        "deals": load_deals(),
        "meetings": load_meetings(),
    }


@app.post("/extract-and-apply")
async def extract_and_apply(req: ExtractApplyRequest):
    application_text = req.application_text.strip()
    if not application_text:
        raise HTTPException(status_code=400, detail="Application text is empty")

    source = (req.source or "email").strip().lower()
    idempotency_key = (req.idempotency_key or req.message_id or "").strip() or None

    tickets = load_tickets()
    index = load_idempotency_index()
    if idempotency_key and idempotency_key in index:
        _, existing = _find_ticket(tickets, index[idempotency_key])
        if existing:
            normalized = normalize_ticket_shape(existing)
            return {
                "reused": True,
                "ticket": build_ticket_row(normalized),
                "ticket_full": normalized,
                "crm_state": {
                    "companies": load_companies(),
                    "contacts": load_contacts(),
                    "deals": load_deals(),
                    "meetings": load_meetings(),
                },
            }

    try:
        extracted = process_meeting(
            application_text,
            req.company_name or "Unknown",
            req.contact_name or "Unknown",
            load_companies(),
            load_contacts(),
            load_deals(),
            load_meetings(),
        )
    except Exception as exc:
        log.error("extract-and-apply extraction failed: %s", exc)
        raise HTTPException(status_code=500, detail="LLM extraction failed")

    warnings = normalize_extracted_payload(extracted)
    source_email = req.source_email or _extract_email(application_text)

    ticket = _prepare_ticket(
        extracted=extracted,
        source=source,
        summary_text=application_text,
        source_email=source_email,
        idempotency_key=idempotency_key,
    )

    should_auto_apply = (
        req.auto_apply
        and ticket["status"] == "approved"
        and not _has_duplicates(ticket.get("duplicates", {}))
    )

    mapping = {}
    if should_auto_apply:
        try:
            mapping = apply_actions(
                {
                    "contacts": ticket["crm_data"]["contact"],
                    "companies": ticket["crm_data"]["company"],
                    "deals": ticket["crm_data"]["deal"],
                    "actions": [],
                }
            )
            ticket["status"] = "approved"
        except Exception as exc:
            log.error("extract-and-apply apply failed: %s", exc)
            ticket["status"] = "pending_review"
            warnings.append("Auto-apply failed; moved to pending_review")

    ticket["ticket_id"] = next_ticket_id(tickets)
    normalized = normalize_ticket_shape(ticket)
    tickets.append(normalized)
    save_tickets(tickets)

    if idempotency_key:
        index[idempotency_key] = normalized["ticket_id"]
        save_idempotency_index(index)

    return {
        "reused": False,
        "warnings": warnings,
        "extracted": extracted,
        "mapping": mapping,
        "ticket": build_ticket_row(normalized),
        "ticket_full": normalized,
        "requires_review": normalized["status"] == "pending_review",
        "crm_state": {
            "companies": load_companies(),
            "contacts": load_contacts(),
            "deals": load_deals(),
            "meetings": load_meetings(),
        },
    }


@app.post("/documents/extract")
async def documents_extract(
    file: UploadFile = File(...),
    source: str = Form("portal"),
    source_email: str = Form(""),
):
    raw = await file.read()
    if len(raw) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File too large (max 10MB)")

    text, warnings = extract_text_from_document(file.filename or "uploaded", raw)
    if not text.strip():
        raise HTTPException(status_code=400, detail="Could not extract text from document")

    extracted = process_meeting(
        text,
        "Unknown",
        "Unknown",
        load_companies(),
        load_contacts(),
        load_deals(),
        load_meetings(),
    )
    normalize_extracted_payload(extracted)

    ticket = _prepare_ticket(
        extracted=extracted,
        source=source,
        summary_text=text,
        source_email=source_email,
        idempotency_key=None,
    )

    tickets = load_tickets()
    ticket["ticket_id"] = next_ticket_id(tickets)
    normalized = normalize_ticket_shape(ticket)
    tickets.append(normalized)
    save_tickets(tickets)

    return {
        "ticket": build_ticket_row(normalized),
        "ticket_full": normalized,
        "warnings": warnings,
        "document": {
            "filename": file.filename,
            "size": len(raw),
            "text_preview": text[:1000],
        },
    }


@app.post("/tickets")
async def create_ticket(req: TicketCreateRequest):
    tickets = load_tickets()
    ticket = {
        "ticket_id": next_ticket_id(tickets),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": (req.source or "manual").strip().lower(),
        "summary": (req.summary or "").strip(),
        "raw_summary": (req.summary or "").strip(),
        "deal_type": (req.deal_type or "").strip().lower() or None,
        "status": "pending_review",
        "confidence": {"overall": 0.0, "contacts": 0.0, "companies": 0.0, "deals": 0.0},
        "duplicates": {"companies": [], "contacts": []},
        "review_notes": "",
        "reply_draft": "",
        "reply_status": "not_generated",
        "sent_at": None,
        "sent_by": None,
        "delivery_status": None,
        "resolved_duplicates": "",
        "crm_data": req.crm_data,
    }

    normalized = normalize_ticket_shape(ticket)
    tickets.append(normalized)
    save_tickets(tickets)
    return {"ticket": build_ticket_row(normalized), "ticket_full": normalized}


@app.get("/tickets")
async def list_tickets(source: Optional[str] = None, search: Optional[str] = None):
    tickets = load_tickets()

    if source and source.strip():
        src = source.strip().lower()
        tickets = [ticket for ticket in tickets if str(ticket.get("source", "")).lower() == src]

    if search and search.strip():
        q = search.strip().lower()
        tickets = [
            ticket
            for ticket in tickets
            if q in str(ticket.get("ticket_id", "")).lower()
            or q in str(ticket.get("summary", "")).lower()
            or q in str(ticket.get("company_name", "")).lower()
            or q in str(ticket.get("deal_type", "")).lower()
            or q in str(ticket.get("status", "")).lower()
        ]

    rows = [build_ticket_row(ticket) for ticket in tickets]
    rows.reverse()
    return {"tickets": rows}


@app.get("/tickets/download")
async def download_all_tickets(format: str = "json"):
    tickets = [normalize_ticket_shape(ticket) for ticket in load_tickets()]
    fmt = format.strip().lower()

    if fmt == "json":
        content = json.dumps(tickets, indent=2)
        return Response(
            content=content,
            media_type="application/json",
            headers={"Content-Disposition": 'attachment; filename="tickets.json"'},
        )

    if fmt == "csv":
        content = tickets_csv_text(tickets)
        return Response(
            content=content,
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="tickets.csv"'},
        )

    raise HTTPException(status_code=400, detail="format must be json or csv")


@app.get("/tickets/{ticket_id}/download")
async def download_ticket(ticket_id: str, format: str = "json"):
    tickets = load_tickets()
    ticket = next((row for row in tickets if row.get("ticket_id") == ticket_id), None)
    if not ticket:
        raise HTTPException(status_code=404, detail="Ticket not found")

    fmt = format.strip().lower()
    normalized = normalize_ticket_shape(ticket)

    if fmt == "json":
        payload = {
            "Ticket": build_ticket_row(normalized),
            "Contact": normalized["crm_data"].get("contact", []),
            "Company": normalized["crm_data"].get("company", []),
            "Deal": normalized["crm_data"].get("deal", []),
        }
        content = json.dumps(payload, indent=2)
        return Response(
            content=content,
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{ticket_id}.json"'},
        )

    if fmt == "csv":
        content = ticket_csv_text(normalized)
        return Response(
            content=content,
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{ticket_id}.csv"'},
        )

    raise HTTPException(status_code=400, detail="format must be json or csv")


@app.post("/tickets/{ticket_id}/approve")
async def approve_ticket(ticket_id: str, req: TicketReviewRequest):
    tickets = load_tickets()
    index, ticket = _find_ticket(tickets, ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail="Ticket not found")

    ticket["status"] = "approved"
    ticket["review_notes"] = (req.review_notes or "").strip()
    ticket = normalize_ticket_shape(ticket)
    tickets[index] = ticket
    save_tickets(tickets)
    return {"ticket": build_ticket_row(ticket), "ticket_full": ticket}


@app.post("/tickets/{ticket_id}/reject")
async def reject_ticket(ticket_id: str, req: TicketReviewRequest):
    tickets = load_tickets()
    index, ticket = _find_ticket(tickets, ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail="Ticket not found")

    ticket["status"] = "rejected"
    ticket["review_notes"] = (req.review_notes or "").strip()
    ticket = normalize_ticket_shape(ticket)
    tickets[index] = ticket
    save_tickets(tickets)
    return {"ticket": build_ticket_row(ticket), "ticket_full": ticket}


@app.post("/tickets/{ticket_id}/resolve-duplicates")
async def resolve_duplicates(ticket_id: str, req: ResolveDuplicatesRequest):
    action = req.action.strip().lower()
    if action not in {"merge", "skip", "create_new"}:
        raise HTTPException(status_code=400, detail="action must be merge, skip or create_new")

    tickets = load_tickets()
    index, ticket = _find_ticket(tickets, ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail="Ticket not found")

    ticket["resolved_duplicates"] = action
    if action in {"merge", "skip"}:
        ticket["duplicates"] = {"companies": [], "contacts": []}
    ticket["review_notes"] = (req.review_notes or ticket.get("review_notes", "")).strip()
    ticket = normalize_ticket_shape(ticket)
    tickets[index] = ticket
    save_tickets(tickets)
    return {"ticket": build_ticket_row(ticket), "ticket_full": ticket}


@app.post("/tickets/{ticket_id}/apply")
async def apply_ticket(ticket_id: str, req: TicketReviewRequest):
    tickets = load_tickets()
    index, ticket = _find_ticket(tickets, ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail="Ticket not found")

    if ticket.get("status") == "rejected":
        raise HTTPException(status_code=400, detail="Rejected tickets cannot be applied")

    duplicates = ticket.get("duplicates", {})
    if _has_duplicates(duplicates) and not ticket.get("resolved_duplicates"):
        raise HTTPException(status_code=400, detail="Resolve duplicates before apply")

    gpt_payload = _ticket_to_gpt_payload(ticket)
    try:
        mapping = apply_actions(gpt_payload)
    except Exception as exc:
        log.error("ticket apply failed: %s", exc)
        raise HTTPException(status_code=500, detail="CRM update failed")

    ticket["status"] = "approved"
    ticket["review_notes"] = (req.review_notes or ticket.get("review_notes", "")).strip()
    ticket = normalize_ticket_shape(ticket)
    tickets[index] = ticket
    save_tickets(tickets)

    return {
        "mapping": mapping,
        "ticket": build_ticket_row(ticket),
        "ticket_full": ticket,
        "crm_state": {
            "companies": load_companies(),
            "contacts": load_contacts(),
            "deals": load_deals(),
            "meetings": load_meetings(),
        },
    }


@app.post("/tickets/{ticket_id}/generate-reply")
async def generate_ticket_reply(ticket_id: str, req: GenerateReplyRequest):
    tickets = load_tickets()
    index, ticket = _find_ticket(tickets, ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail="Ticket not found")

    draft = _generate_reply_from_ticket(ticket, user_instruction=req.instruction or "")
    if not draft:
        raise HTTPException(status_code=500, detail="Failed to generate reply")

    ticket["reply_draft"] = draft
    ticket["reply_status"] = "draft"
    ticket["reply_instruction"] = (req.instruction or "").strip()
    if req.review_notes:
        ticket["review_notes"] = req.review_notes.strip()
    ticket = normalize_ticket_shape(ticket)
    tickets[index] = ticket
    save_tickets(tickets)

    return {"ticket": build_ticket_row(ticket), "ticket_full": ticket, "reply_draft": draft}


@app.post("/tickets/{ticket_id}/send-reply")
async def send_ticket_reply(ticket_id: str, req: SendReplyRequest):
    tickets = load_tickets()
    index, ticket = _find_ticket(tickets, ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail="Ticket not found")

    to_addr = _extract_email(req.recipient_email or "")
    if not to_addr:
        to_addr = _extract_email(ticket.get("source_email", ""))
    if not to_addr:
        contact = _first_dict_item(ticket.get("crm_data", {}).get("contact", []))
        to_addr = _extract_email(str(contact.get("email", "")))

    if not to_addr:
        raise HTTPException(status_code=400, detail="No recipient email available for this ticket")

    reply_text = str(req.reply_text or ticket.get("reply_draft", "")).strip()
    if not reply_text:
        raise HTTPException(status_code=400, detail="Generate a reply draft before sending")

    subject = f"Re: We received your application ({ticket_id})"

    try:
        _send_email(to_addr=to_addr, subject=subject, body=reply_text)
    except Exception as exc:
        log.error("email send failed: %s", exc)
        raise HTTPException(status_code=500, detail="Failed to send email")

    ticket["status"] = "replied"
    ticket["source_email"] = to_addr
    ticket["reply_draft"] = reply_text
    ticket["reply_status"] = "sent"
    ticket["sent_at"] = datetime.now(timezone.utc).isoformat()
    ticket["sent_by"] = (req.approved_by or "reviewer").strip() or "reviewer"
    ticket["delivery_status"] = "sent"
    ticket = normalize_ticket_shape(ticket)
    tickets[index] = ticket
    save_tickets(tickets)

    return {"ticket": build_ticket_row(ticket), "ticket_full": ticket, "sent_to": to_addr}


@app.delete("/tickets/{ticket_id}")
async def delete_ticket(ticket_id: str):
    tickets = load_tickets()
    filtered = [ticket for ticket in tickets if ticket.get("ticket_id") != ticket_id]

    if len(filtered) == len(tickets):
        raise HTTPException(status_code=404, detail="Ticket not found")

    save_tickets(filtered)
    return {"deleted": ticket_id}
