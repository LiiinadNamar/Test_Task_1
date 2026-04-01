import json
import os
import re
import time
from json_repair import repair_json
from rapidfuzz import fuzz
from openai import OpenAI, AuthenticationError


def _clean_env_value(raw: str | None) -> str | None:
    if raw is None:
        return None

    value = raw.strip().strip('"').strip("'")

    # Common copy-paste issue: value wrapped in angle brackets.
    if value.startswith("<") and value.endswith(">"):
        value = value[1:-1].strip()

    return value or None


def get_llm_client():
    """
    Supports both OpenAI and OpenRouter-compatible API endpoints.
    Never hardcode secrets in source code.
    """
    api_key = _clean_env_value(os.getenv("OPENAI_API_KEY")) or _clean_env_value(os.getenv("OPENROUTER_API_KEY"))
    if not api_key:
        raise RuntimeError(
            "Missing API key in server process. Set OPENAI_API_KEY or OPENROUTER_API_KEY in the same terminal before starting uvicorn."
        )

    base_url = _clean_env_value(os.getenv("OPENAI_BASE_URL")) or _clean_env_value(os.getenv("OPENROUTER_BASE_URL"))
    if base_url:
        return OpenAI(api_key=api_key, base_url=base_url)

    return OpenAI(api_key=api_key)

def normalize_records(records, id_field):
    """
    Converts dict-of-dicts → list-of-dicts.
    Leaves list-of-dicts unchanged.
    """
    if isinstance(records, dict):
        fixed = []
        for key, val in records.items():
            if id_field not in val:
                # Generate ID from key if missing
                val[id_field] = key
            fixed.append(val)
        return fixed

    if isinstance(records, list):
        return records

    return []

def load_json(path):
    if not os.path.exists(path):
        return []
    with open(path, "r") as f:
        return json.load(f)

def save_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)

def load_companies(path="existing_companies.json"):
    data = load_json(path)
    return normalize_records(data, "company_id")

def load_contacts(path="existing_contacts.json"):
    data = load_json(path)
    return normalize_records(data, "contact_id")

def load_deals(path="previous_deals.json"):
    data = load_json(path)
    return normalize_records(data, "deal_id")

def load_meetings(path="previous_meetings.json"):
    data = load_json(path)
    return normalize_records(data, "meeting_id")
def extract_json(raw_text: str):
    if not raw_text:
        return {}

    try:
        return json.loads(raw_text)
    except:
        pass

    start = raw_text.find("{")
    end = raw_text.rfind("}")
    if start != -1 and end != -1:
        candidate = raw_text[start:end+1]
    else:
        candidate = raw_text

    try:
        fixed = repair_json(candidate)
        return json.loads(fixed)
    except:
        print("JSON extraction failed.")
        return {}
def generate_crm_update(prompt_text: str) -> str:
    system_msg = (
        "You are an enterprise CRM assistant. "
        "Return ONLY a valid JSON object. No explanation. No markdown."
    )

    response_text = ""

    model_name = os.getenv("CRM_MODEL", "gpt-5.1")
    client = get_llm_client()

    with client.responses.stream(
        model=model_name,
        input=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": prompt_text}
        ],
        temperature=0.0,
        max_output_tokens=20000
    ) as stream:

        for event in stream:
            if event.type == "response.output_text.delta":
                response_text += event.delta

    return response_text


def _extract_response_text(response) -> str:
    text = getattr(response, "output_text", "") or ""
    if text:
        return text

    chunks = []
    for item in getattr(response, "output", []) or []:
        for content in getattr(item, "content", []) or []:
            if getattr(content, "type", "") == "output_text":
                chunks.append(getattr(content, "text", ""))
    return "".join(chunks).strip()


def generate_freeform_text(user_prompt: str, system_prompt: str, max_tokens: int = 1000) -> str:
    model_name = os.getenv("CRM_MODEL", "gpt-5.1")
    client = get_llm_client()
    response = client.responses.create(
        model=model_name,
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        max_output_tokens=max_tokens,
    )
    return _extract_response_text(response)


def _to_conf(value, default=0.5):
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, num))


def _normalize_phone(value):
    return re.sub(r"\D", "", str(value or ""))


def calculate_extraction_confidence(extracted):
    if not isinstance(extracted, dict):
        return {"overall": 0.0, "contacts": 0.0, "companies": 0.0, "deals": 0.0}

    provided = extracted.get("confidence", {})
    if isinstance(provided, dict) and provided:
        contacts_conf = _to_conf(provided.get("contacts"), 0.6)
        companies_conf = _to_conf(provided.get("companies"), 0.6)
        deals_conf = _to_conf(provided.get("deals"), 0.6)
        overall_conf = _to_conf(
            provided.get("overall"),
            (contacts_conf + companies_conf + deals_conf) / 3,
        )
        return {
            "overall": overall_conf,
            "contacts": contacts_conf,
            "companies": companies_conf,
            "deals": deals_conf,
        }

    contacts = extracted.get("contacts", [])
    companies = extracted.get("companies", [])
    deals = extracted.get("deals", [])

    contacts_score = 0.35
    if contacts:
        valid_names = sum(1 for c in contacts if str(c.get("name", "")).strip())
        valid_emails = sum(1 for c in contacts if "@" in str(c.get("email", "")))
        contacts_score = min(1.0, 0.4 + (valid_names / len(contacts)) * 0.4 + (valid_emails / len(contacts)) * 0.2)

    companies_score = 0.35
    if companies:
        valid_names = sum(1 for c in companies if str(c.get("name", "")).strip())
        companies_score = min(1.0, 0.45 + (valid_names / len(companies)) * 0.55)

    deals_score = 0.35
    if deals:
        valid_values = sum(1 for d in deals if isinstance(d.get("value"), (int, float)))
        valid_names = sum(1 for d in deals if str(d.get("name", "")).strip())
        deals_score = min(1.0, 0.3 + (valid_values / len(deals)) * 0.4 + (valid_names / len(deals)) * 0.3)

    overall = round((contacts_score + companies_score + deals_score) / 3, 3)
    return {
        "overall": overall,
        "contacts": round(contacts_score, 3),
        "companies": round(companies_score, 3),
        "deals": round(deals_score, 3),
    }


def detect_duplicates(extracted, existing_companies, existing_contacts, company_threshold=90, contact_threshold=90):
    duplicates = {"companies": [], "contacts": []}

    for company in extracted.get("companies", []):
        in_name = str(company.get("name", "")).strip()
        if not in_name:
            continue
        best = None
        best_score = 0
        for existing in existing_companies:
            ex_name = str(existing.get("name", "")).strip()
            if not ex_name:
                continue
            score = fuzz.token_set_ratio(in_name.lower(), ex_name.lower())
            if score > best_score:
                best_score = score
                best = existing
        if best and best_score >= company_threshold:
            duplicates["companies"].append(
                {
                    "input_name": in_name,
                    "matched_id": best.get("company_id"),
                    "matched_name": best.get("name"),
                    "score": best_score,
                }
            )

    for contact in extracted.get("contacts", []):
        in_name = str(contact.get("name", "")).strip()
        in_email = str(contact.get("email", "")).strip().lower()
        in_phone = _normalize_phone(contact.get("phone", ""))

        matched = None
        reason = ""
        score = 0

        for existing in existing_contacts:
            ex_email = str(existing.get("email", "")).strip().lower()
            ex_phone = _normalize_phone(existing.get("phone", ""))
            if in_email and ex_email and in_email == ex_email:
                matched = existing
                reason = "email_exact"
                score = 100
                break
            if in_phone and ex_phone and in_phone == ex_phone:
                matched = existing
                reason = "phone_exact"
                score = 100
                break

        if not matched and in_name:
            best = None
            best_score = 0
            for existing in existing_contacts:
                ex_name = str(existing.get("name", "")).strip()
                if not ex_name:
                    continue
                fuzzy_score = fuzz.token_set_ratio(in_name.lower(), ex_name.lower())
                if fuzzy_score > best_score:
                    best_score = fuzzy_score
                    best = existing
            if best and best_score >= contact_threshold:
                matched = best
                reason = "name_fuzzy"
                score = best_score

        if matched:
            duplicates["contacts"].append(
                {
                    "input_name": in_name,
                    "matched_id": matched.get("contact_id"),
                    "matched_name": matched.get("name"),
                    "score": score,
                    "reason": reason,
                }
            )

    return duplicates
def generate_with_retries(prompt_text, retries=3):
    for attempt in range(1, retries+1):
        print(f"[CRM] Attempt {attempt}")
        try:
            raw = generate_crm_update(prompt_text)
        except AuthenticationError as exc:
            print(f"[CRM] Authentication failed: {exc}")
            raise RuntimeError(
                "LLM authentication failed. Verify OPENROUTER_API_KEY/OPENAI_API_KEY and OPENAI_BASE_URL."
            ) from exc

        data = extract_json(raw)

        if isinstance(data, dict) and "actions" in data:
            print("[CRM] Success")
            return data

        print("[CRM] Invalid JSON, retrying…")
        time.sleep(1)

    return {"contacts": [], "companies": [], "deals": [], "actions": []}
def find_company(companies, company_name):
    target = company_name.lower().strip()
    best = None
    best_score = 0

    for comp in companies:
        score = fuzz.token_set_ratio(target, comp["name"].lower())
        if score > best_score:
            best_score = score
            best = comp

    return best if best_score >= 80 else None
def find_contacts(contacts, contact_name, company_id=None):
    target = contact_name.lower()
    results = []

    for c in contacts:
        if company_id and c.get("company_id") == company_id:
            results.append(c)
        if fuzz.token_set_ratio(target, c["name"].lower()) > 80:
            results.append(c)

    unique = {c["contact_id"]: c for c in results}.values()
    return list(unique)[:3]

def find_recent_deals(existing_deals, company_name):
    deals = [d for d in existing_deals if d.get("company_name") == company_name]
    return deals[-3:]
def find_previous_meetings(existing_meetings, company_name):
    meets = [m for m in existing_meetings if m.get("company_name") == company_name]
    return meets[-3:]
def get_crm_context(meeting_company_name,
                    meeting_contact_name,
                    CRM_COMPANIES,
                    CRM_CONTACTS,
                    CRM_DEALS,
                    CRM_MEETINGS):

    company = find_company(CRM_COMPANIES, meeting_company_name)
    company_name = company.get("name") if company else None

    contacts = find_contacts(CRM_CONTACTS, meeting_contact_name,
                             company.get("company_id") if company else None)

    deals = find_recent_deals(CRM_DEALS, company_name) if company_name else []
    meetings = find_previous_meetings(CRM_MEETINGS, company_name) if company_name else []

    return company, contacts, deals, meetings
def build_crm_prompt(
    meeting_notes,
    existing_contacts,
    existing_company,
    previous_deals,
    previous_meetings
):
    return f"""
You are an intelligent CRM extraction assistant.
Return ONLY valid JSON. No explanations.

If the input looks like a loan/credit application email or portal submission,
prioritize extracting these fields:
- Applicant full name -> contacts[].name
- Applicant phone -> contacts[].phone
- Requested loan amount -> deals[].value
- Currency when available -> deals[].currency

For missing values, use "Unknown" instead of inventing details.

EXISTING CONTACTS:
{json.dumps(existing_contacts, indent=2)}

EXISTING COMPANY:
{json.dumps(existing_company, indent=2)}

PREVIOUS DEALS:
{json.dumps(previous_deals, indent=2)}

PREVIOUS MEETINGS:
{json.dumps(previous_meetings, indent=2)}

NEW MEETING:
{meeting_notes}

JSON SCHEMA:
{{
  "contacts":[{{"temp_id":"c1","existing_id":null,"name":"string","job_title":"string",
    "email":"string","phone":"string","decision_power":"yes/no/maybe/Unknown"}}],

  "companies":[{{"temp_id":"co1","existing_id":null,"name":"string","industry":"string",
    "size":"string","location":"string"}}],

  "deals":[{{"temp_id":"d1","existing_id":null,"name":"string","value":"number or Unknown",
    "currency":"string","stage":"string","timeline":"string","next_steps":"string",
    "competitors":["string"]}}],

  "actions":[{{"entity":"contact/company/deal","operation":"create/update",
    "target_temp_id":"c1/co1/d1","reason":"string"}}]

    ,"confidence":{{
        "overall":0.0,
        "contacts":0.0,
        "companies":0.0,
        "deals":0.0
    }}
}}
"""
def process_meeting(
    meeting_summary,
    meeting_company_name,
    meeting_contact_name,
    CRM_COMPANIES,
    CRM_CONTACTS,
    CRM_DEALS,
    CRM_MEETINGS
):
    company, contacts, deals, meetings = get_crm_context(
        meeting_company_name,
        meeting_contact_name,
        CRM_COMPANIES,
        CRM_CONTACTS,
        CRM_DEALS,
        CRM_MEETINGS
    )

    prompt = build_crm_prompt(
        meeting_summary,
        contacts,
        company,
        deals,
        meetings
    )

    return generate_with_retries(prompt)
def next_id(prefix, existing_list, id_field):
    nums = []
    for item in existing_list:
        if id_field in item:
            try:
                nums.append(int(item[id_field].split("-")[1]))
            except:
                pass
    new_number = max(nums or [2000]) + 1
    return f"{prefix}-{new_number}"
def apply_actions(gpt_json,
                  companies_path="existing_companies.json",
                  contacts_path="existing_contacts.json",
                  deals_path="previous_deals.json"):

    companies = load_companies(companies_path)
    contacts  = load_contacts(contacts_path)
    deals     = load_deals(deals_path)

    temp_map = {}

    companies_payload = gpt_json.get("companies", []) if isinstance(gpt_json, dict) else []
    contacts_payload = gpt_json.get("contacts", []) if isinstance(gpt_json, dict) else []
    deals_payload = gpt_json.get("deals", []) if isinstance(gpt_json, dict) else []

    # ---------- COMPANIES ----------
    for co in companies_payload:
        temp = co["temp_id"]
        if co["existing_id"] is None:
            new_id = next_id("CO", companies, "company_id")
            new_co = {
                "company_id": new_id,
                "name": co["name"],
                "industry": co["industry"],
                "size": co["size"],
                "location": co["location"]
            }
            companies.append(new_co)
            temp_map[temp] = new_id
        else:
            for c in companies:
                if c["company_id"] == co["existing_id"]:
                    c.update({
                        "name": co["name"],
                        "industry": co["industry"],
                        "size": co["size"],
                        "location": co["location"]
                    })
                    temp_map[temp] = co["existing_id"]

    # ---------- CONTACTS ----------
    linked_company_id = None
    if companies_payload:
        linked_company_id = temp_map.get(companies_payload[0].get("temp_id"))

    for ct in contacts_payload:
        temp = ct["temp_id"]
        if ct["existing_id"] is None:
            new_id = next_id("C", contacts, "contact_id")
            new_contact = {
                "contact_id": new_id,
                "name": ct["name"],
                "job_title": ct["job_title"],
                "email": ct["email"],
                "phone": ct["phone"],
                "decision_power": ct["decision_power"],
                "company_id": linked_company_id
            }
            contacts.append(new_contact)
            temp_map[temp] = new_id
        else:
            for c in contacts:
                if c["contact_id"] == ct["existing_id"]:
                    c.update({
                        "name": ct["name"],
                        "job_title": ct["job_title"],
                        "email": ct["email"],
                        "phone": ct["phone"],
                        "decision_power": ct["decision_power"]
                    })
                    temp_map[temp] = ct["existing_id"]

    # ---------- DEALS ----------
    for dl in deals_payload:
        temp = dl["temp_id"]
        if dl["existing_id"] is None:
            new_id = next_id("D", deals, "deal_id")
            company_name = ""
            if companies_payload:
                company_name = companies_payload[0].get("name", "")

            new_deal = {
                "deal_id": new_id,
                "company_name": company_name,
                "deal_name": dl["name"],
                "value": dl["value"],
                "currency": dl["currency"],
                "stage": dl["stage"],
                "timeline": dl["timeline"],
                "next_steps": dl["next_steps"],
                "competitors": dl["competitors"]
            }
            deals.append(new_deal)
            temp_map[temp] = new_id
        else:
            for d in deals:
                if d["deal_id"] == dl["existing_id"]:
                    d.update({
                        "deal_name": dl["name"],
                        "value": dl["value"],
                        "currency": dl["currency"],
                        "stage": dl["stage"],
                        "timeline": dl["timeline"],
                        "next_steps": dl["next_steps"],
                        "competitors": dl["competitors"]
                    })
                    temp_map[temp] = dl["existing_id"]

    save_json(companies_path, companies)
    save_json(contacts_path, contacts)
    save_json(deals_path, deals)

    return temp_map
