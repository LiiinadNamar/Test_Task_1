import imaplib
import email
import json
import os
import time
from email.header import decode_header
from urllib import request, error

CONFIG_PATH = "loan_config.json"
PROCESSED_PATH = "processed_emails.json"


def load_config(path=CONFIG_PATH):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_processed_ids(path=PROCESSED_PATH):
    if not os.path.exists(path):
        return set()
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return set(data)


def save_processed_ids(ids, path=PROCESSED_PATH):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(sorted(ids), f, indent=2)


def decode_subject(raw_subject):
    if not raw_subject:
        return ""
    parts = decode_header(raw_subject)
    out = []
    for text, enc in parts:
        if isinstance(text, bytes):
            out.append(text.decode(enc or "utf-8", errors="ignore"))
        else:
            out.append(text)
    return "".join(out)


def extract_plain_text(msg):
    if msg.is_multipart():
        for part in msg.walk():
            content_type = part.get_content_type()
            disposition = str(part.get("Content-Disposition", ""))
            if content_type == "text/plain" and "attachment" not in disposition.lower():
                payload = part.get_payload(decode=True) or b""
                charset = part.get_content_charset() or "utf-8"
                return payload.decode(charset, errors="ignore")
        return ""

    payload = msg.get_payload(decode=True) or b""
    charset = msg.get_content_charset() or "utf-8"
    return payload.decode(charset, errors="ignore")


def post_extract_and_apply(api_url, body):
    payload = json.dumps(body).encode("utf-8")
    req = request.Request(
        api_url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    with request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def process_unseen_emails(cfg):
    processed = load_processed_ids()

    host = cfg["imap"]["host"]
    port = cfg["imap"].get("port", 993)
    username = cfg["imap"]["username"]
    password = cfg["imap"]["password"]
    mailbox = cfg["imap"].get("mailbox", "INBOX")

    api_url = cfg["api"]["extract_apply_url"]
    source = cfg.get("source", "email")
    dry_run = bool(cfg.get("dry_run", False))

    with imaplib.IMAP4_SSL(host, port) as mail:
        mail.login(username, password)
        mail.select(mailbox)

        status, messages = mail.search(None, "UNSEEN")
        if status != "OK":
            print("[worker] failed to list UNSEEN emails")
            return

        ids = messages[0].split()
        print(f"[worker] unseen emails: {len(ids)}")

        for email_id in ids:
            status, data = mail.fetch(email_id, "(RFC822)")
            if status != "OK" or not data:
                continue

            raw_email = data[0][1]
            msg = email.message_from_bytes(raw_email)

            message_id = (msg.get("Message-ID") or f"imap-{email_id.decode()}").strip()
            if message_id in processed:
                continue

            subject = decode_subject(msg.get("Subject"))
            sender = msg.get("From", "")
            body_text = extract_plain_text(msg).strip()

            if not body_text:
                print(f"[worker] skip empty body: {message_id}")
                processed.add(message_id)
                continue

            application_text = f"Subject: {subject}\nFrom: {sender}\n\n{body_text}"
            req_body = {
                "application_text": application_text,
                "company_name": "Unknown",
                "contact_name": "Unknown",
                "source": source,
                "message_id": message_id,
                "idempotency_key": message_id,
                "source_email": sender,
                "auto_apply": False
            }

            if dry_run:
                print(f"[worker][dry-run] parsed email {message_id}")
                processed.add(message_id)
                continue

            try:
                resp = post_extract_and_apply(api_url, req_body)
                warning_count = len(resp.get("warnings", []))
                print(f"[worker] processed {message_id} warnings={warning_count}")
                processed.add(message_id)
            except error.HTTPError as e:
                print(f"[worker] API HTTP error {e.code} for {message_id}")
            except Exception as e:
                print(f"[worker] failed {message_id}: {e}")

    save_processed_ids(processed)


def run_loop():
    cfg = load_config()
    poll_seconds = int(cfg.get("poll_interval_seconds", 60))

    while True:
        try:
            process_unseen_emails(cfg)
        except Exception as exc:
            print(f"[worker] loop error: {exc}")

        time.sleep(poll_seconds)


if __name__ == "__main__":
    run_loop()
