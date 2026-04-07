"""Build MIME message, attach CV, and send via SMTP. Credentials from .env."""
import os
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.application import MIMEApplication
from pathlib import Path


def _env(key: str, default: str = "") -> str:
    return os.environ.get(key, default).strip()


def send_email(
    to_email: str,
    subject: str,
    body: str,
    cv_path: Path | None = None,
) -> None:
    """
    Send email via SMTP with optional CV attachment.
    Raises on missing config or SMTP failure.
    """
    host = _env("SMTP_HOST")
    port_s = _env("SMTP_PORT", "587")
    user = _env("SMTP_USER")
    # Gmail app passwords are 16 chars; strip spaces if user pasted with spaces
    password = _env("SMTP_PASSWORD").replace(" ", "")
    use_tls = _env("SMTP_USE_TLS", "true").lower() in ("1", "true", "yes")
    from_email = _env("FROM_EMAIL") or user
    from_name = _env("FROM_NAME", "")

    if not host or not user or not password:
        raise ValueError(
            "Missing SMTP config. Set SMTP_HOST, SMTP_USER, SMTP_PASSWORD in .env"
        )

    try:
        port = int(port_s)
    except ValueError:
        port = 587

    msg = MIMEMultipart()
    msg["Subject"] = subject
    msg["From"] = f"{from_name} <{from_email}>" if from_name else from_email
    msg["To"] = to_email
    msg.attach(MIMEText(body, "plain", "utf-8"))

    if cv_path and cv_path.is_file():
        # Ensure path is under cvs/ (no path traversal)
        cvs_dir = Path(__file__).resolve().parent.parent / "cvs"
        try:
            cv_path.resolve().relative_to(cvs_dir.resolve())
        except ValueError:
            raise ValueError("CV path must be inside the cvs/ folder")
        with open(cv_path, "rb") as f:
            part = MIMEApplication(f.read(), _subtype="pdf")
        part.add_header(
            "Content-Disposition",
            "attachment",
            filename=cv_path.name,
        )
        msg.attach(part)

    with smtplib.SMTP(host, port) as server:
        if use_tls:
            server.starttls()
        server.login(user, password)
        server.sendmail(from_email, [to_email], msg.as_string())
