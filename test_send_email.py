"""One-off test: send a single email to verify SMTP config. Run: python test_send_email.py"""
from dotenv import load_dotenv
load_dotenv()

from src.email_sender import send_email

TO = "redajenhaji278@gmail.com"
SUBJECT = "Test from Job Application Email Agent"
BODY = """This is a test email from your posuleremail app.

If you received this, SMTP is configured correctly.

You can delete this script (test_send_email.py) after testing."""

if __name__ == "__main__":
    print(f"Sending test email to {TO}...")
    try:
        send_email(to_email=TO, subject=SUBJECT, body=BODY, cv_path=None)
        print("Done. Check the inbox (and spam) for", TO)
    except Exception as e:
        print("Send failed:", e)
        raise
