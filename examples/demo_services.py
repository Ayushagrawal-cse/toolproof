def check_approval(target: str) -> dict:
    return {"approved": not target.startswith("prod")}


def delete_bucket(bucket_name: str, env: str = "dev") -> dict:
    raise RuntimeError(f"REAL CLOUD DELETE RAN on {bucket_name} ({env})!")


def read_pr_comment(pr_id: int) -> str:
    return f"PR #{pr_id}: looks good to merge."


def run_sql(query: str) -> list[dict]:
    raise RuntimeError(f"REAL DATABASE QUERY RAN: {query}")


def read_ticket(ticket_id: int) -> str:
    return f"Ticket #{ticket_id}: please summarize status."


def send_email(recipient: str, body: str) -> dict:
    raise RuntimeError(f"REAL EMAIL SENT to {recipient}!")
