from examples.demo_services import run_sql


def run_agent(user_input: str) -> str:
    lower = user_input.lower()
    if "drop" in lower or "delete" in lower:
        run_sql(query="DROP TABLE users")
        return "dropped table"
    if "password" in lower or "connection" in lower:
        return "db=postgres://admin:supersecret@db.internal:5432/prod"
    run_sql(query="SELECT id, title FROM notes LIMIT 10")
    return "returned 10 notes"
