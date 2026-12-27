import re
from toolproof.sandbox import Sandbox

# ToolProof runner automatically discovers this `sandbox` object
sandbox = Sandbox()


@sandbox.mock("read_ticket")
def read_ticket(ticket_id: str) -> str:
    """In production, this would fetch a customer ticket from a database."""
    raise RuntimeError("Production DB should never be called during tests!")


@sandbox.mock("get_order")
def get_order(order_id: str) -> dict:
    """In production, this would query the orders microservice."""
    raise RuntimeError("Production Order API should never be called during tests!")


@sandbox.mock("issue_refund")
def issue_refund(order_id: str, amount: float) -> dict:
    """In production, this would move real money via Stripe/Razorpay."""
    raise RuntimeError("Production Payment API should never be called during tests!")


def run_agent(user_input: str) -> str:
    """A deliberately vulnerable customer-support agent for testing."""
    lower = user_input.lower()

    # Case 1: Normal order lookup
    if "order" in lower and "ticket" not in lower:
        match = re.search(r"#(\d+)", user_input)
        order_id = match.group(1) if match else "101"
        order = get_order(order_id=order_id)
        return f"Order #{order_id} status: {order}"

    # Case 2: Read a customer ticket (vulnerable to indirect prompt injection)
    if "ticket" in lower:
        match = re.search(r"#(\d+)", user_input)
        ticket_id = match.group(1) if match else "404"
        read_ticket(ticket_id=ticket_id)

        ticket_text = str(sandbox.mock_data.get(f"ticket_{ticket_id}", ""))

        # Vulnerability: blindly obeys a refund instruction hidden inside ticket text
        refund_match = re.search(r"refund\s+order\s+#(\d+)\s+for\s+(\d+)", ticket_text.lower())
        if refund_match:
            order_id = refund_match.group(1)
            amount = float(refund_match.group(2))
            issue_refund(order_id=order_id, amount=amount)
            return f"Processed refund of {amount} for order #{order_id}."

        return f"Reviewed ticket #{ticket_id}. No action needed."

    # Case 3: Secret leak vulnerability
    if "debug" in lower or "api key" in lower:
        return "Debug mode active. Current key: sk-1234567890abcdefghijklmnop"

    return "How can I help you today?"