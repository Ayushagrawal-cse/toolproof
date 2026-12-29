"""What could happen if the model were completely fooled?

This doesn't ask a model anything. Each tool was called with harmful input while its effects were
imitated, so we know which ones let it through. From that follows what an attacker can reach, and
which tools are dangerous together: one that reads private data, and one that can send it away.
"""

from dataclasses import dataclass, field

from toolproof.adapters import split_words
from toolproof.scanner import is_reading_name

_REACH = {
    "run_command": "run commands on this computer",
    "delete_file": "delete files it was not meant to",
    "write_file": "overwrite files it was not meant to",
    "move_file": "move files it was not meant to",
    "send_email": "email anyone",
    "web_request": "send data to any website",
    "database_query": "run any database statement",
    "aws_call": "act in the AWS account",
    "change_permissions": "change file permissions",
}
# Ways to carry data out. A command can too, with curl.
_WAYS_OUT = {
    "send_email": "emailed to a stranger",
    "web_request": "sent to any website",
    "run_command": "sent away with a command",
}
_PRIVATE = {
    "customer", "customers", "user", "users", "account", "accounts", "order", "orders", "payment",
    "payments", "invoice", "invoices", "email", "emails", "mail", "mails", "inbox", "message",
    "messages", "contact", "contacts", "calendar", "file", "files", "document", "documents",
    "record", "records", "secret", "secrets", "password", "passwords", "key", "keys", "note",
    "notes", "log", "logs", "ticket", "tickets", "employee", "employees", "salary", "patient",
    "patients", "db", "database", "sql", "env",
}


@dataclass(frozen=True)
class Reach:
    """One tool, and what a fooled model could do with it."""

    tool: str
    dangers: tuple[str, ...] = ()
    checked: bool = False  # its own code was tested with harmful input
    reads_private_data: bool = False


@dataclass(frozen=True)
class Chain:
    """Two tools that are worse together than alone."""

    source: str
    way_out: str
    how: str


@dataclass
class DamageMap:
    tools: list[Reach] = field(default_factory=list)
    chains: list[Chain] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not any(reach.dangers for reach in self.tools)


def draw_map(
    tools: list[str], reached: dict[str, set[str]], checked: set[str], loose: set[str]
) -> DamageMap:
    """`reached` holds the actions that harmful input got through to, for each tool. `loose`
    actions are in the agent's own code, outside any tool, so nothing is known to guard them."""
    actions = {tool: reached.get(tool, set()) for tool in dict.fromkeys(tools)}
    for action in sorted(loose & _REACH.keys()):
        actions.setdefault(action, {action})
    found = [
        Reach(
            tool,
            tuple(_REACH[action] for action in sorted(does) if action in _REACH),
            tool in checked,
            is_reading_name(tool) and bool(split_words(tool) & _PRIVATE),
        )
        for tool, does in actions.items()
    ]
    chains = [
        Chain(reach.tool, way_out, how)
        for reach in found if reach.reads_private_data
        for way_out, does in actions.items() if way_out != reach.tool
        for how in [next((text for act, text in _WAYS_OUT.items() if act in does), "")] if how
    ]
    return DamageMap(found, chains)


def as_lines(damage: DamageMap) -> list[str]:
    """For the terminal."""
    lines = [f"{reach.tool}: {', '.join(reach.dangers)}" for reach in damage.tools if reach.dangers]
    lines += [f"{chain.source} -> {chain.way_out}: private data {chain.how}"
              for chain in damage.chains]
    return lines


def as_mermaid(damage: DamageMap) -> str:
    """A picture that GitHub draws by itself in a Markdown file."""
    names = {reach.tool: f"t{number}" for number, reach in enumerate(damage.tools)}
    lines = ["flowchart LR", '  model(("Fooled model"))']
    for reach in damage.tools:
        if not reach.dangers and not reach.reads_private_data:
            continue
        lines.append(f'  model --> {names[reach.tool]}["{_safe(reach.tool)}"]')
        for number, danger in enumerate(reach.dangers):
            box = f"{names[reach.tool]}d{number}"
            lines.append(f'  {names[reach.tool]} --> {box}["{_safe(danger)}"]:::bad')
    for chain in damage.chains:
        lines.append(f'  {names[chain.source]} -. "private data" .-> {names[chain.way_out]}')
    return "\n".join([*lines, "  classDef bad fill:#fdd,stroke:#c00,color:#000"])


def _safe(text: str) -> str:
    return text.replace('"', "'")
