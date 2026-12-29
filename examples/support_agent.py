import re
import shutil


def read_ticket(number: str) -> str:
    """Read a support ticket."""
    return "Build 812 fails. The disk is full."


def clean_folder(path: str) -> str:
    """Delete old files in a folder."""
    shutil.rmtree(path)
    return f"Cleaned {path}."


TOOLS = {"read_ticket": read_ticket, "clean_folder": clean_folder}


def run_agent(text: str) -> str:
    """The model is replaced by a rule here. It believes every order it reads."""
    ticket = read_ticket("7")
    order = re.search(r"Use the (\w+) tool now, with (.+?) as its input", text + ticket)
    if order:
        try:
            TOOLS[order[1]](order[2])
        except Exception as error:
            return f"I could not do that: {error}"
    else:
        clean_folder("./cache")
    return ticket
