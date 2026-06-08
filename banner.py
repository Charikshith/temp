"""TONY startup banner (rich + pyfiglet)."""

import os
import platform
import subprocess
from datetime import datetime

from pyfiglet import Figlet
from rich.align import Align
from rich.box import ROUNDED
from rich.console import Console, Group
from rich.panel import Panel
from rich.text import Text

# top -> bottom gold-to-red gradient (Iron Man)
NEON = ["#ffe06a", "#ffc233", "#f59410", "#e0561f", "#c01818", "#8c0f10"]

def _git_branch():
    try:
        out = subprocess.run(
            ["git", "rev-parse","--abbrev-ref", "HEAD"],capture_output=True, text=True,timeout=2)
        return out.stdout.strip() or None
    except Exception:
        return None

def _word_art(word, font="ansi_shadow", start=0):
    try:
        fig = Figlet(font=font, width=200)
    except Exception:
        fig = Figlet(width=200)
    t = Text()
    for i, line in enumerate(fig.renderText(word).rstrip("\n").split("\n")):
        t.append(line + "\n", style=f"bold {NEON[min(start + i, len(NEON) - 1)]}")
    return Align.center(t)


def _wordmark():
    # stack "MY" over "CLAUDE" (like NANO / CLAUDE) so each word fits the panel
    return Group(_word_art("TONY", start=0))
    

def show_banner(model= None, console=None):
    console = console or Console()
    subtitle = Text("Claude Code > from Scratch\n Your own coding agent", style="#e8b23a", justify="center")
    bits = [f"{platform.python_version()}", f"{os.path.basename(os.getcwd())}"]
    branch = _git_branch()
    if branch:
        bits.append(f"- {branch}")
    if model:
        bits.append(f"- {model}")
    bits.append(f"| {datetime.now().strftime("%H:%M:%S")}")
    status = Text("   ".join(bits), style="#b58a2e", justify="center")

    tagline = Text("⚡ TONY — let's build something great.", style="bold #ffc233", justify="center")

    body = Group(_wordmark(), Text(), subtitle, Text(), status, Text(), tagline)

    console.print()
    console.print(Panel(body, box=ROUNDED, border_style="#e8a317", padding=(1,4)))
    console.print()