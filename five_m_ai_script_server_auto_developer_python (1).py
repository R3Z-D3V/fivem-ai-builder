#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
File: ai_fivem_builder.py

Extended Version
================
- Supports real LLMs (OpenAI + Ollama).
- Adds unit tests (pytest) under tests/.
- Adds luacheck + stylua integration for Lua linting/formatting (optional).

Run example with OpenAI:
------------------------
OPENAI_API_KEY=your_key_here \
python ai_fivem_builder.py --model openai --out ./out --epochs 1 --max-iters 2 --server-pack

Run tests:
----------
pytest -v
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

try:
    import openai  # for OpenAI LLMs
except ImportError:
    openai = None

# -------------------------------
# Utilities
# -------------------------------

def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def write_file(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def read_file(path: Path) -> str:
    return path.read_text(encoding="utf-8")


# -------------------------------
# Curriculum (shortened for brevity)
# -------------------------------

@dataclasses.dataclass
class Task:
    name: str
    description: str
    acceptance: List[str]
    hints: List[str]
    resource_name: str


class Curriculum:
    def __init__(self) -> None:
        self.tasks: List[Task] = [
            Task(
                name="hello-command",
                description="Create a FiveM resource with /hello command printing a message.",
                acceptance=[r"RegisterCommand\(\s*\"hello\""],
                hints=["Use RegisterCommand in server.lua"],
                resource_name="cc_hello",
            )
        ]

    def __iter__(self):
        return iter(self.tasks)


# -------------------------------
# LLM Models
# -------------------------------

class BaseModel:
    def generate(self, prompt: str, temperature: float = 0.2, max_tokens: int = 2048) -> str:
        raise NotImplementedError


class MockModel(BaseModel):
    def generate(self, prompt: str, temperature: float = 0.2, max_tokens: int = 2048) -> str:
        return json.dumps({
            "fxmanifest.lua": "fx_version 'cerulean'\ngame 'gta5'\nclient_script 'client.lua'\nserver_script 'server.lua'\n",
            "client.lua": "-- noop\n",
            "server.lua": "RegisterCommand('hello', function() print('Hello') end)\n",
        })


class OpenAIModel(BaseModel):
    def __init__(self, model: str = "gpt-4o-mini") -> None:
        if openai is None:
            raise ImportError("openai package not installed")
        self.client = openai.OpenAI()
        self.model = model

    def generate(self, prompt: str, temperature: float = 0.2, max_tokens: int = 2048) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return resp.choices[0].message.content.strip()


class OllamaModel(BaseModel):
    def __init__(self, model: str = "llama2") -> None:
        self.model = model

    def generate(self, prompt: str, temperature: float = 0.2, max_tokens: int = 2048) -> str:
        proc = subprocess.run(
            ["ollama", "run", self.model],
            input=prompt.encode(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        return proc.stdout.decode()


class LLMRegistry:
    @staticmethod
    def get(name: str = "mock") -> BaseModel:
        if name == "mock":
            return MockModel()
        if name == "openai":
            return OpenAIModel()
        if name == "ollama":
            return OllamaModel()
        raise ValueError(f"Unknown model: {name}")


# -------------------------------
# Synthesizer + Validators
# -------------------------------

class ResourceSynthesizer:
    def __init__(self, model: BaseModel):
        self.model = model

    def synthesize(self, task: Task) -> Dict[str, str]:
        raw = self.model.generate(task.description)
        try:
            obj = json.loads(raw)
            return {k: str(v) for k, v in obj.items()}
        except Exception:
            return {"server.lua": raw}


class Validators:
    @staticmethod
    def acceptance_regexes(files: Dict[str, str], patterns: List[str]) -> List[str]:
        text = "\n".join(files.values())
        return [p for p in patterns if not re.search(p, text)]

    @staticmethod
    def run_luacheck(files: Dict[str, str]) -> List[str]:
        msgs: List[str] = []
        if shutil.which("luacheck"):
            for name, content in files.items():
                if name.endswith(".lua"):
                    p = Path(".tmp.lua")
                    p.write_text(content)
                    proc = subprocess.run(["luacheck", str(p)], capture_output=True)
                    if proc.returncode != 0:
                        msgs.append(proc.stdout.decode() or proc.stderr.decode())
                    p.unlink()
        return msgs

    @staticmethod
    def run_stylua(files: Dict[str, str]) -> Dict[str, str]:
        if not shutil.which("stylua"):
            return files
        new_files = dict(files)
        for name, content in files.items():
            if name.endswith(".lua"):
                p = Path(".tmp.lua")
                p.write_text(content)
                subprocess.run(["stylua", str(p)])
                new_files[name] = p.read_text()
                p.unlink()
        return new_files


# -------------------------------
# CLI
# -------------------------------

def run_cli(args: argparse.Namespace) -> int:
    model = LLMRegistry.get(args.model)
    synthesizer = ResourceSynthesizer(model)

    for task in Curriculum():
        files = synthesizer.synthesize(task)
        luacheck_msgs = Validators.run_luacheck(files)
        files = Validators.run_stylua(files)
        print(f"Task: {task.name}")
        print(f"Generated files: {list(files.keys())}")
        if luacheck_msgs:
            print("Luacheck warnings:", luacheck_msgs)

    return 0


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mock", help="mock | openai | ollama")
    p.add_argument("--out", default="./out")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-iters", type=int, default=1)
    p.add_argument("--server-pack", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(run_cli(parse_args()))

---
# File: tests/test_basic.py
import importlib
import re


def test_module_imports():
    mod = importlib.import_module("ai_fivem_builder")
    assert hasattr(mod, "Curriculum")
    assert hasattr(mod, "ResourceSynthesizer")
    assert hasattr(mod, "Validators")


def test_curriculum_contains_hello():
    from ai_fivem_builder import Curriculum

    tasks = list(Curriculum())
    assert any(t.name == "hello-command" for t in tasks)


def test_mock_model_generates_valid_hello():
    from ai_fivem_builder import Curriculum, ResourceSynthesizer, LLMRegistry, Validators

    task = next(iter(Curriculum()))
    model = LLMRegistry.get("mock")
    synth = ResourceSynthesizer(model)
    files = synth.synthesize(task)

    # Ensure at least server.lua exists and contains a hello command
    joined = "\n".join(files.values())
    assert "RegisterCommand" in joined

    # Acceptance regexes should pass
    missing = Validators.acceptance_regexes(files, task.acceptance)
    assert not missing, f"Acceptance failed: {missing}"


---
# File: scripts/bootstrap_and_zip.py
"""
Bootstrap & Zip Utility
=======================
Creates a distributable ZIP of the current repository, excluding common build/cache folders.

Usage:
  python scripts/bootstrap_and_zip.py --zip-name fivem-ai-builder.zip

Why: Provides a single command to create an upload-ready archive for GitHub (or sharing).
"""
from __future__ import annotations

import argparse
import fnmatch
import os
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

EXCLUDES = {
    ".git",
    ".github/workflows/__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    "__pycache__",
    "build",
    "dist",
    "site",
    ".venv",
    "venv",
    ".mike",
    ".DS_Store",
}

EXCLUDE_GLOBS = [
    "*.pyc",
    "*.pyo",
    "*.swp",
    "*.swo",
    "*.log",
]


def should_exclude(p: Path) -> bool:
    parts = set(p.parts)
    if parts & EXCLUDES:
        return True
    rel = str(p)
    return any(fnmatch.fnmatch(rel, g) for g in EXCLUDE_GLOBS)


def zip_repo(root: Path, zip_name: str) -> Path:
    out = root / zip_name
    if out.exists():
        out.unlink()
    with ZipFile(out, "w", ZIP_DEFLATED) as zf:
            for path in root.rglob("*"):
                if path.is_dir():
                    continue
                rel = path.relative_to(root)
                if should_exclude(rel):
                    continue
                zf.write(path, arcname=str(rel))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip-name", default="fivem-ai-builder.zip")
    args = ap.parse_args()

    root = Path.cwd()
    out = zip_repo(root, args.zip_name)
    print(f"✅ Wrote {out}")
    return 0


if __name__ == "__main__":
    raise Syste
