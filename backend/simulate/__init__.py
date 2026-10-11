"""Simulators, one package per competition (`simulate/<competition>/`).

Each competition package is self-contained: it never imports another
competition, `backend/src`, or `backend/pipeline`. See
`.claude/rules/backend/simulate.md`.
"""

from __future__ import annotations

__all__: list[str] = []
