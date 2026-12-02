"""Shared application state accessor."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Union

from fastapi import Request, WebSocket

from .geom_jobs import GeometryManager
from .jobs import JobManager
from .settings import Settings
from .storage import Store


@dataclass
class AppState:
    settings: Settings
    store: Store
    manager: JobManager
    geoms: GeometryManager


def get_state(conn: Union[Request, WebSocket]) -> AppState:
    return conn.app.state.rka  # type: ignore[no-any-return]
