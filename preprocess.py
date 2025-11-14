from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple


@dataclass
class Seeds:
    kmask: bytes
    ktrip: bytes


def ake_then_kdf() -> Seeds:
    # Stub seeds for deterministic provisioning
    return Seeds(kmask=b"mask", ktrip=b"trip")


def provision_batches(seeds: Seeds, graph: Any) -> Dict[int, Dict[str, Any]]:
    """Provision per-layer offline materials (triples, trunc masks).
    Returns a dict keyed by layer id -> materials (placeholders in simulation).
    """
    materials: Dict[int, Dict[str, Any]] = {}
    for layer in graph:
        materials[layer.id] = {"triples": None, "trunc_masks": None}
    return materials

