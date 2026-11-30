"""
Fracton Storage Module
======================

KRONOS v2: a conceptual genealogy tree on the PAC-Lazy substrate.

Provides:
- KronosGraph: the genealogy tree (nodes, edges, ancestry, PAC conservation checks)
- KronosNode, KronosEdge: a concept (identity = confluence of its parents) and a relationship
- GeometricConfidence, KronosResponseGenerator: topology-based confidence and field-aware responses
- FDOSerializer: PAC delta <-> FDO format conversion
- TemporalIndex, EpisodeTracker: time-based retrieval and field evolution sequences
- GraphBackend, VectorBackend, BackendFactory: persistence (SQLite, Neo4j, ChromaDB, Qdrant)

KronosMemory and KronosBackend (v1) were removed in v2; the v1 code is archived in legacy/v1_rag/.

Example:
    from fracton.storage import KronosGraph, KronosNode

    graph = KronosGraph()
    graph.add_node(KronosNode(id="entropy", name="Entropy", definition="Disorder in a field."))
    graph.add_node(KronosNode(id="sec", name="Symbolic Entropy Collapse",
                              definition="Collapse driven by entropy.", parent_potentials=["entropy"]))

    graph.get_ancestors("sec")          # [KronosNode(id="entropy", ...)]
    graph.verify_conservation("sec")    # True
"""

# v2 Core Components
from .node import KronosNode, DocumentReference, CrystallizationEvent
from .edge import KronosEdge, RelationType as EdgeRelationType
from .confidence import GeometricConfidence
from .graph import KronosGraph
from .response_generator import KronosResponseGenerator, ResponseContext

# v1 Legacy (archived in legacy/v1_rag/, no longer importable)
# KronosBackend and KronosMemory were removed in v2. Use KronosGraph instead.
def __getattr__(name):
    _v1_removed = {"KronosBackend", "KronosMemory"}
    if name in _v1_removed:
        raise ImportError(
            f"{name} was removed in Fracton v2. "
            f"Use KronosGraph (from fracton.storage import KronosGraph) instead."
        )
    raise AttributeError(f"module 'fracton.storage' has no attribute {name}")

# Support components
from .fdo_serializer import FDOSerializer
from .temporal_index import TemporalIndex
from .episode_tracker import EpisodeTracker
from .backends import (
    GraphBackend,
    VectorBackend,
    BackendConfig,
)
from .backend_factory import BackendFactory, create_backends_from_env
from .embeddings import EmbeddingService, create_embedding_service, EMBEDDING_MODELS

__all__ = [
    # v2 Core Components
    'KronosNode',
    'DocumentReference',
    'CrystallizationEvent',
    'KronosEdge',
    'EdgeRelationType',
    'GeometricConfidence',
    'KronosGraph',
    'KronosResponseGenerator',
    'ResponseContext',

    # v1 Legacy (archived in legacy/v1_rag/)
    # 'KronosMemory',
    # 'PACMemoryNode',
    # 'NodeType',
    # 'RelationType',
    # 'ResonanceResult',
    # 'KronosBackend',

    # Support Components
    'FDOSerializer',
    'TemporalIndex',
    'EpisodeTracker',

    # Backend Abstraction
    'GraphBackend',
    'VectorBackend',
    'BackendConfig',
    'BackendFactory',
    'create_backends_from_env',

    # Embeddings
    'EmbeddingService',
    'create_embedding_service',
    'EMBEDDING_MODELS',
]
# Backend imports added in separate append
