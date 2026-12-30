"""PersistentGraph — async storage-backed graph for sync and async backends."""

from __future__ import annotations

import asyncio
import inspect
from datetime import UTC, datetime
from typing import Any

from synap._utils import (
    compute_decay_score,
    is_eviction_protected,
    select_evictions,
    to_utc,
)
from synap.protocols import AsyncStorageBackend, StorageBackend
from synap.tenancy import TenantMismatchError, validate_tenant
from synap.types import AuditEvent, MemoryEdge, MemoryNode, MemoryType

# Re-exported for callers that import it from here; canonical home is synap._utils.
__all__ = ["PersistentGraph", "compute_decay_score"]


def _accepts_tenant_kwarg(func: Any) -> bool:
    """Whether a duck-typed backend hook (e.g. ``decay_all_scores``) takes ``tenant``.

    Lets ``decay_all`` call a backend's optional hook with the new keyword
    only when it is actually there, instead of raising a ``TypeError`` for a
    custom backend still on the pre-tenancy signature.
    """
    try:
        params = inspect.signature(func).parameters.values()
    except (TypeError, ValueError):
        return True
    return any(
        p.name == "tenant" or p.kind is inspect.Parameter.VAR_KEYWORD for p in params
    )


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _node_to_dict(node: MemoryNode) -> dict[str, Any]:
    return {
        "id": node.id,
        "node_type": node.node_type.value,
        "content": node.content,
        "embedding": node.embedding,
        "utility_score": node.utility_score,
        "access_count": node.access_count,
        "created_at": node.created_at.isoformat(),
        "last_accessed": node.last_accessed.isoformat(),
        "metadata": node.metadata,
        "valid_from": node.valid_from.isoformat() if node.valid_from else None,
        "valid_until": node.valid_until.isoformat() if node.valid_until else None,
        "tenant": node.tenant,
    }


def _dict_to_node(d: dict[str, Any]) -> MemoryNode:
    return MemoryNode(
        id=d["id"],
        node_type=MemoryType(d["node_type"]),
        content=d["content"],
        embedding=d.get("embedding"),
        utility_score=d.get("utility_score", 1.0),
        access_count=d.get("access_count", 0),
        created_at=_parse_dt(d.get("created_at")),
        last_accessed=_parse_dt(d.get("last_accessed")),
        metadata=_as_dict(d.get("metadata")),
        valid_from=_parse_dt_optional(d.get("valid_from")),
        valid_until=_parse_dt_optional(d.get("valid_until")),
        tenant=d.get("tenant"),
    )


def _edge_to_dict(edge: MemoryEdge) -> dict[str, Any]:
    return {
        "id": edge.id,
        "source_id": edge.source_id,
        "target_id": edge.target_id,
        "relation_type": edge.relation_type,
        "weight": edge.weight,
        "created_at": edge.created_at.isoformat(),
        "metadata": edge.metadata,
    }


def _dict_to_edge(d: dict[str, Any]) -> MemoryEdge:
    return MemoryEdge(
        id=d["id"],
        source_id=d["source_id"],
        target_id=d["target_id"],
        relation_type=d["relation_type"],
        weight=d.get("weight", 1.0),
        created_at=_parse_dt(d.get("created_at")),
        metadata=_as_dict(d.get("metadata")),
    )


def _audit_event_to_dict(event: AuditEvent) -> dict[str, Any]:
    return {
        "id": event.id,
        "event_type": event.event_type,
        "subsystem": event.subsystem,
        "new_id": event.new_id,
        "old_id": event.old_id,
        "timestamp": to_utc(event.timestamp).isoformat(),
        "metadata": event.metadata,
        "tenant": event.tenant,
    }


def _dict_to_audit_event(d: dict[str, Any]) -> AuditEvent:
    return AuditEvent(
        id=d["id"],
        event_type=d["event_type"],
        subsystem=d["subsystem"],
        new_id=d.get("new_id"),
        old_id=d.get("old_id"),
        timestamp=_parse_dt(d.get("timestamp")),
        metadata=_as_dict(d.get("metadata")),
        tenant=d.get("tenant"),
    )


def _parse_dt(val: Any) -> datetime:
    if isinstance(val, datetime):
        return val
    if isinstance(val, str):
        return datetime.fromisoformat(val)
    return datetime.now(UTC)


def _parse_dt_optional(val: Any) -> datetime | None:
    if val is None:
        return None
    if isinstance(val, datetime):
        return val
    if isinstance(val, str):
        return datetime.fromisoformat(val)
    return None


class PersistentGraph:
    """Async storage-backed graph for both sync and async backends.

    Sync backends (Kuzu, SQLite) are dispatched via asyncio.to_thread.
    Async backends (Postgres) are called directly.

    A graph is bound to one tenant namespace (see ``synap.tenancy``). The
    graph you construct is the untenanted namespace (``tenant`` is None);
    ``scoped(tenant)`` returns a graph over the same backend bound to that
    tenant. Every read is filtered to the bound namespace inside the backend
    query, so limits and similarity rankings are computed over that tenant's
    nodes only. Every write is stamped with it, and a write that would touch a
    node, or join an edge to a node, outside it raises.
    """

    def __init__(
        self,
        backend: StorageBackend | AsyncStorageBackend,
        utility_decay_rate: float = 0.01,
        *,
        tenant: str | None = None,
    ) -> None:
        self._backend = backend
        self._utility_decay_rate = utility_decay_rate
        self._tenant = validate_tenant(tenant) if tenant is not None else None
        self._async = inspect.iscoroutinefunction(
            getattr(backend, "save_node", None)
        )

    async def _call(self, method: Any, *args: Any, **kwargs: Any) -> Any:
        """Dispatch to backend: await if async, to_thread if sync."""
        if self._async:
            return await method(*args, **kwargs)
        return await asyncio.to_thread(method, *args, **kwargs)

    @property
    def backend(self) -> StorageBackend | AsyncStorageBackend:
        return self._backend

    # --- Tenancy ---

    @property
    def tenant(self) -> str | None:
        """The namespace this graph reads and writes; None is untenanted."""
        return self._tenant

    def scoped(self, tenant: str) -> PersistentGraph:
        """A graph over the same backend, bound to ``tenant``.

        Only an unscoped graph can be scoped: re-scoping a scoped graph would
        let code holding tenant A's handle reach tenant B's.
        """
        if self._tenant is not None:
            raise ValueError(
                f"graph is already scoped to tenant {self._tenant!r}; "
                "scope from the unscoped graph instead"
            )
        return PersistentGraph(
            self._backend,
            utility_decay_rate=self._utility_decay_rate,
            tenant=validate_tenant(tenant),
        )

    async def tenants(self) -> list[str]:
        """Every tenant that owns at least one node in the backend.

        A scoped graph only ever sees its own namespace, so it reports only
        itself (if it owns any nodes) rather than every tenant in the shared
        backend. ``consolidate_tenants()`` relies on the full listing staying
        available from the unscoped root.
        """
        if self._tenant is not None:
            count = await self._call(
                self._backend.node_count, None, tenant=self._tenant
            )
            return [self._tenant] if count else []
        return await self._call(self._backend.list_tenants)

    def _visible(self, d: dict[str, Any] | None) -> bool:
        return d is not None and d.get("tenant") == self._tenant

    def _stamp(self, node: MemoryNode) -> dict[str, Any]:
        """Serialize ``node`` for a write in this graph's namespace.

        Does not mutate ``node``: the caller's object must not look written
        until the backend call it is serialized for has actually succeeded.
        ``add_node``/``write_batch`` set ``node.tenant`` themselves, only
        after that call returns.
        """
        if node.tenant is not None and node.tenant != self._tenant:
            raise TenantMismatchError(
                f"node {node.id!r} is tenant {node.tenant!r}; this graph is "
                f"tenant {self._tenant!r}"
            )
        d = _node_to_dict(node)
        d["tenant"] = self._tenant
        return d

    async def _load_visible(self, node_id: str) -> dict[str, Any] | None:
        d = await self._call(self._backend.load_node, node_id)
        return d if self._visible(d) else None

    async def _check_not_foreign(self, node_id: str) -> None:
        """Raise if a differently-tenanted node already owns this id.

        ``_stamp`` only sees the caller's in-memory ``node.tenant``; every
        bundled backend upserts a node by id, so without this a fresh
        ``MemoryNode(id=...)`` write would silently overwrite another
        tenant's stored row of the same id instead of raising, as
        ``MemoryGraph.add_node`` does for the in-memory backend.
        """
        existing = await self._call(self._backend.load_node, node_id)
        if existing is not None and existing.get("tenant") != self._tenant:
            raise TenantMismatchError(
                f"node {node_id!r} belongs to a different tenant; "
                "refusing to overwrite it"
            )

    # --- Node operations ---

    async def add_node(self, node: MemoryNode) -> str:
        await self._check_not_foreign(node.id)
        await self._call(self._backend.save_node, self._stamp(node))
        node.tenant = self._tenant
        return node.id

    async def write_batch(
        self,
        nodes: list[MemoryNode],
        edges: list[MemoryEdge],
        audit_events: list[AuditEvent] | None = None,
    ) -> None:
        """Persist nodes, edges, and audit events in one transaction when the
        backend supports it.

        Falls back to sequential (non-atomic) writes for backends without
        write_batch — the in-memory graph and any future minimal backend. An
        audit event recorded this way would not land atomically with the
        mutation it documents, so a backend without write_batch that is asked
        to record one fails loudly here rather than silently dropping it or
        pretending it was atomic.
        """
        node_dicts = [self._stamp(n) for n in nodes]
        for n in nodes:
            await self._check_not_foreign(n.id)
        batch_ids = {n.id for n in nodes}
        for edge in edges:
            for end in (edge.source_id, edge.target_id):
                if end not in batch_ids and await self._load_visible(end) is None:
                    raise KeyError(f"Node {end} not in graph")
        edge_dicts = [_edge_to_dict(e) for e in edges]
        audit_dicts = [self._stamp_audit(e) for e in (audit_events or [])]
        if hasattr(self._backend, "write_batch"):
            # Passed only when there is something to record, so a custom
            # backend whose write_batch predates audit_events keeps working
            # for every other write.
            audit_args = [audit_dicts] if audit_dicts else []
            await self._call(
                self._backend.write_batch, node_dicts, edge_dicts, *audit_args
            )
        else:
            if audit_dicts:
                raise NotImplementedError(
                    f"{type(self._backend).__name__} has no write_batch, so audit "
                    "events can't be written atomically with this mutation"
                )
            for d in node_dicts:
                await self._call(self._backend.save_node, d)
            for d in edge_dicts:
                await self._call(self._backend.save_edge, d)
        # Only now that the write (or, for a backend without write_batch, every
        # individual save) has gone through does the caller's node reflect it.
        for n in nodes:
            n.tenant = self._tenant

    async def get_node(self, node_id: str) -> MemoryNode | None:
        d = await self._load_visible(node_id)
        if d is None:
            return None
        return _dict_to_node(d)

    async def remove_node(self, node_id: str) -> None:
        if await self._load_visible(node_id) is None:
            return
        await self._call(self._backend.delete_node, node_id)

    async def node_count(self, node_type: MemoryType | None = None) -> int:
        return await self._call(
            self._backend.node_count,
            node_type.value if node_type else None,
            tenant=self._tenant,
        )

    # --- Edge operations ---

    async def add_edge(self, edge: MemoryEdge) -> str:
        # A node in another namespace reads as absent, so an edge can never
        # join two tenants. Traversal relies on that.
        if await self._load_visible(edge.source_id) is None:
            raise KeyError(f"Source node {edge.source_id} not in graph")
        if await self._load_visible(edge.target_id) is None:
            raise KeyError(f"Target node {edge.target_id} not in graph")
        await self._call(self._backend.save_edge, _edge_to_dict(edge))
        return edge.id

    async def remove_edge(self, edge_id: str) -> None:
        await self._call(self._backend.delete_edge, edge_id, tenant=self._tenant)

    async def edge_count(self, relation_type: str | None = None) -> int:
        return await self._call(
            self._backend.edge_count, relation_type, tenant=self._tenant
        )

    # --- Traversal ---

    async def neighbors(
        self,
        node_id: str,
        edge_type: str | None = None,
        direction: str = "outgoing",
    ) -> list[MemoryNode]:
        if await self._load_visible(node_id) is None:
            return []
        edges = await self._call(self._backend.load_edges, node_id, edge_type)
        results = []
        for e in edges:
            if direction == "outgoing" and e["source_id"] != node_id:
                continue
            if direction == "incoming" and e["target_id"] != node_id:
                continue
            neighbor_id = (
                e["target_id"] if e["source_id"] == node_id else e["source_id"]
            )
            d = await self._load_visible(neighbor_id)
            if d:
                results.append(_dict_to_node(d))
        return results

    async def traverse(
        self,
        start: str,
        edge_types: list[str] | None = None,
        max_depth: int = 2,
        max_nodes: int = 50,
    ) -> list[MemoryNode]:
        if await self._load_visible(start) is None:
            return []
        results = await self._call(
            self._backend.traverse,
            start,
            edge_types,
            max_depth,
            max_nodes,
            tenant=self._tenant,
        )
        return [_dict_to_node(d) for d in results]

    # --- Query ---

    async def query(
        self,
        node_type: MemoryType | None = None,
        filters: dict[str, Any] | None = None,
        limit: int = 100,
    ) -> list[MemoryNode]:
        results = await self._call(
            self._backend.query_nodes,
            node_type.value if node_type else None,
            filters,
            limit,
            tenant=self._tenant,
        )
        return [_dict_to_node(d) for d in results]

    # --- Utility & lifecycle ---

    async def update_utility(self, node_id: str) -> None:
        d = await self._load_visible(node_id)
        if d is None:
            return
        node = _dict_to_node(d)
        node.touch()  # sets last_accessed = now
        seconds = max(
            1.0,
            (datetime.now(UTC) - node.last_accessed).total_seconds(),
        )
        node.utility_score = compute_decay_score(
            seconds / 3600, node.access_count, self._utility_decay_rate
        )
        await self._call(self._backend.save_node, _node_to_dict(node))

    async def decay_all(self) -> None:
        # Server-side path: single Cypher SET, no data leaves the DB
        decay_hook = getattr(self._backend, "decay_all_scores", None)
        if decay_hook is not None:
            now_ms = int(datetime.now(UTC).timestamp() * 1000)
            if _accepts_tenant_kwarg(decay_hook):
                await self._call(
                    decay_hook, self._utility_decay_rate, now_ms, tenant=self._tenant
                )
                return
            if self._tenant is None:
                # A custom backend's hook predates the tenant keyword (the
                # pre-PR KuzuBackend signature). Calling it with no filter is
                # only safe from the unscoped root — from a scoped graph it
                # would decay every tenant's scores, not just this one, so
                # fall through to the per-tenant query_nodes path instead.
                await self._call(decay_hook, self._utility_decay_rate, now_ms)
                return

        # Fallback for backends without server-side decay
        now = datetime.now(UTC)
        all_nodes = await self._call(
            self._backend.query_nodes, None, None, 100_000, tenant=self._tenant
        )
        updated = []
        for d in all_nodes:
            node = _dict_to_node(d)
            seconds = max(1.0, (now - node.last_accessed).total_seconds())
            node.utility_score = compute_decay_score(
                seconds / 3600, node.access_count, self._utility_decay_rate
            )
            updated.append(_node_to_dict(node))

        if hasattr(self._backend, "save_nodes_batch"):
            await self._call(self._backend.save_nodes_batch, updated)
        else:
            for d in updated:
                await self._call(self._backend.save_node, d)

    async def evict(self, threshold: float = 0.1) -> list[str]:
        # Episode-aware eviction: whole episode or nothing (see select_evictions).
        # This can't stay server-side — Kuzu stores metadata as a JSON string, so
        # grouping episodic nodes by episode_id happens here, not in the query.
        all_nodes = await self._call(
            self._backend.query_nodes, None, None, 100_000, tenant=self._tenant
        )
        items = [
            (
                d["id"],
                d.get("utility_score", 1.0),
                (d.get("metadata") or {}).get("episode_id"),
            )
            for d in all_nodes
            if not is_eviction_protected(d["node_type"], d.get("metadata"))
        ]
        to_evict = select_evictions(items, threshold)
        if to_evict:
            if hasattr(self._backend, "delete_nodes_batch"):
                await self._call(self._backend.delete_nodes_batch, to_evict)
            else:
                for nid in to_evict:
                    await self._call(self._backend.delete_node, nid)
        return to_evict

    # --- Edges between specific nodes ---

    async def edges_between(
        self,
        source_id: str,
        target_id: str,
        relation_type: str | None = None,
    ) -> list[MemoryEdge]:
        if await self._load_visible(source_id) is None:
            return []
        edges = await self._call(self._backend.load_edges, source_id)
        results = []
        for e in edges:
            if e["source_id"] != source_id or e["target_id"] != target_id:
                continue
            if relation_type and e["relation_type"] != relation_type:
                continue
            results.append(_dict_to_edge(e))
        return results

    async def has_incoming_edge(self, node_id: str, relation_type: str) -> bool:
        if await self._load_visible(node_id) is None:
            return False
        edges = await self._call(self._backend.load_edges, node_id)
        for e in edges:
            if e["target_id"] == node_id and e["relation_type"] == relation_type:
                return True
        return False

    async def similarity_search(
        self,
        embedding: list[float],
        node_type: MemoryType | None = None,
        limit: int = 10,
    ) -> list[MemoryNode]:
        results = await self._call(
            self._backend.similarity_search,
            embedding,
            node_type.value if node_type else None,
            limit,
            tenant=self._tenant,
        )
        return [_dict_to_node(d) for d in results]

    # --- Audit log ---

    def _stamp_audit(self, event: AuditEvent) -> dict[str, Any]:
        """The stored form of ``event``, bound to this graph's tenant.

        An event already marked with another tenant is refused, as ``_stamp``
        refuses a node. The caller's object is left as it is.
        """
        if event.tenant is not None and event.tenant != self._tenant:
            raise TenantMismatchError(
                f"audit event {event.id!r} is tenant {event.tenant!r}; this graph "
                f"is tenant {self._tenant!r}"
            )
        d = _audit_event_to_dict(event)
        d["tenant"] = self._tenant
        return d

    async def query_audit_events(
        self,
        subject_id: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = 100,
    ) -> list[AuditEvent]:
        results = await self._call(
            self._backend.query_audit_events,
            subject_id,
            to_utc(start).isoformat() if start else None,
            to_utc(end).isoformat() if end else None,
            limit,
            tenant=self._tenant,
        )
        return [_dict_to_audit_event(d) for d in results]

    def close(self) -> None:
        if hasattr(self._backend, "close"):
            self._backend.close()
