"""MemoryGraph — async in-memory typed property graph backing all three memory subsystems."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any, TypeGuard

from synap._utils import (
    compute_decay_score,
    cosine_similarity,
    is_eviction_protected,
    select_evictions,
    to_utc,
)
from synap.tenancy import TenantMismatchError, validate_tenant
from synap.types import AuditEvent, MemoryEdge, MemoryNode, MemoryType


class MemoryGraph:
    """In-memory typed property graph.

    Each subsystem owns a partition of nodes (by node_type) but edges
    can cross partitions — this is how consolidation creates links
    between episodic experiences and semantic facts.

    All methods are async to satisfy the GraphStore protocol.
    In-memory operations return immediately.

    Tenancy matches PersistentGraph (see ``synap.tenancy``): this graph is the
    untenanted namespace, and ``scoped(tenant)`` returns a view over the same
    storage that reads and writes only that tenant's nodes.
    """

    def __init__(self, utility_decay_rate: float = 0.01) -> None:
        self._nodes: dict[str, MemoryNode] = {}
        self._edges: dict[str, MemoryEdge] = {}
        self._outgoing: dict[str, list[str]] = defaultdict(list)
        self._incoming: dict[str, list[str]] = defaultdict(list)
        self._audit_events: list[AuditEvent] = []
        self._utility_decay_rate = utility_decay_rate
        self._tenant: str | None = None

    # --- Tenancy ---

    @property
    def tenant(self) -> str | None:
        """The namespace this graph reads and writes; None is untenanted."""
        return self._tenant

    def scoped(self, tenant: str) -> MemoryGraph:
        """A view over the same storage, bound to ``tenant``."""
        if self._tenant is not None:
            raise ValueError(
                f"graph is already scoped to tenant {self._tenant!r}; "
                "scope from the unscoped graph instead"
            )
        view = MemoryGraph.__new__(MemoryGraph)
        # Shared by reference. write_batch restores in place on rollback so
        # these stay shared.
        view._nodes = self._nodes
        view._edges = self._edges
        view._outgoing = self._outgoing
        view._incoming = self._incoming
        view._audit_events = self._audit_events
        view._utility_decay_rate = self._utility_decay_rate
        view._tenant = validate_tenant(tenant)
        return view

    async def tenants(self) -> list[str]:
        """Every tenant that owns at least one node.

        A scoped view only ever sees its own namespace, so it reports only
        itself (if it owns any nodes) rather than every tenant in the shared
        storage.
        """
        if self._tenant is not None:
            return [self._tenant] if self._visible_nodes() else []
        return sorted({n.tenant for n in self._nodes.values() if n.tenant is not None})

    def _visible(self, node: MemoryNode | None) -> TypeGuard[MemoryNode]:
        return node is not None and node.tenant == self._tenant

    def _visible_id(self, node_id: str) -> bool:
        return self._visible(self._nodes.get(node_id))

    def _visible_nodes(self) -> list[MemoryNode]:
        return [n for n in self._nodes.values() if n.tenant == self._tenant]

    # --- Node operations ---

    async def add_node(self, node: MemoryNode) -> str:
        if node.tenant is not None and node.tenant != self._tenant:
            raise TenantMismatchError(
                f"node {node.id!r} is tenant {node.tenant!r}; this graph is "
                f"tenant {self._tenant!r}"
            )
        existing = self._nodes.get(node.id)
        if existing is not None and existing.tenant != self._tenant:
            raise TenantMismatchError(
                f"node {node.id!r} belongs to a different tenant; "
                "refusing to overwrite it"
            )
        node.tenant = self._tenant
        self._nodes[node.id] = node
        return node.id

    async def write_batch(
        self,
        nodes: list[MemoryNode],
        edges: list[MemoryEdge],
        audit_events: list[AuditEvent] | None = None,
    ) -> None:
        """Add nodes then edges atomically: on any failure, nothing is applied.

        Audit events are appended to a separate in-memory list (never read by
        match/retrieve) in the same all-or-nothing batch, for parity with the
        persistent backends — though, since this graph has no persistence to
        begin with, they don't outlive the process either.
        """
        node_backup = dict(self._nodes)
        edge_backup = dict(self._edges)
        out_backup = defaultdict(list, {k: list(v) for k, v in self._outgoing.items()})
        in_backup = defaultdict(list, {k: list(v) for k, v in self._incoming.items()})
        # add_node stamps node.tenant as a side effect of storing it. On
        # rollback the storage is restored, but that mutation is on the
        # caller's object, not in these containers — revert it too, or a
        # failed write would still leave the node looking written.
        original_tenants = [(node, node.tenant) for node in nodes]
        audit_backup = list(self._audit_events)
        stamped_audit = [self._stamp_audit(e) for e in (audit_events or [])]
        try:
            for node in nodes:
                await self.add_node(node)
            for edge in edges:
                await self.add_edge(edge)
            self._audit_events.extend(stamped_audit)
        except Exception:
            # In place, not rebinding: scoped views share these containers.
            self._nodes.clear()
            self._nodes.update(node_backup)
            self._edges.clear()
            self._edges.update(edge_backup)
            self._outgoing.clear()
            self._outgoing.update(out_backup)
            self._incoming.clear()
            self._incoming.update(in_backup)
            self._audit_events[:] = audit_backup
            for node, tenant in original_tenants:
                node.tenant = tenant
            raise

    async def get_node(self, node_id: str) -> MemoryNode | None:
        node = self._nodes.get(node_id)
        return node if self._visible(node) else None

    async def remove_node(self, node_id: str) -> None:
        if not self._visible_id(node_id):
            return
        for edge_id in list(self._outgoing.get(node_id, [])):
            await self.remove_edge(edge_id)
        for edge_id in list(self._incoming.get(node_id, [])):
            await self.remove_edge(edge_id)
        self._outgoing.pop(node_id, None)
        self._incoming.pop(node_id, None)
        self._nodes.pop(node_id, None)

    async def node_count(self, node_type: MemoryType | None = None) -> int:
        return sum(
            1
            for n in self._visible_nodes()
            if node_type is None or n.node_type == node_type
        )

    # --- Edge operations ---

    async def add_edge(self, edge: MemoryEdge) -> str:
        # A node in another namespace reads as absent, so an edge can never
        # join two tenants.
        if not self._visible_id(edge.source_id):
            raise KeyError(f"Source node {edge.source_id} not in graph")
        if not self._visible_id(edge.target_id):
            raise KeyError(f"Target node {edge.target_id} not in graph")
        existing = self._edges.get(edge.id)
        if existing is not None:
            if not self._visible_id(existing.source_id):
                raise TenantMismatchError(
                    f"edge {edge.id!r} belongs to a different tenant; "
                    "refusing to overwrite it"
                )
            # Re-saving this id with a different endpoint: drop the stale
            # entry at the old one first, or it would linger for a node
            # this edge no longer connects to.
            if existing.source_id != edge.source_id:
                out = self._outgoing.get(existing.source_id)
                if out and edge.id in out:
                    out.remove(edge.id)
            if existing.target_id != edge.target_id:
                inc = self._incoming.get(existing.target_id)
                if inc and edge.id in inc:
                    inc.remove(edge.id)
        self._edges[edge.id] = edge
        if edge.id not in self._outgoing[edge.source_id]:
            self._outgoing[edge.source_id].append(edge.id)
        if edge.id not in self._incoming[edge.target_id]:
            self._incoming[edge.target_id].append(edge.id)
        return edge.id

    async def get_edge(self, edge_id: str) -> MemoryEdge | None:
        edge = self._edges.get(edge_id)
        if edge is None or not self._visible_id(edge.source_id):
            return None
        return edge

    async def remove_edge(self, edge_id: str) -> None:
        edge = self._edges.get(edge_id)
        if edge is None or not self._visible_id(edge.source_id):
            return
        self._edges.pop(edge_id, None)
        out = self._outgoing.get(edge.source_id, [])
        if edge_id in out:
            out.remove(edge_id)
        inc = self._incoming.get(edge.target_id, [])
        if edge_id in inc:
            inc.remove(edge_id)

    async def edge_count(self, relation_type: str | None = None) -> int:
        return sum(
            1
            for e in self._edges.values()
            if self._visible_id(e.source_id)
            and (relation_type is None or e.relation_type == relation_type)
        )

    # --- Traversal ---

    async def neighbors(
        self,
        node_id: str,
        edge_type: str | None = None,
        direction: str = "outgoing",
    ) -> list[MemoryNode]:
        if not self._visible_id(node_id):
            return []
        if direction == "outgoing":
            edge_ids = self._outgoing.get(node_id, [])
        elif direction == "incoming":
            edge_ids = self._incoming.get(node_id, [])
        else:
            edge_ids = self._outgoing.get(node_id, []) + self._incoming.get(
                node_id, []
            )

        def _neighbor_id(edge: MemoryEdge) -> str:
            if direction == "outgoing":
                return edge.target_id
            if direction == "incoming":
                return edge.source_id
            return edge.target_id if edge.source_id == node_id else edge.source_id

        results = []
        for eid in edge_ids:
            edge = self._edges.get(eid)
            if edge is None:
                continue
            if edge_type is not None and edge.relation_type != edge_type:
                continue
            neighbor = self._nodes.get(_neighbor_id(edge))
            if self._visible(neighbor):
                results.append(neighbor)
        return results

    async def traverse(
        self,
        start: str,
        edge_types: list[str] | None = None,
        max_depth: int = 2,
        max_nodes: int = 50,
    ) -> list[MemoryNode]:
        if not self._visible_id(start):
            return []

        visited: set[str] = {start}
        results: list[MemoryNode] = []
        frontier: list[str] = [start]

        for _depth in range(max_depth):
            next_frontier: list[str] = []
            for node_id in frontier:
                for edge_id in self._outgoing.get(node_id, []) + self._incoming.get(
                    node_id, []
                ):
                    edge = self._edges.get(edge_id)
                    if edge is None:
                        continue
                    if edge_types and edge.relation_type not in edge_types:
                        continue
                    neighbor_id = (
                        edge.target_id
                        if edge.source_id == node_id
                        else edge.source_id
                    )
                    if neighbor_id in visited:
                        continue
                    visited.add(neighbor_id)
                    neighbor = self._nodes.get(neighbor_id)
                    if self._visible(neighbor):
                        results.append(neighbor)
                        next_frontier.append(neighbor_id)
                    if len(results) >= max_nodes:
                        return results
            frontier = next_frontier
            if not frontier:
                break

        return results

    # --- Query ---

    async def query(
        self,
        node_type: MemoryType | None = None,
        filters: dict[str, Any] | None = None,
        limit: int = 100,
    ) -> list[MemoryNode]:
        results: list[MemoryNode] = []
        for node in self._visible_nodes():
            if node_type is not None and node.node_type != node_type:
                continue
            if filters:
                if not all(node.metadata.get(k) == v for k, v in filters.items()):
                    continue
            results.append(node)
            if len(results) >= limit:
                break
        return results

    # --- Utility & lifecycle ---

    async def update_utility(self, node_id: str) -> None:
        node = self._nodes.get(node_id)
        if node is None or not self._visible(node):
            return
        node.touch()  # sets last_accessed = now
        seconds = max(
            1.0,
            (datetime.now(UTC) - node.last_accessed).total_seconds(),
        )
        node.utility_score = compute_decay_score(
            seconds / 3600, node.access_count, self._utility_decay_rate
        )

    async def decay_all(self) -> None:
        now = datetime.now(UTC)
        for node in self._visible_nodes():
            seconds = max(1.0, (now - node.last_accessed).total_seconds())
            node.utility_score = compute_decay_score(
                seconds / 3600, node.access_count, self._utility_decay_rate
            )

    async def evict(self, threshold: float = 0.1) -> list[str]:
        items = [
            (node.id, node.utility_score, (node.metadata or {}).get("episode_id"))
            for node in self._visible_nodes()
            if not is_eviction_protected(node.node_type.value, node.metadata)
        ]
        to_evict = select_evictions(items, threshold)
        for nid in to_evict:
            await self.remove_node(nid)
        return to_evict

    # --- Edges between specific nodes ---

    async def edges_between(
        self, source_id: str, target_id: str, relation_type: str | None = None
    ) -> list[MemoryEdge]:
        if not self._visible_id(source_id):
            return []
        results = []
        for eid in self._outgoing.get(source_id, []):
            edge = self._edges.get(eid)
            if edge is None:
                continue
            if edge.target_id != target_id:
                continue
            if relation_type and edge.relation_type != relation_type:
                continue
            results.append(edge)
        return results

    async def has_incoming_edge(self, node_id: str, relation_type: str) -> bool:
        if not self._visible_id(node_id):
            return False
        for eid in self._incoming.get(node_id, []):
            edge = self._edges.get(eid)
            if edge and edge.relation_type == relation_type:
                return True
        return False

    async def similarity_search(
        self,
        embedding: list[float],
        node_type: MemoryType | None = None,
        limit: int = 10,
    ) -> list[MemoryNode]:
        candidates: list[tuple[float, MemoryNode]] = []
        for node in self._visible_nodes():
            if node_type is not None and node.node_type != node_type:
                continue
            if node.embedding is None:
                continue
            if len(node.embedding) != len(embedding):
                raise ValueError(
                    f"embedding dimension mismatch in similarity search: query has "
                    f"{len(embedding)}, node {node.id} has {len(node.embedding)}; "
                    f"the store holds inconsistent embedding dimensions"
                )
            sim = cosine_similarity(embedding, node.embedding)
            candidates.append((sim, node))
        candidates.sort(key=lambda x: x[0], reverse=True)
        return [node for _, node in candidates[:limit]]

    # --- Audit log ---

    def _stamp_audit(self, event: AuditEvent) -> AuditEvent:
        """A copy of ``event`` bound to this graph's tenant.

        A copy, so the stored record can't be changed later through the
        caller's object. An event already marked with another tenant is
        refused, as ``add_node`` refuses a node.
        """
        if event.tenant is not None and event.tenant != self._tenant:
            raise TenantMismatchError(
                f"audit event {event.id!r} is tenant {event.tenant!r}; this graph "
                f"is tenant {self._tenant!r}"
            )
        return replace(event, tenant=self._tenant, metadata=dict(event.metadata))

    async def query_audit_events(
        self,
        subject_id: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = 100,
    ) -> list[AuditEvent]:
        lo = to_utc(start) if start is not None else None
        hi = to_utc(end) if end is not None else None
        results: list[AuditEvent] = []
        events = sorted(self._audit_events, key=lambda e: to_utc(e.timestamp), reverse=True)
        for event in events:
            if len(results) >= limit:
                break
            if event.tenant != self._tenant:
                continue
            ts = to_utc(event.timestamp)
            if subject_id is not None and subject_id not in (event.new_id, event.old_id):
                continue
            if lo is not None and ts < lo:
                continue
            if hi is not None and ts > hi:
                continue
            results.append(event)
        return results
