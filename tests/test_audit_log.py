"""Append-only audit log for memory mutations (CH-760).

A durable record of supersession events, kept separate from the
working-memory graph so it survives eviction of the node(s) it names. The
backend-level tests use the same cross-backend fixture pattern as
test_backend_contract.py and test_episode_atomicity.py; the integration
tests exercise it through ProceduralMemory.register() and
SemanticMemory.store(), the two call sites that currently produce events.
"""

from __future__ import annotations

import inspect
import os
import uuid
from datetime import UTC, datetime, timedelta, timezone

import pytest

from synap.backends.kuzu import KuzuBackend
from synap.backends.postgres import PostgresBackend
from synap.backends.sqlite import SQLiteBackend
from synap.facade import CognitiveMemory
from synap.graph import MemoryGraph
from synap.persistent_graph import PersistentGraph
from synap.procedural import ProceduralMemory
from synap.semantic import SemanticMemory
from synap.types import AuditEvent, MemoryEdge, MemoryNode, MemoryType, Procedure
from tests.conftest import FakeEmbedder, FakeLLM
from tests.pg_pool import AVAILABLE as PG_AVAILABLE
from tests.pg_pool import open_pool

DSN = os.environ.get("SYNAP_TEST_POSTGRES_DSN")


async def _call(backend, method: str, *args, **kwargs):
    """Invoke a backend method uniformly, awaiting async backends."""
    result = getattr(backend, method)(*args, **kwargs)
    if inspect.iscoroutine(result):
        return await result
    return result


def _node(id: str) -> dict:
    return {
        "id": id,
        "node_type": "semantic",
        "content": f"content {id}",
        "embedding": [0.1, 0.2, 0.3],
        "utility_score": 1.0,
        "access_count": 0,
        "created_at": "2026-01-01T00:00:00+00:00",
        "last_accessed": "2026-01-01T00:00:00+00:00",
        "metadata": {},
    }


def _audit(id: str, new_id: str | None, old_id: str | None, ts: str) -> dict:
    return {
        "id": id,
        "event_type": "supersession",
        "subsystem": "semantic",
        "new_id": new_id,
        "old_id": old_id,
        "timestamp": ts,
        "metadata": {"note": id},
    }


@pytest.fixture(params=["kuzu", "sqlite", "postgres"])
async def backend(request, tmp_path):
    name = request.param
    if name == "kuzu":
        b = KuzuBackend(tmp_path / "graph", embedding_dim=3)
        try:
            yield b
        finally:
            b.close()
    elif name == "sqlite":
        b = SQLiteBackend(tmp_path / "graph.db")
        try:
            yield b
        finally:
            b.close()
    else:
        if not PG_AVAILABLE or not DSN:
            pytest.skip("set SYNAP_TEST_POSTGRES_DSN (with psycopg) for Postgres audit log parity")
        prefix = f"aud_{uuid.uuid4().hex[:12]}_"
        pool = await open_pool(DSN)
        b = PostgresBackend(pool, embedding_dim=3, table_prefix=prefix)
        await b.init()
        try:
            yield b
        finally:
            async with pool.connection() as conn:
                await conn.execute(f"DROP TABLE IF EXISTS {prefix}edges CASCADE")
                await conn.execute(f"DROP TABLE IF EXISTS {prefix}nodes CASCADE")
                await conn.execute(f"DROP TABLE IF EXISTS {prefix}audit_log CASCADE")
            await pool.close()


# --- Cross-backend contract ---


async def test_write_batch_persists_audit_events(backend):
    events = [_audit("a1", "new1", "old1", "2026-01-01T00:00:00+00:00")]
    await _call(backend, "write_batch", [], [], events)

    found = await _call(backend, "query_audit_events")
    assert [e["id"] for e in found] == ["a1"]


async def test_audit_write_is_atomic_with_the_mutation_it_documents(backend):
    """A write_batch that fails on the node write must not leave the audit
    record behind with no mutation for it to describe."""
    good = _node("n1")
    bad = {"id": "n2", "node_type": "semantic"}  # missing 'content' -> raises
    events = [_audit("a1", "n2", "n1", "2026-01-01T00:00:00+00:00")]

    with pytest.raises(Exception):
        await _call(backend, "write_batch", [good, bad], [], events)

    assert await _call(backend, "query_audit_events") == []
    assert await _call(backend, "node_count") == 0, "partial write was persisted"


async def test_audit_events_survive_eviction_of_the_nodes_they_reference(backend):
    await _call(backend, "save_node", _node("n1"))
    events = [_audit("a1", "n1", None, "2026-01-01T00:00:00+00:00")]
    await _call(backend, "write_batch", [], [], events)

    await _call(backend, "delete_node", "n1")
    assert await _call(backend, "load_node", "n1") is None  # evicted

    found = await _call(backend, "query_audit_events", subject_id="n1")
    assert [e["id"] for e in found] == ["a1"], "audit record lost when its node was evicted"


async def test_query_by_subject_id_matches_either_side_of_the_lineage(backend):
    events = [
        _audit("a1", "new1", "old1", "2026-01-01T00:00:00+00:00"),
        _audit("a2", "new2", "old2", "2026-01-02T00:00:00+00:00"),
    ]
    await _call(backend, "write_batch", [], [], events)

    assert [e["id"] for e in await _call(backend, "query_audit_events", subject_id="new1")] == ["a1"]
    assert [e["id"] for e in await _call(backend, "query_audit_events", subject_id="old2")] == ["a2"]
    assert await _call(backend, "query_audit_events", subject_id="nope") == []


async def test_query_by_time_range(backend):
    events = [
        _audit("a1", "n1", None, "2026-01-01T00:00:00+00:00"),
        _audit("a2", "n2", None, "2026-06-01T00:00:00+00:00"),
        _audit("a3", "n3", None, "2026-12-01T00:00:00+00:00"),
    ]
    await _call(backend, "write_batch", [], [], events)

    in_range = await _call(
        backend,
        "query_audit_events",
        start="2026-02-01T00:00:00+00:00",
        end="2026-07-01T00:00:00+00:00",
    )
    assert [e["id"] for e in in_range] == ["a2"]


async def test_query_orders_most_recent_first(backend):
    events = [
        _audit("a_old", "n1", None, "2026-01-01T00:00:00+00:00"),
        _audit("a_new", "n2", None, "2026-06-01T00:00:00+00:00"),
    ]
    await _call(backend, "write_batch", [], [], events)

    found = await _call(backend, "query_audit_events")
    assert [e["id"] for e in found] == ["a_new", "a_old"]


async def test_query_respects_limit(backend):
    events = [
        _audit(f"a{i}", f"n{i}", None, f"2026-01-{i + 1:02d}T00:00:00+00:00")
        for i in range(5)
    ]
    await _call(backend, "write_batch", [], [], events)

    assert len(await _call(backend, "query_audit_events", limit=2)) == 2
    assert await _call(backend, "query_audit_events", limit=0) == []


async def test_audit_write_is_append_only(backend):
    """No update path: an event whose id already exists fails the write
    rather than silently overwriting the prior record."""
    event = _audit("dup", "n1", None, "2026-01-01T00:00:00+00:00")
    await _call(backend, "write_batch", [], [], [event])

    with pytest.raises(Exception):
        await _call(
            backend, "write_batch", [], [], [dict(event, metadata={"changed": True})]
        )

    found = await _call(backend, "query_audit_events", subject_id="n1")
    assert len(found) == 1
    assert found[0]["metadata"] == {"note": "dup"}, "a colliding id overwrote the original record"


async def test_time_range_in_a_non_utc_zone(backend):
    """SQLite and Kuzu compare timestamps as strings, so a window given in
    another zone must be converted to UTC before it reaches the backend."""
    graph = PersistentGraph(backend=backend)
    ny = timezone(timedelta(hours=-5))
    event = AuditEvent(
        event_type="supersession",
        subsystem="semantic",
        new_id="n1",
        timestamp=datetime(2026, 12, 16, 3, 0, tzinfo=UTC),  # 22:00 NY on the 15th
    )
    await graph.write_batch([], [], [event])

    inside = await graph.query_audit_events(
        start=datetime(2026, 12, 15, 21, 0, tzinfo=ny),
        end=datetime(2026, 12, 15, 23, 0, tzinfo=ny),
    )
    assert [e.id for e in inside] == [event.id]

    before = await graph.query_audit_events(
        end=datetime(2026, 12, 15, 21, 0, tzinfo=ny)
    )
    assert before == []


async def test_events_round_trip_through_persistent_graph(backend):
    graph = PersistentGraph(backend=backend)
    older = AuditEvent(
        event_type="supersession", subsystem="procedural", new_id="v2", old_id="v1",
        timestamp=datetime(2026, 1, 1, 0, 0, 0, 500_000, tzinfo=UTC),
        metadata={"task_type": "classify"},
    )
    newer = AuditEvent(
        event_type="supersession", subsystem="procedural", new_id="v3", old_id="v2",
        timestamp=datetime(2026, 1, 1, 0, 0, 1, tzinfo=UTC),
    )
    await graph.write_batch([], [], [older, newer])

    found = await graph.query_audit_events(subject_id="v2")
    assert [e.id for e in found] == [newer.id, older.id]
    assert found[1].timestamp == older.timestamp
    assert found[1].metadata == {"task_type": "classify"}


# --- In-memory graph parity ---


async def test_memorygraph_accepts_a_naive_time_bound():
    graph = MemoryGraph()
    event = AuditEvent(
        event_type="supersession", subsystem="semantic", new_id="n1",
        timestamp=datetime(2026, 6, 1, tzinfo=UTC),
    )
    await graph.write_batch([], [], [event])

    found = await graph.query_audit_events(start=datetime(2026, 1, 1))
    assert [e.id for e in found] == [event.id]


async def test_memorygraph_write_batch_and_query():
    graph = MemoryGraph()
    node = MemoryNode(id="n1", content="c", node_type=MemoryType.SEMANTIC)
    event = AuditEvent(
        event_type="supersession", subsystem="semantic", new_id="n1", old_id="n0"
    )
    await graph.write_batch([node], [], [event])

    assert [e.id for e in await graph.query_audit_events(subject_id="n1")] == [event.id]
    assert [e.id for e in await graph.query_audit_events(subject_id="n0")] == [event.id]
    assert await graph.query_audit_events(subject_id="nope") == []


async def test_memorygraph_audit_rollback_on_failed_write():
    graph = MemoryGraph()
    bad_edge = MemoryEdge(
        source_id="missing", target_id="also-missing", relation_type="supersedes"
    )
    event = AuditEvent(event_type="supersession", subsystem="semantic", new_id="n1")

    with pytest.raises(KeyError):
        await graph.write_batch([], [bad_edge], [event])

    assert await graph.query_audit_events() == []


async def test_memorygraph_audit_survives_node_removal():
    graph = MemoryGraph()
    node = MemoryNode(id="n1", content="c", node_type=MemoryType.SEMANTIC)
    event = AuditEvent(event_type="supersession", subsystem="semantic", new_id="n1")
    await graph.write_batch([node], [], [event])

    await graph.remove_node("n1")

    found = await graph.query_audit_events(subject_id="n1")
    assert [e.id for e in found] == [event.id]


async def test_memorygraph_audit_time_range_and_limit():
    def ev(new_id: str, ts: datetime) -> AuditEvent:
        return AuditEvent(
            event_type="create", subsystem="semantic", new_id=new_id, timestamp=ts
        )

    graph = MemoryGraph()
    events = [
        ev("n1", datetime(2026, 1, 1, tzinfo=UTC)),
        ev("n2", datetime(2026, 6, 1, tzinfo=UTC)),
        ev("n3", datetime(2026, 12, 1, tzinfo=UTC)),
    ]
    await graph.write_batch([], [], events)

    in_range = await graph.query_audit_events(
        start=datetime(2026, 2, 1, tzinfo=UTC), end=datetime(2026, 7, 1, tzinfo=UTC)
    )
    assert [e.new_id for e in in_range] == ["n2"]

    newest_only = await graph.query_audit_events(limit=1)
    assert [e.new_id for e in newest_only] == ["n3"]
    assert await graph.query_audit_events(limit=0) == []


# --- Integration: the two call sites that produce events ---


def _proc(task_type: str, description: str, fields: list[str]) -> Procedure:
    return Procedure(
        task_type=task_type, description=description, schema={}, field_ordering=fields
    )


async def test_procedural_supersession_writes_audit_event():
    graph, embedder = MemoryGraph(), FakeEmbedder()
    proc = ProceduralMemory(graph=graph, embedding_provider=embedder)
    v1 = _proc("classify", "Classify v1", ["evidence", "classification"])
    v2 = _proc("classify", "Classify v2", ["evidence_for", "classification"])
    await proc.register(v1)
    await proc.register(v2)

    events = await graph.query_audit_events(subject_id=v2.id)
    assert len(events) == 1
    event = events[0]
    assert event.event_type == "supersession"
    assert event.subsystem == "procedural"
    assert event.new_id == v2.id
    assert event.old_id == v1.id
    assert event.metadata["task_type"] == "classify"

    # The same record is found from the retired version's id too.
    assert [e.id for e in await graph.query_audit_events(subject_id=v1.id)] == [event.id]


async def test_procedural_supersession_audit_survives_eviction_of_retired_version():
    graph, embedder = MemoryGraph(), FakeEmbedder()
    proc = ProceduralMemory(graph=graph, embedding_provider=embedder)
    v1 = _proc("classify", "Classify v1", ["evidence", "classification"])
    v2 = _proc("classify", "Classify v2", ["evidence_for", "classification"])
    await proc.register(v1)
    await proc.register(v2)

    await graph.remove_node(v1.id)  # the retired version is evicted

    events = await graph.query_audit_events(subject_id=v1.id)
    assert len(events) == 1, "audit record lost when the retired node was evicted"


async def test_semantic_supersession_writes_audit_event():
    graph = MemoryGraph()
    sem = SemanticMemory(graph, FakeEmbedder(), FakeLLM())
    v1_id = await sem.store("Policy X is in effect")
    v2_id = await sem.store("Policy X is no longer in effect")

    events = await graph.query_audit_events(subject_id=v2_id)
    assert len(events) == 1
    event = events[0]
    assert event.event_type == "supersession"
    assert event.subsystem == "semantic"
    assert event.new_id == v2_id
    assert event.old_id == v1_id


async def test_semantic_plain_store_writes_no_audit_event():
    """A store that doesn't supersede anything (no contradiction detected)
    produces no event — only a real mutation gets audited."""
    graph = MemoryGraph()
    sem = SemanticMemory(graph, FakeEmbedder(), FakeLLM())
    await sem.store("Policy X is in effect")

    assert await graph.query_audit_events() == []


# --- Facade entry point ---


async def test_facade_audit_events_reaches_the_underlying_graph():
    graph = MemoryGraph()
    embedder = FakeEmbedder()
    llm = FakeLLM()
    domain = SemanticMemory(graph=graph, embedding_provider=embedder, llm_provider=llm)
    memory = CognitiveMemory(
        domain=domain,
        embedding_provider=embedder,
        llm_provider=llm,
        graph=graph,
    )

    v1_id = await domain.store("Policy X is in effect")
    v2_id = await domain.store("Policy X is no longer in effect")

    events = await memory.audit_events(subject_id=v2_id)
    assert len(events) == 1
    assert events[0].new_id == v2_id
    assert events[0].old_id == v1_id


# --- Consumer-chosen snapshot of the retired version ---


def _keep_schema(node: MemoryNode) -> dict:
    return {
        "schema": node.metadata["schema"],
        "field_ordering": node.metadata["field_ordering"],
    }


@pytest.fixture(params=["kuzu", "sqlite", "postgres"])
async def graph8(request, tmp_path):
    """A PersistentGraph per backend, sized for FakeEmbedder's 8 dimensions."""
    name = request.param
    if name == "kuzu":
        b = KuzuBackend(tmp_path / "graph", embedding_dim=8)
        try:
            yield PersistentGraph(backend=b)
        finally:
            b.close()
    elif name == "sqlite":
        b = SQLiteBackend(tmp_path / "graph.db")
        try:
            yield PersistentGraph(backend=b)
        finally:
            b.close()
    else:
        if not PG_AVAILABLE or not DSN:
            pytest.skip("set SYNAP_TEST_POSTGRES_DSN (with psycopg) for Postgres audit log parity")
        prefix = f"aud8_{uuid.uuid4().hex[:12]}_"
        pool = await open_pool(DSN)
        b = PostgresBackend(pool, embedding_dim=8, table_prefix=prefix)
        await b.init()
        try:
            yield PersistentGraph(backend=b)
        finally:
            async with pool.connection() as conn:
                await conn.execute(f"DROP TABLE IF EXISTS {prefix}edges CASCADE")
                await conn.execute(f"DROP TABLE IF EXISTS {prefix}nodes CASCADE")
                await conn.execute(f"DROP TABLE IF EXISTS {prefix}audit_log CASCADE")
            await pool.close()


async def test_procedure_snapshot_survives_eviction_on_every_backend(graph8):
    proc = ProceduralMemory(graph8, FakeEmbedder(), audit_snapshot=_keep_schema)
    v1 = Procedure(
        task_type="classify", description="v1",
        schema={"evidence": {"type": "string"}}, field_ordering=["evidence"],
    )
    v2 = _proc("classify", "v2", ["evidence_for", "classification"])
    await proc.register(v1)
    await proc.register(v2)

    await graph8.remove_node(v1.id)  # the retired version is evicted

    [event] = await graph8.query_audit_events(subject_id=v1.id)
    assert event.metadata["snapshot"] == {
        "schema": {"evidence": {"type": "string"}},
        "field_ordering": ["evidence"],
    }
    assert event.metadata["task_type"] == "classify"


async def test_no_snapshot_function_keeps_ids_only():
    graph = MemoryGraph()
    proc = ProceduralMemory(graph, FakeEmbedder())
    await proc.register(_proc("classify", "v1", ["a"]))
    v2 = _proc("classify", "v2", ["b"])
    await proc.register(v2)

    [event] = await graph.query_audit_events(subject_id=v2.id)
    assert "snapshot" not in event.metadata


async def test_semantic_snapshot_records_the_retired_fact():
    graph = MemoryGraph()
    sem = SemanticMemory(
        graph, FakeEmbedder(), FakeLLM(),
        audit_snapshot=lambda n: {"content": n.content},
    )
    await sem.store("Policy X is in effect")
    v2_id = await sem.store("Policy X is no longer in effect")

    [event] = await graph.query_audit_events(subject_id=v2_id)
    assert event.metadata["snapshot"] == {"content": "Policy X is in effect"}


async def test_snapshot_sees_the_version_as_it_was_while_live():
    """The function gets the retired node before it is marked superseded."""
    seen: list[bool] = []

    def record(node: MemoryNode) -> dict:
        seen.append(bool(node.metadata.get("superseded")))
        return {}

    proc = ProceduralMemory(MemoryGraph(), FakeEmbedder(), audit_snapshot=record)
    await proc.register(_proc("classify", "v1", ["a"]))
    await proc.register(_proc("classify", "v2", ["b"]))
    assert seen == [False]


async def test_facade_passes_the_procedural_snapshot_through():
    graph = MemoryGraph()
    embedder = FakeEmbedder()
    memory = CognitiveMemory(
        domain=SemanticMemory(graph=graph, embedding_provider=embedder),
        embedding_provider=embedder,
        llm_provider=FakeLLM(),
        graph=graph,
        procedural_audit_snapshot=_keep_schema,
    )
    await memory.procedural.register(_proc("classify", "v1", ["a"]))
    v2 = _proc("classify", "v2", ["b"])
    await memory.procedural.register(v2)

    [event] = await memory.audit_events(subject_id=v2.id)
    assert event.metadata["snapshot"] == {"schema": {}, "field_ordering": ["a"]}


def _raises(node: MemoryNode) -> dict:
    raise KeyError("schema")


@pytest.mark.parametrize(
    "snapshot, error",
    [
        (_raises, KeyError),
        # Works in memory without the check; json.dumps fails on every real backend.
        (lambda n: {"retired_at": n.created_at}, TypeError),
        (lambda n: [n.id], TypeError),
        # Python's json accepts these by default; Postgres jsonb refuses them.
        (lambda n: {"score": float("nan")}, TypeError),
        (lambda n: {"scores": [float("-inf")]}, TypeError),
    ],
    ids=["raises", "not-json", "not-a-dict", "nan", "infinity"],
)
async def test_bad_snapshot_fails_the_procedure_supersession(snapshot, error):
    graph = MemoryGraph()
    proc = ProceduralMemory(graph, FakeEmbedder(), audit_snapshot=snapshot)
    v1 = _proc("classify", "v1", ["a"])
    await proc.register(v1)  # nothing retired, so the function isn't called

    with pytest.raises(error):
        await proc.register(_proc("classify", "v2", ["b"]))

    assert (await graph.get_node(v1.id)).metadata.get("superseded") is not True
    assert await graph.query_audit_events() == []
    assert (await proc.match("classify")).id == v1.id


async def test_bad_snapshot_fails_the_fact_supersession():
    graph = MemoryGraph()
    sem = SemanticMemory(
        graph, FakeEmbedder(), FakeLLM(),
        audit_snapshot=lambda n: {"valid_from": n.valid_from},
    )
    v1_id = await sem.store("Policy X is in effect")

    with pytest.raises(TypeError):
        await sem.store("Policy X is no longer in effect")

    assert (await graph.get_node(v1_id)).valid_until is None
    assert await graph.query_audit_events() == []
    assert await graph.node_count() == 1  # the replacement fact wasn't written


# --- Custom write_batch written before audit_events existed ---


class _TwoArgBackend(SQLiteBackend):
    def write_batch(self, nodes, edges):
        super().write_batch(nodes, edges)


class _TwoArgGraph(MemoryGraph):
    async def write_batch(self, nodes, edges):
        await super().write_batch(nodes, edges)


@pytest.fixture(params=["backend", "graph"])
def two_arg_graph(request, tmp_path):
    if request.param == "graph":
        yield _TwoArgGraph()
        return
    b = _TwoArgBackend(tmp_path / "graph.db")
    try:
        yield PersistentGraph(backend=b)
    finally:
        b.close()


async def test_two_argument_write_batch_works_when_nothing_is_retired(two_arg_graph):
    proc = ProceduralMemory(two_arg_graph, FakeEmbedder())
    sem = SemanticMemory(two_arg_graph, FakeEmbedder())

    v1 = _proc("classify", "v1", ["a"])
    await proc.register(v1)
    fact_id = await sem.store("Policy X is in effect")

    assert await two_arg_graph.get_node(v1.id) is not None
    assert await two_arg_graph.get_node(fact_id) is not None


async def test_two_argument_write_batch_fails_a_supersession(two_arg_graph):
    """It can't record the audit event, so nothing is written: the event must
    not be dropped to make the call fit."""
    proc = ProceduralMemory(two_arg_graph, FakeEmbedder())
    v1 = _proc("classify", "v1", ["a"])
    await proc.register(v1)

    with pytest.raises(TypeError):
        await proc.register(_proc("classify", "v2", ["b"]))

    assert (await two_arg_graph.get_node(v1.id)).metadata.get("superseded") is not True
    assert await two_arg_graph.node_count() == 1


# --- Tenancy: one tenant's audit history stays out of another's reads ---


async def test_backend_filters_audit_events_by_tenant(backend):
    from synap.tenancy import ALL_TENANTS

    ts = "2026-01-01T00:00:00+00:00"
    events = [
        {**_audit("a1", "n1", "o1", ts), "tenant": "acme"},
        {**_audit("b1", "n1", "o1", ts), "tenant": "globex"},
        {**_audit("u1", "n1", "o1", ts), "tenant": None},
    ]
    await _call(backend, "write_batch", [], [], events)

    async def ids(tenant):
        found = await _call(backend, "query_audit_events", "n1", tenant=tenant)
        return sorted(e["id"] for e in found)

    assert await ids("acme") == ["a1"]
    assert await ids("globex") == ["b1"]
    assert await ids(None) == ["u1"]
    assert await ids(ALL_TENANTS) == ["a1", "b1", "u1"]
    [acme] = await _call(backend, "query_audit_events", tenant="acme")
    assert acme["tenant"] == "acme"


async def _graphs_under_test(graph8):
    """The same scenario runs on the in-memory graph and each backend."""
    return [MemoryGraph(), graph8]


async def test_scoped_graph_reads_only_its_own_audit_events(graph8):
    for root in await _graphs_under_test(graph8):
        acme, globex = root.scoped("acme"), root.scoped("globex")
        event = AuditEvent(event_type="supersession", subsystem="procedural",
                           new_id="new", old_id="old")
        await acme.write_batch([], [], [event])

        [stored] = await acme.query_audit_events(subject_id="old")
        assert stored.id == event.id
        assert stored.tenant == "acme"
        assert await globex.query_audit_events(subject_id="old") == []
        assert await root.query_audit_events(subject_id="old") == []
        assert event.tenant is None  # the caller's object is not changed


async def test_audit_event_marked_for_another_tenant_is_refused(graph8):
    from synap.tenancy import TenantMismatchError

    for root in await _graphs_under_test(graph8):
        acme, globex = root.scoped("acme"), root.scoped("globex")
        node = MemoryNode(content="x", node_type=MemoryType.SEMANTIC, embedding=[0.0] * 8)
        foreign = AuditEvent(event_type="supersession", subsystem="semantic",
                             new_id=node.id, tenant="acme")
        with pytest.raises(TenantMismatchError):
            await globex.write_batch([node], [], [foreign])

        # Refused whole: neither the node nor any audit record was written.
        assert await globex.get_node(node.id) is None
        for graph in (root, acme, globex):
            assert await graph.query_audit_events(subject_id=node.id) == []


async def test_scoped_memory_keeps_its_snapshot_and_its_history_to_itself():
    graph, embedder = MemoryGraph(), FakeEmbedder()
    root = CognitiveMemory(
        domain=SemanticMemory(graph=graph, embedding_provider=embedder,
                              audit_snapshot=lambda n: {"content": n.content}),
        embedding_provider=embedder,
        llm_provider=FakeLLM(),
        graph=graph,
        procedural_audit_snapshot=_keep_schema,
    )
    acme, globex = root.scoped("acme"), root.scoped("globex")

    await acme.procedural.register(_proc("classify", "v1", ["a"]))
    v2 = _proc("classify", "v2", ["b"])
    await acme.procedural.register(v2)

    [event] = await acme.audit_events(subject_id=v2.id)
    # The snapshot functions carry over to the scoped instance and its domain.
    assert event.metadata["snapshot"] == {"schema": {}, "field_ordering": ["a"]}
    assert acme._domain._audit_snapshot is root._domain._audit_snapshot
    assert await globex.audit_events(subject_id=v2.id) == []
    assert await root.audit_events(subject_id=v2.id) == []
