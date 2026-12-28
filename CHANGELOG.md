# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `AuditEvent`, a durable record of a memory mutation (CH-760). Separate from the working-memory graph — a new `audit_log` table (SQLite, Postgres) or `AuditEvent` node table (Kuzu) with no foreign key or relationship to the node(s) it names, so it survives their eviction. `ProceduralMemory.register()` and `SemanticMemory.store()` write one on every supersession, in the same transaction as the version it retires (`write_batch` now takes an optional third argument, `audit_events`). Query it with `CognitiveMemory.audit_events(subject_id=..., start=..., end=...)`, which matches an id on either side of a supersession's lineage (the new version or the one it retired).
- `StorageBackend`/`AsyncStorageBackend` protocol method `query_audit_events(subject_id, start, end, limit, *, tenant)`, implemented by all three backends.
- Audit records are scoped to a tenant, like nodes. A scoped graph writes its own tenant on every audit record (`AuditEvent.tenant`) and refuses a record already marked with another tenant. `audit_events()` on a scoped memory returns only that tenant's records, and the unscoped memory returns only untenanted ones. The filter runs inside each backend query. A scoped `CognitiveMemory` keeps the root's snapshot functions, for procedures and for a rebuilt `SemanticMemory` domain.
- `AuditEvent` is exported from the `synap` package.
- The consumer chooses what an audit record keeps of the retired version, with an `AuditSnapshot` function: `CognitiveMemory(..., procedural_audit_snapshot=fn)` for procedures, `SemanticMemory(..., audit_snapshot=fn)` for facts. The function gets the retired node as it was while live, and the dict it returns is stored in the record's `metadata["snapshot"]`. With no function (the default) a record keeps ids only. The choice belongs to the consumer because only it knows whether its memory holds content, such as patient information, that must not be kept forever in an append-only log. If the function raises, or returns something that isn't a dict or can't be stored as JSON (NaN and Infinity included), the supersession fails and nothing is written. Skipping the snapshot would leave a gap on every run, for a consumer that asked for the content. The JSON check runs on the in-memory graph too, so a function that only works in memory fails in tests.

### Changed

- **Breaking:** `PostgresBackend(..., create_schema=False)` now requires a `{prefix}audit_log` table, including its `tenant` column. `schema_sql()` includes it, and `init()` refuses to start without it, naming the missing table. A deployment whose migrations were written from an earlier `schema_sql()` must add the table (the `CREATE TABLE ... audit_log` and its four indexes in `schema_sql()`) before upgrading. With `create_schema=True` it is created automatically.
- **Breaking:** `GraphStore.write_batch()` (and every implementation: `MemoryGraph`, `PersistentGraph`, `KuzuBackend`, `SQLiteBackend`, `PostgresBackend`) takes an optional third argument, `audit_events`. Existing two-argument calls are unaffected. A custom backend or graph whose `write_batch` takes only two arguments keeps working for writes that retire nothing, because synap passes `audit_events` only when there is something to record; a supersession on one raises `TypeError` and writes nothing. A backend without `write_batch` (none of the three shipped ones) now raises if asked to record an audit event, rather than silently writing it non-atomically or dropping it.

## [0.4.0] - 2026-12-12

### Added

- **Tenant isolation.** `CognitiveMemory.scoped(tenant)` returns a memory restricted to one tenant: every subsystem read and write, the domain, and consolidation stay inside it. The tenant filter runs inside each backend query (Postgres, Kuzu, SQLite, in-memory), so limits and similarity ranking are computed over that tenant's nodes only. Also `CognitiveMemory.tenants()`, `CognitiveMemory.consolidate_tenants()` (one consolidation pass per tenant), `GraphStore.scoped()` / `tenant` / `tenants()`, `MemoryNode.tenant`, and the `synap.tenancy` module (`ALL_TENANTS`, `TenantMismatchError`). See "Tenancy" in `docs/api.md`.
- `CognitiveMemory(domain_factory=...)` builds the domain for each scoped instance; required to scope a domain that is not a plain `SemanticMemory`.
- Postgres: a scoped similarity search ranks exactly over that tenant's rows (a `MATERIALIZED` CTE filtered on `tenant`, served by `idx_nodes_tenant_type`) instead of relying on the HNSW index's approximate iterative scan, so a tenant owning a small share of the table isn't short-changed by `hnsw.max_scan_tuples`.

### Changed

- **Breaking (custom backends):** `StorageBackend` / `AsyncStorageBackend` read methods (`query_nodes`, `similarity_search`, `traverse`, `node_count`, `edge_count`) and `delete_edge` take a keyword-only `tenant` argument, and backends must implement `list_tenants()`. `PersistentGraph` always passes `tenant`, so a backend without it raises `TypeError`. `load_node()` must return `"tenant"` in its dict (`None` for untenanted) — `PersistentGraph` reads it before every write to refuse an overwrite across tenants, so a backend that omits it loses that guard. The bundled backends add a `tenant` column on open (idempotent forward migration); existing rows become untenanted. A backend's optional `decay_all_scores` hook may now take a keyword-only `tenant`; `PersistentGraph` only passes it when the hook declares the parameter, so a hook on the pre-tenancy signature keeps working from the unscoped root (a scoped graph without the parameter falls back to the row-by-row path instead of decaying every tenant's scores).
- **Breaking:** a graph now reads and writes one namespace. An unscoped graph (and the `CognitiveMemory` built on it) sees only untenanted nodes, which is every node in a store written before this release, so single-tenant users see no difference in results. On Postgres there is a performance difference: `PersistentGraph` always passes a tenant filter, so every search — including the unscoped namespace's — now goes through the exact `MATERIALIZED` CTE rank instead of the HNSW index, and cost grows with namespace size instead of staying constant. See "Tenancy" in `docs/api.md`.
- A write whose node id already exists under another tenant raises `TenantMismatchError` instead of overwriting it, on every backend — `PersistentGraph` checks the stored node's own tenant itself rather than trusting the backend to refuse it. On Postgres, a cross-tenant `save_node` is detected from the upsert's affected-row count (`cursor.rowcount == 0`, since the conflicting row's `WHERE` clause refuses the update). The same holds for `save_edge`/`write_batch`: an edge id that already exists under a different tenant (found via its stored source node) raises `TenantMismatchError` instead of being overwritten or moved, on SQLite, Postgres and the in-memory graph. Kùzu needs no equivalent change: a relationship there isn't keyed on the `id` property, so a colliding id can't overwrite another tenant's relationship.
- `tenants()` on a scoped `CognitiveMemory`/`GraphStore` returns only its own tenant (or an empty list), not every tenant in the shared store.
- Consolidated fact ids include the tenant, so the same pattern in two tenants produces two facts. Untenanted ids are unchanged.
- `CognitiveMemory.consolidate_tenants()`: one tenant's consolidation raising no longer aborts the rest. The failure is logged (tenant id included) and recorded as a failed `ConsolidationResult` under that tenant's key, so the other tenants' results aren't lost and the caller can see what failed.
- `PostgresBackend(..., create_schema=False)`'s startup check now also requires the `tenant` column, and `schema_sql()` includes it in the DDL it returns.

### Fixed

- `write_batch` (`MemoryGraph` and `PersistentGraph`) no longer stamps the caller's `MemoryNode.tenant` when the write doesn't go through (e.g. an edge referencing a node outside the batch and outside the tenant) — the node is left exactly as passed in, so a retry isn't working from a half-written object.
- A scoped `PersistentGraph` could remove another tenant's edge: `remove_edge`/`delete_edge` took no tenant and deleted by id alone on every backend. `delete_edge` now takes a keyword-only `tenant` and only deletes an edge whose source node is in that namespace (a no-op otherwise), matching `MemoryGraph.remove_edge`, which already checked.
- The same bug on the write side: a scoped graph could overwrite or move another tenant's edge by reusing its id — SQLite's `INSERT OR REPLACE` and Postgres's `ON CONFLICT ... DO UPDATE` keyed on id alone, and `MemoryGraph.add_edge` wrote `self._edges[edge.id]` unconditionally. `add_edge`/`save_edge`/`write_batch` now check the existing edge's tenant (via its stored source node) first and raise `TenantMismatchError` instead, matching the read-side and delete-side checks.
- `MemoryGraph.add_edge`, re-saving an id already in the graph under a *different* source or target node, left the stale edge id behind in the old node's `_outgoing`/`_incoming` index; a later traversal from that node could follow it to an edge that no longer points there. It now drops the stale entry first. Postgres's edge upsert is also brought to parity with SQLite's `INSERT OR REPLACE`: it now updates `source_id`/`target_id` on conflict too, instead of silently keeping the old endpoints while the relation's own fields changed.
- `CognitiveMemory.consolidate_tenants()` called on an already-scoped instance now runs that one tenant's pass directly instead of raising through `scoped()`'s re-scoping guard.

## [0.3.0] - 2026-11-28

### Changed

- **Breaking:** `PostgresBackend` uses psycopg 3 instead of asyncpg, and takes a `psycopg_pool.AsyncConnectionPool` where it took an `asyncpg.Pool`. The `postgres` extra installs `psycopg[binary]` and `psycopg-pool`. The reason is ProxySQL 3.0: it doesn't implement the protocol's Flush message, which asyncpg sends on every query, so every query failed behind it. psycopg sends Sync instead. The backend runs every statement unprepared and never uses `executemany()` or pipeline mode, which also send Flush.
- **Breaking:** `PostgresBackend.close()` no longer closes the pool. The caller creates the pool and may share it with the rest of the application, so the caller closes it (`await pool.close()`) when the application shuts down. `close()` now does nothing.

### Added

- `PostgresBackend(..., create_schema=False)` for deployments whose application role can't run DDL. `init()` then creates nothing. It checks that both tables exist with every column and the configured embedding size, and that the nodes table has the hnsw cosine index similarity search needs. It raises naming what doesn't match.
- `synap.backends.postgres.schema_sql(table_prefix, embedding_dim)` returns the DDL `init()` runs, for putting into a deployment's own migrations.

## [0.2.0] - 2026-09-17

### Changed

- **Breaking:** `EpisodicMemory.recall()` now reconstructs episodes from graph traversal instead of an in-memory dict — episodic memory now works correctly across process restarts with persistent storage
- **Breaking:** `EpisodicMemory.find_patterns()` is now async (`await ep.find_patterns(...)`)
- **Breaking:** `EpisodicMemory.episode_count` property replaced with async method `episode_count()` (`await ep.episode_count()`)
- **Breaking:** `CognitiveMemory.evaluate()` is now async (`await memory.evaluate()`)
- **Breaking:** `ProceduralMemory.match()` now reconstructs procedures from graph — procedures survive process restarts with persistent storage
- **Breaking:** `ProceduralMemory.get_procedure()` and `list_procedures()` are now async
- **Breaking:** `StorageBackend` protocol now requires `node_count()` and `edge_count()` methods
- `EpisodicMemory.record()` now stores structured metadata (episode content, tool calls, correction) on graph nodes for round-trip reconstruction
- `ProceduralMemory.register()` now stores all Procedure fields in node metadata for reconstruction
- `ConsolidationEngine.run_periodic()` queries the graph instead of accessing internal episodic state
- `PersistentGraph.node_count()` and `edge_count()` delegate to backend-native counts instead of loading all rows
- **Breaking:** the utility score now gates frequency by recency — `recency * (1 + frequency_bonus)` instead of `recency + frequency_bonus` — so a cold node becomes evictable regardless of access count; `utility_score` values and eviction timing change. `update_utility` now decays from `last_accessed` rather than creation time
- **Breaking:** `SemanticDomain.absorb()` takes a fourth argument, `node_id: str | None = None`, and consolidation passes it on every call. Custom domain adapters written against the 0.1.0 three-argument signature raise `TypeError` when consolidation runs; since `ConsolidationEngine.process()` turns exceptions into a failed `ConsolidationResult`, this shows up as consolidation silently doing nothing rather than as a crash. Adapters should accept the parameter and, when it is set, store the insight under that id (replacing any existing node with the same id) — that is what makes repeated consolidation of one pattern converge on a single fact
- **Breaking:** MCP server environment variables renamed from `ENGRAM_*` to `SYNAP_*` (`SYNAP_DB`, `SYNAP_EMBEDDING_DIM`, `SYNAP_HOST`, `SYNAP_PORT`)
- Active procedures are never evicted while active; retired (superseded) procedures and other node types still evict normally
- Retirement is recorded intrinsically — a `superseded` flag on procedures, `valid_until` on semantic facts — and read instead of the `supersedes` edge, so deleting a superseder no longer resurrects the old version
- `ProceduralMemory.match()` breaks ties by specificity (longest matching `task_type`) rather than by utility order
- CI now runs ruff (lint) and mypy (type-checking)

### Fixed

- **Procedural consolidation now actually amends procedures** — `_consolidate_to_procedural` generates a new schema field via LLM, registers a new Procedure version with `supersedes` edge, so `prepare_call()` returns the amended schema
- **Corrective hints now work** — `_corrective_hints()` reads correction text from episode outcome nodes; hints are injected into schema descriptions of fields with prerequisites (decision fields)
- `CognitiveMemory.evaluate()` now populates `cold_spots` (task types with ≤2 episodes) — previously always returned empty
- Warning effectiveness tracking is now per-call, not cumulative across the session
- **Split-graph guard** — `CognitiveMemory` raises `ValueError` if the domain adapter's graph differs from the graph passed to the constructor
- Removed misleading `sqlite` optional dependency (`aiosqlite`) — `SQLiteBackend` uses stdlib `sqlite3`
- `SQLiteBackend` works with `PersistentGraph`'s threaded dispatch — it opened its connection with `check_same_thread=True` and crashed on the first write off the constructing thread
- Consolidating the same recurring pattern now yields one fact instead of near-duplicates (deterministic id from a stable pattern key); a re-consolidation preserves an existing fact's retirement and lifecycle instead of resurrecting it
- A procedure is no longer re-amended — churning versions and inserting duplicate fields — for a failure pattern it has already absorbed
- `ProceduralMemory.register()` reads the version to retire from the graph instead of from its in-process index. The index starts empty on a fresh instance, so registering from a process restart, a second instance sharing a graph, or any caller that hadn't run `match()` first left two procedures active for one task type — and since active procedures are exempt from eviction, the duplicate never decayed away. Registration also retires every active version it finds, so a store that already holds duplicates is healed on the next registration
- The installed wheel no longer imports test code, so `python -m synap.mcp_server` runs from a clean install

### Added

- `EpisodicMemory._reconstruct_episode()` — rebuilds Episode from graph traversal (cue→content→outcome)
- `EpisodicMemory.all_episodes()` — reconstructs all episodes from the graph
- `ProceduralMemory._reconstruct_procedure()` — rebuilds Procedure from graph node metadata
- `StorageBackend.node_count()` and `edge_count()` — efficient count queries for Kuzu and SQLite backends
- Shared `_utils.cosine_similarity()` — deduplicated from graph, episodic, and sqlite modules
- Offline placeholder providers (`HashEmbedder`, `PlaceholderLLM`) in `synap.providers`, so the library and MCP server run with no external services
- An hnsw index on the Postgres backend's `embedding` column, using `vector_cosine_ops` to match the `<=>` operator `search_similar` orders by. Without it every similarity search was a sequential scan over all nodes
- `PostgresBackend` now refuses an `embedding_dim` above 2000 at construction, with the limit named. pgvector's hnsw index caps there, so a larger dimension could not have an index built for it — previously any dimension worked because nothing indexed the column
- Clearer failures when pgvector is missing or too old: a missing extension control file (the extension is not installed on the server, which no privilege fixes) and a missing hnsw access method (pgvector older than 0.5.0) each say what is actually wrong instead of surfacing a raw driver error

## [0.1.0] - 2026-03-17

### Added

- Three-subsystem cognitive memory architecture: semantic, procedural, episodic
- `CognitiveMemory` facade with `prepare_call`, `record_outcome`, `consolidate`
- Pluggable `SemanticDomain` protocol for domain-specific knowledge types
- Built-in `SemanticMemory` with embedding-based graph traversal
- `ProceduralMemory` with output schema enforcement via field ordering
- `EpisodicMemory` with cue-content-outcome subgraphs and pattern detection
- `ToolCall` tracking for structured tool invocation recording
- `ConsolidationEngine` for episodic-to-domain learning
- `Bootstrap` helper for cold-start knowledge extraction
- In-memory `MemoryGraph` with BFS traversal and cosine similarity
- `KuzuBackend` with native Cypher traversal and vector search
- `SQLiteBackend` with JSON blob storage and indexed queries
- `PersistentGraph` async wrapper for storage backends
- Async-first public API designed for framework integration
