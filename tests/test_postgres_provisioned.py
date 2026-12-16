"""PostgresBackend with create_schema=False: tables from migrations, no DDL at runtime.

Deployments whose application role can't run DDL create synap's tables in their
own migrations (``schema_sql()`` gives the DDL) and construct the backend with
``create_schema=False``. Then ``init()`` creates nothing and only checks that the
tables match: present, with every column, the configured embedding size, and
the hnsw cosine index similarity search needs.

Needs a live Postgres with pgvector, like ``test_postgres.py``, and a DSN whose
role may create roles (the suite creates an application role with no DDL rights).
"""

from __future__ import annotations

import os
import uuid

import pytest

pytest.importorskip("psycopg_pool")

from psycopg import errors  # noqa: E402
from psycopg.conninfo import make_conninfo  # noqa: E402

from synap.backends.postgres import PostgresBackend, schema_sql  # noqa: E402
from tests.pg_pool import open_pool  # noqa: E402

DSN = os.environ.get("SYNAP_TEST_POSTGRES_DSN")

pytestmark = pytest.mark.skipif(
    not DSN, reason="set SYNAP_TEST_POSTGRES_DSN to run the Postgres backend suite"
)


def _node(node_id: str = "n1") -> dict:
    return {
        "id": node_id,
        "node_type": "semantic",
        "content": "provisioned",
        "embedding": [0.1, 0.2, 0.3],
        "created_at": "2026-01-01T00:00:00Z",
        "last_accessed": "2026-01-01T00:00:00Z",
        "metadata": {},
    }


@pytest.fixture
async def provisioned():
    """Tables created as the migrator would, plus an app role with DML only.

    Yields (prefix, app_dsn, admin_pool).

    The role loses CREATE on schema public through PUBLIC as well as directly.
    On Postgres 14 and older PUBLIC has CREATE there by default, and every role
    is a member of PUBLIC, so revoking from the role alone would leave it able
    to run DDL and the no-DDL tests would prove nothing. PUBLIC's grant is
    database-wide, so the fixture records whether PUBLIC had it and restores
    it afterwards. On Postgres 15 and newer PUBLIC has no such grant and the
    fixture leaves PUBLIC alone.
    """
    tag = uuid.uuid4().hex[:10]
    prefix = f"prov_{tag}_"
    role = f"synap_app_{tag}"
    password = uuid.uuid4().hex
    admin = await open_pool(DSN)
    public_could_create = False
    try:
        async with admin.connection() as conn:
            cur = await conn.execute(
                "SELECT has_schema_privilege('public', 'public', 'CREATE')"
            )
            row = await cur.fetchone()
            public_could_create = bool(row and row[0])
            await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            await conn.execute(schema_sql(prefix, 3))
            await conn.execute(f"CREATE ROLE {role} LOGIN PASSWORD '{password}'")
            await conn.execute(f"REVOKE CREATE ON SCHEMA public FROM {role}")
            if public_could_create:
                await conn.execute("REVOKE CREATE ON SCHEMA public FROM PUBLIC")
            for table in (f"{prefix}nodes", f"{prefix}edges"):
                await conn.execute(
                    f"GRANT SELECT, INSERT, UPDATE, DELETE ON {table} TO {role}"
                )
        yield prefix, make_conninfo(DSN, user=role, password=password), admin
    finally:
        async with admin.connection() as conn:
            if public_could_create:
                await conn.execute("GRANT CREATE ON SCHEMA public TO PUBLIC")
            await conn.execute(f"DROP TABLE IF EXISTS {prefix}edges CASCADE")
            await conn.execute(f"DROP TABLE IF EXISTS {prefix}nodes CASCADE")
            await conn.execute(f"DROP TABLE IF EXISTS {prefix}audit_log CASCADE")
            await conn.execute(f"DROP ROLE IF EXISTS {role}")
        await admin.close()


async def test_an_app_role_without_ddl_rights_starts_and_writes(provisioned):
    prefix, app_dsn, _ = provisioned
    pool = await open_pool(app_dsn)
    try:
        backend = PostgresBackend(
            pool, embedding_dim=3, table_prefix=prefix, create_schema=False
        )
        await backend.init()
        await backend.save_node(_node())
        loaded = await backend.load_node("n1")
    finally:
        await pool.close()
    assert loaded is not None
    assert loaded["content"] == "provisioned"


async def test_the_same_role_cannot_run_the_ddl(provisioned):
    """Proves the role above really lacks DDL rights, so the first test means something."""
    prefix, app_dsn, _ = provisioned
    pool = await open_pool(app_dsn)
    try:
        async with pool.connection() as conn:
            with pytest.raises(errors.InsufficientPrivilege):
                await conn.execute(f"CREATE TABLE {prefix}probe (id int)")
    finally:
        await pool.close()


async def test_missing_tables_are_refused_with_their_names():
    prefix = f"absent_{uuid.uuid4().hex[:10]}_"
    pool = await open_pool(DSN)
    try:
        backend = PostgresBackend(
            pool, embedding_dim=3, table_prefix=prefix, create_schema=False
        )
        with pytest.raises(RuntimeError) as exc:
            await backend.init()
    finally:
        await pool.close()
    assert f"table {prefix}nodes does not exist" in str(exc.value)
    assert f"table {prefix}edges does not exist" in str(exc.value)


async def test_a_different_embedding_size_is_refused(provisioned):
    prefix, _, admin = provisioned
    backend = PostgresBackend(
        admin, embedding_dim=4, table_prefix=prefix, create_schema=False
    )
    with pytest.raises(RuntimeError) as exc:
        await backend.init()
    assert "embedding is vector(3)" in str(exc.value)
    assert "embedding_dim=4" in str(exc.value)


async def test_a_missing_column_is_refused_by_name(provisioned):
    prefix, _, admin = provisioned
    async with admin.connection() as conn:
        await conn.execute(f"ALTER TABLE {prefix}nodes DROP COLUMN valid_until")
    backend = PostgresBackend(
        admin, embedding_dim=3, table_prefix=prefix, create_schema=False
    )
    with pytest.raises(RuntimeError) as exc:
        await backend.init()
    assert f"{prefix}nodes has no column valid_until" in str(exc.value)


async def test_init_creates_nothing_when_create_schema_is_false():
    prefix = f"none_{uuid.uuid4().hex[:10]}_"
    pool = await open_pool(DSN)
    try:
        backend = PostgresBackend(
            pool, embedding_dim=3, table_prefix=prefix, create_schema=False
        )
        with pytest.raises(RuntimeError):
            await backend.init()
        async with pool.connection() as conn:
            cur = await conn.execute(
                "SELECT to_regclass(%s), to_regclass(%s)",
                (f"{prefix}nodes", f"{prefix}edges"),
            )
            row = await cur.fetchone()
    finally:
        await pool.close()
    assert row == (None, None)


@pytest.mark.parametrize("spelling", ["upper-case", "schema-qualified"])
async def test_a_prefix_postgres_folds_or_qualifies_is_checked_not_crashed(
    provisioned, spelling
):
    """A prefix the queries accept must pass the check too.

    The table names are interpolated unquoted, so Postgres folds "PROV_X_nodes"
    to prov_x_nodes and resolves "public.prov_x_nodes" to the same table. The
    check used to key its catalog rows by relname and raise a bare KeyError
    for either spelling.
    """
    prefix, _, admin = provisioned
    configured = prefix.upper() if spelling == "upper-case" else f"public.{prefix}"
    backend = PostgresBackend(
        admin, embedding_dim=3, table_prefix=configured, create_schema=False
    )
    await backend.init()
    await backend.save_node(_node())
    loaded = await backend.load_node("n1")
    assert loaded is not None
    assert loaded["content"] == "provisioned"


async def test_a_folded_prefix_still_reports_what_is_wrong(provisioned):
    """With the folding handled, a mismatch raises the designed error."""
    prefix, _, admin = provisioned
    async with admin.connection() as conn:
        await conn.execute(f"ALTER TABLE {prefix}edges DROP COLUMN weight")
    backend = PostgresBackend(
        admin, embedding_dim=3, table_prefix=prefix.upper(), create_schema=False
    )
    with pytest.raises(RuntimeError) as exc:
        await backend.init()
    assert f"{prefix.upper()}edges has no column weight" in str(exc.value)


@pytest.mark.parametrize("replacement", [None, "vector_l2_ops"])
async def test_a_missing_similarity_index_is_refused_by_name(provisioned, replacement):
    """Without the hnsw cosine index every search is a full scan, and nothing errors.

    An hnsw index with vector_l2_ops looks healthy in the catalog but cannot
    serve search_similar's `<=>` order, so it is refused the same way.
    """
    prefix, _, admin = provisioned
    async with admin.connection() as conn:
        await conn.execute(f"DROP INDEX idx_{prefix}nodes_embedding")
        if replacement:
            await conn.execute(
                f"CREATE INDEX {prefix}l2 ON {prefix}nodes "
                f"USING hnsw (embedding {replacement})"
            )
    backend = PostgresBackend(
        admin, embedding_dim=3, table_prefix=prefix, create_schema=False
    )
    with pytest.raises(RuntimeError) as exc:
        await backend.init()
    message = str(exc.value)
    assert f"{prefix}nodes has no hnsw index on embedding" in message
    assert f"idx_{prefix}nodes_embedding" in message


async def test_a_differently_named_similarity_index_is_accepted(provisioned):
    """The index is found by what it is, not by schema_sql()'s name for it."""
    prefix, _, admin = provisioned
    async with admin.connection() as conn:
        await conn.execute(f"DROP INDEX idx_{prefix}nodes_embedding")
        await conn.execute(
            f"CREATE INDEX {prefix}migrated_vec ON {prefix}nodes "
            "USING hnsw (embedding vector_cosine_ops)"
        )
    backend = PostgresBackend(
        admin, embedding_dim=3, table_prefix=prefix, create_schema=False
    )
    await backend.init()
