from contextlib import contextmanager
from typing import Any
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

import config

pool: ConnectionPool | None = None


def init_pool() -> None:
    global pool
    if pool is None:
        pool = ConnectionPool(
            conninfo=config.DATABASE_URL,
            min_size=1,
            max_size=10,
            kwargs={"row_factory": dict_row},
        )


def close_pool() -> None:
    global pool
    if pool is not None:
        pool.close()
        pool = None


@contextmanager
def get_conn():
    if pool is None:
        init_pool()
    assert pool is not None
    with pool.connection() as conn:
        yield conn


def write_audit(
    cur,
    username: str,
    action: str,
    entity: str | None = None,
    entity_id: Any = None,
    payload: dict | None = None,
) -> None:
    cur.execute(
        """
        INSERT INTO audit_log (username, action, entity, entity_id, payload)
        VALUES (%s, %s, %s, %s, %s)
        """,
        (
            username,
            action,
            entity,
            str(entity_id) if entity_id is not None else None,
            Jsonb(payload) if payload is not None else None,
        ),
    )

