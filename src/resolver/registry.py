
import sqlite3
import unicodedata
from pathlib import Path


ENTITY_TYPES = {"APP", "FILE", "FOLDER"}


def normalize_alias(value: str) -> str:
    """Normalize text for exact alias matching."""
    return unicodedata.normalize(
        "NFKC", value
    ).strip().casefold()


class EntityRegistry:
    def __init__(self, db_path):
        db_path = Path(db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)

        self.connection = sqlite3.connect(str(db_path))
        self.connection.row_factory = sqlite3.Row

        self.connection.execute("PRAGMA foreign_keys = ON")

        self.connection.executescript("""
            CREATE TABLE IF NOT EXISTS entities (
                entity_id TEXT PRIMARY KEY,
                entity_type TEXT NOT NULL
                    CHECK(entity_type IN ('APP', 'FILE', 'FOLDER')),
                display_name TEXT NOT NULL,
                workspace_id TEXT NOT NULL,
                workspace_version TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS entity_aliases (
                entity_id TEXT NOT NULL,
                alias TEXT NOT NULL,
                alias_key TEXT NOT NULL,

                PRIMARY KEY (entity_id, alias_key),

                FOREIGN KEY (entity_id)
                    REFERENCES entities(entity_id)
                    ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_alias_key
            ON entity_aliases(alias_key);

            CREATE INDEX IF NOT EXISTS idx_entity_workspace
            ON entities(workspace_id, workspace_version);
        """)

    def register_entity(
        self,
        entity_id,
        entity_type,
        display_name,
        workspace_id,
        workspace_version,
        aliases=None,
    ):
        """Insert an entity with a stable ID and aliases."""

        if entity_type not in ENTITY_TYPES:
            raise ValueError("Unsupported entity type.")

        required = (
            entity_id,
            display_name,
            workspace_id,
            workspace_version,
        )

        if not all(isinstance(x, str) and x.strip()
                   for x in required):
            raise ValueError("Required fields cannot be empty.")

        all_aliases = [display_name] + list(aliases or [])

        with self.connection:
            self.connection.execute(
                """
                INSERT INTO entities (
                    entity_id, entity_type, display_name,
                    workspace_id, workspace_version
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    entity_id,
                    entity_type,
                    display_name,
                    workspace_id,
                    workspace_version,
                ),
            )

            for alias in all_aliases:
                if not isinstance(alias, str) or not alias.strip():
                    raise ValueError("Invalid alias.")

                self.connection.execute(
                    """
                    INSERT OR IGNORE INTO entity_aliases
                    (entity_id, alias, alias_key)
                    VALUES (?, ?, ?)
                    """,
                    (
                        entity_id,
                        alias,
                        normalize_alias(alias),
                    ),
                )

    def get_entity(
        self, entity_id, workspace_id, workspace_version
    ):
        row = self.connection.execute(
            """
            SELECT * FROM entities
            WHERE entity_id = ?
              AND workspace_id = ?
              AND workspace_version = ?
            """,
            (entity_id, workspace_id, workspace_version),
        ).fetchone()

        return dict(row) if row else None

    def find_exact(
        self,
        name,
        workspace_id,
        workspace_version,
        entity_type=None,
    ):
        """Return every entity matching a normalized alias."""

        if entity_type is not None and entity_type not in ENTITY_TYPES:
            raise ValueError("Unsupported entity type.")

        sql = """
            SELECT DISTINCT
                e.entity_id,
                e.entity_type,
                e.display_name,
                e.workspace_id,
                e.workspace_version
            FROM entities e
            JOIN entity_aliases a
                ON e.entity_id = a.entity_id
            WHERE a.alias_key = ?
              AND e.workspace_id = ?
              AND e.workspace_version = ?
        """

        parameters = [
            normalize_alias(name),
            workspace_id,
            workspace_version,
        ]

        if entity_type is not None:
            sql += " AND e.entity_type = ?"
            parameters.append(entity_type)

        sql += " ORDER BY e.entity_id"

        rows = self.connection.execute(
            sql, parameters
        ).fetchall()

        return [dict(row) for row in rows]
    
    
    def list_search_entries(
        self,
        workspace_id,
        workspace_version,
        entity_type=None,
    ):
        """List searchable aliases within one workspace."""

        if entity_type is not None and entity_type not in ENTITY_TYPES:
            raise ValueError("Unsupported entity type.")

        sql = """
            SELECT
                e.entity_id,
                e.entity_type,
                e.display_name,
                e.workspace_id,
                e.workspace_version,
                a.alias
            FROM entities e
            JOIN entity_aliases a
                ON e.entity_id = a.entity_id
            WHERE e.workspace_id = ?
              AND e.workspace_version = ?
        """

        params = [workspace_id, workspace_version]

        if entity_type is not None:
            sql += " AND e.entity_type = ?"
            params.append(entity_type)

        sql += " ORDER BY e.entity_id, a.alias_key"

        rows = self.connection.execute(sql, params).fetchall()
        return [dict(row) for row in rows]


    def close(self):
        self.connection.close()
