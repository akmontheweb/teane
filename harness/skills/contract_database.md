---
applies_to: [fastapi]
---

## App contract — database location and lifecycle

Every acceptance test runs against its own fresh database. That is only possible if the environment can relocate the database and the app builds itself on an empty one.

### Rules
1. **The location is a settings field the environment can set**: `db_path` (a filesystem path) or `database_url` (a SQLAlchemy URL) on a `BaseSettings` class. Give it a sensible production default (a per-user data directory). No hard-coded path anywhere else.
2. **One engine factory** in `database.py` (`get_engine()` / `get_session()`), built **lazily from the settings when first called**. Do not open the database, create an engine or touch the filesystem at import time.
3. **Tables are declared on one SQLAlchemy `Base`** and created by `init_db()` (`Base.metadata.create_all`), which `create_app()` calls at startup. A brand-new empty database must be enough to serve every route; a manual migration step is never required for a first run.
4. **Sessions come from one FastAPI dependency** (`get_session`), closed after the request.
5. An optional native driver (database encryption) follows the optional-dependency rule: never required to start; see the native-dependencies skill.

### Pattern
```python
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="APP_")
    db_path: Path = Path.home() / ".myapp" / "app.db"      # APP_DB_PATH

_engine = None
def get_engine():
    global _engine
    if _engine is None:
        _engine = build_engine(get_settings().db_path)
    return _engine

def init_db() -> None:
    Base.metadata.create_all(get_engine())
```
The harness checks that the app's tables can be isolated per test through this setting.
