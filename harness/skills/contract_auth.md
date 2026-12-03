---
applies_to: [fastapi]
---

## App contract — authentication (when the spec requires it)

The acceptance harness authenticates a test the way production does: it sets the credential in the environment and presents it. It can only do that if the app follows this shape. If the spec requires no authentication, add none.

### Rules
1. **One credential, held in a settings field.** A `pydantic_settings.BaseSettings` field whose name ends in `token` or `api_key` (`api_token`, `api_key`), read from the environment. If the app also generates and stores a token on first run (a local app), the **environment value takes precedence** — never a file alone, or nothing can supply it.
2. **One presentation scheme**: `fastapi.security.HTTPBearer` (`Authorization: Bearer <credential>`), or `APIKeyHeader(name="X-API-Key")`.
3. **One dependency** (`require_auth`) compares the presented value to the setting with `hmac.compare_digest`. Apply it to **every non-public route** — at the router (`APIRouter(dependencies=[Depends(require_auth)])`), not route by route. Public routes (for example `/health`) are declared explicitly.
4. A missing or wrong credential is `401` with the spec's error envelope.
5. **Never branch on "am I under test".** No `PYTEST_CURRENT_TEST`, no `_is_test_environment()`, no "accept any token when the database is a temp file", no `test-token` fallback. A check that relaxes under test is a bypass. The harness supplies the credential through the environment; so do your own tests.

### Pattern
```python
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="APP_")
    api_token: str | None = None          # APP_API_TOKEN

_bearer = HTTPBearer(auto_error=False)

def require_auth(creds: HTTPAuthorizationCredentials | None = Depends(_bearer),
                 settings: Settings = Depends(get_settings)) -> None:
    expected = settings.api_token or load_or_create_token()   # env wins
    if creds is None or not hmac.compare_digest(creds.credentials, expected):
        raise UnauthorizedError("Missing or invalid credential")
```
The harness checks, with real requests, that a request with no credential and one with a wrong credential are both rejected.
