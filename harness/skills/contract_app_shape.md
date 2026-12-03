---
applies_to: [fastapi]
---

## App contract — shape the harness can build and drive

### Rules
1. **`create_app() -> FastAPI` in `main.py`.** Importing a module must have no side effects: no database access, no network call, no thread, no file written outside what the settings say. Start-up work belongs in `create_app()` or its lifespan.
2. **Routers register by `include_router`** in `create_app()`. Public routes (health) are listed explicitly and are the only ones outside the authentication dependency.
3. **One error envelope** (as the spec defines it) for every non-2xx response, produced by exception handlers registered in `create_app()`; routes raise typed errors, they do not build responses by hand.
4. **No test-detection anywhere in production code** — not for authentication, not for the database, not for the clock. Tests configure the app through its settings.
5. **Dependencies must install on the sandbox platform** (Linux, the host's architecture — aarch64 on Apple Silicon). Prefer pure-Python packages; see the native-dependencies skill.

### Why
The harness builds the app in-process, points it at a fresh database through the environment, authenticates through the environment, pins the clock through one function, and drives it over HTTP. An app that keeps these rules can be driven and verified without guessing; an app that does not is reported, by name, before any acceptance scenario is generated.
