---
applies_to: [fastapi, react]
---

## Build and deploy files are owned by the harness

This applies when `.teane/protected.json` exists (every new Python build). The harness renders the build from templates; an edit to an owned file is refused.

### Never create or edit
`Dockerfile`, `docker-compose.yml`, `.dockerignore`, `Makefile`, `.teane/*`, `server/requirements.lock`, `client/package-lock.json`, `client/vite.config.ts`, `client/tsconfig.json`, `client/tailwind.config.js`, `client/postcss.config.js`.

### What you write instead
- **Python libraries:** `server/requirements.txt`. The harness locks it.
- **Frontend libraries:** `dependencies` / `devDependencies` in `client/package.json`. The harness keeps the toolchain entries and the `dev` / `build` / `preview` scripts; your other entries stay.
- **Theme:** `client/tailwind.theme.js` (`export default { colors: {...} }`) is merged into `theme.extend`.
- **Tests setup:** with `vitest` listed, `client/src/test-setup.ts` is picked up automatically.

### The shape the image expects
- `server/app/main.py` defines `create_app()` (or `app = FastAPI()`).
- The frontend is `client/`, built to `client/dist`. Imports may use `@/` for `client/src/`.
- `client/src/App.tsx` is **yours**: default-export the application root and mount every page there. `client/index.html`, `client/src/main.tsx` (which imports `./App` and `./index.css`) and `client/src/index.css` are added if you do not write them; you may then edit them.
- **Do not serve the built frontend yourself.** The harness entrypoint mounts it after your routes, with fallback to `index.html`. Keep API routes under `/api`. The one exception: an app that has to put a credential into the page declares that page route itself (see the authentication contract).
- The frontend calls the API by relative URL (`/api/...`), never `http://localhost:8000`.
- The database location comes from the settings field (`db_path` / `database_url`); the image points it at a volume. For PostgreSQL list `psycopg[binary]` and use a `database_url` setting.
