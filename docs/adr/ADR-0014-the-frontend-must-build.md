# ADR-0014: The Frontend Must Build — a Compile Gate Independent of the Build Command

**Status:** Accepted. Shipped 2026-12-03. Not yet exercised on a live build.
**Date:** 2026-12-03
**Related:** [[ADR-0011]] (a registry outage is infrastructure), [[ADR-0013]], FR-094, SPEC_ARCHITECTURE §5.109.

## Context

Build-command detection (`cli._detect_default_build_command`) returns the first **backend** manifest it finds; the Node command is only a fallback for frontend-only repositories. In the layout the harness itself produces — `server/` beside `client/` — `npm` therefore never ran. TypeScript diagnostics run in `diagnostics_node`, but they do not show that the application builds.

lumina's workspace had a frontend that did not build: `client/postcss.config.js` loads `tailwindcss`, which `client/package.json` never declared. Every gate had passed it.

## Decision

After the backend build is green, `compiler_node` builds every Node package the build command did not already build (`harness/client_build.py`):

- copy the package (without `node_modules` / `dist`) to `/tmp` **inside the sandbox**, so a Linux `node_modules` is never written into the operator's workspace;
- `npm install`, then `tsc --noEmit` when the build script does not already run it, then `npm run build` (or `vite build`);
- failures become repair diagnostics: one per `tsc` error with workspace-relative paths, otherwise `CLIENT_INSTALL_FAILED` / `CLIENT_BUILD_FAILED` carrying the output tail; the compile is red;
- a frontend whose sources are unchanged since it last built is not rebuilt;
- a registry outage is infrastructure (ADR-0011): npm's DNS and network codes were added to the classifier and `registry.npmjs.org` to the probe hosts;
- a timeout or sandbox error is **neither a pass nor the code's fault**: it is logged and recorded as `client_build_unverified` on `node_state`, and does not fail the compile.

Keys: `compiler.client_build_check` (true), `client_build_timeout_seconds` (600), `client_build_memory_limit` ("2g").

Alongside: `teane resume` now keeps the checkpoint's build command. It had recomputed one without the greenfield flag and logged `make build` (the model's Makefile, which a new build ignores); the state channel was never overwritten, so only the log was wrong.

## Consequences

- An application whose frontend does not compile can no longer pass.
- About a minute or more per changed frontend: dependencies are installed in a fresh container.
- This gate proves the client **builds**, not that it behaves; there are still no browser-level tests in the build.
- The build command itself is unchanged, so `teane test` and deployment are unaffected.
- Dependency versions remain unpinned (no lockfile), so a build can still differ between runs.

## Since ADR-0015

The image build also builds the frontend, at the end of a run. This gate is kept because it fails a broken frontend at each compile instead.
