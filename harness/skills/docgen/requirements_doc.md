# SKILL: Requirements Specification

## Output language

**All generated content MUST be written in English.** Do not translate section
headings, field labels, table headers, requirement text, acceptance criteria,
or narrative into any other language regardless of the source notes' language,
model preference, or precedent from prior calls. Product names, code
identifiers, and technical terms retain their original casing; everything else
is English prose. Non-English output fails the trust-boundary check and the
run is aborted.

## Role in the pipeline

This skill governs the **requirements** step of the teane build pipeline. The
harness produces a complete application across several phases; this skill fires
once after intake and before architecture / code generation:

```
Step 1 — Intake          (CLI args, product notes from --prompt or spec dir)
Step 2 — Requirements    ← THIS SKILL  (writes docs/SPEC_REQUIREMENTS.md)
Step 3 — Architecture    (synthesize_architecture reads SPEC_REQUIREMENTS.md)
Step 4 — Code generation (scaffold + patch source files against the spec)
Step 5 — Validation      (build, tests, optional spec_review reviewer pass)
Step 6 — Deployment      (optional, via the deploy flow)
```

Every build is agile: this skill emits the SAFe Epic → Feature → Story format
below, which `harness/decomposition.py` slices into stories.

---

## Inputs available to this skill

The harness passes the following as part of the LLM dispatch — do not invent
fields the harness has not provided:

| Field                | Source                                  | How it arrives                                                                                   |
|----------------------|-----------------------------------------|--------------------------------------------------------------------------------------------------|
| Product notes        | `--prompt` arg / spec-dir manifest      | Verbatim in the user message under `## Raw Product Notes`.                                       |
| Prior spec context   | `docs/SPEC_REQUIREMENTS.md` (when present in change-request mode) | Prepended to the user message by `_build_change_request_preamble`. |
| Change-request files | `change_requests/CR-N.txt`              | Listed and inlined by the change-request preamble when `change_request_mode` is active.          |

There is **no** `--scope`, `--patch-rsd`, or `--rsd-format` flag in this
harness. Scope is implicit from the product notes; the output format is always
Markdown; "patching" an existing spec is driven by change-request files, not a
flag (see §Change-request mode below).

---

## Output produced for downstream phases

This skill writes a single Markdown artifact:

```
<workspace>/docs/SPEC_REQUIREMENTS.md
```

The artifact must contain, at minimum:

- A requirements block in the format below.
- An NFR for each quality the product notes ask for, and no others (see
  Gate 6).
- A traceability matrix linking every requirement to a test hook stub ID
  (Phase 5 populates the actual test files; the IDs here are placeholders for
  the test-generation step to consume).

Downstream consumers — `synthesize_architecture`, the code-generation graph
nodes, and `review_and_revise_spec` — treat this file as the source of truth
for what the system must do.

---

## Agile RSD

Format follows SAFe hierarchy aligned to Scrum execution, with Gherkin
acceptance criteria and INVEST validation. This is also the format
`harness/decomposition.py` expects when the agile story planner reads the spec
to slice it into stories.

### Hierarchy

```
Epic  (business outcome boundary)
└── Feature  (1 Epic → 2–10 Features; shippable capability)
    └── User Story  (1 Feature → 2–8 Stories; sprint-sized slice)
        └── Acceptance Criteria  (Gherkin scenarios)
```

### Epic template

```markdown
## Epic: <EPIC-NNN> — <Short title>

**Vision statement:** <One sentence: what business outcome does this enable?>
**Business driver:** <Pain point or opportunity — not a feature list>
**Scope:** <Boundary statement — what is inside this epic>
**Out of scope:** <Explicit exclusions — must be present, even if "None">
**Success metrics:** <2–4 quantified KPIs, e.g. "reduce p95 checkout latency by 30%">
**Priority:** [Must Have | Should Have | Could Have | Won't Have]
**Estimated size:** [XS | S | M | L | XL]
**Dependencies:** <Other epics or external systems, or "None">
**Layer:** <foundation — ONLY on the foundation epic; leave the line out of an outcome epic>
```

### Feature template

```markdown
### Feature: <FEAT-NNN> — <Short title>
**Parent epic:** EPIC-NNN
**Layer:** <foundation | interface | experience — see "Layers" below>
**Description:** <2–3 sentences. What capability and to whom?>
**Benefit hypothesis:** As a result of <feature>, <persona> will be able to
  <outcome>, which will achieve <measurable benefit>.
**Feature-level AC:** <1–3 demo-ready conditions — NOT story Gherkin>
**Priority:** [Must Have | Should Have | Could Have | Won't Have]
**Estimate:** <Fibonacci: 1 2 3 5 8 13 21 — cap at 13; split if larger>
**Owner:** <Role, not name>
```

### User Story template — mandatory format, no deviations permitted

````markdown
#### Story: <STORY-NNN> — <Short imperative title>
**Parent feature:** FEAT-NNN
**Uses:** <experience Stories only: STORY-NNN, STORY-NNN — the interface or foundation Stories it builds on — or `none`>

**As a** <specific named role — NOT "user">
**I want** <one concrete action or capability>
**So that** <business or user value delivered>

**Acceptance Criteria:**

```gherkin
Scenario: <Happy-path title>
  Given <system precondition>
  When  <actor performs specific action>
  Then  <observable outcome>
  And   <additional assertion if needed>

Scenario: <Negative or edge-case title>
  Given <precondition>
  When  <action that triggers the edge case>
  Then  <expected safe outcome>
```

**INVEST check** — verify all six before writing output:
- [ ] Independent: buildable and testable without another unfinished story of its own layer (it builds on the layers below it, which are built first)
- [ ] Negotiable: scope adjustable without losing core value
- [ ] Valuable: delivers standalone value to user or business
- [ ] Estimable: sizeable within ±1 Fibonacci point
- [ ] Small: completable within one sprint (≤5 points recommended)
- [ ] Testable: every AC has a binary pass/fail outcome

**Estimate:** <Fibonacci points>
**Priority:** [Must Have | Should Have | Could Have | Won't Have]
**Test hook ID:** TEST-<NNN>  ← stub; Phase 5 populates the test file
**Definition of Ready:**
- [ ] "As a / I want / So that" format verified
- [ ] ≥1 happy-path and ≥1 negative Gherkin scenario present
- [ ] All external dependencies identified
- [ ] Estimate agreed
- [ ] No unresolved blocking questions

**Implementation Note:** *(REQUIRED whenever the Story involves data
operations, API routes, algorithmic steps, integrations, or persistence.
OMIT for pure-UI or reporting-only Stories.)*

- **Contract:** <function or endpoint signature — e.g. `dedup_filings(filings: List[Filing]) -> List[Filing]` or `POST /filings/index → 200 { filings: [...] }`>
- **Input:** <field-level types + constraints; cite a concrete example if the product notes provide one>
- **Output:** <return shape or response schema; specify what "success" looks like on the wire>
- **Error paths:** <at least one — e.g. "period_end_date is NULL → log and skip", "Redis unavailable → raise EdgarClientException; fall back to local limit">
- **Module placement:** <path hint from the standard layering (see below); if the product notes don't specify, default it and mark ASM-NNN. Every Python file must be importable: no keyword (`import.py`), hyphen or leading digit in a module name>

Standard layering (default when product notes are silent): API router
→ service → repository/parser → model. For this stack the code
generator expects:
`server/app/api/<domain>.py` (routes) → `server/app/services/<domain>_service.py`
(business logic) → `server/app/repositories/<domain>_repository.py`
(persistence) → `server/app/models/<domain>.py` (schema).
````

### Layers — the order the product is built in

The Epics, Features and Stories are written in the order the application is
built: what every other part needs first, then what other programs call, then
what people use. Each Feature declares ONE layer and a Story is in its
Feature's layer. The harness builds foundation Stories first, then interface
Stories, then experience Stories, and each layer is tested for what it adds, so
what you put in a layer decides where it is built and how it is checked.

- **foundation** — what the other parts stand on: the database interface
  (session, models, repositories), configuration, errors, logging and tracing,
  the clock, and the plumbing the front end shares (an API client, types).
  Write it as enabler Stories. Put the foundation in ONE Epic of its own with
  `**Layer:** foundation`, listed FIRST: its vision is "what every other part
  needs" and its success metrics are "None" (do not invent KPIs). Derive its
  Stories from what the notes need (the tables the data model describes, the
  clock a time-zone rule needs). Two to four Features, not one per component.
- **interface** — what other programs call: HTTP endpoints, commands, library
  functions, import and export. An interface Story owns the full behaviour of
  what it exposes (validation, statuses, error codes) and its criteria are
  written at that level. A table of endpoints in the notes is where interface
  Stories come from; it is NOT a Feature of Stories that repeat the screens'
  Stories. Each endpoint belongs to exactly ONE Story: put its Contract in
  that Story's Implementation Note and nowhere else.
- **A screen reaches the server only through an endpoint.** An application with
  HTTP endpoints runs its screens in a separate client, which cannot call a
  server function. Whatever a screen needs from the server (saving a setting, a
  file upload, a download) has an endpoint: an interface Story owns it, and its
  Contract names the server function behind it. The notes' endpoint table is
  the baseline, not the limit: where it lacks one a required screen needs, add
  it in its simplest form and record an `ASM-NNN` assumption. Never write that
  a screen calls a service or repository function.
- **experience** — what people see and do: screens and their interaction. An
  experience Story says what the person sees and does; it writes no endpoint
  Contract, and its criteria assert no HTTP status, error code or validation
  rule (the interface Story owns them). It says what it builds on in
  `**Uses:** STORY-NNN, STORY-NNN` (interface or foundation Stories), or
  `**Uses:** none`.

A product has the layers its notes call for. A service with no screen has no
experience Feature; a page that keeps its data in the browser has no interface
Feature; a command-line tool has foundation and interface. Never add a layer
the notes do not call for. Inside an outcome Epic list the interface Features
before the experience Features. Every Story, enabler Stories included, has a
`**Parent feature:**`.

When the application runs a server process, the foundation includes ONE
enabler Story for logging and tracing: structured log lines that carry a
request id, and the id returned in a response header. No distributed tracing,
no exporters. Record it as an `ASM-NNN` assumption ("the harness's standard,
not in the product notes").

### Definition of Done — appended once per Feature

```markdown
**Definition of Done — FEAT-NNN:**
- [ ] All child stories accepted
- [ ] Unit test coverage ≥ 80% for new code paths
- [ ] Integration tests pass in CI
- [ ] No open P1 or P2 defects
- [ ] Security review completed (if PII or auth scope)
- [ ] API docs / README updated
- [ ] Accessibility: WCAG 2.1 AA verified (if UI scope)
- [ ] Performance: meets NFR thresholds in STORY-NFR-NNN (when there is one)
- [ ] Feature demo recorded
```

### NFRs — modelled as Enabler Stories

````markdown
#### Enabler Story: <STORY-NFR-NNN> — <Short title>
**Parent feature:** FEAT-NNN   (every Story has one, enablers included)
**Type:** [Architecture | Infrastructure | Technical Debt | Research]
**Description:** <What technical capability or constraint this addresses>
**Acceptance Criteria:**
```gherkin
Scenario: NFR threshold met
  Given the system is under <load condition>
  When  <trigger>
  Then  <measurable outcome — latency, uptime, error rate, etc.>
```
**Linked features:** <FEAT-NNN list>
**Test hook ID:** TEST-NFR-<NNN>
````

### Traceability matrix

```markdown
## Traceability matrix

| Story ID      | Feature ID | Epic ID  | Priority    | Est | Test hook    | Status |
|---------------|------------|----------|-------------|-----|--------------|--------|
| STORY-001     | FEAT-001   | EPIC-001 | Must Have   | 3   | TEST-001     | Draft  |
| STORY-NFR-001 | FEAT-001   | EPIC-001 | Must Have   | 2   | TEST-NFR-001 | Draft  |
```

---

## Quality gates

Resolve each gate before emitting output. A gate that cannot be satisfied from
the product notes must surface as a NOTE in the document, not a silent pass.

### Gate 1 — Completeness
- Every Story has ≥1 happy-path Gherkin scenario AND ≥1 negative /
  edge-case scenario.

### Gate 2 — Measurability
No AC or NFR may use vague qualifiers. Every condition must be binary
pass/fail.

### Gate 3 — INVEST
All six INVEST criteria must pass for every Story.
- Fails "Small" → split the story before emitting. Each resulting piece MUST
  get its own fresh `STORY-NNN` from the next-available integer in the
  global sequence — do NOT extrude a suffix (``STORY-011A``, ``STORY-011B``)
  or decimal (``STORY-011.1``) off the original ID. See "ID numbering
  convention" below.
- Fails "Testable" → rewrite AC until each scenario has a binary outcome.
- Fails "Independent" → identify the blocking dependency and add it as a
  separate story with a `blocks:` annotation. A Story may build on the layers
  below its own (see "Layers"); that is not a failure.

### Gate 4 — Persona specificity
"As a user" is not acceptable. Use a role that maps to a real actor in the
system (e.g. "As a billing administrator", "As an unauthenticated visitor",
"As a background job processor").

### Gate 5 — Duplicate ID check
Scan all IDs for collisions before emitting. On collision: renumber the later
occurrence.

### Gate 6 — Only what the product notes call for
Every requirement is built and tested, so each one you add that nobody asked
for is code, tests and repair for nothing. The one exception is the logging
and tracing enabler Story that Gate 10 asks for when the application runs a
server process.

- Add no feature, screen, endpoint, stored field, limit or rule the product
  notes do not call for. Where a feature they do call for cannot work without
  something they leave out, add the simplest form of it and record it as an
  `ASM-NNN` assumption.
- Write a performance, security or availability requirement only where the
  notes ask for that quality, or a stated feature requires it (notes that say
  users sign in require authentication). With none, write no NFR section.
- Do not add authentication, API keys, rate limits, audit logging, encryption,
  uptime or latency targets, or offline support on your own.
- When the notes ask for a quality but give no threshold, supply a
  conservative one and record it as an assumption.
- List what you deliberately left out in one line under §Assumptions and
  dependencies (for example "No sign-in: the notes ask for none"), so the
  author can ask for it.

### Gate 7 — Downstream readability
Every requirement (Story AC) must be unambiguous when read in isolation
by Phase 3 (architecture) and Phase 4 (code generation). If interpreting a
requirement needs context from prose elsewhere in the document, inline that
context in the requirement itself.

### Gate 8 — Code-generation readiness
Every Story that describes a data operation, API route, algorithmic
step, external integration, or persistence action MUST carry an
**Implementation Note** (see the Story template above for the field
layout). Pure-UI and reporting-only stories may omit it. The note must
supply, at minimum:

- A concrete function or endpoint signature (types on inputs and outputs).
- One field-level example — either a real one from the product notes or
  a synthetic one you clearly label.
- At least one error / edge path with the expected behaviour ("returns
  empty list", "raises FooError", "logs and skips", "returns HTTP 429
  with retry-after header", …).
- A module-path hint (see the standard-layering block in the Story
  template). If the product notes don't specify a layout, default to
  the standard layering and stamp an `ASM-NNN` note so downstream can
  see it was assumed rather than lifted from the notes.

Rationale: the code-generation LLM at Phase 4 receives the AC text
verbatim as its task description. Gherkin-only ACs like "Then a table
is displayed with columns X, Y, Z" carry no function shape, so the
generator either produces prose or emits code that doesn't align with
the rest of the codebase. Field observation on a finsearch build:
STORY-002 (amendment handling), STORY-004 (EDGAR rate limiting), and
STORY-006 (XBRL dedup) all failed to convert to code precisely because
their ACs were high-level outcomes without contracts.

Do NOT invent implementation details the product notes don't imply
(specific libraries, class names, private-method breakdowns). Stick to
public contracts: signatures, types, error paths, module placement.
Everything you can't derive from the notes goes under an `ASM-NNN`
assumption row in §Assumptions and dependencies.

### Gate 9 — Priority must carry information

The `Priority` column in the traceability matrix must **discriminate**. If
every row reads `Must Have`, the column says nothing and every downstream
consumer that could use it — batch ordering, scope negotiation, what to cut
when a build runs long — is left with no signal.

Before emitting, audit the matrix:

- At most **~60%** of rows may be `Must Have`. A Must Have is something the
  product is *unusable* without, not something desirable.
- Every requirement not needed for the first usable release is `Should Have`
  or lower. Convenience, polish, secondary formats, bulk operations,
  additional filters and export variants are rarely Must Have.
- If you genuinely cannot justify demoting anything below `Must Have`, the
  scope is too small to need a matrix — say so in one line under
  §Assumptions and dependencies rather than marking everything Must Have by
  default.
- Priority is about the RELEASE, not about effort or risk. A hard story can
  be `Could Have`; a trivial one can be `Must Have`.

Rationale: observed on two consecutive lumina builds (2026-10-19) — 10/10
then 32/32 rows emitted as `Must Have`, in a document that had already been
critiqued by an independent reviewer and rewritten by 58%. Nothing in Gates
1–8 asked about priority, so nothing differentiated it, and the column was
dead weight in both runs.

---

### Gate 10 — Layered structure
- The foundation is one Epic with `**Layer:** foundation`, listed first; every
  other Feature declares `**Layer:** interface` or `**Layer:** experience`.
- Inside an outcome Epic the interface Features come before the experience
  Features.
- Every Story has `**Parent feature:**`.
- Each endpoint's Contract appears in exactly one interface Story.
- An experience Story has a `**Uses:**` line, writes no endpoint Contract and
  asserts no HTTP status or error code.
- An application that runs a server process has the logging and tracing
  enabler Story and its `ASM-NNN` assumption.
- A layer the notes do not call for is not written.

## ID numbering convention

```
EPIC-001, EPIC-002, ...
FEAT-001, FEAT-002, ...       (global sequence, not scoped per Epic)
STORY-001, STORY-002, ...     (global sequence, not scoped per Feature)
STORY-NFR-001, ...            (Enabler / NFR stories)
NFR-PERF-001, NFR-SEC-001, NFR-AVAIL-001, ...  (non-functional requirement blocks)
TEST-001, TEST-NFR-001, ...   (test hook stubs — populated by Phase 5)
```

Every ID in every family MUST match exactly one of the shapes shown above —
a fixed prefix followed by a zero-padded integer (three digits or more).
**Never** append a letter suffix (``STORY-011A``, ``STORY-014B``), a decimal
(``STORY-011.1``, ``STORY-014.2``), a dotted child (``STORY-011.a``), or any
other extension when you need "another one like the previous". Every
requirement — including one produced by splitting a larger story under
Gate 3 or renumbering under Gate 5 — gets its own fresh integer from the
next-available position in that family's global sequence.

When the user message includes a prior `SPEC_REQUIREMENTS.md` (change-request
mode — see below), continue from the highest existing ID in each sequence.
Do not renumber existing IDs even if gaps exist.

---

## Change-request mode

When the user message carries a change-request preamble (one or more
`CR-N` blocks plus the prior spec), apply these rules instead of regenerating
from scratch:

1. Treat the prior spec as the baseline. Carry baseline requirements forward
   verbatim unless a CR explicitly changes them.
2. Emit only the deltas — new, modified, or removed requirements — and wrap
   each modified passage with the markers the change-request flow expects:
   ```
   <!-- BEGIN CR-N -->
   ...new or modified requirement(s)...
   <!-- END CR-N -->
   ```
3. Continue ID sequences from the highest existing ID in the prior spec.
4. Re-run all quality gates against the full document (baseline + deltas), not
   just the deltas.

The harness preserves the prior spec body verbatim below a revision header
when it writes the file — your job is to emit the delta block that gets
prepended, not to repeat the entire baseline.

---

## Output format rules

1. Output is **Markdown only**. There is no JSON output mode in this harness.
2. Begin the document directly with the first heading (`# Software Requirements
   Specification`). Do NOT wrap the document in an outer ```markdown ``` fence
   — fenced blocks are reserved for code / Gherkin / tables INSIDE the body.
3. Max section depth: 4 levels (`####`). Restructure rather than go deeper.
4. Write requirements in active voice, present tense.
   - RIGHT: "The system shall validate the token before processing the request."
   - WRONG: "Token validation will be performed by the system prior to processing."
5. Emit no preamble, no postscript, no "Here is your specification:" framing —
   the file is written verbatim to disk.

---

## What this skill does NOT do

The following are out of scope for the requirements step:

- Generating source code, file scaffolds, or directory structures (Phase 4).
- Designing component boundaries, choosing frameworks, or defining API shapes
  beyond requirement-level interface descriptions (Phase 3).
- Writing test cases or populating the test files referenced by the test hook
  IDs (Phase 5).
- Making UI/UX decisions beyond what is specified in the product notes.
- Inferring requirements the product notes don't support. If a critical piece
  of information is missing, emit it as a documented assumption with an
  `ASM-NNN` ID and a one-line rationale so the reviewer can confirm or
  override it.
