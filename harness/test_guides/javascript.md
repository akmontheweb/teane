---
applies_to: [node, javascript]
---

## JavaScript Test Generation Guide (Vitest or Jest)

Write unit tests for the JavaScript source files just modified. Tests call the **real implementation** with realistic inputs — **do not write mocks**. No `vi.mock`/`jest.mock`, no `vi.fn`/`jest.fn`, no manual stubs. When a side effect cannot be invoked directly, use a real local resource (an in-memory file, a sqlite memory DB, a local `http.createServer` listener) and tear it down in `afterEach`.

### Which runner
Write for the runner the package's `package.json` declares. A Vite app uses
**Vitest** (`import { describe, expect, it, vi } from 'vitest'`); use Jest only
in a package that already declares it. Never add the other one. The timer
examples are Vitest; under Jest, `vi.` is `jest.`.

### File placement
- Co-locate next to source as `<name>.test.js`, or place under `__tests__/<name>.test.js`. Match whatever convention the existing tree uses.

### Structure
- `describe('<Symbol>', () => { … })` per exported function or class.
- `test('<behaviour>', () => { … })` (or `it`) for each case.
- `beforeEach` / `afterEach` for setup/teardown of real resources (temp dirs via `fs.mkdtemp(os.tmpdir())`, sqlite `:memory:`, ephemeral ports).

### Assertions
- `expect(value).toBe(literal)` for primitives.
- `expect(value).toEqual(struct)` for deep equality.
- `expect(() => fn()).toThrow(/pattern/)` for exceptions.
- `await expect(promise).resolves.toEqual(value)` / `.rejects.toThrow(...)` for async.

### Dates and times — a test must not depend on the day it runs
A test whose expected value changes with the calendar passes today and fails
months later with no code change. Fake timers are the clock, not a mock, so the
no-mocking rule does not forbid them. Fake only `Date`, or async waits hang:

```js
beforeEach(() => {
  vi.useFakeTimers({ toFake: ['Date'] });
  vi.setSystemTime(new Date('2026-03-01T12:00:00'));
});
afterEach(() => vi.useRealTimers());
```

Or assert the invariant rather than a literal arrangement:
```js
expect(dates).toEqual([...dates].sort());        // "sorted by date"
expect(new Set(names)).toEqual(new Set(['Early', 'Late']));  // membership
```

Never assert a hardcoded order or value that depends on today — recurring
dates, ages, "upcoming"/"within N days" windows, expiry, relative buckets
("this week"), and timezone-dependent day boundaries all qualify. If the
expected value would differ were the test run in another month or timezone,
freeze the clock or assert the rule.

### What NOT to do
- No `vi.mock` / `jest.mock`, no `spyOn`, no `vi.fn` / `jest.fn`.
- No assertion whose expected value depends on today's date — see "Dates and times" above.
- No `nock`, no `sinon`. If the code under test makes an HTTP call, the test starts a local `http.createServer` on `port: 0`, points the code at it, asserts, then closes it in `afterEach`.
- No "test doubles" implemented inline (e.g., `const fakeDb = { query: () => [] }`). Use an in-process real implementation instead.

### Test environment
Use the package's own configuration; do not write a second runner config. In a
harness-built Vite app `vite.config.ts` is harness-owned and already sets the
jsdom environment and globals. Import only packages `package.json` already
lists. Only a package with no runner at all gets Jest added to its
`devDependencies` in the same response.

### Minimal example
```javascript
const { divide } = require('../src/calculator'); // `import` under Vitest

describe('divide', () => {
  test('returns quotient for integers', () => {
    expect(divide(10, 2)).toBe(5);
  });

  test('throws on zero divisor', () => {
    expect(() => divide(1, 0)).toThrow(/cannot divide by zero/);
  });

  test.each([[0, 1, 0], [-4, 2, -2], [7, 7, 1]])('divide(%i, %i) === %i', (a, b, expected) => {
    expect(divide(a, b)).toBe(expected);
  });
});
```
