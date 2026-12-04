---
applies_to: [typescript]
---

## TypeScript Test Generation Guide (Vitest or Jest)

Same conventions as the JavaScript guide — real implementations, no mocks. Adapt for TypeScript:

### Which runner
Write for the runner the package's `package.json` declares. A Vite app uses
**Vitest**; use Jest only in a package that already declares it. Never add the
other one. The examples below are Vitest; under Jest, `vi.` is `jest.` and
there is no import from `vitest`.

### File placement
- Co-locate next to source as `<name>.test.ts` (`.test.tsx` for components), or under `__tests__/`.

### Imports & types
- `import { describe, expect, it } from 'vitest';`
- `import { divide } from './calculator';` (ES modules form).
- Annotate the test data types when they aren't obvious from inference (e.g. `const cases: ReadonlyArray<[number, number, number]> = [...]`).
- Avoid `any`. If the production code returns a discriminated union, narrow it with `if ('error' in result)` before asserting fields.
- Import only packages `package.json` already lists. Adding one invalidates the lock file the image build installs from.

### Async
- Use `async`/`await` test functions; do not return promises from sync test functions.
- `await expect(promise).resolves.toEqual(...)` / `.rejects.toThrow(...)`.

### Dates and times — a test must not depend on the day it runs
A test whose expected value changes with the calendar passes today and fails
months later with no code change. Fake timers are the clock, not a mock, so the
no-mocking rule does not forbid them. Fake only `Date`, or `findBy*` and
`waitFor` hang:

```ts
beforeEach(() => {
  vi.useFakeTimers({ toFake: ['Date'] });
  vi.setSystemTime(new Date('2026-03-01T12:00:00'));
});
afterEach(() => vi.useRealTimers());
```

Or assert the invariant rather than a literal arrangement:
```ts
expect(dates).toEqual([...dates].sort());        // "sorted by date"
expect(new Set(names)).toEqual(new Set(['Early', 'Late']));  // membership
```

Never assert a hardcoded order or value that depends on today — recurring
dates, ages, "upcoming"/"within N days" windows, expiry, relative buckets
("this week"), and timezone-dependent day boundaries all qualify. If the
expected value would differ were the test run in another month or timezone,
freeze the clock or assert the rule.

### What NOT to do
- No `vi.mock`, no `vi.fn` (nor their `jest.` forms), no `ts-mockito`, no `sinon`.
- No assertion whose expected value depends on today's date — see "Dates and times" above.
- Do not invent `Partial<T>` shapes to stand in for real values; construct full objects (use a factory function defined in the test file if the type has many required fields).
- NEVER paper over missing types with `@ts-ignore`, `declare const expect`, or hand-rolled ambient declarations.

### Test environment
The tests run with the package's own configuration. In a harness-built Vite app
`vite.config.ts` is harness-owned and already sets `environment: 'jsdom'` and
`globals: true`: do not edit it and do not write a second config. For the
`toBeInTheDocument` family of matchers, put
`import '@testing-library/jest-dom/vitest';` at the top of the test file.

### React components (@testing-library/react)
- `render(<Panel {...props} />)` then query via `screen` by role or
  accessible text: `screen.getByRole('button', { name: /save/i })`.
  Do not assert on class names, DOM structure, or component internals.
- Interactions through `@testing-library/user-event` when `package.json` lists
  it, otherwise `fireEvent`; `await screen.findByText(...)` for anything that
  appears asynchronously.
- One render per test; no shared component instances across tests.

### Minimal example
```typescript
import { describe, expect, it } from 'vitest';
import { divide } from './calculator';

describe('divide', () => {
  it('returns quotient for integers', () => {
    expect(divide(10, 2)).toBe(5);
  });

  it('throws on zero divisor', () => {
    expect(() => divide(1, 0)).toThrow(/cannot divide by zero/);
  });

  it.each<[number, number, number]>([[0, 1, 0], [-4, 2, -2]])(
    'divide(%i, %i) === %i',
    (a, b, expected) => {
      expect(divide(a, b)).toBe(expected);
    },
  );
});
```
