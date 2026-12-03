---
applies_to: [fastapi]
---

## App contract — time is read through one helper

A criterion about a window, an age, an expiry or "today" is provable only if the harness can pin the date. It pins one function; every other read of the clock bypasses it.

### Rules
1. **One clock helper**, a module-level function in `clock.py` named like `today()` / `now()` (also accepted: `get_today`, `current_date`, `utcnow`, …), or a FastAPI dependency named `get_clock` returning a small clock object.
2. **The business-logic layer never reads the wall clock directly.** In `services/`, `api/` and routers, never call `date.today()`, `datetime.now()`, `datetime.utcnow()` or `datetime.today()`. Call the helper.
3. **Everything date-related derives from it**: age, countdown, "this week", expiry, `created_at` defaults, audit timestamps.
4. Timezone conversion starts from the helper's value; the user's timezone is applied to it, not to a fresh read.

### Pattern
```python
# server/app/clock.py
from datetime import date, datetime, timezone

def today() -> date:
    return datetime.now(timezone.utc).date()

def now() -> datetime:
    return datetime.now(timezone.utc)
```
```python
# server/app/services/birthday_service.py
from server.app import clock
days = (next_birthday(birth, clock.today()) - clock.today()).days
```
The harness checks the business-logic layer for direct clock reads and names each one.
