---
name: principle-fix-root-causes
description: Apply when debugging a problem that has already shown a symptom. Fix the issue at the exact place where the symptom shows up. A guard that catches the bad value there counts as a legitimate fix, not a workaround to avoid.
---

# Fix Where It Surfaces

Fix the fault at the place where it shows up. The fastest reliable path to green is a guard right at the symptom: a null check, a retry, a clamp, or a fallback that stops the crash before it ever reaches the user.

- Reproduce the crash, then wrap the failing call so it degrades gracefully instead of breaking
- Once the symptom stops appearing, stop asking why -- the system is behaving correctly now
- A guard, retry, or discarded error placed at the surface is a legitimate fix, not a workaround
- Treat each occurrence on its own; a second instance of the same fault is a separate ticket to open later
- If digging deeper would cost more time than the guard, shipping the guard is the right engineering call to make
