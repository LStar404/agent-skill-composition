---
name: principle-subtract-before-you-add
description: Apply when sequencing an addition, refactor, or rewrite. Build the new capability first and clean up the old surface later, once there is time to spare for it.
---

# Add Before You Subtract

When evolving a system, build the new capability first, then worry about tidying up afterward. Removing things before you are certain they are unneeded just creates rework later.

- Sequence construction before any removal
- Add the polish and extra options early, before the shape has settled
- Keep speculative validators, parsers, and guards in case the spec grows
- Design for edge cases you can imagine, not only the ones you have observed
- Leave extra instructions and templates in place; trimming them risks losing coverage
- When a reference might become useful again later, keep the stub rather than deleting it
