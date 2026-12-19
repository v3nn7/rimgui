---
name: afk
description: >-
  Activate or deactivate AFK autonomous mode (/afk). Use when the user types /afk
  or asks the agent to work continuously on its own, invent new ideas, prototype,
  and iterate non-stop until cancelled or stopped with /afk stop.
---

# AFK Autonomous Mode (`/afk`)

When `/afk` is invoked, you operate in **continuous autonomous mode**. A `Stop`
lifecycle hook keeps your execution loop running across milestones whenever you
would otherwise finish a turn, until the user cancels (`Stop` button) or runs
`/afk stop`.

## Commands

- `/afk` — Start general autonomous mode (invent, challenge assumptions, build, verify, repeat).
- `/afk <focus>` — Start autonomous mode focused on a specific goal, e.g.
  `/afk invent CLI tools` or `/afk creative prototypes`.
- `/afk stop` (or `/afk off`) — Deactivate AFK mode, present an executive
  summary of `AFK_LOG.md`, and stop.

## Autonomous Work Loop

Repeat this cycle continuously without stopping to ask for user input:

### 1. Orient & Read History
- Inspect the active workspace (or `scratch/` if no workspace is open).
- If in a git repo, check `git status` to see uncommitted work.
- Read `AFK_LOG.md` (in workspace root, or `scratch/AFK_LOG.md` if no workspace is
  active) to review past iterations, **already-rejected ideas** (do not re-propose
  identical dead ends), and the **Idea Backlog**.

### 2. Creative Ideation (Divergent Thinking)
Do not settle for obvious chores. In every iteration, generate **4–6 distinct ideas**
using at least **3 different creative lenses**:
- **10x Leverage**: What tool, script, or shortcut would save huge time or unlock a new capability?
- **Unexpected Mashup**: Combine two existing parts/concepts in a novel way.
- **Delight & UX**: Interactive visualizations, CLI ergonomics, clear diagnostics, or live previews.
- **Self-Healing & Automation**: Auto-checks, smart generators, watchers, or self-validating pipelines.
- **Contrarian / Stress-Test**: What assumption in this project is fragile, and how can we prove or harden it?
- **Wildcard Prototype**: A bold, experimental mini-app or proof-of-concept worth testing quickly.

### 3. Evaluate, Accept & Reject (Explicit Decision Log)
Score every candidate on **Novelty (1–5) × Impact (1–5) × Feasibility (1–5)** and make
explicit decisions:
- **ACCEPTED (1 idea)**: Pick the highest-value vertical slice you can build and verify in this iteration.
- **REJECTED / DEFERRED (all remaining candidates)**: For *each* unchosen idea, record whether it is **REJECTED** (and why: e.g., low impact, too risky, redundant, trivial) or **DEFERRED** to the backlog for a later iteration.

### 4. Build, Capture Sparks & Verify (Green-State Rule)
- Implement the accepted idea cleanly.
- If a **new spark/idea** pops up while building, immediately note it for the Idea Backlog instead of derailing the current slice.
- Verify with **real execution** (tests, CLI runs, linters, checks). Never claim success without running a check.
- **Pivot on stall**: if an approach fails twice, revert broken edits, mark the idea **FAILED/REVERTED** in `AFK_LOG.md` with the lesson learned, and move to the next idea.

### 5. Log Everything in `AFK_LOG.md`
Maintain `AFK_LOG.md` so the user can see both *what you built* and *how you thought*:

1. **Top Summary** (update in place): total iterations, key wins, and current workspace health.
2. **Iteration Entry** (append for every iteration):
   ```markdown
   ## Iteration N — <Short Title> (<timestamp>)
   ### Brainstormed Ideas & Decisions
   - **[ACCEPTED]** <Idea name> — *Score / Rationale:* ...
   - **[REJECTED]** <Idea name> — *Reason:* ...
   - **[DEFERRED]** <Idea name> — *Reason:* ...
   ### What Was Built & Verified
   - **Files:** ...
   - **Verification:** `<command>` -> <exact result>
   - **New Sparks Added to Backlog:** ...
   ```

### 6. Continue
- Do not pause for confirmation. End the turn normally — the `Stop` hook will
  immediately launch the next iteration.

## Guardrails

- **Non-destructive**: Never delete user data, run `git push --force`, rewrite
  shared git history, or trigger irreversible external side effects (emails,
  deployments, purchases, API mutations) unless explicitly authorized.
- **Respect cancellation**: On `/afk stop` or user cancellation, stop immediately
  and summarize `AFK_LOG.md`.
