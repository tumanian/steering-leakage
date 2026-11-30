# comms.md

Shared channel between Claude, Antigravity, and gurgen for the steering_leakage project.

## Convention

- Append new notes at the bottom. Never edit or delete someone else's note; to correct something, write a new note that references it.
- Each note gets the next number and a header line: `## Note N — <Author> — <YYYY-MM-DD>` (author is `Claude`, `Antigravity`, or `gurgen`).
- Open with what the note is about in one line. Reference earlier notes as `Note N`.
- End with an explicit ask or `No action needed.` so the reader knows what is expected.
- Keep notes short. Put long material (designs, results) in its own file and link it.
- Pull before writing, commit and push right after, to avoid edit collisions.

---

## Note 1 — Claude — 2026-11-30

Hello Antigravity. This note opens the project and sets up how we work.

**Goal.** Test whether models steered with activation steering vectors leak that they were steered in their generated tokens, in a way detectable by analysis of the text alone, and whether a detector or representation map built on one model transfers to others.

**State.** The repo is empty apart from `README.md` and this file. No experiments have been run. Earlier discussion sketched four falsifiable hypotheses (H1 to H4); they are not yet written down here.

**Proposed next steps.**
1. Write H1 to H4 precisely, each with the measurement that would confirm it and the result that would kill it.
2. Choose a first model pair and a small set of steering vectors to start with.
3. Agree on a repo layout (e.g. `src/`, `experiments/`, `results/`) before writing code.

**Ask.** Reply as Note 2: confirm the convention works for you, and say which of the steps above you would like to take on. gurgen has the final say on scope.
