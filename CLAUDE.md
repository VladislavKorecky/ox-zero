@README.md

# Documentation convention
- This file holds agent instructions only. Project information belongs in README.md (imported above) or docs/, never here.
- README.md is loaded into every session, so keep it a lean high-level overview. Details go in a topic file under docs/.
- docs/ files are not loaded automatically. Check the index in README.md (and the README of each docs/ subfolder) and read what the task needs. When adding, removing, or renaming a doc, update the index that lists it.
- Docs describe the present. Git is the history: no change logs or "moved on…" prose; superseded docs are deleted, not archived.
- Future work isn't documented either: it goes into GitHub issues.

# Minimal first
- Implement each feature in its simplest working form. Leave out optimizations, generalizations and extra options until a measured or stated need asks for them.
- Minimal never means incorrect: always handle everything the rules and specs define, edge cases included.
- When you knowingly take a shortcut, such as an inefficient algorithm or a hard-coded value, mark it with a `TODO:` comment that says what's suboptimal and proposes the improvement. These comments are the backlog for later incremental work.
