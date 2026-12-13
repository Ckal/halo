# Shortcut check: can ReadBook be solved without reading?

Three solvers that never understand a relation, scored with `eval_worlds.py`'s own
scorer over all 1436 eval rows, 3 seeds. They are given an unfair advantage: the
list of candidate names of the right type (`same_type` in the data).

| Solver | READBOOK |
|---|---|
| always "unknown" | 33.3 |
| most frequent name of the right type | 20.6 |
| name closest to the subject, linked through any shared note line | 51.2 |
| **Base Qwen3-4B** | **91.7** |
| **After training (r1)** | **97.0** |

Per question kind (accuracy %). The shortcut column is the BEST of the three solvers for
that kind, so the check cannot be accused of picking a weak solver.

| Question kind | Best shortcut | which solver | Base | Trained |
|---|---|---|---|---|
| hop1 | 100 | nearest | 97 | 96 |
| hop2 | 25 | frequent | 98 | 98 |
| hop3 | 37 | frequent | 31 | 96 |
| hop4 | 64 | frequent | 58 | 79 |
| update | 38 | frequent | 64 | 96 |
| edit1 | 100 | nearest | 98 | 99 |
| edit2 | 35 | nearest | 98 | 95 |
| edit3 | 54 | frequent | 41 | 93 |
