# ReadBook results

seeds 0, 1, 2, 0, 1, 2, temperature 0.7, data data/readbook, backend hf, max_tokens 1536

| metric | Qwen3-4B-Instruct-2507 | readbook-qwen3-4b-r1 |
|------|---|
| READBOOK | 91.7 ± 0.0 | 97.0 ± 0.3 |
| reading | 74.1 ± 1.0 | 91.6 ± 0.2 |
| abstain | 96.0 ± 1.0 | 98.3 ± 1.2 |
| edit_follow | 83.2 ± 0.3 | 96.0 ± 0.5 |
| missing_seen | 97.2 ± 0.3 | 97.8 ± 1.0 |
| real_follow | 100.0 ± 0.0 | 98.3 ± 1.6 |
| real_control | 100.0 ± 0.0 | 100.0 ± 0.0 |
| edit_memory (lower is better) | 0.0 ± 0.0 | 0.0 ± 0.0 |
| missing_memory (lower is better) | 0.0 ± 0.0 | 0.2 ± 0.3 |
| real_prior (lower is better) | 0.0 ± 0.0 | 0.2 ± 0.4 |
| general | 99.3 ± 0.7 | 99.8 ± 0.4 |
| strict_all | 86.0 ± 0.3 | 95.3 ± 0.2 |
| no_box (lower is better) | 0.1 ± 0.1 | 0.4 ± 0.1 |
| general_capitals | 100.0 ± 0.0 | 100.0 ± 0.0 |
| general_arith | 99.0 ± 1.0 | 99.7 ± 0.6 |

Per split and kind (accuracy %, mean over seeds):

| split/kind | Qwen3-4B-Instruct-2507 | readbook-qwen3-4b-r1 |
|------|---|
| edit_seen/edit1 | 98.0 | 98.8 |
| edit_seen/edit2 | 98.0 | 94.9 |
| edit_seen/edit3 | 41.0 | 92.9 |
| fresh/friend | 96.3 | 83.3 |
| fresh/hop1 | 97.0 | 96.3 |
| fresh/hop2 | 98.0 | 98.3 |
| fresh/hop3 | 30.7 | 96.0 |
| fresh/hop4 | 58.0 | 79.0 |
| fresh/missing | 96.0 | 98.3 |
| fresh/update | 64.3 | 96.3 |
| general/arith | 99.0 | 99.7 |
| general/capital_closed | 100.0 | 100.0 |
| missing_seen/missing_seen | 97.2 | 97.8 |
| realworld/real2hop | 100.0 | 96.7 |
| realworld/realconflict | 100.0 | 100.0 |
| realworld/realcontrol | 100.0 | 100.0 |
