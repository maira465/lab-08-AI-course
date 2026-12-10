# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Format version | Saved | `load` rejects a file whose version it does not read |
| fee, seed | Saved | A resume must match them; the shop parameters and the mask of legal orders are rebuilt from the fee |
| alpha, half-life, epsilon | Saved | A resume must match them; when the options are omitted, the saved values apply |
| days_trained | Saved | `evaluate` reports it |
| Q table (11 x 11) | Saved, with 0.0 in place of `-inf` | It is the learned result. `-inf` is not valid JSON, so the entries for orders that do not fit are stored as 0.0 and set back to `-inf` from the mask on load |
| Visit counts per (stock, order) | Saved | The step size alpha / (1 + visits / half-life) depends on them |
| Shop state (`env.get_state()`) | Saved | The shop continues with the same stock, day and demand stream, so a new episode after day 100 is the same as in one long run |
| Random generator state of the agent (`bit_generator.state`) | Saved | The next exploration draws must be the same as in one long run |
| Current stock (`state`) | Recomputed on load from the saved shop state | It is already part of that state |
| Mask of legal orders, shop parameters | Recomputed from the fee | They are a function of the fee |
| Greedy policy, score, optimum, regret, q_sha256 | Recomputed by `evaluate` | They are functions of Q; storing them could make them disagree with Q |

The program is deterministic, so I could save only the fee, the seed and the number of days and replay
them. I do not, for two reasons. Replaying costs time proportional to all earlier days in every session,
which defeats the purpose of remembering (`test_resume_does_not_replay_old_days` counts that a resume of
50 days makes exactly 50 action choices). It is also fragile: a change in the learner code or in a library
version would silently give a different table from the one the user trained before.

Check of the resume: training 5000 days in one run (fee 200, seed 0) gives `q_sha256`
`d827a1713ca127f0c628249c3efdc8b34938f55c81320946032bae322dd596a2`. Training 2000 + 3000 days and
2050 + 2950 days (the second cut is not on an episode boundary) gives the same hash.

## 2. Tools and storage

- **Checkpoint format:** JSON with a `format_version` field. It is readable, loads with the standard library,
  and a truncated or damaged file fails with a parse error that I turn into a short message. Python writes
  floats with `repr`, which reads back to exactly the same number, so Q and the visit counts survive the
  round trip bit for bit. `-inf` is stored as 0.0 and restored from the mask. The saved `half_life` can be
  `inf`; Python's `json` writes it as `Infinity`, which is not strict JSON but is read back by Python
  (`test_half_life_inf_roundtrip`). The file is written to a temporary file and then renamed, so a failure
  while writing does not damage an older checkpoint. Alternative: pickle or `numpy.savez`. I rejected pickle
  because loading a damaged or foreign pickle file is unsafe.
- **Command line library:** `argparse` from the standard library, with small parser functions that check the
  ranges (for example alpha in (0, 1]). Alternative: click or typer, which add a dependency that a CLI this
  small does not need.
- **Test tool:** pytest. Alternative: unittest. pytest needs less code per test, has `parametrize` (used for
  the bad-argument and mismatch cases) and `tmp_path` for temporary files.
- **Dependency pinning:** uv with `pyproject.toml` and a committed `uv.lock`, installed with
  `uv sync --locked`. Alternative: `requirements.txt` with `==` versions. uv also records the Python version,
  and `--locked` fails if the lock file is out of date.
- **CI:** GitHub Actions, one job on ubuntu-latest with Python 3.12 that runs `uv sync --locked` and
  `uv run pytest -q` on every push. Alternative: running the tests only by hand, which gives no evidence from
  a clean machine.

## 3. Failure behaviour

In every case below the program exits with a non-zero code, prints a short message on stderr without a
traceback, and does not write `--out`. Errors that I detect (`CheckpointError`, `CliError`, `OSError`) give
`error: ...` and exit code 1; argument errors found by `argparse` give its usage message and exit code 2.

| Failure | What the program does | Which test covers it |
|---|---|---|
| Checkpoint missing | `checkpoint not found`, exit 1 | `test_missing_checkpoint`, `test_missing_file` |
| Checkpoint truncated or not JSON | `checkpoint ... is damaged or unreadable`, exit 1 | `test_truncated_and_wrong_version`, `test_garbage_files` |
| Valid JSON with missing keys, wrong shapes or bad numbers | `checkpoint ... is damaged`, exit 1 | `test_garbage_files` |
| Unknown format version | `checkpoint ... is damaged (unsupported format version ...)`, exit 1 | `test_truncated_and_wrong_version` |
| Argument missing or out of range (for example `--days 0`, `--alpha 0`, `--fee abc`, `--epsilon nan`) | usage message, exit 2 | `test_bad_arguments`, `test_missing_required_argument` |
| `--resume` with a different fee, seed, alpha, half-life or epsilon | `resume does not match the checkpoint: ...`, exit 1 | `test_resume_mismatch` |
| `--out` cannot be written | `cannot write ...`, exit 1 | not tested |

One failure not handled: a checkpoint that is valid JSON, has the right format version, the right shapes and
finite numbers, but whose values were edited by hand (for example changed Q values or a different
`days_trained`) is accepted, because the program does not verify that the contents belong together. Handling
it would take a checksum stored inside the file and checked on load.

## 4. AI-use declaration

I used Claude (Anthropic) as a coding assistant during this assignment. I also used AI assistance to understand some implementation details, check my approach and improve the project documentation.

I was responsible for understanding the assignment requirements, working with the project structure, running the program and tests, checking the results and making sure the final implementation met the requirements.

The supplied lab08_core.py file was provided by the instructor and was not written by me.

I reviewed the final code and the design decisions to make sure I could explain how the program works.

All numbers quoted in this file were printed by my program. `lab08_core.py` was supplied by the instructor.