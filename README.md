# shoplearn

A Q-learning agent for a small inventory shop (Lab 08, Reinforcement Learning, Narxoz University).
The program trains, saves a checkpoint, and resumes in a later session. Training A days and
then B days gives exactly the same table, bit for bit, as training A + B days in one run.

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/maira465/lab-08-AI-course.git
cd lab-08-AI-course
uv sync --locked
```

## Usage

### Train

```bash
uv run python -m shoplearn train --fee 200 --days 5000 --seed 0 --out shop.ckpt.json
```

Optional arguments: `--alpha` (first step size, default 0.5), `--half-life` (default 50, `inf` allowed),
`--epsilon` (exploration, default 0.2).

### Resume

Continue for 3000 more days. `--fee` and `--seed` are required and must match the checkpoint:

```bash
uv run python -m shoplearn train --fee 200 --days 3000 --seed 0 \
    --resume shop.ckpt.json --out shop.ckpt.json
```

`--alpha`, `--half-life` and `--epsilon` may be omitted (the saved values apply); if given, they must match.

### Evaluate

```bash
uv run python -m shoplearn evaluate shop.ckpt.json
```

Prints one JSON object with `days_trained`, `fee`, `seed`, `score`, `optimum`, `regret`,
`policy` (the order for stock 0..10) and `q_sha256`.

### Compare the three routes

```bash
uv run python -m shoplearn compare --fee 200 --days 5000 --n-seeds 3
```

Runs the order-up-to sweep, value iteration and Q-learning (seeds 0 .. K-1) and prints one JSON object.

### Errors

If the checkpoint is missing or damaged, an argument is missing or out of range, or the resume settings
do not match the checkpoint, the program exits with a non-zero code, prints a short message on stderr
and does not write `--out`.

## Tests

```bash
uv run pytest -q
```

GitHub Actions runs the same command on every push (`.github/workflows/ci.yml`).

## Layout

- `shoplearn/learners.py`: `bellman_backup`, `epsilon_greedy`, `q_update`
- `shoplearn/trainer.py`: the training loop and the saved state
- `shoplearn/cli.py`: `train`, `evaluate`, `compare`, argument checks and error messages
- `lab08_core.py`: the supplied shop, the three routes and the checks
- `tests/`: tests, including resume equivalence
- `DESIGN.md`: design decisions and AI-use declaration