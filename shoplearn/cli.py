"""Command line: python -m shoplearn train | evaluate | compare."""
import argparse
import hashlib
import json
import sys


import numpy as np

from lab08_core import compare_strategies, greedy_policy, run_value_iteration, score_policy
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.trainer import DEFAULTS, GAMMA, CheckpointError, Trainer


class CliError(Exception):
    """A request that makes no sense (e.g. a resume that does not match the file)."""


def _int(minimum):
    def parse(text):
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None
        if value < minimum:
            raise argparse.ArgumentTypeError(f"must be >= {minimum}, got {value}")
        return value
    return parse


def _float(text):
    try:
        return float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None


def _alpha(text):
    value = _float(text)
    if not 0.0 < value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in (0, 1], got {text}")
    return value


def _half_life(text):
    value = _float(text)
    if not value > 0.0:
        raise argparse.ArgumentTypeError(f"must be > 0 (inf is allowed), got {text}")
    return value


def _epsilon(text):
    value = _float(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in [0, 1], got {text}")
    return value


def cmd_train(args):
    if args.resume is None:
        trainer = Trainer(args.fee, args.seed,
                          DEFAULTS["alpha"] if args.alpha is None else args.alpha,
                          DEFAULTS["half_life"] if args.half_life is None else args.half_life,
                          DEFAULTS["epsilon"] if args.epsilon is None else args.epsilon)
    else:
        trainer = Trainer.load(args.resume)
        problems = []
        if args.fee != trainer.fee:
            problems.append(f"--fee {args.fee} but the checkpoint has {trainer.fee}")
        if args.seed != trainer.seed:
            problems.append(f"--seed {args.seed} but the checkpoint has {trainer.seed}")
        for name, flag in (("alpha", "--alpha"), ("half_life", "--half-life"),
                           ("epsilon", "--epsilon")):
            given = getattr(args, name)
            if given is not None and given != getattr(trainer, name):
                problems.append(f"{flag} {given} but the checkpoint has {getattr(trainer, name)}")
        if problems:
            raise CliError("resume does not match the checkpoint: " + "; ".join(problems))
    trainer.run(args.days)
    trainer.save(args.out)
    return 0


def cmd_evaluate(args):
    t = Trainer.load(args.file)
    policy = greedy_policy(t.q, t.mask)
    score = score_policy(t.params, policy, GAMMA)
    optimum = run_value_iteration(t.params, GAMMA, bellman_backup).score
    q_bytes = np.ascontiguousarray(t.q, dtype="<f8").tobytes()
    print(json.dumps({
        "days_trained": t.days_trained, "fee": t.fee, "seed": t.seed,
        "score": score, "optimum": optimum, "regret": optimum - score,
        "policy": [int(a) for a in policy.probs.argmax(axis=1)],
        "q_sha256": hashlib.sha256(q_bytes).hexdigest(),
    }))
    return 0


def cmd_compare(args):
    from lab08_core import ShopParams
    params = ShopParams(order_fixed_cost=args.fee)
    cmp = compare_strategies(params, GAMMA, backup=bellman_backup, choose_action=epsilon_greedy,
                             update=q_update, q_steps=args.days, seeds=tuple(range(args.n_seeds)))
    print(json.dumps({
        "fee": args.fee, "days": args.days, "n_seeds": args.n_seeds, "optimum": cmp.optimum,
        "routes": [{"route": r["route"], "runs": r["runs"], "regret_mean": r["regret_mean"],
                    "score_sd": r["score_sd"]} for r in cmp.rows()],
    }))
    return 0


def build_parser():
    parser = argparse.ArgumentParser(prog="shoplearn")
    sub = parser.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="train (or continue training) and save a checkpoint")
    t.add_argument("--fee", type=_int(0), required=True)
    t.add_argument("--days", type=_int(1), required=True)
    t.add_argument("--seed", type=_int(0), required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--resume")
    t.add_argument("--alpha", type=_alpha)
    t.add_argument("--half-life", dest="half_life", type=_half_life)
    t.add_argument("--epsilon", type=_epsilon)
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("evaluate", help="print the quality of a saved policy as JSON")
    e.add_argument("file")
    e.set_defaults(func=cmd_evaluate)

    c = sub.add_parser("compare", help="compare the three routes of Lab 07")
    c.add_argument("--fee", type=_int(0), required=True)
    c.add_argument("--days", type=_int(1), required=True)
    c.add_argument("--n-seeds", dest="n_seeds", type=_int(2), required=True)
    c.set_defaults(func=cmd_compare)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (CheckpointError, CliError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1