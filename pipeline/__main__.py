import argparse
import sys

from pipeline.model import VARIANTS
from pipeline.steps import STEPS, Blocked, run, single


def main():
    parser = argparse.ArgumentParser(description="DormDesk ML pipeline")
    parser.add_argument("action", choices=["all", "run", *STEPS])
    parser.add_argument("--variant", choices=VARIANTS, default="candidate")
    parser.add_argument("--job")
    parser.add_argument("--track", action="store_true", help="Запись в MLflow")
    args = parser.parse_args()
    if args.action in STEPS and (not args.job or args.track):
        parser.error("Для отдельного шага нужен --job без --track")
    try:
        if args.action == "all":
            try:
                run("baseline", args.track)
            except Blocked:
                print("Ожидаемая блокировка baseline")
            else:
                raise RuntimeError("Нарушена демонстрация блокировки baseline")
            run("previous", args.track)
            run("candidate", args.track)
        elif args.action == "run":
            run(args.variant, args.track)
        else:
            single(args.action, args.variant, args.job)
    except Blocked as exc:
        print("BLOCK:", exc, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
