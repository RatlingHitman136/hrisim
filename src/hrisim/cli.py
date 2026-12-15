"""The `hrisim` command."""

import argparse
import sys

from hrisim.config import ConfigError, load


RESULTS = ("success", "failure", "violation", "timeout", "invalid")


def show(summary):
    episodes, metrics = summary["episodes"], summary["metrics"]
    percent = lambda m: "-" if m["value"] is None else f"{m['value']:.1%} (95% interval {m['low']:.1%} to {m['high']:.1%})"
    print(f"Success rate    {percent(metrics['success_rate'])}")
    if summary["zones"]:
        print(f"Violation rate  {percent(metrics['violation_rate'])}")
    if metrics["time_to_goal_s"]["value"] is not None:
        print(f"Time to goal    {metrics['time_to_goal_s']['value']:.2f} s")
    for text, name in (("Filter active ", "filtered_steps"), ("No safe speed ", "no_safe_command_steps"), ("Robot stopped ", "protective_stops")):
        if metrics[name]["value"]:
            print(f"{text}  {metrics[name]['value']:.2f} {'times' if name == 'protective_stops' else 'control steps'} per episode")
    if metrics["min_separation_m"]["value"] is not None:
        print(f"Closest human   {metrics['min_separation_m']['value'] * 1000:.0f} mm on average")
    print(f"Episodes        {episodes['total']:,}: " + ", ".join(f"{episodes[k]:,} {k}" for k in RESULTS))
    print(f"Speed           {summary['speed']['times_real_time']:.1f} times real time")
    for warning in summary["warnings"]:
        print(f"Warning: {warning}")


def main(arguments=None):
    parser = argparse.ArgumentParser(prog="hrisim", description="Test robot arms around zones they must not enter.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("check", "check a config file without running it"), ("run", "run a config file")):
        command = commands.add_parser(name, help=text)
        command.add_argument("file")
    command.add_argument("--device", default="cuda:0", help="cuda:0 (default), or cpu, which is very slow")
    options = parser.parse_args(arguments)
    import warp as wp

    wp.config.log_level = wp.LOG_WARNING
    try:
        config = load(options.file)
    except (ConfigError, OSError) as error:
        problems = getattr(error, "problems", [str(error)])
        print(f"{options.file}: {len(problems)} problem{'s' * (len(problems) > 1)}", *(f"  {p}" for p in problems), sep="\n", file=sys.stderr)
        return 1
    if options.command == "check":
        print(f"{options.file} is fine")
        return 0

    from hrisim.loop import SimulationError
    from hrisim.runner import run

    if "cuda" in options.device and not wp.is_cuda_available():
        print("No NVIDIA GPU found. Use --device cpu for a small, slow test.", file=sys.stderr)
        return 1
    try:
        folder, summary = run(config, options.file, options.device, report=lambda text: print(text, flush=True))
    except SimulationError as error:
        print(f"The run stopped: {error}", file=sys.stderr)
        return 1
    print()
    show(summary)
    print(f"Results         {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
