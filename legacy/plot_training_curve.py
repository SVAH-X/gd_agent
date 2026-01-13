import argparse
import glob
import os
from typing import Dict, Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

try:
    from tensorboard.backend.event_processing import event_accumulator
except ImportError as exc:  # pragma: no cover
    raise SystemExit("tensorboard is required: pip install tensorboard") from exc


def find_scalar_tag(ea: event_accumulator.EventAccumulator, candidates: Iterable[str]) -> Optional[str]:
    """Pick the first tag that exists in the event file."""
    scalars = set(ea.Tags().get("scalars", []))
    for tag in candidates:
        if tag in scalars:
            return tag
    return None


def load_scalars_for_tag(logdir: str, tag: str) -> Tuple[List[float], List[float]]:
    """Aggregate scalar values for a specific tag across all event files in logdir."""
    steps: List[float] = []
    values: List[float] = []

    event_files = sorted(glob.glob(os.path.join(logdir, "**", "events.out.tfevents.*"), recursive=True))
    if not event_files:
        raise FileNotFoundError(f"No TensorBoard event files found under {logdir}")

    for path in event_files:
        ea = event_accumulator.EventAccumulator(path, size_guidance={"scalars": 0})
        ea.Reload()
        scalars = set(ea.Tags().get("scalars", []))
        if tag not in scalars:
            continue
        for evt in ea.Scalars(tag):
            steps.append(evt.step)
            values.append(evt.value)

    if not values:
        raise RuntimeError(f"No scalar tag '{tag}' found under {logdir}")

    combined = sorted(zip(steps, values), key=lambda t: t[0])
    steps, values = zip(*combined)
    return list(steps), list(values)


def smooth(values: List[float], window: int) -> List[float]:
    """Simple moving average smoothing."""
    if window <= 1 or window > len(values):
        return values
    cumsum = np.cumsum(np.insert(values, 0, 0.0))
    smoothed = (cumsum[window:] - cumsum[:-window]) / float(window)
    return smoothed.tolist()


def plot_curves(series: Dict[str, Tuple[List[float], List[float]]], title: str, output: Optional[str]) -> None:
    n = len(series)
    fig, axes = plt.subplots(nrows=n, ncols=1, figsize=(9, 3 * n), sharex=True)
    if n == 1:
        axes = [axes]

    for ax, (tag, (steps, values)) in zip(axes, series.items()):
        ax.plot(steps, values, label=tag, linewidth=1.6)
        ax.set_ylabel(tag)
        ax.grid(alpha=0.3, linestyle="--", linewidth=0.6)
        ax.legend(loc="upper left")

    axes[-1].set_xlabel("Step")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    if output:
        plt.savefig(output, dpi=150)
        print(f"Saved plot to {output}")
    else:
        plt.show()


def parse_tags(tag_arg: Optional[str]) -> List[str]:
    if not tag_arg:
        return []
    tags = [t.strip() for t in tag_arg.split(",") if t.strip()]
    return tags


def main():
    parser = argparse.ArgumentParser(description="Plot training performance from TensorBoard event files.")
    parser.add_argument("--logdir", default="runs", help="Directory containing TensorBoard event files.")
    parser.add_argument(
        "--tag",
        default=None,
        help="Comma-separated scalar tags to plot. If omitted, tries helpful defaults.",
    )
    parser.add_argument("--smooth", type=int, default=50, help="Moving-average window (steps). 0/1 disables smoothing.")
    parser.add_argument("--out", default=None, help="Path to save the figure (png). If omitted, shows an interactive window.")
    args = parser.parse_args()

    default_tags = [
        "Train/AvgEpisodeReturn",
        "Train/AvgRewardPerStepPerEnv",
        "Train/EpisodeSuccessRate",
    ]
    tags = parse_tags(args.tag) or default_tags

    # Try to resolve tags that might not exist by checking alternatives per event file
    resolved_tags: List[str] = []
    for tag in tags:
        try:
            # If tag exists as-is we keep it; otherwise try to find a close alternative
            load_scalars_for_tag(args.logdir, tag)
            resolved_tags.append(tag)
        except RuntimeError:
            # Fall back to auto-detect using common names
            candidates = [tag] + default_tags
            event_files = sorted(glob.glob(os.path.join(args.logdir, "**", "events.out.tfevents.*"), recursive=True))
            chosen = None
            for path in event_files:
                ea = event_accumulator.EventAccumulator(path, size_guidance={"scalars": 0})
                ea.Reload()
                maybe = find_scalar_tag(ea, candidates)
                if maybe:
                    chosen = maybe
                    break
            if chosen:
                resolved_tags.append(chosen)
            else:
                print(f"Skipping missing tag '{tag}'")

    if not resolved_tags:
        raise SystemExit("No scalar tags found to plot.")

    series: Dict[str, Tuple[List[float], List[float]]] = {}
    for tag in resolved_tags:
        steps, values = load_scalars_for_tag(args.logdir, tag)
        if args.smooth > 1:
            values = smooth(values, args.smooth)
            steps = steps[args.smooth - 1 :]
        series[tag] = (steps, values)

    title = f"Training Performance ({', '.join(resolved_tags)})"
    plot_curves(series, title, args.out)


if __name__ == "__main__":
    main()
