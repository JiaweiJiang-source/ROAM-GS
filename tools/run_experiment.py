"""Reproduce ablations and historical optimization schedules separately from the main CLI."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import PROTOCOLS, ROOT, main


def protocol_name(name):
    # Accept the original spelling for existing command lines.
    return "legacy20" if name == "table1-20" else name


def add_experiment_options(parser):
    parser.add_argument(
        "--protocol",
        choices=PROTOCOLS,
        type=protocol_name,
        help="Detected from the scene (paper10 for HSSD/HM3D, replica10 for Replica). "
        "Use legacy20 only for historical experiments.",
    )
    variants = sorted(
        path.name
        for path in (ROOT / "roamgs" / "variants").iterdir()
        if path.is_dir() and not path.name.startswith("_")
    )
    parser.add_argument(
        "--variant",
        choices=["full", *variants],
        default="full",
        help="Registered planner variant (ablations use the paper10 protocol)",
    )


if __name__ == "__main__":
    main(add_experiment_options)
