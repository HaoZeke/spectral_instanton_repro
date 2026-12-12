"""type7_ends rejects a sample shorter than the timed repeats."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_numbers import type7_ends


def test_five_samples_raise():
    try:
        type7_ends([1.0, 2.0, 3.0, 4.0, 5.0])
    except ValueError as exc:
        if "5" not in str(exc):
            raise SystemExit(f"unexpected message: {exc}") from exc
        return
    raise SystemExit("type7_ends accepted 5 samples")


if __name__ == "__main__":
    test_five_samples_raise()
