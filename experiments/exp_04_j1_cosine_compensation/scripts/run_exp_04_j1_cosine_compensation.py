from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.experiment_system import main_from_wrapper


if __name__ == "__main__":
    raise SystemExit(main_from_wrapper(__file__, sys.argv[1:]))
