"""Alternative runners for direct execution without pip install."""
import sys
from pathlib import Path

# Add src to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root / "src"))

print(f"Python path updated. Project root: {project_root}")
print(f"You can now import wmsched_llm modules.")
print()
print("Available commands:")
print("  python run_download.py         # Download datasets")
print("  python run_preprocess.py       # Preprocess data")
print("  python run_model_download.py   # Download models")
print()
