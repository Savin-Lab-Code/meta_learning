import re
import subprocess
import sys
from pathlib import Path
import pytest

import meta_learn_lib as ml

README = Path(__file__).parent.parent.parent / "README.md"
HEAVY = ("clearml", "grain", "hydra", "matplotlib", "torch", "umap")


def test_the_examples_in_the_readme_run_and_the_first_one_ends_as_it_says():
    tuning, maml, recurrent = re.findall(r"```python\n(.*?)```", README.read_text(), flags=re.DOTALL)
    names = {}
    exec(tuning, names)
    assert abs(names["state"].hyperparameters["learning_rate"] - 0.09) < 0.01
    assert names["logs"]["validation_loss"] < 1e-9
    exec(maml, names)
    exec(recurrent, names)


@pytest.mark.parametrize("name", [name for name in ml.__all__ if ".training." in getattr(ml, name).__module__])
def test_every_public_name_of_the_training_part_has_a_help_text(name: str):
    help_text = getattr(ml, name).__doc__
    assert help_text is not None
    assert not help_text.startswith(f"{name}(")


def test_importing_the_library_loads_nothing_heavy():
    program = f"import sys, meta_learn_lib; print([name for name in {HEAVY} if name in sys.modules])"
    printed = subprocess.run([sys.executable, "-c", program], cwd=Path(__file__).parent.parent, capture_output=True)
    assert printed.stdout.decode().strip() == "[]"
