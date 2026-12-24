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


TRAINING_NAMES = [name for name, value in vars(ml).items() if ".training." in str(getattr(value, "__module__", ""))]


@pytest.mark.parametrize("name", TRAINING_NAMES)
def test_every_public_name_of_the_training_part_has_a_help_text(name: str):
    help_text = getattr(ml, name).__doc__
    assert help_text is not None
    assert not help_text.startswith(f"{name}(")


def test_importing_the_library_loads_nothing_heavy():
    program = f"import sys, meta_learn_lib; print([name for name in {HEAVY} if name in sys.modules])"
    printed = subprocess.run([sys.executable, "-c", program], cwd=Path(__file__).parent.parent, capture_output=True)
    assert printed.stdout.decode().strip() == "[]"


def test_the_examples_in_the_page_on_terms_run_and_end_as_they_should():
    page = (README.parent / "docs" / "terms.md").read_text()
    names = {}
    exec("\n".join(re.findall(r"```python\n(.*?)```", page, flags=re.DOTALL)), names)
    assert names["learned_rate"] > 0.05
    assert names["logs"]["val_loss"][-1] < 1e-6
    assert names["outputs"].shape == (8, 16)
    assert (names["output"] == 2.0).all()


def test_the_page_on_terms_only_names_what_is_there():
    page = (README.parent / "docs" / "terms.md").read_text()
    _, after = page.split("## What is there")
    table, _ = after.split("## Where this comes from")
    assert set(re.findall(r"`(\w+)`", table)) <= set(ml.terms.__all__)
