import pyadjoint
import pytest

from src.control import new_tape


@pytest.fixture(autouse=True)
def fresh_tape():
    """pyadjoint's tape is global: every test starts with an empty one."""
    new_tape()
    yield
    pyadjoint.pause_annotation()