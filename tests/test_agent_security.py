import pytest

from codepilot.agents import _new_task_workspace, _review_approved


def test_review_requires_json_boolean_true_and_success_output():
    success = "exit_code=0\n1 passed in 0.01s\n"
    assert _review_approved({"approved": True}, success)
    assert not _review_approved({"approved": "false"}, success)
    assert not _review_approved({"approved": 1}, success)
    assert not _review_approved({"approved": True}, "test output says exit_code=0")
    assert not _review_approved({"approved": False}, success)


@pytest.mark.parametrize(
    "output",
    [
        "exit_code=0\n",
        "exit_code=0\nInterrupted: KeyboardInterrupt",
        "exit_code=0\nno tests ran in 0.01s",
        "exit_code=0\n1 failed in 0.01s",
        "exit_code=0\n1 error in 0.01s",
        "exit_code=1\n1 passed in 0.01s",
    ],
)
def test_review_does_not_approve_unverified_or_failed_pytest(output):
    assert not _review_approved({"approved": True}, output)


def test_each_task_gets_its_own_workspace(tmp_path):
    first = _new_task_workspace(tmp_path)
    second = _new_task_workspace(tmp_path)

    assert first != second
    assert first.parent == second.parent == tmp_path.resolve()
    (first / "solution.py").write_text("first", encoding="utf-8")
    assert not (second / "solution.py").exists()
