"""Static contract checks for the independent Modal worker entrypoint."""
import ast
from pathlib import Path


def test_modal_chat_worker_is_independent_identifier_only_function_with_timeout():
    source = (Path(__file__).parents[1] / "deploy" / "modal_app.py").read_text(encoding="utf-8")
    module = ast.parse(source)
    function = next(
        node for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == "process_chat_generation"
    )
    assert [arg.arg for arg in function.args.args] == ["generation_id", "dispatch_token"]
    decorator = next(
        item for item in function.decorator_list
        if isinstance(item, ast.Call) and isinstance(item.func, ast.Attribute)
        and item.func.attr == "function"
    )
    # Verify timeout is explicitly set to prevent premature container kill on
    # large-document summarization (Modal's default is 300s).
    timeout_kw = next((kw for kw in decorator.keywords if kw.arg == "timeout"), None)
    assert timeout_kw is not None, "process_chat_generation must set an explicit timeout"
    assert ast.literal_eval(timeout_kw.value) == 1800
    assert "run_chat_generation" in ast.unparse(function)


def test_modal_chat_generation_queue_poller_contract():
    """Verify poll_chat_generation_queue static contract in deploy/modal_app.py."""
    source = (Path(__file__).parents[1] / "deploy" / "modal_app.py").read_text(encoding="utf-8")
    module = ast.parse(source)
    function = next(
        node for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == "poll_chat_generation_queue"
    )
    assert len(function.args.args) == 0, "Poller should take 0 parameters"
    decorator = next(
        item for item in function.decorator_list
        if isinstance(item, ast.Call) and isinstance(item.func, ast.Attribute)
        and item.func.attr == "function"
    )
    # Check timeout keyword is present
    timeout_kw = next((kw for kw in decorator.keywords if kw.arg == "timeout"), None)
    assert timeout_kw is not None
    assert ast.literal_eval(timeout_kw.value) == 60

    # Check schedule keyword is present
    schedule_kw = next((kw for kw in decorator.keywords if kw.arg == "schedule"), None)
    assert schedule_kw is not None
    assert "Period" in ast.unparse(schedule_kw.value)

    # Verify no infinite loop in poller body
    for node in ast.walk(function):
        assert not isinstance(node, (ast.While,)), "Poller must not contain infinite loops"

    # Verify invocation of poll_and_dispatch
    assert "poll_and_dispatch" in ast.unparse(function)
