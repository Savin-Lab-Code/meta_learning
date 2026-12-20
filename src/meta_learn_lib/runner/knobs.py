import ast
import inspect
from collections.abc import Mapping
from functools import reduce
from types import ModuleType
from typing import Any
from hydra.core.config_store import ConfigStore
from omegaconf import BooleanNode, DictConfig, FloatNode, IntegerNode, StringNode

from .run import Trial

CALL = "_call"

type Knobs = bool | int | float | str | dict[str, Knobs]


def assignment(statement: ast.stmt) -> tuple[list[str], ast.expr] | None:
    match statement:
        case ast.Assign(targets=targets, value=value):
            return [node.id for target in targets for node in ast.walk(target) if isinstance(node, ast.Name)], value
        case ast.AnnAssign(target=ast.Name(id=name), value=ast.expr() as value):
            return [name], value
        case _:
            return None


def is_dotted_name(node: ast.AST) -> bool:
    match node:
        case ast.Name():
            return True
        case ast.Attribute(value=value):
            return is_dotted_name(value)
        case _:
            return False


def leaf_of(node: ast.AST) -> bool | int | float | str | None:
    match node:
        case ast.Constant(value=bool() | int() | float() as value):
            return value
        case ast.UnaryOp(op=ast.USub(), operand=ast.Constant(value=int() | float() as value)):
            return -value
        case _ if is_dotted_name(node):
            return ast.unparse(node)
        case _:
            return None


def holds_knobs(node: ast.AST) -> bool:
    return any(leaf_of(inside) is not None for inside in ast.walk(node))


def positional_names(func: ast.expr, scope: Mapping[str, Any]) -> list[str] | None:
    if not is_dotted_name(func):
        return None
    first, *rest = ast.unparse(func).split(".")
    try:
        parameters = inspect.signature(reduce(getattr, rest, scope[first])).parameters.values()
    except (KeyError, AttributeError, TypeError, ValueError):
        return None
    return [found.name for found in parameters if found.kind in (found.POSITIONAL_ONLY, found.POSITIONAL_OR_KEYWORD)]


def keys_of(members: list[ast.AST]) -> list[str]:
    called = [
        ast.unparse(member.func) if isinstance(member, ast.Call) and is_dotted_name(member.func) else None
        for member in members
    ]
    return [
        name if name is not None and called.count(name) == 1 else str(place)
        for place, name in enumerate(called)
    ]


def members_of(node: ast.AST, scope: Mapping[str, Any]) -> list[tuple[str, ast.AST]]:
    match node:
        case ast.Call(func=func, args=args, keywords=keywords):
            named = [(keyword.arg, keyword.value) for keyword in keywords if keyword.arg is not None]
            names = positional_names(func, scope)
            if names is not None and len(args) <= len(names):
                return [(key, member) for key, member in [*zip(names, args), *named] if holds_knobs(member)]
            receiver = [func.value] if isinstance(func, ast.Attribute) else [func]
            loose = [*([] if is_dotted_name(func) else receiver), *args]
            skipped = not is_dotted_name(func)
        case _:
            named = []
            loose = list(ast.iter_child_nodes(node))
            skipped = True
    holding = [member for member in loose if holds_knobs(member)]
    keys = [""] if skipped and len(holding) == 1 and not named else keys_of(holding)
    return [*zip(keys, holding), *((key, member) for key, member in named if holds_knobs(member))]


def tree_of(node: ast.AST, scope: Mapping[str, Any]) -> Knobs | None:
    leaf = leaf_of(node)
    if leaf is not None:
        return leaf
    members = members_of(node, scope)
    found = {key: tree for key, member in members if (tree := tree_of(member, scope)) is not None}
    if len(found) < len(members):
        raise ValueError(f"two parts under one key in {ast.unparse(node)}")
    match node:
        case ast.Call(func=func) if is_dotted_name(func):
            return {CALL: ast.unparse(func), **found}
        case _ if list(found) == [""]:
            return found[""]
        case _ if found:
            return found
        case _:
            return None


def expression_of(knob: Knobs) -> ast.expr:
    match knob:
        case bool() | int() | float():
            return ast.Constant(knob)
        case str():
            return ast.parse(knob, mode="eval").body
        case dict():
            return ast.Call(
                func=expression_of(knob[CALL]),
                args=[],
                keywords=[
                    ast.keyword(arg=key, value=expression_of(value)) for key, value in knob.items() if key != CALL
                ],
            )


def replacements(node: ast.AST, scope: Mapping[str, Any], wanted: Knobs) -> dict[int, ast.expr]:
    whole_spot = not isinstance(wanted, dict) and isinstance(tree_of(node, scope), dict)
    if leaf_of(node) is not None or whole_spot:
        return {id(node): expression_of(wanted)}
    members = members_of(node, scope)
    if [key for key, member in members] == [""]:
        return replacements(members[0][1], scope, wanted)
    if not isinstance(wanted, dict):
        raise TypeError(f"{ast.unparse(node)} has parts, got {wanted!r}")
    written = {key for key, member in members}
    match node:
        case ast.Call(func=func, keywords=keywords):
            fixed = written - {keyword.arg for keyword in keywords}
            node.keywords = [
                *(keyword for keyword in keywords if keyword.arg not in written or keyword.arg in wanted),
                *(
                    ast.keyword(arg=key, value=expression_of(value))
                    for key, value in wanted.items()
                    if key != CALL and key not in written
                ),
            ]
            new_func = {id(func): expression_of(wanted[CALL])} if is_dotted_name(func) else {}
        case _:
            fixed = written
            new_func = {}
            if added := set(wanted) - written:
                raise KeyError(f"only a call takes new arguments: {sorted(added)} on {ast.unparse(node)}")
    if missing := fixed - set(wanted):
        raise KeyError(f"only an argument given by name can be taken out: {sorted(missing)} on {ast.unparse(node)}")
    below = [replacements(member, scope, wanted[key]) for key, member in members if key in wanted]
    return reduce(dict.__or__, below, new_func)


def with_replaced(node: ast.AST, replaced: Mapping[int, ast.expr]) -> ast.AST:
    for name, value in ast.iter_fields(node):
        match value:
            case ast.AST():
                setattr(node, name, replaced.get(id(value)) or with_replaced(value, replaced))
            case list():
                setattr(
                    node,
                    name,
                    [
                        replaced.get(id(item)) or with_replaced(item, replaced) if isinstance(item, ast.AST) else item
                        for item in value
                    ],
                )
    return node


def knobs_of(configs: ModuleType) -> dict[str, Knobs]:
    scope = vars(configs)
    found = {}
    for statement in ast.parse(inspect.getsource(configs)).body:
        match assignment(statement):
            case [[root, *others], ast.Constant(value=str() as text)]:
                found[root] = text
            case [[root, *others], value] if (tree := tree_of(value, scope)) is not None:
                found[root] = tree
    return found


def plain(node: object) -> Knobs:
    match node:
        case DictConfig():
            return {str(key): plain(node[key]) for key in node}
        case bool() | int() | float() | str():
            return node
        case _:
            raise TypeError(f"not a knob value: {node!r}")


def typed(knobs: Knobs) -> Any:
    match knobs:
        case bool():
            return BooleanNode(knobs)
        case int():
            return IntegerNode(knobs)
        case float():
            return FloatNode(knobs)
        case str():
            return StringNode(knobs)
        case dict():
            return {key: typed(value) for key, value in knobs.items()}


def store_knobs(configs: ModuleType, name: str, also: Mapping[str, object], changed: Mapping[str, Knobs]) -> None:
    written = knobs_of(configs)
    if taken := written.keys() & {"defaults", "hydra", "trial", *also}:
        raise ValueError(f"{configs.__name__} sets names the entry script needs: {sorted(taken)}")
    if unknown := changed.keys() - written.keys():
        raise ValueError(f"{configs.__name__} has no top-level name for these saved knobs: {sorted(unknown)}")
    knobs = {**written, **changed}
    store = ConfigStore.instance()
    for trial in sorted(found for found, value in vars(configs).items() if isinstance(value, Trial)):
        store.store(group="trial", name=trial, package="_global_", node={"trial": trial})
    store.store(
        name=name,
        node={
            "defaults": [
                {"trial": "???"},
                {"override hydra/job_logging": "disabled"},
                {"override hydra/hydra_logging": "disabled"},
                "_self_",
            ],
            **also,
            **typed(knobs),
            "hydra": {"run": {"dir": "."}, "output_subdir": None},
        },
    )


def trial_with_knobs(configs: ModuleType, config: DictConfig) -> Trial:
    scope = vars(configs)
    roots = knobs_of(configs).keys()
    namespace: dict[str, Any] = {"__name__": configs.__name__, "__package__": configs.__package__}
    for statement in ast.parse(inspect.getsource(configs)).body:
        match assignment(statement):
            case [[root, *others], ast.Constant(value=str()) as value] if root in roots:
                with_replaced(statement, {id(value): ast.Constant(config[root])})
            case [[root, *others], value] if root in roots:
                with_replaced(statement, replacements(value, scope, plain(config[root])))
        ast.fix_missing_locations(statement)
        exec(compile(ast.Module([statement], []), inspect.getfile(configs), "exec"), namespace)
    return namespace[config.trial]
