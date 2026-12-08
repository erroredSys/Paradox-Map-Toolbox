"""The Wrangle language: Python-like snippets, run by our own interpreter.

Safety: a snippet is never handed to Python's exec/eval/compile. `ast.parse` only turns the
text into a syntax tree; this module then walks that tree itself and only knows a whitelist of
statements, operators, functions and methods. There is no import, no attribute access except a
few list/dict/str methods, no access to Python objects or files, and every run has a step budget,
loop and recursion caps and size caps, so a snippet can't take over or hang the program.

`@name` is an attribute of the current element (Houdini style); it becomes `_at_name` before
parsing. Names the user writes may not start with "_".

Vector mode (Pixel Wrangle): values are numpy arrays over all pixels at once. An `if` on an
array runs both branches with a mask, assignments only change the masked pixels.
"""
from __future__ import annotations

import ast
import operator
from typing import Any, Callable

import numpy as np

from ..nodes.types import Cancelled

AT = "_at_"
MAX_STEPS = 3_000_000       # evaluated syntax nodes per run (per element in element mode)
MAX_ITER = 200_000          # iterations of one loop
MAX_SIZE = 1_000_000        # elements in one list / characters in one string
MAX_DEPTH = 60              # nested user function calls
MAX_POW = 10_000            # largest integer exponent


class WrangleError(Exception):
    def __init__(self, msg: str, line: int | None = None):
        super().__init__(f"line {line}: {msg}" if line else msg)
        self.line = line


def preprocess(src: str) -> str:
    """Replace @name by _at_name, except inside plain string literals (f-strings are done too,
    so f"{@owner}" works). Comments are copied as they are."""
    out, i, n = [], 0, len(src)

    def at(j) -> bool:
        return src[j] == "@" and j + 1 < n and (src[j + 1].isalpha() or src[j + 1] == "_")

    while i < n:
        ch = src[i]
        if ch == "#":
            j = src.find("\n", i)
            j = n if j < 0 else j
            out.append(src[i:j])
            i = j
        elif ch in "'\"":
            k = i
            while k > 0 and src[k - 1].isalpha() and i - k < 2:
                k -= 1
            is_f = "f" in src[k:i].lower()
            quote = src[i : i + 3] if src[i : i + 3] in ("'''", '"""') else ch
            out.append(quote)
            j = i + len(quote)
            while j < n and not src.startswith(quote, j):
                if src[j] == "\\":
                    out.append(src[j : j + 2])
                    j += 2
                elif is_f and at(j):
                    out.append(AT)
                    j += 1
                else:
                    out.append(src[j])
                    j += 1
            out.append(quote if j < n else "")
            i = j + len(quote)
        elif at(i):
            out.append(AT)
            i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse(src: str) -> ast.Module:
    try:
        tree = ast.parse(preprocess(src), mode="exec")
    except SyntaxError as exc:
        raise WrangleError(f"syntax error: {exc.msg}", exc.lineno) from None
    except (RecursionError, MemoryError, ValueError):
        raise WrangleError("the snippet is nested too deeply or too big") from None
    if len(src) > 100_000:
        raise WrangleError("the snippet is too long (max 100,000 characters)")
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id.startswith("_") and not node.id.startswith(AT):
            raise WrangleError(f"names can't start with '_' ({node.id})", node.lineno)
        if isinstance(node, ast.arg) and node.arg.startswith("_"):
            raise WrangleError(f"names can't start with '_' ({node.arg})", node.lineno)
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise WrangleError(f"'{node.attr}' isn't allowed", node.lineno)
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_"):
            raise WrangleError("function names can't start with '_'", node.lineno)
    return tree


# ---- Values the interpreter hands around ------------------------------------------------

class _Break(Exception):
    pass


class _Continue(Exception):
    pass


class _Return(Exception):
    def __init__(self, value):
        self.value = value


class UserFunction:
    """A `def` or `lambda` from a snippet. Calling it runs our interpreter, never Python code."""

    def __init__(self, interp: "Interpreter", name: str, args: ast.arguments, body, env: dict, is_lambda: bool):
        if args.vararg or args.kwarg or args.kwonlyargs or args.posonlyargs:
            raise WrangleError("only plain arguments (with defaults) are supported", getattr(body, "lineno", None))
        self.interp, self.name, self.body, self.env, self.is_lambda = interp, name, body, env, is_lambda
        self.params = [a.arg for a in args.args]
        defaults = [interp.eval(d, env) for d in args.defaults]
        self.defaults = dict(zip(self.params[len(self.params) - len(defaults):], defaults))

    def __call__(self, *args, **kwargs):
        it = self.interp
        if len(args) > len(self.params):
            raise WrangleError(f"{self.name}() takes {len(self.params)} arguments")
        local = dict(self.defaults)
        local.update(zip(self.params, args))
        for k, v in kwargs.items():
            if k not in self.params:
                raise WrangleError(f"{self.name}() has no argument '{k}'")
            local[k] = v
        missing = [p for p in self.params if p not in local]
        if missing:
            raise WrangleError(f"{self.name}() is missing {', '.join(missing)}")
        it.depth += 1
        if it.depth > MAX_DEPTH:
            raise WrangleError("too many nested function calls (recursion limit)")
        saved_mask, it.mask = it.mask, None
        env = _Scope(local, self.env)
        try:
            if self.is_lambda:
                return it.eval(self.body, env)
            try:
                it.exec_block(self.body, env)
            except _Return as r:
                return r.value
            return None
        finally:
            it.depth -= 1
            it.mask = saved_mask


class _Scope(dict):
    """Function locals that can read (not write) the enclosing variables."""

    def __init__(self, local: dict, parent: dict):
        super().__init__(local)
        self.parent = parent

    def __missing__(self, key):
        return self.parent[key]

    def __contains__(self, key):
        return dict.__contains__(self, key) or key in self.parent


_BIN = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.BitAnd: operator.and_, ast.BitOr: operator.or_, ast.BitXor: operator.xor,
}
_CMP = {
    ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
    ast.Gt: operator.gt, ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b,
    ast.Is: lambda a, b: a is b, ast.IsNot: lambda a, b: a is not b,
}
# Methods that may be called on plain values (receiver type -> allowed names).
_METHODS = {
    list: {"append", "pop", "insert", "remove", "extend", "index", "count", "sort", "reverse", "copy", "clear"},
    dict: {"keys", "values", "items", "get", "pop", "update", "copy", "setdefault", "clear"},
    str: {"upper", "lower", "startswith", "endswith", "replace", "split", "join", "strip", "lstrip", "rstrip",
          "find", "count", "title", "capitalize", "isdigit", "isalpha", "format"},
    tuple: {"index", "count"},
    set: {"add", "discard", "remove", "union", "intersection", "difference", "copy"},
}
_OK_TYPES = (bool, int, float, str, type(None), list, tuple, dict, set, np.ndarray, np.generic,
             UserFunction)


def _is_arr(v) -> bool:
    return isinstance(v, np.ndarray) and v.ndim > 0


class Interpreter:
    """Walks a parsed snippet. `functions` are the whitelisted callables, `get_attr(name)` /
    `set_attr(name, value, mask)` read and write @attributes of the current element."""

    def __init__(self, functions: dict[str, Callable], get_attr, set_attr, vector: bool = False,
                 check: Callable[[], None] | None = None):
        self.functions = functions
        self.get_attr, self.set_attr = get_attr, set_attr
        self.vector = vector
        self.check = check
        self.mask = None
        self.steps = 0
        self.depth = 0

    # ---- entry ----
    def run(self, tree: ast.Module, env: dict | None = None) -> dict:
        env = {} if env is None else env
        self.steps, self.depth, self.mask = 0, 0, None
        try:
            self.exec_block(tree.body, env)
        except (_Break, _Continue):
            raise WrangleError("break/continue outside a loop") from None
        except _Return:
            pass  # a top-level return just ends the snippet
        return env

    def _tick(self, node) -> None:
        self.steps += 1
        if self.steps > MAX_STEPS:
            raise WrangleError("the snippet took too many steps (endless loop?)", getattr(node, "lineno", None))
        if self.check is not None and self.steps % 20000 == 0:
            self.check()

    # ---- statements ----
    def exec_block(self, body, env) -> None:
        for stmt in body:
            self.exec(stmt, env)

    def exec(self, node, env) -> None:
        self._tick(node)
        try:
            method = getattr(self, "_s_" + type(node).__name__, None)
            if method is None:
                raise WrangleError(f"'{type(node).__name__}' statements aren't supported", node.lineno)
            method(node, env)
        except WrangleError as exc:
            if exc.line is None and getattr(node, "lineno", None):
                raise WrangleError(str(exc), node.lineno) from None
            raise
        except (_Break, _Continue, _Return):
            raise
        except Exception as exc:  # noqa: BLE001 - reported as a snippet error with its line
            if isinstance(exc, Cancelled):
                raise
            raise WrangleError(f"{type(exc).__name__}: {exc}", getattr(node, "lineno", None)) from None

    def _s_Expr(self, node, env):
        self.eval(node.value, env)

    def _s_Pass(self, node, env):
        pass

    def _s_Assign(self, node, env):
        value = self.eval(node.value, env)
        for target in node.targets:
            self._assign(target, value, env)

    def _s_AugAssign(self, node, env):
        op = _BIN.get(type(node.op))
        if op is None:
            raise WrangleError("operator not supported", node.lineno)
        cur = self.eval(node.target, env)
        self._assign(node.target, self._binop(op, cur, self.eval(node.value, env), node), env)

    def _assign(self, target, value, env):
        if isinstance(target, ast.Name):
            name = target.id
            if name.startswith(AT):
                self.set_attr(name[len(AT):], value, self.mask)
                return
            if name in self.functions:
                raise WrangleError(f"'{name}' is a built-in function and can't be assigned", target.lineno)
            if self.mask is not None and name in env:
                old = env[name]
                value = np.where(self.mask, value, old)
            env[name] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            items = list(value)
            if len(items) != len(target.elts):
                raise WrangleError(f"expected {len(target.elts)} values to unpack, got {len(items)}", target.lineno)
            for t, v in zip(target.elts, items):
                self._assign(t, v, env)
        elif isinstance(target, ast.Subscript):
            obj = self.eval(target.value, env)
            if not isinstance(obj, (list, dict)):
                raise WrangleError("only list and dict items can be assigned", target.lineno)
            key = self.eval(target.slice, env)
            if self.mask is not None:
                raise WrangleError("list/dict items can't be assigned inside a per-pixel if", target.lineno)
            obj[key] = value
            if isinstance(obj, dict) and len(obj) > MAX_SIZE:
                raise WrangleError("dict too big", target.lineno)
        else:
            raise WrangleError("can't assign to that", target.lineno)

    def _s_If(self, node, env):
        test = self.eval(node.test, env)
        if _is_arr(test):
            if not self.vector:
                raise WrangleError("an if needs a single true/false value", node.lineno)
            cond = np.asarray(test, dtype=bool)
            outer = self.mask
            yes = cond if outer is None else (outer & cond)
            no = ~cond if outer is None else (outer & ~cond)
            try:
                if yes.any():
                    self.mask = yes
                    self.exec_block(node.body, env)
                if node.orelse and no.any():
                    self.mask = no
                    self.exec_block(node.orelse, env)
            except (_Break, _Continue, _Return):
                raise WrangleError("break/continue/return can't depend on a per-pixel condition", node.lineno)
            finally:
                self.mask = outer
            return
        if test:
            self.exec_block(node.body, env)
        else:
            self.exec_block(node.orelse, env)

    def _iterate(self, value, node):
        if _is_arr(value):
            raise WrangleError("can't loop over per-pixel values", node.lineno)
        if isinstance(value, dict):
            value = list(value.keys())
        if not isinstance(value, (list, tuple, range, str, set)):
            raise WrangleError(f"can't loop over {type(value).__name__}", node.lineno)
        if len(value) > MAX_ITER:
            raise WrangleError(f"loop too long (max {MAX_ITER})", node.lineno)
        return value

    def _s_For(self, node, env):
        for item in self._iterate(self.eval(node.iter, env), node):
            self._tick(node)
            self._assign(node.target, item, env)
            try:
                self.exec_block(node.body, env)
            except _Break:
                return
            except _Continue:
                continue
        self.exec_block(node.orelse, env)

    def _s_While(self, node, env):
        n = 0
        while True:
            test = self.eval(node.test, env)
            if _is_arr(test):
                raise WrangleError("a while needs a single true/false value", node.lineno)
            if not test:
                break
            n += 1
            if n > MAX_ITER:
                raise WrangleError(f"while loop ran more than {MAX_ITER} times", node.lineno)
            try:
                self.exec_block(node.body, env)
            except _Break:
                return
            except _Continue:
                continue
        self.exec_block(node.orelse, env)

    def _s_Break(self, node, env):
        raise _Break()

    def _s_Continue(self, node, env):
        raise _Continue()

    def _s_Return(self, node, env):
        raise _Return(None if node.value is None else self.eval(node.value, env))

    def _s_FunctionDef(self, node, env):
        if node.decorator_list:
            raise WrangleError("decorators aren't supported", node.lineno)
        if node.name in self.functions:
            raise WrangleError(f"'{node.name}' is a built-in function", node.lineno)
        env[node.name] = UserFunction(self, node.name, node.args, node.body, env, False)

    # ---- expressions ----
    def eval(self, node, env) -> Any:
        self._tick(node)
        method = getattr(self, "_e_" + type(node).__name__, None)
        if method is None:
            raise WrangleError(f"'{type(node).__name__}' expressions aren't supported", getattr(node, "lineno", None))
        value = method(node, env)
        if not isinstance(value, _OK_TYPES) and not isinstance(value, range) and not callable(value):
            raise WrangleError(f"unsupported value type {type(value).__name__}", getattr(node, "lineno", None))
        return value

    def _e_Constant(self, node, env):
        if isinstance(node.value, (bytes, complex)) or node.value is Ellipsis:
            raise WrangleError("that kind of constant isn't supported", node.lineno)
        return node.value

    def _e_Name(self, node, env):
        name = node.id
        if name.startswith(AT):
            return self.get_attr(name[len(AT):])
        if name in env:
            return env[name]
        if name in self.functions:
            return self.functions[name]
        if name in ("True", "False", "None"):
            return {"True": True, "False": False, "None": None}[name]
        raise WrangleError(f"unknown name '{name}'", node.lineno)

    def _binop(self, op, a, b, node):
        if op is operator.pow and isinstance(a, int) and isinstance(b, int) and abs(b) > MAX_POW:
            raise WrangleError("exponent too big", node.lineno)
        if op is operator.mul and (isinstance(a, (str, list, tuple)) or isinstance(b, (str, list, tuple))):
            n = b if isinstance(a, (str, list, tuple)) else a
            seq = a if isinstance(a, (str, list, tuple)) else b
            if isinstance(n, int) and len(seq) * max(n, 0) > MAX_SIZE:
                raise WrangleError("result too big", node.lineno)
        if op in (operator.and_, operator.or_, operator.xor) and (_is_arr(a) or _is_arr(b)):
            a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
        result = op(a, b)
        if isinstance(result, (str, list, tuple)) and len(result) > MAX_SIZE:
            raise WrangleError("result too big", node.lineno)
        return result

    def _e_BinOp(self, node, env):
        op = _BIN.get(type(node.op))
        if op is None:
            raise WrangleError("operator not supported", node.lineno)
        a, b = self.eval(node.left, env), self.eval(node.right, env)
        if op in (operator.truediv, operator.floordiv, operator.mod) and (_is_arr(a) or _is_arr(b)):
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.nan_to_num(op(np.asarray(a, dtype=np.float64), b), nan=0.0, posinf=0.0, neginf=0.0)
        return self._binop(op, a, b, node)

    def _e_UnaryOp(self, node, env):
        v = self.eval(node.operand, env)
        if isinstance(node.op, ast.Not):
            return ~np.asarray(v, dtype=bool) if _is_arr(v) else (not v)
        if isinstance(node.op, ast.USub):
            return -v
        if isinstance(node.op, ast.UAdd):
            return +v
        if isinstance(node.op, ast.Invert):
            return ~np.asarray(v, dtype=bool) if _is_arr(v) else ~v
        raise WrangleError("operator not supported", node.lineno)

    def _e_BoolOp(self, node, env):
        is_and = isinstance(node.op, ast.And)
        result = self.eval(node.values[0], env)
        for sub in node.values[1:]:
            if _is_arr(result):
                other = self.eval(sub, env)
                a, b = np.asarray(result, dtype=bool), np.asarray(other, dtype=bool)
                result = (a & b) if is_and else (a | b)
                continue
            if is_and and not result:
                return result
            if not is_and and result:
                return result
            result = self.eval(sub, env)
        return result

    def _e_Compare(self, node, env):
        left = self.eval(node.left, env)
        result = True
        for op, comp in zip(node.ops, node.comparators):
            right = self.eval(comp, env)
            r = _CMP[type(op)](left, right)
            if _is_arr(r) or _is_arr(result):
                result = np.asarray(result, dtype=bool) & np.asarray(r, dtype=bool)
            else:
                result = result and r
                if not result:
                    return False
            left = right
        return result

    def _e_IfExp(self, node, env):
        test = self.eval(node.test, env)
        if _is_arr(test):
            return np.where(np.asarray(test, dtype=bool), self.eval(node.body, env), self.eval(node.orelse, env))
        return self.eval(node.body, env) if test else self.eval(node.orelse, env)

    def _e_List(self, node, env):
        return [self.eval(e, env) for e in node.elts]

    def _e_Tuple(self, node, env):
        return tuple(self.eval(e, env) for e in node.elts)

    def _e_Set(self, node, env):
        return {self.eval(e, env) for e in node.elts}

    def _e_Dict(self, node, env):
        if any(k is None for k in node.keys):
            raise WrangleError("** in dicts isn't supported", node.lineno)
        return {self.eval(k, env): self.eval(v, env) for k, v in zip(node.keys, node.values)}

    def _e_Subscript(self, node, env):
        obj = self.eval(node.value, env)
        key = self.eval(node.slice, env)
        if not isinstance(obj, (list, tuple, dict, str, np.ndarray)):
            raise WrangleError(f"can't index a {type(obj).__name__}", node.lineno)
        return obj[key]

    def _e_Slice(self, node, env):
        part = lambda v: None if v is None else self.eval(v, env)  # noqa: E731
        return slice(part(node.lower), part(node.upper), part(node.step))

    def _e_JoinedStr(self, node, env):
        out = []
        for v in node.values:
            out.append(str(self.eval(v, env)))
        s = "".join(out)
        if len(s) > MAX_SIZE:
            raise WrangleError("string too long", node.lineno)
        return s

    def _e_FormattedValue(self, node, env):
        v = self.eval(node.value, env)
        if node.format_spec is not None:
            spec = self.eval(node.format_spec, env)
            if len(spec) > 20:
                raise WrangleError("format spec too long", node.lineno)
            return format(v, spec)
        return str(v) if node.conversion in (-1, 115) else repr(v)

    def _e_Lambda(self, node, env):
        return UserFunction(self, "lambda", node.args, node.body, env, True)

    def _comprehension(self, node, env, make):
        if len(node.generators) > 3:
            raise WrangleError("too many nested for's in one comprehension", node.lineno)
        local = _Scope({}, env)
        results = []

        def walk(i):
            if i == len(node.generators):
                results.append(make(local))
                if len(results) > MAX_SIZE:
                    raise WrangleError("comprehension too big", node.lineno)
                return
            gen = node.generators[i]
            if gen.is_async:
                raise WrangleError("async isn't supported", node.lineno)
            for item in self._iterate(self.eval(gen.iter, local), node):
                self._tick(node)
                self._assign(gen.target, item, local)
                if all(self.eval(c, local) for c in gen.ifs):
                    walk(i + 1)
        walk(0)
        return results

    def _e_ListComp(self, node, env):
        return self._comprehension(node, env, lambda l: self.eval(node.elt, l))

    _e_GeneratorExp = _e_ListComp

    def _e_SetComp(self, node, env):
        return set(self._comprehension(node, env, lambda l: self.eval(node.elt, l)))

    def _e_DictComp(self, node, env):
        return dict(self._comprehension(node, env, lambda l: (self.eval(node.key, l), self.eval(node.value, l))))

    def _e_Call(self, node, env):
        args = []
        for a in node.args:
            if isinstance(a, ast.Starred):
                v = self.eval(a.value, env)
                if not isinstance(v, (list, tuple)):
                    raise WrangleError("* only works on lists", node.lineno)
                args.extend(v)
            else:
                args.append(self.eval(a, env))
        kwargs = {}
        for k in node.keywords:
            if k.arg is None:
                raise WrangleError("** isn't supported", node.lineno)
            kwargs[k.arg] = self.eval(k.value, env)
        f = node.func
        if isinstance(f, ast.Attribute):  # a method of a plain value
            obj = self.eval(f.value, env)
            allowed = next((names for t, names in _METHODS.items() if isinstance(obj, t)), set())
            if f.attr not in allowed:
                raise WrangleError(f"'{type(obj).__name__}' has no method '{f.attr}' here", node.lineno)
            if f.attr == "join" and len(args) == 1 and len(args[0]) > MAX_SIZE:
                raise WrangleError("result too big", node.lineno)
            if f.attr == "format":
                raise WrangleError("use f-strings instead of .format()", node.lineno)
            result = getattr(obj, f.attr)(*args, **kwargs)
            if isinstance(result, (type({}.keys()), type({}.values()), type({}.items()))):
                result = list(result)
            if isinstance(obj, list) and len(obj) > MAX_SIZE:
                raise WrangleError("list too big", node.lineno)
            return result
        if isinstance(f, ast.Name) and f.id.startswith(AT):
            # @a(dx, dy): the input at an offset (Pixel Wrangle)
            offset = self.functions.get("_offset")
            if offset is None:
                raise WrangleError("@attr(dx, dy) only works in the Pixel Wrangle", node.lineno)
            return offset(f.id[len(AT):], *args)
        func = self.eval(f, env)
        if not callable(func):
            raise WrangleError("that isn't a function", node.lineno)
        if not isinstance(func, UserFunction) and func not in self.functions.values():
            raise WrangleError("that function isn't allowed", node.lineno)
        return func(*args, **kwargs)
