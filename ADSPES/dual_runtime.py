#!/usr/bin/env python3
"""
Dual-Channel Code Runtime (Track 1: Inquiry Channel <-> Locked-Exec Channel).

Applies the Dual-Channel architecture directly to CODE EXECUTION itself:
  1. INQUIRY CHANNEL (Read-Only, Zero Side-Effects):
     - q_human(key, question, parser): if `key` is missing, cleanly suspends
       execution and emits a structured # Q_HUMAN: request without mutating state.
     - q_env(probe): runs a strictly read-only environment probe (Python eval or
       read-only SandboxedShellTerminal command) and caches verified # ENV: facts.
     - q_assert(expr_code): verifies invariants before entering Locked-Exec.
  2. LOCKED-EXEC CHANNEL (Deterministic, Post-Verification):
     - Runs only once all Inquiry dependencies & assertions pass; records trace
       events and commits target outputs/state cleanly.
"""

import ast
import inspect
import io
import os
import re
import shutil
import subprocess
import tempfile
import textwrap
from contextlib import redirect_stdout

from probe import SandboxedShellTerminal

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "enumerate": enumerate, "filter": filter, "float": float, "int": int,
    "len": len, "list": list, "map": map, "max": max, "min": min,
    "print": print, "range": range, "reversed": reversed, "round": round,
    "set": set, "sorted": sorted, "str": str, "sum": sum, "tuple": tuple,
    "zip": zip,
}

# Read-only shell probe allowlist prefix guard
READONLY_SH_PREFIXES = ("wc ", "seq ", "head ", "tail ", "cat ", "sort ", "echo ", "date", "cal", "rev", "cut ", "nl")
FORBIDDEN_SH_TOKENS = (">", ">>", "rm ", "mv ", "cp ", "chmod ", "mkdir ", "touch ", "sed -i", "tee ")


class DualSuspended(Exception):
    """Raised cleanly from Inquiry Channel when a program needs external input to resume."""

    def __init__(self, channel, key, question):
        super().__init__(question)
        self.channel = channel
        self.key = key
        self.question = question


def run_py_verified(code, extra_env=None, assert_code=""):
    """Execute Python code in SAFE_BUILTINS sandbox, optionally followed by assert_code."""
    buf = io.StringIO()
    ns = {"__builtins__": SAFE_BUILTINS}
    if extra_env:
        ns.update(extra_env)
    try:
        compiled = compile(code, "<spes_code>", "exec")
        with redirect_stdout(buf):
            exec(compiled, ns, ns)
            if assert_code.strip():
                compiled_assert = compile(assert_code, "<spes_assert>", "exec")
                exec(compiled_assert, ns, ns)
        out = buf.getvalue().strip()
        return (out if out else "<NONE>"), 0, None, ns
    except Exception as e:
        return "", 1, type(e).__name__, ns


FORBIDDEN_LEAN_TOKENS = (
    "IO.Process",
    "IO.FS.write",
    "IO.FS.remove",
    "IO.FS.createDir",
    "System.FilePath",
)


def find_lean_binary():
    """Locate a core Lean 4 executable without starting a persistent LSP/Lake server."""
    candidates = [
        os.environ.get("LEAN_BIN", ""),
        shutil.which("lean") or "",
        os.path.expanduser("~/.elan/bin/lean"),
        "/opt/homebrew/bin/lean",
        "/usr/local/bin/lean",
    ]
    for cand in candidates:
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def get_lean_status():
    """Return Lean 4 availability & version metadata for UI/CLI diagnostics."""
    lean_bin = find_lean_binary()
    if not lean_bin:
        return {"available": False, "bin": None, "version": None}
    try:
        proc = subprocess.run([lean_bin, "--version"], capture_output=True, text=True, timeout=3)
        ver = (proc.stdout or proc.stderr).strip().splitlines()[0] if (proc.stdout or proc.stderr) else "unknown"
        return {"available": proc.returncode == 0, "bin": lean_bin, "version": ver}
    except Exception as e:
        return {"available": False, "bin": lean_bin, "version": str(e)}


def run_lean_verified(code, assert_code="", timeout=8, lean_bin=None):
    """Verify Lean 4 source via single-shot `lean --stdin` (zero Mathlib / zero persistent LSP)."""
    src = code if not assert_code.strip() else f"{code.rstrip()}\n\n{assert_code.strip()}\n"
    if not src.strip():
        return "", 1, "EmptyLeanCode", {"lean_available": True}
    for bad in FORBIDDEN_LEAN_TOKENS:
        if bad in src:
            return "", 1, f"WriteDeniedInLeanSandbox({bad})", {"lean_available": True}

    bin_path = lean_bin or find_lean_binary()
    if not bin_path:
        return (
            "",
            127,
            "LeanNotInstalled",
            {
                "lean_available": False,
                "hint": "Install core Lean 4 via elan (without Mathlib) or set LEAN_BIN",
            },
        )
    try:
        proc = subprocess.run(
            [bin_path, "--stdin"],
            input=src,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        combined = "\n".join(x for x in (proc.stdout.strip(), proc.stderr.strip()) if x).strip()
        if proc.returncode == 0:
            return (combined if combined else "<PROVEN>"), 0, None, {"lean_available": True, "bin": bin_path}
        first_err = combined.splitlines()[0][:180] if combined else f"LeanExit({proc.returncode})"
        return combined, proc.returncode, first_err, {"lean_available": True, "bin": bin_path}
    except subprocess.TimeoutExpired:
        return "", 124, "LeanTimeout", {"lean_available": True, "bin": bin_path}


def run_spes32_verified(code, timeout=5):
    """Assemble and execute SPES-32 assembly in an isolated temp binary via `./vm`."""
    vm_bin = os.path.join(ROOT_DIR, "vm")
    if not (os.path.isfile(vm_bin) and os.access(vm_bin, os.X_OK)):
        return "", 127, "SpesVmNotBuilt", {"vm_bin": vm_bin}
    try:
        import asm as spes_asm
    except Exception as e:
        return "", 1, f"AssemblerImportError:{type(e).__name__}", {}

    with tempfile.TemporaryDirectory(prefix="spes32_run_") as tmpdir:
        src_path = os.path.join(tmpdir, "prog.spes")
        bin_path = os.path.join(tmpdir, "prog.bin")
        with open(src_path, "w", encoding="utf-8") as f:
            f.write(code)
        try:
            buf = io.StringIO()
            with redirect_stdout(buf):
                spes_asm.assemble(src_path, bin_path)
        except Exception as e:
            return "", 1, f"SpesAssembleError:{e}", {}
        try:
            proc = subprocess.run([vm_bin, bin_path], capture_output=True, text=True, timeout=timeout)
            out = (proc.stdout or proc.stderr).strip()
            err = None if proc.returncode == 0 else f"VmExit({proc.returncode})"
            return (out if out else "<HALT>"), proc.returncode, err, {"vm_bin": vm_bin}
        except subprocess.TimeoutExpired:
            return "", 124, "SpesVmTimeout", {"vm_bin": vm_bin}


def verify_code_by_lang(lang, code, assert_code="", timeout=8):
    """Unified multi-language verifier returning (out, rc, err, meta)."""
    key = (lang or "python").strip().lower()
    if key in ("python", "py"):
        return run_py_verified(code, assert_code=assert_code)
    if key in ("lean", "lean4"):
        return run_lean_verified(code, assert_code=assert_code, timeout=timeout)
    if key in ("spes", "spes32", "asm"):
        return run_spes32_verified(code, timeout=timeout)
    if key in ("shell", "sh"):
        obs, rc, err = run_readonly_env_probe(code)
        return obs, rc, err, {}
    return "", 1, f"UnsupportedLanguage:{lang}", {}


def run_readonly_env_probe(probe, sh_term=None):
    """Execute a strictly read-only environment probe (# Q_ENV:) and return (obs, rc, err)."""
    p = probe.strip()
    if not p:
        return "", 1, "EmptyProbe"

    if any(bad in p for bad in FORBIDDEN_SH_TOKENS):
        return "", 1, "WriteDeniedInReadOnlyChannel"

    # Decide shell vs python probe
    is_shell = any(p.startswith(pfx) for pfx in READONLY_SH_PREFIXES)
    if is_shell:
        term = sh_term or SandboxedShellTerminal()
        res = term.execute(p)
        if res["exit_code"] != 0:
            return "", res["exit_code"], "ShellProbeError"
        first_line = res["output"].splitlines()[0].strip() if res["output"] else ""
        return first_line, 0, None

    # Python read-only probe: forbid file write / mutation calls
    if re.search(r"\bopen\s*\([^)]*['\"][wa+]", p):
        return "", 1, "WriteDeniedInReadOnlyChannel"
    out, rc, err, _ = run_py_verified(p)
    return (out.splitlines()[0] if out else ""), rc, err


class DualProgramContext:
    """Resumable execution context separating Read-Only Inquiry from Locked-Exec."""

    def __init__(self, answers=None, sh_term=None):
        self.answers = dict(answers or {})
        self.env_cache = {}
        self.sh_term = sh_term or SandboxedShellTerminal()
        self.trace = []
        self.side_effects = []
        self._locked = False

    def q_human(self, key, question, parser=None):
        if key in self.answers and self.answers[key] not in ("", None):
            val = self.answers[key]
            if parser is not None:
                val = parser(val)
            self.trace.append(("INQUIRY_RESUME", key, val))
            return val
        self.trace.append(("INQUIRY_SUSPEND", key, question))
        raise DualSuspended("# Q_HUMAN: ", key, question)

    def q_env(self, key, probe):
        if key in self.env_cache:
            return self.env_cache[key]
        obs, rc, err = run_readonly_env_probe(probe, sh_term=self.sh_term)
        if rc != 0:
            self.trace.append(("INQUIRY_ENV_FAIL", key, err))
            raise RuntimeError(f"EnvProbeFailed({key}): {err}")
        self.env_cache[key] = obs
        self.trace.append(("INQUIRY_ENV_OK", key, obs))
        return obs

    def q_assert(self, cond, message="Assertion failed in Inquiry Channel"):
        if not cond:
            self.trace.append(("INQUIRY_ASSERT_FAIL", message))
            raise AssertionError(message)
        self.trace.append(("INQUIRY_ASSERT_OK", "verified"))

    def commit_locked(self, fn):
        """Enter Locked-Exec channel only after all Inquiry calls succeed without suspending."""
        self._locked = True
        self.trace.append(("LOCKED_EXEC_ENTER", fn.__name__))
        result = fn()
        self.side_effects.append(result)
        self.trace.append(("LOCKED_EXEC_COMMIT", result))
        self._locked = False
        return result


class DualStaticError(SyntaxError):
    """Raised at compile/AST-check time when Inquiry vs Locked-Exec contract is violated."""


MUTATING_METHODS = {"append", "extend", "insert", "pop", "remove", "clear", "write", "writelines", "update"}
FORBIDDEN_INQUIRY_CALLS = {"open", "exec", "eval", "system", "popen"}


def verify_dual_ast(fn, source=None):
    """Static AST verifier proving Inquiry (read-only + q_assert) precedes Locked-Exec."""
    src = textwrap.dedent(source if source is not None else inspect.getsource(fn))
    tree = ast.parse(src)
    fn_node = next((n for n in tree.body if isinstance(n, ast.FunctionDef)), tree.body[0])
    saw_assert = False
    saw_commit = False

    for stmt in fn_node.body:
        # Nested def _execute(): holds the Locked-Exec channel body; check outer Inquiry statements!
        if isinstance(stmt, ast.FunctionDef) and stmt.name.startswith("_"):
            continue
        for node in ast.walk(stmt):
            if isinstance(node, (ast.Global, ast.Nonlocal)):
                raise DualStaticError(f"Inquiry channel forbids {type(node).__name__} state mutation")
            if isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Name) and func.id in FORBIDDEN_INQUIRY_CALLS:
                    raise DualStaticError(f"Inquiry channel forbids side-effect call '{func.id}()'")
                if isinstance(func, ast.Attribute):
                    if func.attr == "q_assert":
                        saw_assert = True
                    elif func.attr == "commit_locked":
                        if not saw_assert:
                            raise DualStaticError("commit_locked() requires q_assert() verification first")
                        saw_commit = True
                    elif func.attr in ("q_human", "q_env") and saw_commit:
                        raise DualStaticError(f"'{func.attr}()' cannot occur after commit_locked()")
                    elif func.attr in MUTATING_METHODS:
                        raise DualStaticError(f"Inquiry channel forbids mutating call '.{func.attr}()'")
    return {"verified": True, "saw_assert": saw_assert, "saw_commit": saw_commit}


def run_resumable_program(program_fn, answer_provider, sh_term=None, max_turns=6):
    """Run a dual-channel Python function across Inquiry pauses until Locked-Exec commits."""
    verify_dual_ast(program_fn)
    answers = {}
    history = []
    for _ in range(max_turns):
        ctx = DualProgramContext(answers=answers, sh_term=sh_term)
        try:
            res = program_fn(ctx)
            return {
                "status": "COMMITTED",
                "result": res,
                "side_effects": list(ctx.side_effects),
                "trace": list(ctx.trace),
                "turns": history,
            }
        except DualSuspended as susp:
            reply = answer_provider(susp.channel, susp.key, susp.question)
            history.append({"channel": susp.channel, "key": susp.key, "question": susp.question, "answer": reply})
            answers[susp.key] = reply
    return {"status": "MAX_TURNS_EXCEEDED", "turns": history}


def _demo_dual_code():
    """Demonstrate Static AST + Resumable Dual-Channel Code Runtime."""
    side_effect_log = []

    def bad_mutating_inquiry(ctx):
        side_effect_log.append("illegal_before_inquiry")
        ctx.q_assert(True)
        return ctx.commit_locked(lambda: 1)

    try:
        verify_dual_ast(bad_mutating_inquiry)
        raise AssertionError("Should have rejected mutation in Inquiry channel!")
    except DualStaticError:
        pass

    def dual_square_sum_scaled_by_file(ctx):
        # Channel 1: Read-Only Inquiry (statically proven side-effect free!)
        n = ctx.q_human("n", "請問平方和要算到幾 (n)？", parser=lambda x: int(re.search(r"-?\d+", str(x)).group()))
        lines_str = ctx.q_env("sample_lines", "wc -l probe_sample.txt")
        if not lines_str.isdigit():
            m = re.search(r"\d+", lines_str)
            lines = int(m.group()) if m else 0
        else:
            lines = int(lines_str)
        ctx.q_assert(n >= 1 and lines >= 1, "n and file lines must be positive")

        # Channel 2: Locked-Exec (only reached once n & sample_lines are verified!)
        def _execute():
            total = sum(i * i for i in range(1, n + 1)) * lines
            side_effect_log.append(total)
            return {"n": n, "file_lines": lines, "total": total}

        return ctx.commit_locked(_execute)

    # Read-only write guard refuses mutation in # Q_ENV:
    obs_bad, rc_bad, err_bad = run_readonly_env_probe("rm -rf /tmp/x")
    assert rc_bad != 0 and err_bad == "WriteDeniedInReadOnlyChannel"

    # Run AST-verified resumable dual-channel program: pauses once for `n`, probes, asserts, commits!
    res = run_resumable_program(
        dual_square_sum_scaled_by_file,
        answer_provider=lambda ch, key, q: "5",
    )
    assert res["status"] == "COMMITTED"
    assert res["result"]["n"] == 5 and res["result"]["total"] == 55 * res["result"]["file_lines"]
    assert len(side_effect_log) == 1  # Executed strictly ONCE (never re-committed during suspension!)
    return res


if __name__ == "__main__":
    demo = _demo_dual_code()
    print(f"Static-AST + Dual-Channel Runtime OK: turns={len(demo['turns'])}, result={demo['result']}, trace_steps={len(demo['trace'])}")
