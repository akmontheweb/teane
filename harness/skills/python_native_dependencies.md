---
applies_to: [python]
---

## Python — native-extension dependencies must be optional

### Why
The build sandbox is a Linux container whose CPU architecture is the host's: on Apple Silicon it is **aarch64**. Many packages that wrap a C/C++ library publish wheels for x86_64 only (`sqlcipher3-binary`, `pysqlcipher3`, some `python-ldap`/`pyodbc`/GPU builds). `uv pip install` then fails with *"has no wheels with a matching platform tag"*, **nothing in the app imports, and every test is blocked** — pinning a different version does not help when no release has a matching wheel. A hard requirement on such a package therefore makes the whole build unverifiable.

### Rules
1. **Prefer pure-Python or multi-platform dependencies.** Choose a package that ships `py3-none-any` or aarch64 wheels when one meets the requirement.
2. **If a native package is genuinely needed, make it optional.**
   - Keep it **out of the unconditional requirements**: list it in `requirements-optional.txt` (or an extra), or guard it with a PEP 508 marker such as `sqlcipher3-binary; platform_machine == "x86_64"`.
   - Import it inside `try: ... except ImportError:` at the point of use — never at module top level of a module every route imports.
   - When it is missing, **degrade deliberately**: log one `WARNING` that names the capability that is off and why, and use the fallback (for example plain SQLite when the SQLCipher driver is unavailable).
3. **Make the policy a setting, not an accident.** Use one config value with three states: `auto` (default — use the package if importable, otherwise warn and fall back), `required` (fail startup if it is missing — for deployments that must not run unprotected), `off` (never use it). The default must let the app start wherever it is installed.
4. **Tests never require the optional package.** Exercise the fallback path by default; test the protected path only behind `pytest.importorskip`.
5. **Say so in the README/spec trail**: when a requirement (for example encryption at rest) is met only where the optional package is installed, state that in the generated docs instead of implying it always holds.

### Pattern
```python
def build_engine(path: str, mode: str):  # mode: auto | required | off
    if mode != "off":
        try:
            import sqlcipher3  # noqa: F401  (optional native driver)
        except ImportError:
            if mode == "required":
                raise RuntimeError("database encryption is required but sqlcipher3 is not installed")
            logger.warning("SQLCipher driver unavailable; database is NOT encrypted at rest")
        else:
            return create_encrypted_engine(path)
    return create_engine(f"sqlite:///{path}")
```
