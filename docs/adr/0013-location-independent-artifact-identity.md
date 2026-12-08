# ADR 0013: Location-independent artifact and runtime identity

Date: 2026-12-07

Status: accepted — owner: @finalflash159; real-flow voice turn deferred, see
[Verification](#verification)

## Context

ADR 0005 pins artifact identity to content. ADR 0006 pins the worker runtime to
a dependency lock and wheel digest. Both decisions are sound. Their
*implementations* compared three values that describe where a file currently
sits rather than what it contains, so relocating the repository invalidated a
correct installation.

This was found by measurement, not by reading. On 2026-12-07 both Qwen profiles
reported `invalid` with the detail `worker runtime identity does not match
artifact`. Bisecting the four clauses of `qwen_readiness._inspect_runtime`
isolated the cause:

| Clause | Result |
| --- | --- |
| `schema_version == 1` | pass |
| `payload["lock_sha256"] == sha256(uv.lock)` | pass |
| `spec.runtime_lock_digest == sha256(uv.lock)` | pass |
| `payload["environment"] == str((root / ".venv").resolve())` | **fail** |

The receipt, written 2026-08-25, recorded
`/Users/vominhthinh/Workspace/shrike-7/runtime/qwen-asr/.venv`. The checkout had
moved to `/Volumes/Kingston_XS1000_Media/shrike-7/...`. Nothing about the
environment changed: same lock digest, same Python 3.11.14, same resident
packages, and the interpreter imports `torch 2.13.0` and `transformers 4.57.6`
without error. Only the path moved.

The failure was silent in the sense that matters: nothing announced it. Qwen is
the default profile (ADR 0012), so readiness was `invalid` from 2026-08-25 until
it was noticed on 2026-12-07 — roughly fourteen weeks — because nothing probes
readiness unless a human asks for it.

### This is the `st_dev` bug, a second time

`qwen_store._load_if_valid` already recorded the general principle, in the
project's own words:

> `st_dev` is deliberately excluded. It identifies the mount, not the file: APFS
> reassigns volume device numbers across reboots and remounts, so every file on
> the volume appears to change at once and activation is invalidated for a
> reason that has nothing to do with the artifact.

The reasoning is right and was applied to exactly one field. The same class of
value — *where the bytes are* rather than *what the bytes are* — survived in
three other comparisons.

## The three defects

### Site 1 — worker runtime path

`qwen_readiness._inspect_runtime` compared `payload["environment"]` against the
resolved `.venv` path. The value is written by `provision_qwen_runtime` as
`str(environment_path.resolve())`.

This is the clause that failed. Severity is the highest of the three because it
gates the default voice profile.

The desktop bundle does not ship a prebuilt runtime; `engine.rs` reads a
`qwen-runtime-root.txt` override and exports `SOCA_QWEN_RUNTIME_ROOT`, so the
receipt is written on the user's machine at the real path. Desktop was therefore
not permanently broken by this — but it breaks the moment that external runtime
directory is moved.

### Site 2 — artifact model path

`QwenArtifactStore.load_receipt` compared `receipt.model_path` against
`str(spec.model_path(self.root))`, where `model_path` was recorded at install as
`str(target)`.

`self.root` derives from `default_asr_model_root()`, which honours
`SOCA_MODEL_ROOT` and `XDG_DATA_HOME`. The *expected* side therefore moves with
configuration while the *recorded* side is frozen at install time. The two
diverge on a repository move, a change to either environment variable, or a
desktop bundle supplying a different app-owned root.

This site did not fire on 2026-12-07 only because the artifacts were installed
after the move. It was armed for the next one.

### Site 3 — `ctime_ns`

`_load_if_valid` compared `inode`, `size`, `mtime_ns` and `ctime_ns`. Measured
behaviour of a rename within one filesystem:

| Field | Across `os.rename` |
| --- | --- |
| `st_dev` | preserved |
| `st_ino` | preserved |
| `st_mtime_ns` | preserved |
| `st_ctime_ns` | **changes** |

`ctime` is the inode-change time. A rename, a `chmod`, or a change of link count
updates it; none touch a byte. This is the same category error as `st_dev`, and
the comment arguing for excluding `st_dev` applies verbatim.

Severity is lower than it first appears, and both mitigations are stated so it
is not overstated: `install_from_snapshot` calls `_make_read_only(target)`
*before* `_build_receipt`, so the post-`chmod` `ctime` is the one recorded and
the install path is self-consistent; and a `refresh` subcommand already exists
to re-issue a receipt over existing bytes.

### A fourth site was investigated and rejected

An earlier draft of this ADR listed `DenseGenerationBuilder._checksum_identity`
in `knowledge/indexing/generations.py` as a fourth instance, because it includes
both `st_dev` and `st_ctime_ns` — the exact fields excluded above.

**That was wrong, and the correction matters more than the original claim.**
`self._verified_files` is a `set` built in `__init__` and never persisted. The
tuple is a *process-local memoisation key* for "I already hashed this exact file
state in this process", plus a TOCTOU guard:

```python
identity = self._checksum_identity(path, expected, metadata)
if identity in self._verified_files:
    return                                   # cache hit: skip re-hashing
if _sha256_file(path) != expected:
    raise DenseGenerationCorrupt(...)
if self._checksum_identity(path, expected, path.lstat()) != identity:
    raise DenseGenerationCorrupt("changed during verification")
```

A cache miss costs one re-hash and can never produce a false `corrupt`. The
second comparison is a deliberate strictness: if `ctime` moved *while the file
was being hashed*, something did touch it, and that is exactly what the guard is
for.

Applying the rule below to that code would have removed a TOCTOU guard and
bought nothing. The rule governs **persisted identity compared across
processes**, not in-memory cache keys. Positional values are the right choice
for a cache key precisely because they are cheap and over-sensitive.

## Decision

Define one rule and apply it wherever identity is persisted and compared:

> **Persisted identity compares content, not location.** A value may participate
> in a persisted identity comparison only if relocating, renaming or
> re-permissioning the bytes leaves it unchanged. Positional values may be
> *recorded* for diagnostics and must not be *compared*. In-memory cache keys
> and TOCTOU guards are out of scope and may use whatever is cheapest.

Classification under that rule:

| Value | Compare when persisted? | Why |
| --- | --- | --- |
| SHA-256 of content | **yes** | the definition of the bytes |
| lock digest, artifact digest | **yes** | content of the dependency closure / file set |
| `size` | **yes** | cheap content-correlated check |
| `st_mtime_ns` | **yes** | preserved by rename; moves whenever bytes are rewritten |
| `st_ino` | **yes, with a stated limit** | see below |
| `st_dev` | **no** | names the mount |
| `st_ctime_ns` | **no** | changes on rename and `chmod` |
| absolute paths (`environment`, `model_path`) | **no** | names the location |

### Changes made

1. Remove `payload["environment"]` from `qwen_readiness._inspect_runtime`.
2. Remove `receipt.model_path` from `QwenArtifactStore.load_receipt`.
3. Remove `ctime_ns` from the per-file comparison in `_load_if_valid`.

All three fields stay in their receipts, as `st_dev` already does, so a
diagnostic can still report that something moved. Removing comparisons only
widens what passes, so existing receipts stay valid and no schema bump or
reinstall is required.

### `st_ino` is kept, and the limit is stated rather than hidden

`st_ino` does not survive a copy to a different filesystem, so by the letter of
the rule it should go too. It is kept deliberately:

- It survives the common case, a rename within one filesystem.
- For a *quick* verify, which does not re-hash, `inode` + `size` + `mtime_ns` is
  the cheap proxy for "same bytes". Dropping `inode` would weaken detection of a
  file swapped in with a forged `mtime` and identical size.

The consequence is explicit: **a cross-volume move still requires
`provision_qwen_asr.py refresh`**, which re-issues the receipt over existing
bytes. That is a typed operator action, not a silent fallback, and it is the
documented repair path.

### Rejected: replacing the path check with a wheel-digest check

The earlier draft proposed comparing the recorded `soca_wheel_sha256` against
the wheel resident in the environment. **This is not implementable.** A wheel is
unpacked at install; `provision_qwen_runtime` builds it in a temporary directory
that no longer exists, and a venv retains no copy or recorded digest of it.

Parsing `.venv/pyvenv.cfg` for `version_info` was also considered and rejected:
it introduces a dependency on venv-writer layout and a new failure mode, for a
property the lock digest already constrains.

No replacement check is added. The binding that matters — receipt ↔ on-disk lock
↔ artifact spec, via two digest comparisons — is already content-based and is
the actual ADR 0006 contract. The path comparison added nothing on top of it:
the receipt lives inside the runtime root it describes, so anyone able to write
the receipt can write a matching path.

### What does not change

The no-fallback contract is untouched. A content mismatch stays terminal: typed
`invalid`, no silent substitution of PhoWhisper, no network refetch. This ADR
narrows what counts as a mismatch; it does not soften the response to one.

The threat model is unchanged. Each removed field is one an attacker who can
replace bytes in place already controls or can leave untouched.

## Consequences

- One stale-path class of false `invalid` disappears from two subsystems.
- Moving a checkout, changing `SOCA_MODEL_ROOT`, or packaging a desktop bundle
  with a different app-owned root stops invalidating correct installations.
- Receipts keep their positional fields, so "this artifact moved" stays
  answerable; it just stops being fatal.
- A cross-volume move still needs `refresh`, by the explicit decision above.

## Verification

Evidence produced for this change:

| # | Check | Result |
| --- | --- | --- |
| 1 | `test_runtime_receipt_survives_a_relocated_checkout` | failed before, passes after |
| 2 | `test_quick_verify_survives_a_relocated_store` | failed before, passes after |
| 3 | `test_quick_verify_survives_a_permission_change` | failed before, passes after |
| 4 | `test_runtime_lock_drift_remains_invalid_after_a_relocation` | passes before and after |
| 5 | `test_quick_verify_still_rejects_a_byte_change_after_a_permission_change` | passes before and after |
| 6 | Full suite | 1,840 passed, 2 skipped (was 1,835 + 5 new), 0 regressions |
| 7 | `ruff check` / `pyright soca` | clean / 0 errors |

Tests 1–3 were written first and confirmed red against the unmodified code;
tests 4–5 are negative controls that must pass in both states, so that widening
identity cannot quietly widen acceptance.

Test 3 was corrected after this ADR was accepted. Its "the chmod really moved
`ctime_ns`" assertion was written against a single chmod, which is sound on APFS
(measured: 0 failures in 200 attempts) and wrong on Linux, where an inode change
is stamped from a jiffy-granular coarse clock and two adjacent chmods share one
`ctime_ns`. It failed on the CI runner. The chmod now repeats until the value
moves, bounded at five seconds, so the assertion that makes the test
non-vacuous is kept rather than relaxed.

Real-flow check on the production artifacts, rather than fixtures: the real
runtime receipt and both artifact receipts were rewritten to carry the previous
volume's absolute paths — the exact state a relocation leaves — and then
restored byte-for-byte from backup.

| Probe, with relocated paths | Result |
| --- | --- |
| `inspect_qwen_readiness(qwen3_asr_0_6b)` | `provisioned · artifact verified` |
| `inspect_qwen_readiness(qwen3_asr_1_7b)` | `provisioned · artifact verified` |
| `soca status` | `Runtime profiles: ok — 2/2 ready` |

Negative controls on the same production receipt, each reverted after:
corrupting `artifact_digest`, `runtime_lock_digest`, a file `sha256`, or a file
`mtime_ns` each still yields terminal `invalid`.

### Deferred

- **A real voice turn on `qwen-release` after a relocation** is not included.
  Owner: @finalflash159. The static probe above proves the receipt validates; it
  does not prove the service starts, accepts microphone audio, returns a
  transcript and completes a turn. Nothing blocks this run: both artifacts are
  `provisioned`, the vault is `ok`, and `soca voice qwen-release` needs only a
  person at the microphone. The private code-switch corpus is **not** a
  prerequisite — it backs the batch WER matrix in `BENCHMARKS.md` §3.2 and is
  read only by `eval`/`local` tooling and two `real_model` tests.
- **Startup readiness surfacing** is not implemented here. `soca status` reports
  profile readiness only when a human runs it, which is why this defect survived
  fourteen weeks. Probing readiness at voice startup and emitting it over the
  engine protocol is a separate change with its own contract, and belongs in its
  own ADR rather than being folded into this one.
