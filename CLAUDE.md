# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repository is

A fork of [kaixxx/noScribe](https://github.com/kaixxx/noScribe) (`upstream`) hosted at
`happyarts/noScribe` (`origin`). noScribe is a local, offline GUI app that turns interview
audio into speaker-attributed transcripts.

The fork's substantial addition is the **Voxtral transcription engine** (`noScribe/voxtral_engine.py`,
documented in `VOXTRAL.md`) — an Apple-Silicon-only alternative to faster-whisper. Most other
fork branches are small fixes intended to go back upstream as PRs. Work destined for `upstream`
should be in English, and everything in the Voxtral set is (docs, tests, scripts). `docs/` holds the measurement write-ups.
They are sorted by topic, not by date: a finding belongs in the
write-up for its subject, or in a comment next to the constant it explains.

The repo ships **two applications**. `noScribe/` is the transcriber (customtkinter/tkinter);
`noScribeEdit/` is a separate PyQt transcript editor with its own README, requirements and
PyInstaller specs. `main.py` starts it as a detached process (`launch_editor`) so it survives
noScribe quitting — the two share no runtime state, only the transcript file. Changes on one
side rarely affect the other.

Supporting code that is neither: `tools/` (model quantisation, loop-detection calibration, and
`check_local_current.py`, which proves `main` still carries every line the open PR branches
add; `upgrade-checks/` logs every library version tried), `docs/scripts/` (one-off measurement scripts behind the write-ups in `docs/`, plus
`docs/scripts/engines/` for scoring rival ASR engines), and
`benchmarks-local/`, which is excluded through `.git/info/exclude` rather than `.gitignore` and
therefore exists only in this working copy.

## Commands

```bash
venv/bin/python3 -m pytest tests/ -q          # full suite
venv/bin/python3 -m pytest tests/test_loop_breaker.py -q
venv/bin/python3 -m pytest tests/ -q -k nemotron
venv/bin/python3 -m noScribe                  # launch the GUI
```

Use `venv/bin/python3` — the binary is `python3`, there is no `python`, and the system
interpreter has neither pytest nor torch. There is no pytest config file; tests are plain
pytest with no fixtures directory. The editor is a separate app with separate dependencies
(`noScribeEdit/environments/`), launched as `venv/bin/python3 noScribeEdit/noScribeEdit.py`.

**Git LFS ships Nemotron's weights** (`noScribe/plugins/local_nemotron/model/model.safetensors`,
397 MB; `.gitattributes`). Without `git lfs pull` the file is a pointer and a job fails with
"Run git lfs pull"; the tests do not need it. git-lfs is installed here (Homebrew) and the
weights are pulled. The `post-commit`, `post-checkout`, `post-merge` and `pre-push` hooks call it
on every operation; where it is missing they fail commits, cherry-picks and pushes, so on such a
machine prefix git commands with `git -c core.hooksPath=/dev/null` (`--no-verify` skips only the
pre-commit and commit-msg hooks). A push to `origin` uploads no LFS object (`git lfs push
--dry-run`): the fork already has the weights.

CI (`.github/workflows/pytest.yml`) runs the suite on Linux against
`environments/requirements_linux.txt` on Python 3.12 and 3.13, so anything added must import
without the macOS-only Voxtral stack — the Voxtral tests use `pytest.importorskip`.
`.github/workflows/pyinstaller.yml` builds the frozen app on every push and pull request.

Dependencies are per-platform under `environments/`. `requirements_macOS_arm64.txt` is the
maintained one; `requirements_voxtral_macOS_arm64.txt` layers the Voxtral stack on top.

## Architecture

### Process model — the part that breaks silently

Transcription and diarization each run in a **spawned subprocess**, and three constraints
conspire here. Get any of them wrong and the test suite stays green while the frozen app dies.

1. `noScribe/__init__.py` loads submodules lazily via PEP 562. This is load-bearing: a spawn
   child re-imports the package just to reach its entrypoint, and an eager
   `from noScribe import main` would drag tkinter, customtkinter and PyAV into every worker.
2. PyInstaller cannot follow those lazy imports, so **every spec in `pyinstaller/` must list
   `noScribe.main` in `hiddenimports`**.
3. Under PyInstaller a spawn child is the frozen binary restarted from the top, so
   `mp.freeze_support()` must run in `noScribe/__main__.py` *before* anything touches
   `noScribe.main`.

`tests/test_worker_import_lightweight.py` guards all three — including a walk over
`pyinstaller/*.spec` for point 2. Claims about frozen behaviour cannot
be derived from source — prove them with a throwaway PyInstaller build (a minimal package that
reproduces the structure freezes in about a minute and needs no models).

### Plugins and the worker protocol

Since upstream's api-server merge (#377) every engine is a
**backend plugin** behind `noScribe/plugins/registry.py`; `main.py` never starts a worker
itself. Models are `ModelRef`s (`local-whisper:precise`, `local-voxtral:voxtral-mini-8bit`),
the GUI's model menu comes from the registry, and `noScribe/plugins/README.md` (upstream's)
is the contract. Upstream ships `local_whisper`, `local_nemotron` and `remote_http`
(`local_pyannote` stays in the tree but is not registered: a server may offer it); the fork
adds `local_voxtral` (registered in `plugins/factory.py`). All local plugins share one
`LocalInferenceBackend` (`inference.py`), whose `run_diarization_worker` (upstream's) and
`run_transcription_worker` (the fork's, part of the Voxtral PR) run any worker that speaks
the queue contract:

```
{"type": "log",      "level": "info|warn|error|debug", "msg": str}
{"type": "status",   "message_id": str, "params": {...}, "level": str}  # translated in main.py
{"type": "state",    "device": str|None, "stage": str}                   # for the CPU fallback
{"type": "progress", "pct": int}                    # diarization adds "step"
{"type": "segment",  "segment": {"start","end","text","words"}}
{"type": "result",   "ok": True,  "info": {...}}    # diarization: "segments", "extensions"
{"type": "result",   "ok": False, ...}              # worker_errors.error_result()
```

Not every worker sends every message: Whisper emits no `progress` (main.py then derives it
from the segments; an engine that sends its own, Voxtral, keeps the bar). Plugin-specific
data travels in `extensions`, keyed by backend ID and JSON-compatible so a server can
carry it: Nemotron's per-frame `probabilities` as base64 float16 under `local-nemotron`
(`plugins/local_nemotron/worker.encode_probabilities`, ~7.7 MB per audio hour).
main.py adds `extensions["noscribe"]` (`needs_timing`, `speaker_names`) to local
transcription requests; Voxtral reads it. The diarization reaches the transcription as
`TranscriptionRequest.diarization`: Voxtral cuts loops at its turns; Whisper ignores it.
Per-plugin settings live in `plugin-settings/<backend-id>.yml` in the user config dir;
the older config.yml keys (`force_nemotron_cpu`, `voxtral_chunk_sec`,
`voxtral_ram_reserve_gb`) still fill fields a plugin file leaves out.

A broken `segment` put is deliberately *not* swallowed — silently truncating a transcript while
reporting success is worse than failing the job. Worker modules stay stdlib-only at import time
and defer heavy imports into the entrypoint.

### Pipeline

`main.py` drives: convert to WAV (`noScribe/audio/convert.py`, PyAV) → diarize (Nemotron,
`plugins/local_nemotron/worker.py`) → transcribe (whisper or voxtral worker), each segment
split at SentenceX sentence ends and every sentence assigned a speaker from the turns and
Nemotron's activity (`plugins/local_nemotron/segmentation.py`) → write the transcript.
`select_diarization_model` takes a remote server's diarization if it has one, else local
Nemotron; `diarization_engine: pyannote` in config.yml asks for pyannote, which only a server
can supply (locally the job fails: "Unknown inference backend"). Nemotron ignores a fixed
speaker count.
Which transcription engine runs is decided by the model's backend (`local-voxtral` or
`local-whisper`); a bare model name saved before the plugins is migrated by `_model_ref`.

`main.py` is large and mixes GUI, queue management and pipeline orchestration; expect to
search rather than read it.

### voxtral_engine.py

The fork's own module, and a large one. Beyond decoding it owns: chunking with pause-aware cut points,
repetition-loop detection and a temperature ladder, per-chunk aligner-language selection, word
timestamps via CTC forced alignment (emissions from transformers, the Viterbi DP in
`noScribe/ctc_align.py` — numpy, torchaudio's kernel is not used; `docs/viterbi-numpy-brief.md`
records why), the log-Mel clamp floor (a percentile of the spectrogram instead of its
maximum, `_PercentileFloorFeatures`, swapped onto the processor so the library stays
unpatched), and prefix salvage when a pass has to be redone. Its tuning
constants carry comments explaining the measurement behind each value — read those before
changing a number, and check whether a test in `tests/` pins it.

## State that lives outside the repository

- **User config**: `appdirs.user_config_dir('noScribe')/config.yml`. Several behaviours are only
  reachable through it (e.g. `pyannote_xpu`, `force_whisper_cpu`, `diarization_engine`), and the
  plugins read `plugin-settings/<backend-id>.yml` beside it.
- **Models**: `models/` holds `fast`, `precise` and `voxtral-mini-8bit`; Voxtral repos are
  downloaded on first use. Nemotron's checkpoint ships in the tree through Git LFS (above);
  `models/nemotron-diarization` is a leftover of the fork's own version.
- **The venv follows the requirements, not a frozen set.** Upgrade it with
  `pip install --upgrade --upgrade-strategy eager -r` on both requirements files and `datasets`
  named in the same call: the measurement scripts need it, no requirements file lists it, and
  left out it is ignored while fsspec moves past what it allows. An older venv fails
  `tests/test_voxtral_pin.py` until then. Such an upgrade moves every unpinned library at once,
  so measure after it, not only the one library that prompted it: `tools/upgrade-checks/README.md`
  logs every check (versions tried, digests, decision, how to run one) and sits beside its
  scripts; only their audio stays in `benchmarks-local/` (`bench_4min.wav` is a real clip
  looped, fine for comparing versions, no measure of transcript quality). Why a library has its
  floor is said in a comment above it in the requirements files.
- **transformers work**: `~/Documents/transformers-src` is a clone for upstream work there;
  `~/Documents/transformers-src-analysis/README.md` says how to work in it (dev venv, checks,
  scripts, PR texts).
- **Frozen worktrees**: `benchmarks-local/src-local-main` (2026-09-17, loaded by
  `whisper-split-ab/` and `ami/`), `benchmarks-local/wt-nemo` (the pre-plugin Nemotron
  branch, loaded by `nemotron/vc_voxnew.py`) and `benchmarks-local/wt-vc`
  (`archive/nemotron-voice-check`: the voice check that left `main` with #391, loaded by
  `nemotron/vc_*.py` and `whisper-split-ab/`) are detached code for measurement scripts, not work
  in progress. `benchmarks-local/wt-upstream` (upstream at #391's merge, 05ed1ee) is the
  upstream code `nemotron/vc_kai.py` and `vc_overlap.py` replay (`UPSTREAM=` overrides it). Keep them while those scripts are meant to reproduce their numbers.
- **UI strings**: `trans/noScribe.<lang>.yml`, one file per language. UI-text changes touch these,
  not the Python source; `de.yml` and `en.yml` are the ones kept current.

## Conventions this repo keeps but does not enforce

- **`main` is the integration line**, not a topic branch: the PR branches are cut from
  `upstream-main`, the local branch that stays a clean mirror of `upstream/main`, and `main`
  merges `upstream/main`.
  `tools/check_local_current.py` exists because a merge can drop a branch's improvement while
  `git merge` still says "Already up to date"; its `INTENTIONAL` table records the lines
  `main` deliberately differs on.
- **Bring a PR branch up to date by merging, not rebasing**, once it is under review: a merge
  needs no force push and reruns CI, while "Re-run" on GitHub only retests the old merge ref.
- **Stage explicit paths on branches cut from `upstream-main`.** They carry upstream's `.gitignore`, which
  does not exclude `Audiotest/`, `Audiotest2/` (private recordings), `models/voxtral-*` or
  `venv/`, so `git add -A` there would stage them.
- **`main` is the fork's default branch**, tracking `origin/main` — it is *not* upstream's
  `main`, which lives locally as `upstream-main`.
- **Fix on the topic branch first, then merge it into `main`** — not the other way round, or
  the change has to be carried into the PR branch by hand later.
  On GitHub, never use "Contribute → Open pull request" from it (it would offer the whole fork
  to kaixxx) or "Sync fork → Discard commits" (it would reset it to upstream).
- **Never write `kaixxx/noScribe#N` in a pull request or issue on the fork.** GitHub turns it into
  a permanent cross-reference on the upstream PR that cannot be edited away.
- **No real names.** No real file, person or brand name appears in the repo, in commit messages
  or in issues — the write-ups use a fictional set (Mona, Lena, Muster, VitaFlor, Sonvita) even
  when quoting a real measurement.
- **Commit subjects are full sentences** naming the effect, and usually the reason ("Take the
  log-Mel clamp floor from a percentile, so one loud cell no longer sets it for the whole
  pass"). No prefixes, no imperative fragments.
- **A measurement lives next to what it justifies**: a tuning constant carries it in the comment
  above it, a regression guard in its test docstring, and only what fits neither goes to `docs/`.
- **Pull requests and issues to other projects follow that project's rules.** Read its
  CONTRIBUTING and PR checks first and run its own check commands (for transformers `make
  fix-repo`, `make typing`, `make check-repo`); keep the diff minimal and comments short;
  disclose AI help; where agent-written PRs are unwelcome, ask the maintainer first; tick a
  checklist box only once it is true.

## Upstream pull requests

**Rebuilt upstream as #391** (2026-12-04): Kai took the ideas of #351 (voice check) and #379
(Nemotron) into his own implementation and merged that into his `main`, which `main` here
follows. Nemotron's worker, model and `segmentation.py` live in `plugins/local_nemotron/`;
pyannote is kept only as a possible fallback for more than eight speakers. The fork's own
version is kept for him on `archive/nemotron-voice-check` (the #379 tip, #351 included) and
`archive/main-before-391` (main before the switch, with Voxtral); `check_local_current.py`
skips `archive/*`.

- He asked for a check against our data. `benchmarks-local/nemotron/vc_kai.py` replays his
  sentence assignment on the voice-check pool: words under the wrong speaker 2.62 → 2.50 %
  (Whisper), where the voice check on Nemotron's probabilities gives 1.57 %
  (`benchmarks-local/nemotron/README.md`). He reports that the check lost the overlap marks:
  `vc_overlap.py` finds it kept ~60 % of them, while #391's own flag keeps ~10 %, almost all of the
  loss from `MIN_INTERJECTION_FIT` (0 is better on both pool halves). The draft reply is the German
  mail `benchmarks-local/nemotron/kai-reply-391-mail.md` -- not sent; answers go out only after
  agreeing them with the user.
- Our streaming-tail fix huggingface/transformers#49213 is still open; Kai's worker keeps the
  offline call for the recording's end.
- The two SpeechBrain tests his `main` failed in CI he fixed himself (11abc8e, 2026-12-08); the
  merge took his version, so `fix/speechbrain-guard-test` (on `origin`, no PR) is obsolete.
- **#361 closed** (2026-12-09): Whisper's speech map from the diarization switched on only
  for a local pyannote diarization, which noScribe no longer runs. Removed from `main`; kept on
  `archive/whisper-speech-map-from-diarization`, its text in `benchmarks-local/speech-map-pr.md`.
- **Python 3.12 is the floor** since upstream 841b397 (2026-12-08, on the user's proposal):
  `requires-python`, CI and the dropped `importlib-resources` backport lines.

**Open**, each cut from `upstream-main`, carrying none of the others, and each with its PR
text in `benchmarks-local/`:

- **#352, Voxtral** — `feature/voxtral-engine`, text in `voxtral-pr-description.md`.
- **#362** — `fix/silero-beside-worker`, text in `silero-pr.md`.

**Prepared, not opened** (waiting for Kai's answer on #391 first): `fix/ci-cache-lfs-weights`
caches the Git LFS store in `pyinstaller.yml`, so a run no longer downloads Nemotron's 397 MB
of weights each time; on `origin` and merged into `main`, text in `ci-lfs-cache-pr.md`.

**Parked** (decided 2026-12-09): `fix/decode-audio-without-faster-whisper` (local only, worktree
`benchmarks-local/wt-pyav19`, text in `decode-audio-pr.md`) copies faster-whisper's `decode_audio`
into `noScribe/audio/decode.py` and hands Whisper the array, so `av<19` could go. Not sent: PyAV 18
is still maintained and the gain is small. Once faster-whisper releases 1.2.2 (with
SYSTRAN/faster-whisper#1495), send a one-line PR instead (`av<19` out, `faster-whisper>=1.2.2`)
and drop the branch; if no release comes by about February 2027, send this one.

### The Voxtral pull request

Voxtral goes upstream as **one** feature PR, deliberately not split: five commits (engine,
integration, tests, tools, docs); keep that shape when rebuilding. It overlaps with #362
textually in `noScribe/main.py`; whichever merges first, the other follows. Upstream's
sentence assignment splits a segment only when its words join to its text
(`WordSpans.from_segment`), so the worker sends Voxtral's words with Whisper's leading space
(`voxtral_mp_worker.protocol_segment`; vc_kai.py: wrong-speaker words 4.33 → 2.88 %). That commit
(12ddeb1) is in the PR since 2026-12-08.
`docs/scripts/` needs `git add -f` on the branch -- upstream's `.gitignore` has a `scripts/` entry.

To refresh the branch after `main` moved: check the Voxtral-only files out of
`main` wholesale, and carry `main.py` changes over by hand -- its Voxtral hunks (the job
extension, `_model_ref`, the menu hint, `_engine_progress`, `end_open_line`) sit between the
other branches' hunks. `tests/test_voxtral_plugin.py` and `tests/test_nemotron_plugin.py` are
one file per branch on `main` too.
`tools/check_local_current.py` must stay green for the branch; its `INTENTIONAL` table lists the
lines the branch deliberately differs on. In the branch's copy of `docs/migration-mlx-audio.md`
three references to files outside the PR (`docs/diarization.md`, `benchmarks-local/`) are removed.

This is its boundary:

    added     VOXTRAL.md · environments/requirements_voxtral_macOS_arm64.txt
              noScribe/{voxtral_engine,voxtral_mp_worker,transcript_corrections,ctc_align}.py
              tools/{quantize_voxtral,calibrate_loop_detection}.py
              docs/{voxtral-benchmarks,voxtral-quantisation,voxtral-audio-preprocessing,
                    voxtral-mel-clamp-floor,viterbi-numpy-brief,migration-mlx-audio,
                    other-asr-engines}.md · docs/scripts/ (incl. engines/)
              tests/data/forced_align_ref.npz
              tests/test_{voxtral_smoke,voxtral_worker,voxtral_pin,voxtral_safety_guards,
                          fast_generate,loop_breaker,forced_align_cap,forced_align_density,
                          forced_align_stability,transcript_corrections,turn_split,
                          quant_summary,quantize_group_guard,mel_floor,ctc_align,
                          align_language,cut_and_cue_quality,lost_head_recovery,
                          merged_embeddings,salvage_prefix_alignment,word_prob_format,
                          voxtral_transcribe_guards,align_input_level,voxtral_plugin}.py
              noScribe/plugins/local_voxtral/
    modified  noScribe/main.py · noScribe/transcription.py · trans/*.yml (four keys:
              voxtral_path_long, voxtral_path_short, voxtral_no_disfluencies, loading_voxtral)
              noScribe/__init__.py (one word: ctc_align in _SUBMODULES)
              tests/test_worker_import_lightweight.py (the voxtral worker in WORKER_MODULES and the
                                                      comment above it)
              pyinstaller/noScribe_macOS.spec (the MLX stack in `excludes`)
              .gitignore (only the `models/voxtral-*` line)
              noScribe/plugins/factory.py (registers local-voxtral)
              noScribe/inference.py (run_transcription_worker split out of transcribe(),
                                     and no device assumed)
              tests/test_plugins.py (the local-voxtral manifest)

Nothing else on `main` belongs in it, and not what stays local:

- `Romy` → `Mona` in `tests/test_utils.py` and `tests/test_apostrophe_fix.py`: an edit to
  upstream's own test data. Stays local.
- Fork-only migrations (the renamed `voxtral-small-8bit`, the `voxtral_*` keys in config.yml),
  with `tests/test_fork_migrations.py`.

**These are fork-only and must never appear in any upstream pull request**, however convenient
the diff makes it look:

- **`README.md`** — it carries the fork banner (Voxtral, no packaged download, pointers back to
  kaixxx/noScribe and noscribe.de). It exists for the fork alone. This one is not a judgement
  call; leaving it in would push the fork's advertising into the upstream project.
- **`CLAUDE.md`** — upstream has no such file, and this one describes the fork's own workflow.
- **`tools/check_local_current.py`** — it checks `main` against the *fork's* PR branches;
  upstream has nothing for it to do. Nor for **`tools/upgrade-checks/`**, the fork's own log.
- **The deletion of `environments/marked_for_deletion/`** — that directory is the upstream
  maintainers' own staging area (the name says they mean to remove it themselves). Removing it
  for them is not this fork's call, so the deletion stays local.
- **`noScribeEdit/`** — the editor source is tracked in this fork for local work only
  (`.gitignore` no longer excludes it). Upstream keeps the editor in
  its own repository, kaixxx/noScribeEditor, and editor changes go there as PRs from
  happyarts/noScribeEditor. `noScribeEdit/Test/` stays ignored: it holds a real recording.
- **`local_build_stamp()` in `noScribe/main.py`** and its call in the transcript header, plus
  `tests/test_local_build_stamp.py` — stamps transcripts with the git commit and the author's
  initials; local provenance only. The PR keeps `t('doc_header', version=app_version)`.
- The `.gitignore` changes for `noScribeEdit/` (upstream ignores the whole directory, the fork
  only its `Test/`, `build/` and `dist/`), `Audiotest/`, `Audiotest2/` and `venv/` — local
  environment; only `models/voxtral-*` is Voxtral's.

## Test suite character

Many tests are regression guards for defects found in production or in upstream libraries rather
than unit tests of new code — forced-align caps and density, loop breaking, lost head
recovery, prefix-salvage alignment. Their docstrings explain the failure they prevent. When a
test looks arbitrary, read its docstring before changing it: several encode a bug that was
expensive to find, and one (`test_forced_align_stability.py`) pins the numpy forced-alignment DP
(`noScribe/ctc_align.py`) to a reference recorded from torchaudio in `tests/data/`.
