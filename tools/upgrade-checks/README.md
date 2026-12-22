# Library upgrade checks

The baseline for the next time a library in the stack gets a release: which
versions were tested, against what, and what came out. Newest first. Each row's
JSON is `bench_<label>.json` here.

## How to run a check

1. Copy the venv, so the real one stays untouched (a copied venv runs fine when
   its interpreter is called directly):
   `cp -a venv <scratch>/venvX && <scratch>/venvX/bin/python3 -m pip install "<pkg>==<ver>"`
2. Interleave the runs, so that load on the machine does not read as a regression:
   baseline → candidate → baseline again, with the same label scheme
   (`<lib><version>_<other lib><version>`):
   `<venvX>/bin/python3 tools/upgrade-checks/bench_stack.py <label>` (Voxtral, aligner,
   forced_align, pyannote, raw GEMM), then `bench_nemotron.py <label>` for the Nemotron
   worker on cpu and mps (`--compare` on either afterwards). Both write their JSON here.
   Their audio stays out of git: `speech_60s.wav` is a minute of a real recording,
   `bench_4min.wav` a real 26-second clip looped nine times, fine for comparing versions
   but no measure of transcript quality (Voxtral answers the loop instead of transcribing
   it). Both live in `benchmarks-local/` or wherever `NOSCRIBE_BENCH_AUDIO` points; so do the
   Voxtral transcript and Nemotron's per-frame probabilities they write next to it.
3. `<venvX>/bin/python3 -m pytest tests/ -q -p no:cacheprovider`.
4. Read the release notes for what the stack touches: MPS, CPU attention/matmul,
   stft/FFT, removed APIs (grep noScribe, pyannote, transformers, speechbrain for them).
5. Add a row below, delete the copied venv.

The digests must stay equal; timings only mean something against the baseline
run next to them. A digest that moved between rows with the *same* versions
came from our code (the log-Mel floor on 2026-08-23, aligner changes in
September), not from a library.

## Current digests (torch 2.13.0 to 2.16.0, torchaudio 2.11.0 and 2.11.1, transformers 5.18.0 to 5.27.1, huggingface_hub 1.33 to 2.8, mlx 0.32.1 to 0.33.0, mlx-lm 0.31.3 and 0.32.2, pyannote.audio 4.0.7 to 4.2.0, numpy 2.2.6, macOS 27.0.1 to 27.3)

| Check | Digest |
|---|---|
| Voxtral text (60 s) | `d21f430b54bfa7b2` |
| Aligner word stamps | `ff4b4b2462e1f36c` |
| forced_align paths (CPU) | `a70f3c508befdd8c` |
| pyannote bounds (242 segments, 4 speakers) | `a22143a8c73f2f30` |
| Nemotron turns (145, 5 speakers), cpu and mps | `d9e331984c0a553e` |
| Nemotron probabilities cpu / mps, the 2026-09-30 machine, torch 2.16.0 | `c1646df058bc309c` / `b007cf2b225002c2` |
| Nemotron probabilities cpu / mps, the 2026-09-30 machine, torch 2.13.0 | `6371898baa2afc11` / `4068ad505b17ad6b` |
| Nemotron probabilities cpu / mps, M1 Max | `c699808621437ada` / `b6b6f20381066cb4` |

Nemotron's probabilities are bit-identical across versions on one machine but not
between the two machines, on cpu as on mps, with the same versions and macOS
(5.18.0 gave the M1 Max digests there too, `nemotron_torch2130_tf518_m1max_*`).
Compare them only against a baseline from the same machine; the turns and every
`bench_stack.py` digest agree on both.

torchcodec 0.15.0 does not load on this machine under any torch (no FFmpeg
installed); noScribe hands pyannote an in-memory waveform, so this is expected.

## Log

| Date | Candidate | Against | Result | Decision |
|---|---|---|---|---|
| 2026-12-23 | The venv's eager upgrade (transformers 5.27.1, huggingface_hub 2.8.0, ctranslate2 4.9.4, sentencex 1.0.42, scikit-learn 1.10.0, pyarrow 27 and smaller ones; opentelemetry again by hand), then torch 2.16.0 with torchaudio 2.11.1 and torchcodec 1.0.0, then mlx 0.33.0 on top | the venv of 2026-12-09 (torch 2.13.0, transformers 5.27.0, mlx 0.32.4) | All `bench_stack` digests equal in all three steps (`bench_tf5271_ct2494`, `bench_torch2160_tf5271`, `bench_torch2160_tf5271_mlx0330` vs `bench_tf5270_ct2492_1222_{a,b}`). Nemotron: turns equal everywhere; probabilities bit-identical without torch 2.16, with it one float16 step (4.9e-4) in 743 of 24,001 frames on cpu and 365 on mps, none crossing 0.5. The timings in these JSON files are meaningless (load 5 to 67, Voxtral 33 s and 405 s in the two baselines). Repeats at load 4 to 6: Nemotron mps 3.0/1.3/1.3 s on 2.13 against 2.2/1.2/1.1 s on 2.16, cpu level; Voxtral 14.8/16.7 s on mlx 0.32.4 against 17.2/14.7 s on 0.33.0: no clear gain from either. Whisper (`models/fast`, CPU int8, six runs each) varies run to run under ctranslate2 4.9.2 and 4.9.4 alike and the most frequent transcript is the same; the new timestamp rules in 4.9.4 bring no visible speed-up (41 to 71 s). torch 2.16 removes TorchScript; nothing here uses it. mlx 0.33 has no macOS 14 wheel. sentencex splits a German transcript the same. | All adopted on macOS arm64, for currency and not for speed: torch pinned at 2.16 (upstream stays on 2.13), mlx at 0.33.0. av<19 stays: faster-whisper is still 1.2.1. |
| 2026-12-09 | The venv's eager upgrade after upstream's switch to Python 3.12 and its own Nemotron worker (#391): transformers 5.27.0 (with `kernels` 0.19.1, now a dependency of transformers), huggingface_hub 2.6.0, pyannote.audio 4.2.0 (no longer in the requirements; upgraded by hand with its opentelemetry, which fastapi had moved alone), ctranslate2 4.9.2, av 18.1.1, soxr 1.2.0 and smaller ones; also mlx 0.32.5 on top | the same venv before (transformers 5.23.0, pyannote.audio 4.1.0, ctranslate2 4.9.0, mlx 0.32.4) | All `bench_stack` digests equal (`bench_tf5270_pya420`, `bench_tf5270_pya420_mlx0325` vs `bench_tf5230_pya410_dec_{a,b}`); Nemotron turns and probabilities bit-identical on cpu and mps, now through upstream's worker and its checkpoint in the tree (same digests as the HF download before). Timings meaningless (load 40 to 109 during the first runs); a Voxtral-only rerun at load 5 to 8 put mlx 0.32.5 and 0.32.4 level (29.4/31.0 s against 32.6/28.2 s, same text). `test_mel_floor.py::test_a_transient_costs_*` failed with a Metal GPU timeout under 0.32.5, then under 0.32.4 and under the untouched old venv too: a machine under GPU load (media analysis), not a library. Whisper (`models/fast`, CPU int8) is not deterministic run to run here: ctranslate2 4.9.0 and 4.9.2 each produced both of the same two transcripts (169/172 words). Kernels from 5.25 on: no hub kernel is mapped for cpu or mps, and the Nemotron worker loads on CPU before `.to(device)`, so none is fetched on any platform (transformers `kernelize` at load, on the load device; `.to()` does not redo it). PyAV 19 passes `tests/audio` (23 tests); only faster-whisper 1.2.1's `decode_audio` breaks on it. | Kept: the venv follows the requirements. mlx stays pinned at 0.32.4 (0.32.5 changes nothing measurable). av<19 stays while noScribe decodes through faster-whisper; a fork branch that decodes itself (`fix/decode-audio-without-faster-whisper`) is parked until faster-whisper 1.2.2 or February 2027, see CLAUDE.md. Check for faster-whisper > 1.2.1 at every upgrade check. |
| 2026-11-17 | The venv's eager upgrade, which took every unpinned library along: transformers 5.23.0, huggingface_hub 2.4.0, pyobjc 13.0, librosa 1.0.1, ctranslate2 4.9.0, onnxruntime 1.32.0, mistral-common 1.13.1, pandas 3.1.1, datasets 5.2.0 and smaller ones; torch, mlx and numpy unchanged | the same venv before (transformers 5.20.2, hub 2.2, pyobjc 12.2.2) with pyannote.audio 4.1.0 | All `bench_stack` digests equal (`bench_tf5230_pya410*` vs `bench_tf5202_pya410_{a,b}`, run interleaved on battery at load 2 to 5, timings within noise); Nemotron turns and probabilities bit-identical on cpu and mps, also to every run since 2026-09-30 except the torch 2.14.1 ones; 965 tests pass; `NSSpellChecker` flags the same word under pyobjc 13 and 12. `bench_nemotron.py` had failed since the plugin refactor, which moved the probabilities from a file beside the audio into the result's extensions; it now decodes them there, the same float16 bytes, so its digests stay comparable. | Kept: the venv here follows the requirements again. |
| 2026-11-17 | pyannote.audio 4.1.0 (with pyannote-database 6.3.0; `>=4` lets fresh installs take it) | pyannote.audio 4.0.7 | All `bench_stack` digests equal (`bench_pya410*` vs `bench_pya407_{a,b}`), pyannote's bounds included, although 4.1 now computes the WeSpeaker fbank on MPS instead of falling back to CPU. Timings meaningless (load 12 to 27). 4.1 removed `Audio(mono=...)`, which `tests/test_pyannote_fast_embeddings.py` used in its pipeline stub: 5 of its tests failed until the stub built `Audio` as the pipeline does per version; then the fast path matches stock under both, and the rest of the suite (960) passed under 4.1.0. Everything `pyannote_fast_embeddings` relies on (`get_embeddings`, `batchify`, the embedding wrapper with `masks=`, `min_num_samples`) is unchanged; upstream's replacement, pyannote-audio#2048, is still open. Import and pipeline load make no network call, with or without 4.1 (pyannoteai-sdk was already a dependency). Fixes on our path: `Audio.crop` of an in-memory waveform up to its end, VBx with more speakers requested than embeddings. `bench_stack.py` had failed since the plugin refactor, loading the worker as a lone file; it now imports it from the package. Upstream needs nothing: `upstream/main` (`1e146c3`) uses none of the removed APIs, its suite passes under 4.1.0 (483), its `pyannote/config.yaml` is ours, and its Docker locks pin 4.0.7, which stays reproducible. | No pin either way: `>=4` stays, the code runs on 4.0.7 and 4.1.0. The venv here moved to 4.1.0. |
| 2026-10-20 | Everything at once: transformers 5.20.2, huggingface_hub 2.2.0, librosa 1.0.0, av 18.1, tokenizers 0.23.3, ctranslate2 4.8.3, onnxruntime 1.31 (what a fresh install gets), plus mlx 0.32.4, mlx-lm 0.32.2, torch 2.14.1, torchcodec 0.17.0, numpy 2.3.5 and mlx-voxtral 0.0.6 with its `numpy<2.3` cap lifted | torch 2.13.0, tf 5.18.0, mlx 0.32.1, hub 1.33 (the 2026-09-30 machine) | All `bench_stack` digests equal (`bench_torch2141_tf5202_mlx0324*` vs `bench_torch2130_tf518_mlx0321_{a,b,c}`); Nemotron turns equal, probabilities bit-identical on cpu, mps `a9cff4accdb1d301`, the one float16 step torch 2.14.1 gave on 2026-09-30; 654 tests pass. Timings unresolved: other jobs ran (load 6 to 16), and the pairs run back to back disagree in sign (Voxtral 17.4→18.5 s and 21.0→21.7 s, Nemotron cpu 5.9→12.8 s and 9.7→9.5 s), so neither the mlx kernel work nor a slowdown shows. Found on the way: hub 2.x moved to httpx2 and no longer installs httpx, which `voxtral_engine._hub_reachable` imported directly, so every hub looked unreachable and a job whose aligner was not downloaded yet stopped as offline; fixed by taking httpx from `huggingface_hub.utils`. numpy cannot go past 2.3 on Python 3.12 anyway: mistral_common 1.12 caps it at `<2.4` there, and forcing 2.5 made pip fall back to mistral_common 1.9.1. mlx-lm 0.32.2 needs mlx >= 0.32.2, so the two move together; the mlx_lm calls the engine and mlx-voxtral make are unchanged. | Unpinned libraries: fine as fresh installs get them, with the httpx fix. mlx 0.32.4 / mlx-lm 0.32.2 adopted (results identical; speed not the criterion, and Voxtral is not upstream yet). torch: stays 2.13. The venv here moved to the requirements' state the same day (datasets to 5.1.0, the first to allow hub 2.x). |
| 2026-10-06 | transformers 5.19.0 | 5.18.0, 5.18.0.dev0 (torch 2.13.0, M1 Max) | All `bench_stack` digests equal (`bench_torch2130_tf519`); Nemotron turns and probabilities bit-identical to 5.18.0 on cpu and mps (`nemotron_torch2130_tf519_*` vs `nemotron_torch2130_tf518_m1max_*`), and to 5.18.0.dev0 on four AMI test meetings and two German recordings; 653 tests pass. Its changes to the Nemotron files (RoPE by mul instead of matmul, #49265; the MPS autocast workaround removed, #49157) move nothing. It does not carry huggingface/transformers#49213, so the worker keeps taking the end offline. | Adopted on the M1 Max; `>=5.18` stays the floor. |
| 2026-09-30 | torch 2.14.1 | torch 2.13.0, tf 5.18.0 | All digests equal; Nemotron cpu bit-identical, mps one float16 step (4.9e-4) in 306 of 24,001 frames, nothing crosses 0.5, turns equal; 603 tests pass; no timing difference beyond noise (machine under load). Release notes: 2.14's MPS additions (svd, eigh, lstsq, ctc_loss, sampling) and 2.14.1's fixes to them are ops we do not use; removed `torch.qr`/`torch.cholesky` used nowhere in the stack. | Stay on 2.13: nothing gained. Safe to move whenever a dependency needs it. |
| 2026-09-30 | transformers 5.18.0 | 5.18.0.dev0, 5.16.1 | Bit-identical Voxtral text, aligner stamps, pyannote bounds (`bench_tf5180`, `bench_tf518dev`, `bench_tf516`). | Adopted (first release with Nemotron). |
| 2026-09-05 | torch 2.14.0 | torch 2.13.0, tf 5.16.1 | All digests equal (`bench_torch214` vs `bench_torch213`). | Stayed on 2.13. |
| 2026-07-23 | macOS 27 beta | macOS 26.5.2 | All digests equal (`bench_macos27` vs `bench_macos26`). | — |
| 2026-07 | torch 2.13 / torchaudio 2.11 / torchcodec 0.15 | torch 2.8 | pyannote identical output and speed (comment in `environments/requirements_macOS_arm64.txt`). | Adopted on macOS arm64; Linux/Windows stay on 2.8. |
