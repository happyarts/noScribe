"""The CrispASR runtime of the Voxtral engine without a model: how the plugin
offers it, what it hands the worker, and how _CrispVoxtral drives a session.

_CrispVoxtral is the second implementation of `transcribe_array`, so the retry
ladder, the alignment and the corrections run unchanged on it. These tests pin
the places where the two runtimes differ: CrispASR reads seed 0 as "random",
prompts "lang:auto" literally unless told otherwise, and has no repetition
penalty, so the ladder must skip that rung instead of re-running greedy.
"""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from noScribe import voxtral_engine
from noScribe.inference import TranscriptionRequest
from noScribe.models import ModelRef
from noScribe.plugins.local_voxtral import LocalVoxtralPlugin, plugin as plugin_module
from noScribe.plugins.local_voxtral.settings import VoxtralWorkerSettings
from noScribe.voxtral_engine import (
    CRISPASR_MODELS, RETRY_TEMPERATURES, SAMPLE_RATE, _CrispVoxtral,
    _model_kind, _transcribe_guarded)

GGUF = CRISPASR_MODELS["voxtral-mini-8bit"]


class Host:
    def __init__(self):
        self.runs = []

    def run_transcription_worker(self, entrypoint, args, on_segment, **callbacks):
        self.runs.append(args)
        return 'info'


def crispasr_plugin(tmp_path):
    host = Host()
    plugin = LocalVoxtralPlugin(host, corrections_dir=tmp_path,
                                settings=VoxtralWorkerSettings(runtime='crispasr'))
    return plugin, host


def test_runtime_setting_defaults_to_mlx_and_rejects_others():
    assert VoxtralWorkerSettings().runtime == 'mlx'
    assert VoxtralWorkerSettings.from_mapping({'runtime': 'crispasr'}).runtime == 'crispasr'
    with pytest.raises(ValueError, match='runtime'):
        VoxtralWorkerSettings(runtime='onnx')


def test_crispasr_runtime_is_offered_beyond_apple_silicon(tmp_path, monkeypatch):
    """MLX needs an arm64 Mac; CrispASR does not, and it has only the mini GGUF."""
    monkeypatch.setattr(plugin_module, '_apple_silicon', lambda: False)
    monkeypatch.setattr(voxtral_engine, 'is_available', lambda runtime='mlx': runtime == 'crispasr')
    plugin, _ = crispasr_plugin(tmp_path)
    assert [m.ref.model_id for m in plugin.list_models()] == ['voxtral-mini-8bit']
    mlx = LocalVoxtralPlugin(Host(), corrections_dir=tmp_path)
    assert mlx.list_models() == []


def test_crispasr_runtime_hands_the_worker_the_gguf(tmp_path):
    plugin, host = crispasr_plugin(tmp_path)
    request = TranscriptionRequest('a.wav', ModelRef('local-voxtral', 'voxtral-mini-8bit'),
                                   language='de', include_disfluencies=False)
    plugin.transcribe(request, on_segment=print)
    (args,) = host.runs
    assert args['voxtral_repo'] == GGUF


def test_a_model_without_gguf_is_refused_on_crispasr(tmp_path):
    plugin, _ = crispasr_plugin(tmp_path)
    request = TranscriptionRequest('a.wav', ModelRef('local-voxtral', 'voxtral-small-4bit'),
                                   language='de', include_disfluencies=False)
    with pytest.raises(ValueError, match='no CrispASR build'):
        plugin.transcribe(request, on_segment=print)


def test_the_gguf_is_sized_with_its_own_memory_profile():
    assert _model_kind(GGUF) == 'crisp_mini8'
    assert _model_kind('/models/voxtral-mini-3b-2507-q8_0.gguf') == 'crisp_mini8'


def test_the_settings_offer_the_runtimes_the_engine_has():
    """The settings keep their own copy so that they import nothing heavy."""
    from noScribe.plugins.local_voxtral import settings
    assert settings.RUNTIMES == tuple(voxtral_engine.RUNTIME_MODULES)


class FakeSession:
    """Records what _CrispVoxtral sets on a crispasr.Session."""

    def __init__(self, text='Hallo Welt.'):
        self.text = text
        self.calls = []

    def set_max_new_tokens(self, n):
        self.calls.append(('max_new_tokens', n))

    def set_temperature(self, temperature, seed=0):
        self.calls.append(('temperature', temperature, seed))

    def transcribe(self, pcm, sample_rate, *, language=None):
        self.calls.append(('transcribe', pcm.dtype, sample_rate, language))
        return [SimpleNamespace(text=self.text, tokens=[1, 2, 3])]


def crisp_vox(session):
    vox = _CrispVoxtral.__new__(_CrispVoxtral)  # no __init__: no library, no model
    vox.session = session
    return vox


def test_transcribe_array_drives_the_session():
    session = FakeSession()
    info, beats = {}, []
    text = crisp_vox(session).transcribe_array(
        np.zeros(SAMPLE_RATE, dtype=np.float64), None, max_new_tokens=900,
        token_cb=beats.append, info=info)
    assert text == 'Hallo Welt.'
    assert session.calls == [('max_new_tokens', 900), ('temperature', 0.0, 0),
                             ('transcribe', np.float32, SAMPLE_RATE, 'auto')]
    assert info == {'loop_gave_up': False}
    assert beats == [3]


def test_sampled_retries_stay_reproducible():
    """Seed 0 is "random" to CrispASR, and the ladder's first seed is 0."""
    session = FakeSession()
    for temperature, seed in RETRY_TEMPERATURES:
        crisp_vox(session).transcribe_array(np.zeros(10), 'de', temperature=temperature, seed=seed)
    seeds = [c[2] for c in session.calls if c[0] == 'temperature']
    assert seeds == [seed + 1 for _, seed in RETRY_TEMPERATURES]
    assert 0 not in seeds


def test_no_repetition_penalty_on_crispasr():
    with pytest.raises(ValueError, match='repetition penalty'):
        crisp_vox(FakeSession()).transcribe_array(np.zeros(10), 'de', repetition_penalty=1.1)


def test_the_ladder_skips_the_penalty_rung_on_crispasr():
    """Every rung fails; the penalty rung must not run at all (it would raise),
    and the shortest whole-window attempt is kept, as on MLX."""
    loop = ('na ' * 500).strip()
    session = FakeSession(loop)
    out = _transcribe_guarded(crisp_vox(session), np.zeros(60 * SAMPLE_RATE, dtype=np.float32),
                              'de', None, 't')
    assert out == loop
    temperatures = [c[1] for c in session.calls if c[0] == 'temperature']
    assert temperatures == [0.0] + [t for t, _ in RETRY_TEMPERATURES]


def test_the_session_hands_over_the_raw_text(tmp_path, monkeypatch):
    """CrispASR's fix_loops would collapse a loop into text that ends early but
    reads clean, so _looks_degenerate would never start the ladder."""
    model = tmp_path / 'voxtral.gguf'
    model.write_bytes(b'')
    session = SimpleNamespace(backend='voxtral', set_autochunk=lambda enabled: None)
    monkeypatch.setitem(sys.modules, 'crispasr', SimpleNamespace(
        __version__='0.8.61', Session=lambda *a, **k: session))
    monkeypatch.setenv('CRISPASR_NGRAM_LOOPFIX_OFF', '0')  # restored after the test
    monkeypatch.setenv('CRISPASR_VOXTRAL_MEL_CLIP_PERCENTILE', '')
    _CrispVoxtral(str(model))
    assert os.environ['CRISPASR_NGRAM_LOOPFIX_OFF'] == '1'
    # The same clamp floor as on MLX.
    assert (float(os.environ['CRISPASR_VOXTRAL_MEL_CLIP_PERCENTILE'])
            == voxtral_engine.MEL_FLOOR_PERCENTILE)


@pytest.mark.parametrize('version, old', [('0.8.59', True), ('0.8.61', False),
                                          ('0.8.62rc1', False), ('0.10.0', False)])
def test_a_crispasr_without_the_session_fixes_is_refused(monkeypatch, version, old):
    """An older session raises nothing: it cuts the pass into 30-s pieces and
    drops text, so the version is the only sign of it."""
    monkeypatch.setitem(sys.modules, 'crispasr', SimpleNamespace(__version__=version, Session=None))
    # A supported version gets as far as the missing model file.
    with pytest.raises(RuntimeError if old else FileNotFoundError,
                       match='too old' if old else 'not found'):
        _CrispVoxtral('/models/gone.gguf')


@pytest.mark.parametrize('path', ['/models/gone/voxtral-mini-3b-2507-q8_0.gguf',
                                  'models/voxtral-mini-3b-2507-q8_0.gguf',
                                  'C:\\models\\voxtral-mini-3b-2507-q8_0.gguf'])
def test_a_missing_local_gguf_is_reported_as_missing(monkeypatch, path):
    """Only "<owner>/<repo>/<file>" goes to the hub; a local path that is gone
    must not surface as a malformed hub repo id."""
    monkeypatch.setitem(sys.modules, 'crispasr', SimpleNamespace(__version__='0.8.61', Session=None))
    with pytest.raises(FileNotFoundError, match='not found'):
        _CrispVoxtral(path)


def test_a_looping_pass_counts_as_cut_short():
    """A CrispASR pass that loops ends in the loop, stopped or not; the ladder
    must not keep it as covering the whole window."""
    info = {}
    crisp_vox(FakeSession(('na ' * 500).strip())).transcribe_array(np.zeros(10), 'de', info=info)
    assert info == {'loop_gave_up': True}


def test_only_a_hub_reference_counts_as_a_download():
    """A missing local path is no hub repo: announcing a 5 GB download for it,
    or blaming the network, would point the user the wrong way."""
    assert voxtral_engine._hub_file(GGUF) == tuple(GGUF.rsplit('/', 1))
    for path in ('models/voxtral-mini-3b-2507-q8_0.gguf', '/m/a/b.gguf', 'C:\\m\\a\\b.gguf'):
        assert voxtral_engine._hub_file(path) is None
        assert not voxtral_engine._needs_download(path)
