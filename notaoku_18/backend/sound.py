"""Ses üretimi: çalma sırasını (playback.sequence) gerçek örneklenmiş enstrüman sesleriyle WAV'a çevirir.

Ses kaynağı: GeneralUser GS v2.0.3 (S. Christian Collins), assets/sound/GeneralUser-GS.sf2, paketle birlikte gelir;
çalışma anında hiçbir şey indirilmez. Lisans: assets/sound/GeneralUser-GS-LICENSE.txt.

Motor sırası (ilk çalışan kullanılır):
  1. tinysoundfont (MIT, TinySoundFont tabanlı; tam SF2 sentezi)   pip install --no-deps tinysoundfont
  2. backend/sf2.py: yerleşik numpy SF2 çalıcısı (aynı örnekler; modülasyon zarfı/LFO yok)
  3. SoundFont dosyası yoksa: eski yapay (toplamsal sinüs) ses, durumda açıkça yazılır.
Uygulama içi çalma, önizleme ve dışa aktarılan WAV aynı fonksiyonu (render) kullanır."""
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SF_PATH = os.environ.get("NOTAOKU_SF2", os.path.join(ROOT, "assets", "sound", "GeneralUser-GS.sf2"))
SR = 44100

# (anahtar, arayüzde görünen ad, General MIDI program numarası 0-127)
INSTRUMENTS = [
    ("piyano", "Piyano", 0),
    ("e_piyano", "Elektrikli piyano", 4),
    ("gitar", "Klasik gitar (naylon tel)", 24),
    ("keman", "Keman", 40),
    ("cello", "Viyolonsel", 42),
    ("flut", "Flüt", 73),
    ("klarnet", "Klarnet", 71),
    ("akordeon", "Akordeon", 21),
    ("org", "Kilise orgu", 19),
    ("marimba", "Marimba", 12),
]
PROGRAM = {k: p for k, _, p in INSTRUMENTS}
LABEL = {k: t for k, t, _ in INSTRUMENTS}

_SF = None; _TSF = None; _STATE = None


def status():
    """-> dict(engine=tinysoundfont|sf2_numpy|yapay, soundfont=yol veya None, detail=açıklama)"""
    global _STATE
    if _STATE: return _STATE
    if not os.path.exists(SF_PATH):
        _STATE = dict(engine="yapay", soundfont=None, detail="SoundFont bulunamadı (assets/sound/GeneralUser-GS.sf2): yapay ses kullanılıyor")
        return _STATE
    try:
        import tinysoundfont  # noqa: F401
        _STATE = dict(engine="tinysoundfont", soundfont=SF_PATH, detail="GeneralUser GS · TinySoundFont")
    except Exception:
        _STATE = dict(engine="sf2_numpy", soundfont=SF_PATH,
                      detail="GeneralUser GS · yerleşik çalıcı (daha iyi ses için: pip install --no-deps tinysoundfont)")
    return _STATE


def _sf():
    global _SF
    if _SF is None:
        from .sf2 import SoundFont
        _SF = SoundFont(SF_PATH)
    return _SF


def _notes(seq, spb, sounding):
    """seq -> [(başlangıç sn, süre sn, midi, kanal)]; kanal 0 sağ el, 1 sol el."""
    out = []
    for g in seq:
        ch = 1 if g.get("hand") == "L" else 0
        for m in g["midis"]:
            out.append((g["s"] * spb, sounding(g) * spb, int(m), ch))
    return out


def _render_tsf(notes, total, program, vel):
    import tinysoundfont
    syn = tinysoundfont.Synth(samplerate=SR, gain=-3)
    sfid = syn.sfload(SF_PATH)
    for ch in (0, 1): syn.program_select(ch, sfid, 0, program)
    ev = []
    for s, d, m, ch in notes:
        ev.append((s, 1, ch, m)); ev.append((s + d, 0, ch, m))
    ev.sort(key=lambda e: (e[0], e[1]))       # aynı anda biten ve başlayan aynı perde: önce bırak, sonra bas
    n_total = int(total * SR); buf = np.zeros((n_total, 2), np.float32); pos = 0
    for t, on, ch, m in ev + [(total, -1, 0, 0)]:
        k = min(int(round(t * SR)), n_total)
        if k > pos:
            buf[pos:k] = np.frombuffer(syn.generate(k - pos), np.float32).reshape(-1, 2); pos = k
        if on == 1: syn.noteon(ch, m, vel)
        elif on == 0: syn.noteoff(ch, m)
    return buf


def _render_numpy(notes, total, program, vel):
    sf = _sf(); n_total = int(total * SR); buf = np.zeros((n_total, 2), np.float32); cache = {}
    for s, d, m, ch in notes:
        key = (m, round(d, 3))
        if key not in cache: cache[key] = sf.render_note(0, program, m, vel, d, SR)
        w = cache[key]; i0 = int(round(s * SR)); i1 = min(n_total, i0 + len(w))
        if i1 > i0: buf[i0:i1] += w[:i1 - i0]
    return buf


def _render_additive(notes, total):
    """Eski yapay ses (yalnız SoundFont yoksa)."""
    n_total = int(total * SR); buf = np.zeros((n_total, 2), np.float32)
    for s, d, m, ch in notes:
        f = 440.0 * 2 ** ((m - 69) / 12); n = int(SR * (d + 0.35)); t = np.arange(n) / SR; w = np.zeros(n)
        for k, a in enumerate((1.0, .5, .28, .16, .09, .05), 1):
            if f * k < SR / 2 - 100: w += a * np.sin(2 * np.pi * f * k * t) * np.exp(-t * (2.2 + 1.6 * k))
        w *= np.minimum(1, t / 0.004); r0 = int(SR * d); w[r0:] *= np.exp(-(np.arange(n - r0)) / (SR * 0.09))
        i0 = int(round(s * SR)); i1 = min(n_total, i0 + n)
        buf[i0:i1] += (0.22 * w[:i1 - i0])[:, None]
    return buf


def render(seq, bpm, instrument="piyano", vel=90, sounding=None, tail=1.5, normalize=True):
    """-> (stereo float32 [n,2], örnekleme hızı). Zaman 0, ilk vuruşun başıdır: başta sessizlik eklenmez,
    böylece çalma konumu (ms) doğrudan vuruşa çevrilebilir (bkz. playback.Timeline)."""
    from .playback import sounding as _snd, total_beats
    sounding = sounding or _snd
    spb = 60.0 / bpm; notes = _notes(seq, spb, sounding)
    total = total_beats(seq) * spb + tail
    program = PROGRAM.get(instrument, 0); eng = status()["engine"]
    if eng == "tinysoundfont":
        try: buf = _render_tsf(notes, total, program, vel)
        except Exception: buf = _render_numpy(notes, total, program, vel); eng = "sf2_numpy"
    elif eng == "sf2_numpy": buf = _render_numpy(notes, total, program, vel)
    else: buf = _render_additive(notes, total)
    if normalize:
        peak = float(np.abs(buf).max()) or 1.0
        buf *= min(0.89 / peak, 8.0)                      # tepe ~ -1 dBFS; çok sessiz motorda en çok 8 kat yükselt
    return buf, SR


def write_wav(buf, sr, path):
    import wave
    pcm = (np.clip(buf, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(sr); wf.writeframes(pcm.tobytes())
