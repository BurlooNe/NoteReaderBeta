"""Çalma eşzamanlaması testi.

1) Ses tarafı: üretilen WAV'da notaların başladığı anlar (enerji artışı) Timeline'daki zamanlarla örtüşüyor mu?
   Farklı tempolarda (60 / 100 / 160 vpd), iki gerçek görselde ve sentetik sürelerde (birlik..onaltılık, sus, noktalı).
2) Görüntü tarafı: uygulama gerçekten çalarken vurgulanan notalar, OYNATICI KONUMUNA göre beklenen notalar mı?
   Duraklat / devam / başa al / ölçüye atla / çalarken tempo değiştirme sınanır.
Not: bu ortamda ses aygıtı yok; Qt'nin ffmpeg arka ucu konumu yine de ilerletir. Gerçek hoparlör gecikmesi ölçülemez."""
import os, sys, time
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen"); os.environ.setdefault("OMR_ENGINE", "klasik")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, cv2
from backend.detect import analyze_image
from backend.playback import sequence, Timeline
from backend import sound

fails = []
def chk(c, m):
    print(("OK   " if c else "HATA ") + m)
    if not c: fails.append(m)


def actual_start(seq, k, bpm):
    """k. olayın WAV'da gerçekten başladığı an (ms): eser bir kez tam, bir kez o olay çıkarılarak üretilir;
    iki sinyalin ilk ayrıldığı örnek, o notanın sese girdiği andır (normalleştirme kapalı)."""
    full, sr = sound.render(seq, bpm, "piyano", normalize=False)
    rest = [dict(q, midis=[]) if i == k else q for i, q in enumerate(seq)]
    part, _ = sound.render(rest, bpm, "piyano", normalize=False)
    d = np.abs(full - part).max(1); nz = np.nonzero(d > 1e-5)[0]
    return nz[0] / sr * 1000 if len(nz) else None


# --- 1) ses tarafı
synth = dict(width=1, height=1, beats=4.0, systems=[[0]], staves=[dict(lines=[0, 10, 20, 30, 40], events=[
    dict(type="note", x=10 * i, y=0, midi=m, dur=d, step=0, conf=1, name="?", id=i) if m else dict(type="rest", x=10 * i, y=0, dur=d, id=i)
    for i, (m, d) in enumerate([(60, 1), (62, .5), (64, .5), (65, .25), (67, .25), (69, .25), (71, .25), (None, 1), (72, 1.5), (71, .5),
                                (69, 2), (67, 4), (None, .5), (65, .5), (64, 1)])])])
cases = [("sentetik süreler", synth)]
for f in ("ali_baba.jpeg", "kolay_degildir.jpg"):
    cases.append((f, analyze_image(cv2.imread(os.path.join(ROOT, "tests/data", f)))))
for eng in ("tinysoundfont", "sf2_numpy"):
    try:
        if eng == "tinysoundfont": import tinysoundfont  # noqa
    except Exception:
        print("ATLANDI tinysoundfont kurulu değil"); continue
    sound._STATE = dict(engine=eng, soundfont=sound.SF_PATH, detail="")
    for name, R in cases:
        for bpm in (60, 100, 160):
            seq = sequence(R); tl = Timeline(R, bpm, seq)
            ks = [i for i, q in enumerate(seq) if q.get("midis")]
            ks = ks[::max(1, len(ks) // 10)][:10]                     # her durumda ~10 nota, eser boyunca dağılmış
            errs = []
            for k in ks:
                a = actual_start(seq, k, bpm); want_ms = tl.ms_at(seq[k]["s"])
                errs.append(abs(a - want_ms) if a is not None else 1e9)
            chk(max(errs) <= 1.0, f"[{eng}] {name} {bpm} vpd: {len(ks)} notanın WAV'daki başlangıcı zaman çizelgesiyle en çok {max(errs):.2f} ms farklı")

# --- 2) görüntü tarafı (gerçek uygulama, gerçek oynatıcı)
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QTimer, QEventLoop
from PySide6.QtMultimedia import QMediaPlayer
app = QApplication([])
from app import theme as T; T.load_fonts(); app.setStyleSheet(T.QSS)
from app.main import MainWindow
w = MainWindow(); w.resize(1300, 850); w.show()
w.process(cv2.imread(os.path.join(ROOT, "tests/data/ali_baba.jpeg")), auto=False, sync=True, source="ali.jpeg", whole=True)


def wait(ms):
    loop = QEventLoop(); QTimer.singleShot(ms, loop.quit); loop.exec()


def sample(ms_total, every=20):
    """Çalarken (vurgulanan kimlikler, oynatıcının o anki konumu) örnekleri."""
    out = []; t0 = time.time()
    while (time.time() - t0) * 1000 < ms_total:
        wait(every)
        out.append((set(w.view.playing), w.player.position(), w.position_ms()))
    return out


def agreement(samples, tol_ms=60):
    """Vurgulanan notalar, oynatıcı konumunun ±tol aralığındaki beklenen notalardan biriyle aynı mı?"""
    ok = 0
    for ids, pos, est in samples:
        cand = [set(w.timeline.active(pos + d)) for d in range(-tol_ms, tol_ms + 1, 10)]
        ok += any(ids == c for c in cand)
    return ok / max(1, len(samples))


for bpm in (60, 100, 160):
    w.bpm.setValue(bpm); w.stop_play(); w.play_current(); wait(150)
    s = sample(2500)
    a = agreement(s)
    chk(a >= 0.95, f"{bpm} vpd: vurgulama, oynatıcı konumuna göre beklenen notayla örneklerin %{a*100:.0f}'inde aynı (±60 ms)")
    drift = [est - pos for _, pos, est in s]
    chk(max(drift) <= 250 and min(drift) >= 0, f"{bpm} vpd: tahmin edilen konum - oynatıcı konumu {min(drift)}..{max(drift)} ms")

# duraklat / devam
w.bpm.setValue(100); w.stop_play(); w.play_current(); wait(1200)
w.toggle_play(); wait(100)
chk(w.player.playbackState() == QMediaPlayer.PausedState and w.b_play.text() == "Devam et", "duraklat: oynatıcı duraklı, düğme «Devam et»")
p1, ids1 = w.player.position(), set(w.view.playing); wait(700)
chk(abs(w.player.position() - p1) < 30 and set(w.view.playing) == ids1, f"duraklıyken konum ({p1} ms) ve vurgulama sabit")
w.toggle_play(); wait(600)
chk(w.player.position() > p1 + 300, f"devam: konum ilerliyor ({p1} -> {w.player.position()} ms)")
chk(agreement(sample(800)) >= 0.95, "devamdan sonra vurgulama oynatıcıyla uyumlu")
# başa al
w.rewind(); wait(250)
chk(w.player.position() < 400, f"başa al: konum {w.player.position()} ms")
# ölçüye atla
R = w.cur["result"]; m = R["measures"][5]
w.goto_measure(m); wait(150)
ids = [e["id"] for e in R["staves"][m["staff"]]["events"] if e["type"] == "note" and m["start_x"] <= e["x"] <= m["end_x"]]
b = w.timeline.first_beat_of(ids); pos_b = w.timeline.beat_at(w.player.position())
chk(b is not None and b - 0.05 <= pos_b <= b + 0.6, f"ölçü 6'ya atla: beklenen vuruş {b}, oynatıcı vuruşu {pos_b:.2f}")
# çalarken tempo değişikliği: vuruş konumu korunur
beat0 = w.timeline.beat_at(w.position_ms()); w.bpm.setValue(160); wait(200)
beat1 = w.timeline.beat_at(w.position_ms())
chk(w.timeline.bpm == 160 and beat0 - 0.1 <= beat1 <= beat0 + 0.9, f"tempo 100->160 çalarken: vuruş {beat0:.2f} -> {beat1:.2f}, yeni zaman çizelgesi {w.timeline.bpm} vpd")
chk(agreement(sample(1000)) >= 0.95, "tempo değişikliğinden sonra vurgulama oynatıcıyla uyumlu")
# enstrüman değişikliği çalarken
w.instr.setCurrentIndex(3); wait(300)
chk(w.player.playbackState() == QMediaPlayer.PlayingState and w.instr2.currentText() == w.instr.currentText(), f"çalarken enstrüman «{w.instr.currentText()}»: çalma sürüyor, Kaydet sekmesindeki seçim aynı")
w.stop_play(); wait(150)
chk(w.player.playbackState() == QMediaPlayer.StoppedState and not w.view.playing and w.b_play.text() == "Çal", "durdur: vurgulama temiz, düğme «Çal»")
print("BAŞARISIZ" if fails else "OK")
sys.exit(1 if fails else 0)
