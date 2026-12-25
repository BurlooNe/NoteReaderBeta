"""NotaOku masaüstü uygulaması (PySide6).

Akış:  1) Kaynak  — ekranı tara / görsel aç / panodan al / otomatik izle
       2) Eser    — ekrandaki her partisyon ayrı eser olarak sol listede
       3) İncele  — sayfa üzerinde canlı çizim; şüpheli semboller ve tutmayan ölçüler sağda,
                    Göster / Onayla / Sil, perde ve süre düzeltme, nota ekleme, geri al
       4) Dinle ve kaydet — MIDI / WAV / işaretli PNG / JSON
Çalıştır:  python -m app
"""
import os, sys, time, tempfile, datetime
import numpy as np, cv2
from PySide6.QtCore import Qt, QTimer, QThread, Signal, QObject, QSize, QUrl, QElapsedTimer
from PySide6.QtGui import QColor, QImage, QPixmap, QIcon, QGuiApplication, QKeySequence, QShortcut, QFont, QDesktopServices, QAction
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QListWidget, QListWidgetItem,
                               QLabel, QCheckBox, QSpinBox, QFileDialog, QGridLayout, QPlainTextEdit, QSplitter, QStackedWidget,
                               QTabWidget, QToolButton, QFrame, QProgressBar, QComboBox, QMenu, QDialog, QButtonGroup, QSizePolicy,
                               QScrollArea, QStatusBar)

from backend.pieces import split_screen, same_piece, dhash
from backend.exporter import save_piece, summary, write_wav
from backend.playback import sequence, total_beats, Timeline
from backend import sound as SND
from backend import editing as ED
from . import theme as T
from .score_view import ScoreView, bgr_to_pixmap
from .panels import ReviewPanel, Inspector, MeasureStrip, label, section


def thumb(img, w=96):
    f = w / img.shape[1]; small = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    return QIcon(bgr_to_pixmap(small[: int(w * 0.75)]))


class ScanJob(QObject):
    """Ekran / pano görüntüsü birden çok sayfa içerebilir: ayrılır. Açılan tek görsel dosyası tek eserdir."""
    done = Signal(object, float); failed = Signal(str)   # object: liste Qt türüne çevrilmez (numpy dizileri kopyalanmaz)
    def __init__(self, img, whole=False): super().__init__(); self.img = img; self.whole = whole
    def run(self):
        t = time.perf_counter()
        try: pcs = self._whole() if self.whole else split_screen(self.img, keep_ctx=True)
        except Exception as ex: self.failed.emit(str(ex)); return
        self.done.emit(pcs, (time.perf_counter() - t) * 1000)

    def _whole(self):
        from backend.detect import analyze_image
        t0 = time.perf_counter(); res = analyze_image(self.img, keep_ctx=True); res["ms"] = round((time.perf_counter() - t0) * 1000, 1)
        if not res["staves"]: return []
        h, w = self.img.shape[:2]
        return [dict(bbox=(0, 0, w, h), img=self.img, result=res, hash=dhash(self.img))]


class Banner(QFrame):
    """Sayfanın üstünde ince bilgi şeridi: hata (kırmızı) ya da başarı (yeşil). Kapatılabilir."""
    def __init__(self):
        super().__init__(); h = QHBoxLayout(self); h.setContentsMargins(14, 7, 8, 7)
        self.txt = QLabel(); self.txt.setWordWrap(True); h.addWidget(self.txt, 1)
        self.act = QPushButton(); self.act.setObjectName("quiet"); self.act.hide(); h.addWidget(self.act)
        x = QToolButton(); x.setText("Kapat"); x.setObjectName("quiet"); x.clicked.connect(self.hide); h.addWidget(x)
        self.hide(); self._cb = None
        self.act.clicked.connect(lambda: self._cb and self._cb())
    def show_msg(self, text, kind="error", action=None, cb=None):
        self.setObjectName("banner" if kind == "error" else "bannerOk"); self.txt.setObjectName("bannerText" if kind == "error" else "bannerOkText")
        self.setStyleSheet(self.styleSheet()); self.style().unpolish(self); self.style().polish(self); self.txt.style().unpolish(self.txt); self.txt.style().polish(self.txt)
        self.txt.setText(text); self._cb = cb
        self.act.setVisible(bool(action)); self.act.setText(action or ""); self.show()
        if kind != "error": QTimer.singleShot(6000, self.hide)


class EmptyPage(QWidget):
    """İlk açılış: ne yapılacağı ve nasıl başlanacağı."""
    def __init__(self, on_scan, on_open, on_clip, on_cam=None):
        super().__init__(); self.setObjectName("emptyPage"); self.setAttribute(Qt.WA_StyledBackground, True)
        outer = QVBoxLayout(self); outer.addStretch(2)
        box = QWidget(); box.setMaximumWidth(560); v = QVBoxLayout(box); v.setSpacing(10)
        h = QLabel("Ekrandaki notayı dinlenebilir müziğe çevir"); h.setFont(T.serif_font(30)); h.setWordWrap(True); v.addWidget(h)
        v.addWidget(label("Tarayıcıda ya da bir PDF'te açık duran nota sayfasını NotaOku okur, şüpheli yerleri sana gösterir; "
                          "düzelttikten sonra MIDI ve ses dosyası olarak kaydedersin.", "hint", True))
        v.addSpacing(10)
        steps = QGridLayout(); steps.setHorizontalSpacing(14); steps.setVerticalSpacing(10); steps.setColumnStretch(1, 1); steps.setColumnMinimumWidth(0, 22)
        for i, (a, b) in enumerate((("Tara", "Nota sayfasını ekranda aç, «Ekranı tara»ya bas. Ekranda birden çok sayfa varsa her biri ayrı eser olur."),
                                    ("İncele", "Kırmızı işaretli semboller otomatik okumanın emin olmadığı yerler. Göster → doğruysa onayla, yanlışsa sil."),
                                    ("Kaydet", "Dinle, beğenince MIDI / WAV olarak kaydet."))):
            n = QLabel(str(i + 1)); n.setFont(T.serif_font(22)); n.setStyleSheet(f"color:{T.FAINT}"); n.setAlignment(Qt.AlignTop)
            t = QLabel(f"<b>{a}</b><br><span style='color:{T.MUTED}'>{b}</span>"); t.setWordWrap(True)
            steps.addWidget(n, i, 0); steps.addWidget(t, i, 1)
        v.addLayout(steps); v.addSpacing(14)
        r = QHBoxLayout()
        b1 = QPushButton("Ekranı tara"); b1.setObjectName("primary"); b1.clicked.connect(on_scan); b1.setToolTip("Ctrl/⌘ + R")
        b2 = QPushButton("Görsel aç…"); b2.clicked.connect(on_open); b2.setToolTip("Ctrl/⌘ + O")
        b3 = QPushButton("Panodan yapıştır"); b3.clicked.connect(on_clip); b3.setToolTip("Ctrl/⌘ + Shift + V")
        b4 = QPushButton("Kamera"); b4.setToolTip("Kamerayla nota sayfası çek (Ctrl/⌘ + K)")
        if on_cam: b4.clicked.connect(on_cam)
        r.addWidget(b1); r.addWidget(b2); r.addWidget(b3); r.addWidget(b4); r.addStretch(); v.addLayout(r)
        self.busy = QLabel(""); self.busy.setObjectName("hint"); v.addWidget(self.busy)
        v.addSpacing(6)
        v.addWidget(label("İpucu: sayfa ekranda ne kadar büyükse okuma o kadar iyi olur (genişlik en az ~1000 piksel). "
                          "macOS'te ilk taramada Ekran Kaydı izni istenir.", "hint", True))
        hb = QHBoxLayout(); hb.addStretch(); hb.addWidget(box); hb.addStretch(); outer.addLayout(hb); outer.addStretch(3)


class LogDialog(QDialog):
    def __init__(self, parent, log):
        super().__init__(parent); self.setWindowTitle("Günlük"); self.resize(640, 360)
        v = QVBoxLayout(self); v.addWidget(log)


class MainWindow(QMainWindow):
    def __init__(self, capture=None):
        super().__init__()
        self.setWindowTitle("NotaOku"); self.resize(1440, 900); self.setMinimumSize(720, 520)
        self.pieces = []; self._pmap = {}; self.known = []; self.counter = 0; self.threads = []
        self.capture_fn = capture or self.grab_screen
        self.out_dir = os.path.join(os.path.expanduser("~"), "Muzikler", "NotaOku")
        self.tmp = tempfile.mkdtemp(prefix="notaoku_"); self.sound = None; self.busy = False
        self.cur = None; self.compact = None
        self.log = QPlainTextEdit(); self.log.setReadOnly(True)

        root = QWidget(); root.setObjectName("root"); self.setCentralWidget(root)
        rv = QVBoxLayout(root); rv.setContentsMargins(0, 0, 0, 0); rv.setSpacing(0)
        rv.addWidget(self._topbar())
        self.progress = QProgressBar(); self.progress.setRange(0, 0); self.progress.setTextVisible(False); self.progress.setFixedHeight(3); self.progress.hide()
        rv.addWidget(self.progress)

        self.split = QSplitter(Qt.Horizontal); self.split.setChildrenCollapsible(False); self.split.setHandleWidth(1)
        self.split.addWidget(self._side()); self.split.addWidget(self._center()); self.split.addWidget(self._right())
        self.split.setStretchFactor(0, 0); self.split.setStretchFactor(1, 1); self.split.setStretchFactor(2, 0)
        self.split.setSizes([270, 800, 370])
        rv.addWidget(self.split, 1)

        sb = QStatusBar(); self.setStatusBar(sb)
        self.msg = QLabel(""); self.msg.setObjectName("msg"); sb.addWidget(self.msg, 1)
        self.engine_lab = QLabel(""); self.engine_lab.setToolTip("Okumayı hangi motorun yaptığı (Analiz sekmesinde değiştirilebilir)")
        sb.addPermanentWidget(self.engine_lab)
        self.timing = QLabel(""); sb.addPermanentWidget(self.timing)
        lg = QToolButton(); lg.setText("Günlük"); lg.setObjectName("quiet"); lg.clicked.connect(lambda: LogDialog(self, self.log).exec()); sb.addPermanentWidget(lg)

        self.timer = QTimer(self); self.timer.timeout.connect(lambda: self.scan(auto=True))
        self.play_timer = QTimer(self); self.play_timer.setInterval(25); self.play_timer.timeout.connect(self._play_tick); self.play_clock = QElapsedTimer()
        self.player = None; self.timeline = None; self._anchor = (0, 0); self.blip_player = None
        self._shortcuts()
        self.show_empty(); QTimer.singleShot(0, lambda: self.empty.setFocus())
        self.say("Hazır. Nota sayfasını ekranda aç ve «Ekranı tara»ya bas.")

    # ================================================================ yerleşim
    def _topbar(self):
        bar = QWidget(); bar.setObjectName("topbar"); bar.setAttribute(Qt.WA_StyledBackground, True); bar.setFixedHeight(56)
        h = QHBoxLayout(bar); h.setContentsMargins(16, 0, 12, 0); h.setSpacing(8)
        wm = QLabel("NotaOku"); wm.setObjectName("wordmark"); h.addWidget(wm)
        self.crumb = QLabel(""); self.crumb.setObjectName("crumb"); h.addWidget(self.crumb)
        self.piece_combo = QComboBox(); self.piece_combo.setAccessibleName("Eser seç"); self.piece_combo.currentIndexChanged.connect(self._combo_pick); self.piece_combo.hide()
        h.addWidget(self.piece_combo)
        h.addStretch(1)
        self.b_scan = QPushButton("Ekranı tara"); self.b_scan.setToolTip("Ekrandaki bütün nota sayfalarını bul (Ctrl/⌘+R)"); self.b_scan.clicked.connect(self.scan_clicked)
        self.b_open = QPushButton("Görsel aç…"); self.b_open.setToolTip("PNG / JPG nota görseli (Ctrl/⌘+O)"); self.b_open.clicked.connect(self.open_file)
        self.b_clip = QPushButton("Panodan"); self.b_clip.setToolTip("Panodaki ekran görüntüsünü oku (Ctrl/⌘+Shift+V)"); self.b_clip.clicked.connect(self.from_clipboard)
        self.b_cam = QPushButton("Kamera"); self.b_cam.setToolTip("Kamerayla nota sayfası çek (Ctrl/⌘+K)"); self.b_cam.clicked.connect(self.open_camera)
        for b in (self.b_scan, self.b_open, self.b_clip, self.b_cam): h.addWidget(b)
        sep = QFrame(); sep.setObjectName("sep"); sep.setFixedSize(1, 24); h.addWidget(sep)
        self.b_watch = QPushButton("Otomatik izle"); self.b_watch.setObjectName("watch"); self.b_watch.setCheckable(True)
        self.b_watch.setToolTip("Ekranı aralıklarla tarar; yeni açılan nota sayfasını kendiliğinden ekler (ve istersen kaydeder)")
        self.b_watch.toggled.connect(self.toggle_watch); h.addWidget(self.b_watch)
        self.sp_int = QSpinBox(); self.sp_int.setRange(2, 60); self.sp_int.setValue(4); self.sp_int.setSuffix(" sn"); self.sp_int.setAccessibleName("İzleme aralığı"); self.sp_int.setButtonSymbols(QSpinBox.NoButtons); self.sp_int.setFixedWidth(56)
        self.sp_int.setToolTip("Tarama aralığı"); h.addWidget(self.sp_int)
        sep2 = QFrame(); sep2.setObjectName("sep"); sep2.setFixedSize(1, 24); h.addWidget(sep2)
        self.b_undo = QToolButton(); self.b_undo.setText("Geri al"); self.b_undo.setObjectName("quiet"); self.b_undo.setToolTip("Ctrl/⌘+Z"); self.b_undo.clicked.connect(self.undo)
        self.b_redo = QToolButton(); self.b_redo.setText("Yinele"); self.b_redo.setObjectName("quiet"); self.b_redo.setToolTip("Ctrl/⌘+Shift+Z"); self.b_redo.clicked.connect(self.redo)
        h.addWidget(self.b_undo); h.addWidget(self.b_redo)
        self.b_save = QPushButton("Kaydet"); self.b_save.setToolTip("Bu eseri seçili biçimlerde kaydet (Ctrl/⌘+S)"); self.b_save.clicked.connect(self.save_current)
        h.addWidget(self.b_save)
        return bar

    def _side(self):
        w = QWidget(); w.setObjectName("side"); w.setAttribute(Qt.WA_StyledBackground, True); w.setMinimumWidth(230); w.setMaximumWidth(360)
        v = QVBoxLayout(w); v.setContentsMargins(12, 14, 12, 10); v.setSpacing(8)
        head = QHBoxLayout(); head.addWidget(section("Eserler")); head.addStretch(); self.side_count = label("", "count"); head.addWidget(self.side_count); v.addLayout(head)
        self.lst = QListWidget(); self.lst.setIconSize(QSize(56, 42)); self.lst.setTextElideMode(Qt.ElideNone); self.lst.setWordWrap(True); self.lst.setAccessibleName("Bulunan eserler")
        self.lst.currentRowChanged.connect(self.show_piece); self.lst.itemChanged.connect(lambda _: self._side_buttons())
        v.addWidget(self.lst, 1)
        self.side_empty = label("Taradığın her nota sayfası burada ayrı bir eser olarak görünür. Ekranda iki şarkı açıksa iki eser çıkar.", "hint", True)
        v.addWidget(self.side_empty)
        r = QHBoxLayout()
        self.b_merge = QPushButton("Birleştir"); self.b_merge.setToolTip("İşaretli eserleri tek eser yap (aynı şarkının sayfaları)"); self.b_merge.clicked.connect(self.merge_checked)
        self.b_del = QPushButton("Listeden çıkar"); self.b_del.setObjectName("danger"); self.b_del.setToolTip("İşaretli eserleri listeden kaldır (kaydedilmiş dosyalar silinmez)")
        self.b_del.clicked.connect(self.delete_checked)
        r.addWidget(self.b_merge); r.addWidget(self.b_del); v.addLayout(r)
        self.side_hint = label("Kutucukla işaretle: birleştir, çıkar ya da topluca kaydet.", "hint", True); v.addWidget(self.side_hint)
        self.side = w; return w

    def _center(self):
        self.stack = QStackedWidget()
        self.empty = EmptyPage(self.scan_clicked, self.open_file, self.from_clipboard, self.open_camera); self.stack.addWidget(self.empty)
        page = QWidget(); v = QVBoxLayout(page); v.setContentsMargins(0, 0, 0, 0); v.setSpacing(0)
        tb = QWidget(); tb.setObjectName("toolbar"); tb.setAttribute(Qt.WA_StyledBackground, True); th = QHBoxLayout(tb); th.setContentsMargins(10, 6, 10, 6); th.setSpacing(6)
        self.tools = QButtonGroup(self); self.tools.setExclusive(True); self.tool_btns = {}
        for key, txt, tip in (("select", "Seç", "Sembol seç, sürükleyerek kaydır (V)"), ("add", "Nota ekle", "Porteye tıklayarak nota ekle (N)"), ("delete", "Sil", "Tıkladığın sembolü sil (D)")):
            b = QToolButton(); b.setText(txt); b.setCheckable(True); b.setObjectName("tool"); b.setToolTip(tip); b.setAccessibleName(txt)
            b.clicked.connect(lambda _=False, k=key: self.set_tool(k)); self.tools.addButton(b); self.tool_btns[key] = b; th.addWidget(b)
        self.tool_btns["select"].setChecked(True)
        self.add_box = QWidget(); ab = QHBoxLayout(self.add_box); ab.setContentsMargins(8, 0, 0, 0); ab.setSpacing(0)
        ab.addWidget(label("süre ", "hint")); self.add_group = QButtonGroup(self)
        for i, (val, t) in enumerate(Inspector.DURS):
            b = QToolButton(); b.setText(t); b.setCheckable(True); b.setToolTip(ED.dur_name(val)); b.setObjectName("segL" if i == 0 else "segR" if i == len(Inspector.DURS) - 1 else "seg")
            b.clicked.connect(lambda _=False, v_=val: setattr(self.view, "add_dur", v_)); self.add_group.addButton(b); ab.addWidget(b)
            if val == 1.0: b.setChecked(True)
        self.add_box.hide(); th.addWidget(self.add_box)
        th.addStretch()
        self.b_layers = QToolButton(); self.b_layers.setText("Katmanlar"); self.b_layers.setObjectName("quiet"); self.b_layers.setPopupMode(QToolButton.InstantPopup)
        self.b_layers.setToolTip("Sayfa üzerinde hangi işaretlerin görüneceği"); th.addWidget(self.b_layers)
        zo = QToolButton(); zo.setText("−"); zo.setObjectName("quiet"); zo.setToolTip("Uzaklaştır (Ctrl/⌘ −)"); zo.clicked.connect(lambda: self.view.zoom_step(False))
        self.zlab = QLabel("100%"); self.zlab.setFixedWidth(44); self.zlab.setAlignment(Qt.AlignCenter); self.zlab.setObjectName("hint")
        zi = QToolButton(); zi.setText("+"); zi.setObjectName("quiet"); zi.setToolTip("Yakınlaştır (Ctrl/⌘ +)"); zi.clicked.connect(lambda: self.view.zoom_step(True))
        zf = QToolButton(); zf.setText("Sığdır"); zf.setObjectName("quiet"); zf.setToolTip("Sayfayı genişliğe sığdır (Ctrl/⌘ 0)"); zf.clicked.connect(lambda: self.view.fit_width())
        for w_ in (zo, self.zlab, zi, zf): th.addWidget(w_)
        v.addWidget(tb)
        self.banner = Banner(); v.addWidget(self.banner)
        self.view = ScoreView(); v.addWidget(self.view, 1)
        self.view.zoomChanged.connect(lambda k: self.zlab.setText(f"{int(round(k * 100))}%"))
        self.view.selected.connect(lambda eid: self.select(eid, show=False))
        self.view.addRequested.connect(self.add_note); self.view.deleteRequested.connect(lambda eid: self.delete_id(eid))
        self.view.hoverText.connect(lambda t: self.msg.setText(t) if t else None)
        lm = QMenu(self)
        for k, t in ScoreView.LAYERS:
            a = QAction(t, lm); a.setCheckable(True); a.setChecked(True); a.toggled.connect(lambda on, k_=k: self._layer(k_, on)); lm.addAction(a)
        self.b_layers.setMenu(lm)
        foot = QWidget(); foot.setObjectName("footbar"); foot.setAttribute(Qt.WA_StyledBackground, True)
        fv = QVBoxLayout(foot); fv.setContentsMargins(10, 6, 12, 6); fv.setSpacing(4)
        fh = QHBoxLayout(); fh.setSpacing(8); fv.addLayout(fh)          # 1. satır: dinleme denetimleri
        self.b_play = QPushButton("Çal"); self.b_play.setToolTip("Çal / duraklat (Boşluk)"); self.b_play.setFixedWidth(92); self.b_play.clicked.connect(self.toggle_play)
        fh.addWidget(self.b_play)
        self.b_stop = QToolButton(); self.b_stop.setText("Durdur"); self.b_stop.setObjectName("quiet"); self.b_stop.setToolTip("Çalmayı durdur ve başa dön")
        self.b_stop.clicked.connect(self.stop_play); self.b_stop.setEnabled(False); fh.addWidget(self.b_stop)
        self.b_rew = QToolButton(); self.b_rew.setText("Başa al"); self.b_rew.setObjectName("quiet"); self.b_rew.setToolTip("Baştan çal (çalarken de çalışır)")
        self.b_rew.clicked.connect(self.rewind); fh.addWidget(self.b_rew)
        self.ptime = QLabel("0:00 / 0:00"); self.ptime.setObjectName("hint"); self.ptime.setFixedWidth(92); fh.addWidget(self.ptime)
        fh.addWidget(label("Tempo", "hint")); self.bpm = QSpinBox(); self.bpm.setRange(40, 220); self.bpm.setValue(100); self.bpm.setSuffix(" vpd"); self.bpm.setButtonSymbols(QSpinBox.NoButtons); self.bpm.setFixedWidth(74)
        self.bpm.setToolTip("Dakikadaki vuruş (çeyrek nota). Çalarken değişirse ses aynı yerden yeni tempoyla sürer.")
        self.bpm.setAccessibleName("Tempo"); self.bpm.valueChanged.connect(lambda _: self._settings_changed()); fh.addWidget(self.bpm)
        fh.addWidget(label("Enstrüman", "hint"))
        self.instr = QComboBox(); self.instr.setAccessibleName("Enstrüman"); self.instr.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        for k, t_, prg in SND.INSTRUMENTS: self.instr.addItem(t_, k)
        self.instr.setToolTip("Çalma ve kaydedilen WAV/MIDI bu enstrümanla. " + SND.status()["detail"])
        self.instr.currentIndexChanged.connect(lambda _: self._settings_changed()); fh.addWidget(self.instr)
        self.b_hear = QToolButton(); self.b_hear.setText("Dinle"); self.b_hear.setObjectName("quiet")
        self.b_hear.setToolTip("Seçili enstrümanı kısa bir dizi notayla dinlet"); self.b_hear.clicked.connect(self.preview_instrument); fh.addWidget(self.b_hear)
        fh.addStretch()
        fh2 = QHBoxLayout(); fh2.setSpacing(10); fv.addLayout(fh2); fh = fh2   # 2. satır: ölçü şeridi
        fh.addWidget(label("Ölçü", "hint"))
        self.meter = QComboBox(); self.meter.setAccessibleName("Ölçü hanesi"); self.meter.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.meter.addItem("Otomatik", None)
        for m_ in ("2/4", "3/4", "4/4", "5/4", "2/2", "3/8", "6/8", "9/8", "12/8"): self.meter.addItem(m_, m_)
        self.meter.setToolTip("Ölçü hanesi: ölçülerin kaç vuruş olacağı. «Otomatik»: sayfadaki rakamlardan okunur; okunamazsa ölçü "
                              "toplamlarından tahmin edilir. Yanlışsa buradan seç, ölçüler yeniden denetlenir.")
        self.meter.activated.connect(self._meter_changed); fh.addWidget(self.meter)
        self.meter_src = label("", "hint"); fh.addWidget(self.meter_src)
        self.mlab = QLabel(""); self.mlab.setFixedWidth(118); fh.addWidget(self.mlab)
        self.strip = MeasureStrip(); self.strip.clicked.connect(self.goto_measure); fh.addWidget(self.strip, 1)
        v.addWidget(foot)
        self.stack.addWidget(page); self.page = page
        return self.stack

    def _right(self):
        w = QWidget(); w.setObjectName("inspect"); w.setAttribute(Qt.WA_StyledBackground, True); w.setMinimumWidth(320); w.setMaximumWidth(460)
        v = QVBoxLayout(w); v.setContentsMargins(0, 4, 0, 0); v.setSpacing(0)
        self.tabs = QTabWidget(); self.tabs.setDocumentMode(True)
        # İncele
        rv = QWidget(); rv.setObjectName("reviewPage"); rv.setAttribute(Qt.WA_StyledBackground, True); rl = QVBoxLayout(rv); rl.setContentsMargins(0, 0, 0, 0); rl.setSpacing(0)
        self.review = ReviewPanel(); rl.addWidget(self.review, 1)
        self.insp = Inspector(); rl.addWidget(self.insp)
        self.review.showItem.connect(self.show_item); self.review.confirmId.connect(lambda i: self.confirm_id(i, advance=True))
        self.review.deleteId.connect(lambda i: self.delete_id(i, advance=True)); self.review.confirmAll.connect(self.confirm_all)
        self.review.thresholdChanged.connect(self._threshold)
        self.insp.move.connect(lambda k: self._edit_sel(ED.move, k)); self.insp.accidental.connect(lambda a: self._edit_sel(ED.set_accidental, a))
        self.insp.duration.connect(lambda dur: self._edit_sel(ED.set_duration, dur)); self.insp.confirm.connect(lambda: self.cur and self.view.sel and self.confirm_id(self.view.sel))
        self.insp.delete.connect(lambda: self.view.sel and self.delete_id(self.view.sel)); self.insp.close.connect(lambda: self.select(None))
        rsc = QScrollArea(); rsc.setWidgetResizable(True); rsc.setFrameShape(QFrame.NoFrame); rsc.setWidget(rv)
        rsc.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        rv.setMinimumHeight(0); self.review_scroll = rsc
        self.tabs.addTab(rsc, "İncele")
        self.tabs.addTab(self._save_tab(), "Kaydet")
        self.tabs.addTab(self._analysis_tab(), "Analiz")
        v.addWidget(self.tabs)
        self.right = w; return w

    def _save_tab(self):
        sc = QScrollArea(); sc.setWidgetResizable(True); sc.setFrameShape(QFrame.NoFrame)
        w = QWidget(); w.setObjectName("reviewPage"); w.setAttribute(Qt.WA_StyledBackground, True); v = QVBoxLayout(w); v.setContentsMargins(14, 14, 14, 14); v.setSpacing(10)
        v.addWidget(section("Biçimler"))
        self.fmt = {}
        for k, t, d in (("mid", "MIDI", "nota yazılımı ve DAW için; piyanoda sağ/sol el ayrı iz"), ("wav", "Ses (WAV)", "doğrudan dinlemek için; seçili enstrümanla"),
                        ("png", "İşaretli sayfa (PNG)", "okunan sembollerle birlikte görsel"), ("json", "Rapor (JSON)", "ölçüler, güven değerleri, düzeltmeler")):
            cb = QCheckBox(t); cb.setChecked(True); self.fmt[k] = cb; v.addWidget(cb); dl = label(d, "hint"); dl.setContentsMargins(24, -4, 0, 2); v.addWidget(dl)
        v.addSpacing(6); v.addWidget(section("Ses"))
        r0 = QHBoxLayout(); r0.addWidget(label("Enstrüman", "hint"))
        self.instr2 = QComboBox(); self.instr2.setAccessibleName("Kaydedilecek enstrüman")
        for k, t_, prg in SND.INSTRUMENTS: self.instr2.addItem(t_, k)
        self.instr2.currentIndexChanged.connect(lambda i: self.instr.setCurrentIndex(i) if self.instr.currentIndex() != i else None)
        self.instr.currentIndexChanged.connect(lambda i: self.instr2.setCurrentIndex(i) if self.instr2.currentIndex() != i else None)
        r0.addWidget(self.instr2, 1); hb = QToolButton(); hb.setText("Dinle"); hb.setObjectName("quiet"); hb.clicked.connect(self.preview_instrument); r0.addWidget(hb)
        v.addLayout(r0)
        st = SND.status()
        v.addWidget(label(("WAV bu enstrümanın gerçek kaydedilmiş sesiyle üretilir (" + st["detail"] + "). " if st["engine"] != "yapay" else st["detail"] + ". ")
                          + "MIDI dosyasına yalnız enstrüman numarası yazılır; açan program kendi ses bankasıyla çalar. Tempo alttaki çubuktan.", "hint", True))
        v.addSpacing(6); v.addWidget(section("Klasör"))
        self.lbl_dir = label(self.out_dir, None, True); self.lbl_dir.setStyleSheet(f"color:{T.INK_2}"); v.addWidget(self.lbl_dir)
        r = QHBoxLayout(); b = QPushButton("Değiştir…"); b.clicked.connect(self.choose_dir); r.addWidget(b)
        bo = QPushButton("Klasörü aç"); bo.setObjectName("quiet"); bo.clicked.connect(lambda: (os.makedirs(self.out_dir, exist_ok=True), QDesktopServices.openUrl(QUrl.fromLocalFile(self.out_dir))))
        r.addWidget(bo); r.addStretch(); v.addLayout(r)
        self.autosave = QCheckBox("Otomatik izlemede yeni eseri kendiliğinden kaydet"); self.autosave.setChecked(True); v.addWidget(self.autosave)
        v.addSpacing(8)
        self.b_save2 = QPushButton("Bu eseri kaydet"); self.b_save2.setObjectName("primary"); self.b_save2.clicked.connect(self.save_current); v.addWidget(self.b_save2)
        r2 = QHBoxLayout(); b1 = QPushButton("İşaretlileri kaydet"); b1.clicked.connect(lambda: self.save(False)); b2 = QPushButton("Hepsini kaydet"); b2.clicked.connect(lambda: self.save(True))
        r2.addWidget(b1); r2.addWidget(b2); v.addLayout(r2)
        self.save_note = label("", "hint", True); v.addWidget(self.save_note)
        v.addStretch(); sc.setWidget(w); return sc

    def _analysis_tab(self):
        sc = QScrollArea(); sc.setWidgetResizable(True); sc.setFrameShape(QFrame.NoFrame)
        w = QWidget(); w.setObjectName("reviewPage"); w.setAttribute(Qt.WA_StyledBackground, True); v = QVBoxLayout(w); v.setContentsMargins(14, 14, 14, 14); v.setSpacing(10)
        v.addWidget(label("Bu eserin otomatik okuma ölçümleri. Ders raporu ve hata analizi için; düzeltmeler sayılara yansır.", "hint", True))
        # --- YOLO: durum, motor seçimi, güven eşiği, eşik karşılaştırması
        v.addWidget(section("Okuma motoru"))
        self.y_state = label("", None, True); v.addWidget(self.y_state)
        er = QHBoxLayout(); er.addWidget(label("Motor", "hint"))
        self.engine_cb = QComboBox(); self.engine_cb.addItems(["Otomatik (model varsa YOLO)", "YOLO", "Kural tabanlı"])
        self.engine_cb.setAccessibleName("Okuma motoru"); self.engine_cb.currentIndexChanged.connect(self._engine_changed)
        er.addWidget(self.engine_cb, 1); v.addLayout(er)
        cr = QHBoxLayout(); self.yc_lab = label("YOLO güven eşiği", "hint"); cr.addWidget(self.yc_lab)
        from PySide6.QtWidgets import QSlider
        self.yconf = QSlider(Qt.Horizontal); self.yconf.setRange(5, 95); self.yconf.setSingleStep(5); self.yconf.setPageStep(5); self.yconf.setValue(25)
        self.yconf.setAccessibleName("YOLO güven eşiği"); self.yconf.setToolTip("Bu değerin altındaki YOLO tespitleri okumaya alınmaz. Model yeniden çalışmaz; okuma anında yenilenir.")
        self.yconf_v = QLabel("0,25"); self.yconf_v.setFixedWidth(36); self.yconf_v.setFont(T.ui_font(13, QFont.Bold))
        self.yconf.valueChanged.connect(lambda v_: self.yconf_v.setText(f"{v_ / 100:.2f}".replace(".", ",")))
        self.yconf.sliderReleased.connect(self._yconf_apply); self.yconf.valueChanged.connect(lambda _: None if self.yconf.isSliderDown() else self._yconf_timer.start(350))
        self._yconf_timer = QTimer(self); self._yconf_timer.setSingleShot(True); self._yconf_timer.timeout.connect(self._yconf_apply)
        cr.addWidget(self.yconf, 1); cr.addWidget(self.yconf_v); v.addLayout(cr)
        self.b_cmp = QPushButton("Eşikleri karşılaştır"); self.b_cmp.setToolTip("Aynı tespitleri 0,10 / 0,25 / 0,40 / 0,50 / 0,70 eşikleriyle okur")
        self.b_cmp.clicked.connect(self._compare_thresholds); v.addWidget(self.b_cmp)
        self.cmp_tbl = label("", None, True); self.cmp_tbl.setTextFormat(Qt.RichText); v.addWidget(self.cmp_tbl)
        self.ycounts = label("", "hint", True); self.ycounts.setTextFormat(Qt.RichText); v.addWidget(self.ycounts)
        v.addSpacing(6)
        self.an = {}
        def grid(title, rows):
            v.addWidget(section(title)); g = QGridLayout(); g.setHorizontalSpacing(12); g.setVerticalSpacing(4)
            for i, (k, t) in enumerate(rows):
                g.addWidget(label(t), i, 0); val = QLabel("–"); val.setAlignment(Qt.AlignRight); val.setFont(T.ui_font(14, QFont.DemiBold)); g.addWidget(val, i, 1); self.an[k] = val
            g.setColumnStretch(0, 1); v.addLayout(g); v.addSpacing(6)
        grid("Sınıflara göre sayım", (("note", "Nota"), ("chord", "  akor içindeki ek ses"), ("rest", "Sus"), ("bar", "Ölçü çizgisi"), ("acc", "♯ ♭ ♮ işareti"),
                                      ("group", "Kiriş grubu"), ("tie", "Bağ")))
        grid("Güven", (("mean", "Ortalama güven"), ("below", "Eşiğin altında"), ("reviewed", "Elle onaylanan / düzeltilen")))
        grid("Ölçü denetimi", (("meas", "Vuruşu tutan ölçü"), ("beats", "Ölçü başına vuruş")))
        grid("Hız", (("ms", "Analiz süresi"), ("fps", "Saniyedeki sayfa"), ("mode", "Yöntem")))
        v.addStretch(); sc.setWidget(w); return sc

    def _shortcuts(self):
        def sc(keys, fn):
            for k in (keys if isinstance(keys, (list, tuple)) else [keys]):
                s = QShortcut(QKeySequence(k), self); s.activated.connect(fn)
        sc("Ctrl+R", self.scan_clicked); sc("Ctrl+O", self.open_file); sc("Ctrl+Shift+V", self.from_clipboard); sc("Ctrl+K", self.open_camera); sc("Ctrl+S", self.save_current)
        sc("Ctrl+Z", self.undo); sc(["Ctrl+Shift+Z", "Ctrl+Y"], self.redo)
        sc("V", lambda: self.set_tool("select")); sc("N", lambda: self.set_tool("add")); sc("D", lambda: self.set_tool("delete"))
        sc("J", lambda: self._review_step(1)); sc("K", lambda: self._review_step(-1)); sc("G", lambda: self.review.current() and self.show_item(self.review.current()))
        sc(["Delete", "Backspace"], lambda: self.view.sel and self.delete_id(self.view.sel, advance=True))
        sc(["Return", "Enter"], self._enter)
        sc("Escape", lambda: (self.set_tool("select"), self.select(None)))
        sc("Up", lambda: self.view.sel and self._edit_sel(ED.move, 1)); sc("Down", lambda: self.view.sel and self._edit_sel(ED.move, -1))
        sc("Space", self.toggle_play)
        sc(["Ctrl+=", "Ctrl++"], lambda: self.view.zoom_step(True)); sc("Ctrl+-", lambda: self.view.zoom_step(False)); sc("Ctrl+0", lambda: self.view.fit_width())

    # ================================================================ durumlar
    def say(self, t, kind="info"):
        self.log.appendPlainText(time.strftime("%H:%M:%S ") + t)
        col = {"error": T.RED, "ok": T.GREEN}.get(kind, T.MUTED)
        self.msg.setStyleSheet(f"color:{col};padding-left:10px"); self.msg.setText(t)

    def set_busy(self, on, text=""):
        self.busy = on; self.progress.setVisible(on)
        for b in (self.b_scan, self.b_open, self.b_clip, self.b_cam): b.setEnabled(not on)
        self.empty.busy.setText(text if on else "")
        if on: self.say(text)
        QApplication.setOverrideCursor(Qt.BusyCursor) if on else QApplication.restoreOverrideCursor()

    def show_empty(self):
        self.stack.setCurrentIndex(0); self.cur = None
        self.crumb.setText(""); self.b_save.setEnabled(False); self.b_save.setObjectName(""); self.b_scan.setObjectName("primary"); self._repolish(self.b_save, self.b_scan)
        self.review.set_empty_state("Henüz eser yok. Bir nota sayfası taradığında, otomatik okumanın emin olmadığı semboller burada listelenir.")
        self.insp.hide(); self.side_empty.show(); self.side_hint.hide(); self._side_buttons(); self._undo_buttons()
        self.timing.setText("")

    def _repolish(self, *ws):
        for w in ws: w.style().unpolish(w); w.style().polish(w)

    # ================================================================ kaynaklar
    def grab_screen(self, mask_self=False):
        import mss
        with mss.mss() as sct:
            shot = np.array(sct.grab(sct.monitors[0]))[:, :, :3].copy(); mon = sct.monitors[0]
        if mask_self and self.isVisible():
            g = self.frameGeometry(); r = self.devicePixelRatioF()
            x0, y0 = int((g.x() - mon["left"]) * r), int((g.y() - mon["top"]) * r)
            shot[max(0, y0):y0 + int(g.height() * r), max(0, x0):x0 + int(g.width() * r)] = (40, 40, 44)
        return shot

    def scan_clicked(self):
        if self.busy: return
        self.say("Ekran yakalanıyor…"); self.hide(); QApplication.processEvents()
        QTimer.singleShot(350, self._after_hide)

    def _after_hide(self):
        img = None
        try: img = self.capture_fn()
        except Exception as ex:
            self.show(); self.raise_(); self._capture_error(ex); return
        finally: self.show(); self.raise_()
        if img is None or float(np.asarray(img).std()) < 2.0:
            self._capture_error("görüntü boş geldi"); return
        self.process(img, auto=False)

    def _capture_error(self, ex):
        mac = sys.platform == "darwin"
        self.banner.show_msg(("Ekran yakalanamadı. " + ("macOS'te Sistem Ayarları › Gizlilik ve Güvenlik › Ekran Kaydı bölümünde "
                              "NotaOku'yu çalıştıran uygulamaya (Terminal / Python) izin verip programı yeniden başlat." if mac else "")
                              + f" Ayrıntı: {ex}"), "error", "Görsel aç…", self.open_file)
        self.stack.setCurrentIndex(1 if self.pieces else 0)
        if not self.pieces: self.empty.busy.setText(f"<span style='color:{T.RED}'>Ekran yakalanamadı. {'Ekran Kaydı iznini kontrol et.' if mac else ''}</span>")
        self.say(f"Yakalama hatası: {ex}", "error")

    def scan(self, auto=True):
        if self.busy: return
        try: img = self.capture_fn(mask_self=True) if self.capture_fn == self.grab_screen else self.capture_fn()
        except Exception as ex: self.say(f"Yakalama hatası: {ex}", "error"); return
        self.process(img, auto=auto)

    def open_file(self):
        p, _ = QFileDialog.getOpenFileName(self, "Nota görseli", "", "Görüntü (*.png *.jpg *.jpeg *.bmp *.webp)")
        if not p: return
        img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
        if img is None: self.banner.show_msg(f"«{os.path.basename(p)}» açılamadı; dosya bozuk ya da desteklenmeyen biçimde.", "error"); return
        self.process(img, auto=False, source=os.path.basename(p), whole=True)

    def from_clipboard(self):
        im = QGuiApplication.clipboard().image()
        if im.isNull():
            self.banner.show_msg("Panoda görüntü yok. Nota sayfasının ekran görüntüsünü al (macOS: ⌘⇧4 sonra Ctrl tuşu ile panoya; Windows: Win+Shift+S) ve tekrar dene.", "error")
            if self.stack.currentIndex() == 0: self.empty.busy.setText(f"<span style='color:{T.RED}'>Panoda görüntü yok.</span>")
            return
        im = im.convertToFormat(QImage.Format_RGB888); w, h = im.width(), im.height()
        arr = np.frombuffer(im.constBits(), np.uint8).reshape(h, im.bytesPerLine())[:, :w * 3].reshape(h, w, 3)
        self.process(cv2.cvtColor(arr.copy(), cv2.COLOR_RGB2BGR), auto=False, source="pano")

    def open_camera(self):
        """Kamera penceresi: canlı önizleme -> kareyi al -> (isteğe bağlı) sayfayı düzleştir -> oku."""
        if self.busy: return
        from .camera_dialog import CameraDialog
        dlg = CameraDialog(self); dlg.captured.connect(self._camera_frame); dlg.exec()

    def _camera_frame(self, img, rectify, sync=False):
        note = ""
        if rectify:
            from backend.camera import rectify_page
            img2, q = rectify_page(img)
            if q is not None: img, note = img2, " (sayfa kenarları bulundu, düzleştirildi)"
            else: note = " (sayfa kenarları bulunamadı, kare olduğu gibi okundu)"
        self.say("Kamera karesi okunuyor" + note)
        self.process(img, auto=False, sync=sync, source="kamera", whole=True)

    def toggle_watch(self, on):
        if on:
            self.timer.start(self.sp_int.value() * 1000); self.say(f"Otomatik izleme açık: her {self.sp_int.value()} sn'de bir ekran taranıyor.", "ok"); self.scan(auto=True)
        else:
            self.timer.stop(); self.say("Otomatik izleme kapatıldı.")

    # ================================================================ işleme
    def process(self, img, auto, sync=False, source=None, whole=False):
        if self.busy: return
        if not auto: self.set_busy(True, "Nota sayfaları aranıyor ve okunuyor…")
        else: self.busy = True
        job = ScanJob(img, whole); job.failed.connect(lambda m: self._failed(m))
        if sync:
            job.done.connect(lambda p, ms: self.finished(p, ms, auto, source)); job.run(); return
        th = QThread(self); job.moveToThread(th); th.started.connect(job.run)
        job.done.connect(lambda p, ms: self.finished(p, ms, auto, source)); job.done.connect(th.quit); job.failed.connect(th.quit); th.finished.connect(th.deleteLater)
        self.threads.append((th, job)); th.start()

    def _failed(self, m):
        self.set_busy(False); self.banner.show_msg(f"Okuma sırasında hata oluştu: {m}", "error"); self.say(f"Hata: {m}", "error")

    def finished(self, pcs, ms, auto, source=None):
        if not auto: self.set_busy(False)
        else: self.busy = False
        new = []
        for p in pcs:
            if any(same_piece(p["hash"], h) for h in self.known): continue
            self.known.append(p["hash"]); self.counter += 1
            p["name"] = f"Eser {self.counter}" if not source or len(pcs) > 1 else os.path.splitext(source)[0][:28]
            p["saved"] = False; p["hist"] = ED.History(); ED.ensure_ids(p["result"])
            self.pieces.append(p); new.append(p); self.add_item(p)
        if pcs:
            self.say(f"{len(pcs)} nota sayfası bulundu, {len(new)} tanesi yeni · {ms / 1000:.1f} sn", "ok")
            if new and not auto:
                todo = sum(len(ED.review_items(p["result"], self.review.threshold())) for p in new)
                self.banner.show_msg(f"{len(new)} yeni eser eklendi. " + (f"{todo} yere bakman gerekiyor: sağdaki listede «Göster» ile başla (J/K ile gez)." if todo
                                     else "Okuma tamam görünüyor; bakılacak yer yok. Dinleyip kaydedebilirsin."), "ok")
            if not new and not auto: self.banner.show_msg("Ekrandaki sayfalar zaten listede; yeni eser yok.", "ok")
        elif not auto:
            msg = ("Bu görüntüde nota sayfası bulunamadı. Sayfanın tamamı ekranda görünsün ve yeterince büyük olsun "
                   "(porte çizgileri seçilebilmeli; genişlik en az ~1000 piksel).")
            self.banner.show_msg(msg, "error", "Görsel aç…", self.open_file)
            if not self.pieces: self.empty.busy.setText(f"<span style='color:{T.RED}'>{msg}</span>")
            self.say("Nota sayfası bulunamadı.", "error")
        if new:
            self.lst.setCurrentRow(len(self.pieces) - len(new))
        if new and auto and self.autosave.isChecked():
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            for p in new: self.save_one(p, f"{p['name'].replace(' ', '_').lower()}_{stamp}")

    # ================================================================ eser listesi
    def _piece_of(self, item):
        """Liste öğesinin eseri. Öğede yalnız kimlik (int) tutulur: eser sözlüğü Qt'ye verilirse QVariant'a derin kopyalanır
        (sonuçtaki numpy dizileri dahil); hem bellek patlar hem de düzeltmeler kopyaya gider."""
        return self._pmap.get(item.data(Qt.UserRole))

    def add_item(self, p):
        it = QListWidgetItem(thumb(p["img"]), ""); it.setFlags(it.flags() | Qt.ItemIsUserCheckable); it.setCheckState(Qt.Unchecked)
        self._pmap[id(p)] = p; it.setData(Qt.UserRole, id(p)); it.setSizeHint(QSize(10, 70)); self.lst.addItem(it); self.refresh_item(it)
        self.piece_combo.blockSignals(True); self.piece_combo.addItem(p["name"]); self.piece_combo.blockSignals(False)
        self.side_empty.hide(); self.side_hint.show(); self.side_count.setText(str(len(self.pieces)))
        self.piece_combo.setVisible(self.compact in ("medium", "narrow"))

    def refresh_item(self, it):
        p = self._piece_of(it); s = summary(p["result"])
        todo = len(ED.review_items(p["result"], self.review.threshold()))
        state = "kaydedildi" if p.get("saved") and not p.get("dirty") else (f"{todo} yere bakılmalı" if todo else "hazır")
        it.setText(f"{p['name']}\n{s['notes']} nota · {s['measures_ok']}/{s['measures']} ölçü\n{state}")
        it.setForeground(QColor(T.INK))
        it.setToolTip(f"{p['name']} · {s['staves']} porte · {s['notes']} nota · {s['rests']} sus")
        i = self.pieces.index(p) if p in self.pieces else -1
        if 0 <= i < self.piece_combo.count(): self.piece_combo.setItemText(i, f"{p['name']} — {state}")

    def _item_of(self, p):
        for i in range(self.lst.count()):
            if self._piece_of(self.lst.item(i)) is p: return self.lst.item(i)

    def _side_buttons(self):
        n = sum(self.lst.item(i).checkState() == Qt.Checked for i in range(self.lst.count()))
        self.b_merge.setEnabled(n >= 2); self.b_del.setEnabled(n >= 1)
        self.b_merge.setVisible(bool(self.pieces)); self.b_del.setVisible(bool(self.pieces))

    def _combo_pick(self, i):
        if 0 <= i < self.lst.count() and i != self.lst.currentRow(): self.lst.setCurrentRow(i)

    def show_piece(self, row):
        if row < 0 or row >= self.lst.count(): return
        p = self._piece_of(self.lst.item(row)); self.cur = p
        self.stop_play()
        self.stack.setCurrentIndex(1); self.banner.hide() if self.banner.objectName() == "banner" else None
        self.view.threshold = self.review.threshold(); self.view.set_content(p["img"], p["result"])
        self.piece_combo.blockSignals(True); self.piece_combo.setCurrentIndex(row); self.piece_combo.blockSignals(False)
        self.b_scan.setObjectName(""); self.b_save.setObjectName("primary"); self.b_save.setEnabled(True); self._repolish(self.b_scan, self.b_save)
        self.select(None); self.refresh(rebuild=False)
        ms = p["result"].get("ms")
        self.timing.setText(f"Analiz {ms / 1000:.1f} sn" if ms else "")

    # ================================================================ düzeltme
    def refresh(self, rebuild=True):
        p = self.cur
        if not p: return
        R = p["result"]
        if rebuild:
            self.view.threshold = self.review.threshold(); self.view.rebuild()
            if self.view.sel is not None: self.view.select(self.view.sel)
        items = ED.review_items(R, self.review.threshold())
        confs = [e["conf"] for s in R["staves"] for e in s["events"] if e["type"] in ("note", "rest") and not e.get("reviewed")]
        self.review.set_items(items, confs, len(R.get("measures", [])))
        self.strip.set_data(R.get("measures", []), R.get("beats", 4.0))
        s = summary(R); bad = s["measures"] - s["measures_ok"]
        self.mlab.setText(f"<b>{s['measures_ok']}/{s['measures']}</b> ölçü tutuyor" if not bad else f"<b style='color:{T.RED}'>{bad}</b> ölçü tutmuyor")
        src = R.get("beats_source", "tahmin"); mt = R.get("meter")
        self.meter.blockSignals(True)
        i_ = self.meter.findData(mt) if src == "kullanıcı" else 0
        self.meter.setCurrentIndex(max(0, i_))
        self.meter.setItemText(0, f"Otomatik ({mt})" if mt and src != "kullanıcı" else
                               ("Otomatik (" + (R.get("auto_meter") or f"{R.get('auto_beats', R.get('beats', 4)):g} vuruş") + ")" if src == "kullanıcı" else f"Otomatik ({R.get('beats', 4):g} vuruş)"))
        self.meter.blockSignals(False)
        self.meter_src.setText({"ölçü hanesi": "sayfadan okundu", "kullanıcı": "elle seçildi", "tahmin": "okunamadı, tahmin"}.get(src, "okunan hane ölçülerle çelişti, tahmin"))
        self.meter_src.setToolTip("Sayfadaki ölçü hanesi rakamlarından okunan: " + (R.get("meter_read") or R.get("auto_meter") or "yok"))
        self.crumb.setText(f"›  {p['name']}" + ("  · kaydedilmedi" if p.get("dirty") else "  · kaydedildi" if p.get("saved") else ""))
        it = self._item_of(p)
        if it: self.refresh_item(it)
        self._update_time(); self._analysis(); self._undo_buttons()
        e = ED.find(R, self.view.sel) if self.view.sel is not None else None
        self.insp.show_event(e, R) if e else self.insp.hide()

    def _apply(self, fn, *args):
        p = self.cur
        if not p: return None
        p["hist"].push(p["result"]); out = fn(p["result"], *args); p["dirty"] = True
        return out

    def select(self, eid, show=False):
        self.view.select(eid, show=show)
        e = ED.find(self.cur["result"], eid) if (self.cur and eid is not None) else None
        if e: self.insp.show_event(e, self.cur["result"]); self.tabs.setCurrentIndex(0)
        else: self.insp.hide()

    def show_item(self, item):
        if item["kind"] == "symbol": self.select(item["id"], show=True)
        else:
            self.select(None); self.view.reveal_measure(dict(staff=item["staff"], start_x=item["x"], end_x=item.get("x1")))
            self.say(f"Ölçü {item['measure']}: {'eksik sembol var — Nota ekle (N) ile tamamla' if item['status'] in ('short', 'empty') else 'fazla sembol var — yanlış olanı sil'}")
        for i in range(self.review.lst.count()):
            if self.review.lst.item(i).data(Qt.UserRole) is item: self.review.lst.setCurrentRow(i)

    def _next_symbol_after(self, eid):
        items = [i for i in self.review.items if i["kind"] == "symbol"]
        ids = [i["id"] for i in items]
        if eid in ids:
            k = ids.index(eid)
            return items[k + 1] if k + 1 < len(items) else (items[k - 1] if k > 0 else None)
        return None

    def confirm_id(self, eid, advance=False):
        nxt = self._next_symbol_after(eid) if advance else None
        e = self._apply(ED.confirm, eid)
        if e: self.say(f"Onaylandı: {ED.solfej(e.get('name', 'sus'))}", "ok")
        self.refresh()
        if nxt: self.show_item(next((i for i in self.review.items if i.get("id") == nxt["id"]), nxt))
        elif advance: self.select(eid)

    def delete_id(self, eid, advance=False):
        nxt = self._next_symbol_after(eid) if advance else None
        e = self._apply(ED.delete, eid)
        if e: self.say(f"Silindi: {ED.solfej(e.get('name', 'sus')) if e['type'] == 'note' else 'sus'} · geri almak için Ctrl/⌘+Z", "ok")
        self.view.sel = None; self.refresh(); self.insp.hide()
        if nxt: self.show_item(next((i for i in self.review.items if i.get("id") == nxt["id"]), nxt))

    def confirm_all(self):
        p = self.cur
        if not p: return
        ids = [i["id"] for i in ED.review_items(p["result"], self.review.threshold()) if i["kind"] == "symbol"]
        if not ids: return
        p["hist"].push(p["result"])
        for i in ids:
            e = ED.find(p["result"], i); e.setdefault("conf_auto", e["conf"]); e["conf"] = 1.0; e["reviewed"] = True
        ED.recompute(p["result"]); p["dirty"] = True; self.refresh(); self.say(f"{len(ids)} sembol onaylandı.", "ok")

    def _edit_sel(self, fn, arg):
        eid = self.view.sel
        if eid is None or not self.cur: return
        e = ED.find(self.cur["result"], eid)
        if e is None: return
        if fn in (ED.move, ED.set_accidental) and e["type"] != "note": return
        self._apply(fn, eid, arg); self.refresh()
        e = ED.find(self.cur["result"], eid)
        if e is not None and e["type"] == "note": self._beep(e)

    def add_note(self, si, x, y):
        e = self._apply(ED.add_note, si, x, y, self.view.add_dur)
        self.refresh(); self.view.select(e["id"]); self.insp.show_event(e, self.cur["result"])
        self.say(f"Eklendi: {ED.solfej(e['name'])} ({ED.dur_name(e['dur'])}), {si + 1}. porte", "ok"); self._beep(e)

    def _enter(self):
        if self.view.sel is not None: self.confirm_id(self.view.sel, advance=True)
        elif self.review.current(): self.show_item(self.review.current())

    def _review_step(self, k):
        it = self.review.step(k)
        if it: self.show_item(it)

    def undo(self):
        p = self.cur
        if p and p["hist"].undo_(p["result"]): p["dirty"] = True; self.view.sel = None; self.refresh(); self.say("Geri alındı.")
    def redo(self):
        p = self.cur
        if p and p["hist"].redo_(p["result"]): p["dirty"] = True; self.view.sel = None; self.refresh(); self.say("Yinelendi.")
    def _undo_buttons(self):
        p = self.cur
        self.b_undo.setEnabled(bool(p and p["hist"].undo)); self.b_redo.setEnabled(bool(p and p["hist"].redo))

    def set_tool(self, k):
        self.tool_btns[k].setChecked(True); self.view.set_tool(k); self.add_box.setVisible(k == "add")
        self.say({"select": "Seç: sembole tıkla; boş yerde sürükleyerek sayfayı kaydır.",
                  "add": "Nota ekle: porte üzerinde perdeye tıkla. Süreyi araç çubuğundan seç.",
                  "delete": "Sil: kaldırmak istediğin sembole tıkla. Geri almak için Ctrl/⌘+Z."}[k])

    def _layer(self, k, on):
        self.view.layers[k] = on; self.view.rebuild()

    def _threshold(self, t):
        self.view.threshold = t; self.refresh()
        for i in range(self.lst.count()): self.refresh_item(self.lst.item(i))

    def _meter_changed(self, i):
        p = self.cur
        if not p: return
        ED.set_meter(p["result"], self.meter.itemData(i)); p["dirty"] = True
        self.view.rebuild(); self.refresh(rebuild=False); self._update_time()
        s = summary(p["result"]); self.say(f"Ölçü: {p['result'].get('meter') or 'otomatik'} · {s['measures_ok']}/{s['measures']} ölçü tutuyor", "ok")

    def goto_measure(self, m):
        self.view.reveal_measure(m)
        self.play_from_measure(m)

    def _analysis(self):
        p = self.cur; R = p["result"]
        ev = [e for s in R["staves"] for e in s["events"]]
        notes = [e for e in ev if e["type"] == "note"]
        A = self.an
        A["note"].setText(str(len(notes))); A["chord"].setText(str(sum(1 for e in notes if e.get("chord"))))
        A["rest"].setText(str(sum(1 for e in ev if e["type"] == "rest"))); A["bar"].setText(str(sum(1 for e in ev if e["type"] == "bar")))
        A["acc"].setText(str(sum(len(s.get("accidentals", [])) for s in R["staves"])))
        A["group"].setText(str(sum(len({e.get("group") for e in s["events"] if e.get("group")}) for s in R["staves"])))
        A["tie"].setText(str(sum(1 for e in notes if e.get("tie"))))
        auto = [e.get("conf_auto", e["conf"]) for e in notes if not e.get("added")]
        A["mean"].setText(f"%{int(round(100 * sum(auto) / len(auto)))}" if auto else "–")
        A["below"].setText(f"{sum(c < self.review.threshold() for c in auto)} / {len(auto)}")
        A["reviewed"].setText(str(sum(1 for e in ev if e.get("reviewed") or e.get("edited") or e.get("added"))))
        s = summary(R); A["meas"].setText(f"{s['measures_ok']} / {s['measures']}"); A["beats"].setText(f"{R.get('beats', 4):g}")
        ms = R.get("ms"); A["ms"].setText(f"{ms:.0f} ms" if ms else "–"); A["fps"].setText(f"{1000 / ms:.2f}" if ms else "–")
        A["mode"].setText("YOLO + geometri" if R.get("engine") == "yolo" else "kural tabanlı")
        self._yolo_info(R)

    # ================================================================ YOLO
    STATE_TXT = {"etkin": "etkin", "model_yok": "model bekliyor (models/omr.pt yok)", "kutuphane_yok": "kütüphane yok (pip install ultralytics)",
                 "hata": "hata", "kapali": "kapalı (kural tabanlı seçildi)"}

    def _yolo_info(self, R):
        y = R.get("yolo") or {}; st = y.get("state", "model_yok"); used = R.get("engine") == "yolo"
        col = T.GREEN if used else T.RED if st in ("hata",) else T.MUTED
        txt = (f"<b style='color:{col}'>{'YOLO kullanıldı' if used else 'Kural tabanlı motor kullanıldı'}</b><br>"
               f"YOLO durumu: {self.STATE_TXT.get(st, st)}" + (f" · {y.get('detail')}" if y.get("detail") and st != "etkin" else "")
               + (f"<br>Model: {y.get('weights')} · eşik {y.get('conf', 0):.2f} · {y.get('n', 0)} tespit · {y.get('tiles', 0)} karo · {y.get('ms', 0):.0f} ms" if used else ""))
        self.y_state.setText(txt)
        self.engine_lab.setText(("Motor: YOLO · eşik %.2f" % y.get("conf", 0)) if used else ("Motor: kural tabanlı" + (" (YOLO modeli yok)" if st == "model_yok" else "")))
        for w in (self.yconf, self.yc_lab, self.yconf_v, self.b_cmp): w.setEnabled(used)
        if used:
            self.yconf.blockSignals(True); self.yconf.setValue(int(round(y.get("conf", 0.25) * 100))); self.yconf.blockSignals(False)
            self.yconf_v.setText(f"{y.get('conf', 0.25):.2f}".replace(".", ","))
            cc = y.get("counts") or {}
            self.ycounts.setText("YOLO sınıf sayımı (eşik üstü): " + ", ".join(f"{k} {v}" for k, v in sorted(cc.items(), key=lambda kv: -kv[1])))
        else:
            self.ycounts.setText(""); self.cmp_tbl.setText("")

    def _replace_result(self, new, msg):
        p = self.cur
        if not p: return
        p["hist"].push(p["result"]); p["result"] = new; p["dirty"] = True
        self.view.result = new; self.view.sel = None; self.refresh(); self.say(msg, "ok")

    def _yconf_apply(self):
        p = self.cur
        if not p or not p["result"].get("_ctx") or p["result"].get("engine") != "yolo": return
        c = self.yconf.value() / 100
        if abs(c - p["result"]["yolo"].get("conf", 0)) < 1e-6: return
        from backend.detect import rethreshold
        new = rethreshold(p["result"], c); new["ms"] = p["result"].get("ms")
        self._replace_result(new, f"YOLO eşiği {c:.2f}: {new['yolo']['n']} tespit ile yeniden okundu (geri almak için Ctrl/⌘+Z).")

    def _compare_thresholds(self):
        p = self.cur
        if not p or p["result"].get("engine") != "yolo": return
        from backend.detect import rethreshold
        QApplication.setOverrideCursor(Qt.BusyCursor)
        try:
            rows = []
            for c in (0.10, 0.25, 0.40, 0.50, 0.70):
                r = rethreshold(p["result"], c); sm = summary(r)
                rows.append((c, r["yolo"]["n"], sm["notes"], sm["rests"], sm["measures_ok"], sm["measures"]))
        finally: QApplication.restoreOverrideCursor()
        cur = p["result"]["yolo"]["conf"]
        h = "<table cellspacing='0' cellpadding='3'><tr><th align='left'>eşik</th><th>tespit</th><th>nota</th><th>sus</th><th>tutan ölçü</th></tr>"
        for c, n, no, re_, mo, mt in rows:
            b = "font-weight:700" if abs(c - cur) < 1e-6 else ""
            h += f"<tr style='{b}'><td>{c:.2f}</td><td align='right'>{n}</td><td align='right'>{no}</td><td align='right'>{re_}</td><td align='right'>{mo}/{mt}</td></tr>"
        self.cmp_tbl.setText(h + "</table><span style='color:%s'>Doğruluk için referans gerekir; bu tablo yalnız sayıları ve ölçü denetimini karşılaştırır.</span>" % T.MUTED)

    def _engine_changed(self, i):
        from backend import detect as DT
        DT.DEFAULTS["engine"] = ("auto", "yolo", "klasik")[i]
        p = self.cur
        if not p: return
        self.set_busy(True, "Seçilen motorla yeniden okunuyor…"); QApplication.processEvents()
        try:
            t0 = time.perf_counter(); new = DT.analyze_image(p["img"], keep_ctx=True, yolo_conf=self.yconf.value() / 100)
            new["ms"] = round((time.perf_counter() - t0) * 1000, 1)
        finally: self.set_busy(False)
        ED.ensure_ids(new); p["hist"] = ED.History(); p["result"] = new; p["dirty"] = True
        self.view.set_content(p["img"], new, keep_view=True); self.refresh(rebuild=False)
        if DT.DEFAULTS["engine"] == "yolo" and new.get("engine") != "yolo":
            self.banner.show_msg("YOLO seçildi ama kullanılamıyor: " + self.STATE_TXT.get(new["yolo"]["state"], "") + ". Okuma kural tabanlı motorla yapıldı.", "error")
        else:
            self.say(f"Yeniden okundu: {'YOLO' if new.get('engine') == 'yolo' else 'kural tabanlı'} motor.", "ok")

    # ================================================================ birleştir / çıkar
    def checked(self):
        return [self._piece_of(self.lst.item(i)) for i in range(self.lst.count()) if self.lst.item(i).checkState() == Qt.Checked]

    def delete_checked(self):
        for i in reversed(range(self.lst.count())):
            if self.lst.item(i).checkState() == Qt.Checked:
                p = self._piece_of(self.lst.item(i)); k = self.pieces.index(p)
                self.pieces.remove(p); self.lst.takeItem(i); self.piece_combo.removeItem(k)
        self.side_count.setText(str(len(self.pieces)) if self.pieces else "")
        if not self.pieces: self.side_empty.show(); self.side_hint.hide(); self.show_empty()
        self._side_buttons()

    def merge_checked(self):
        sel = [(i, self._piece_of(self.lst.item(i))) for i in range(self.lst.count()) if self.lst.item(i).checkState() == Qt.Checked]
        if len(sel) < 2: return
        from backend.detect import analyze_image
        sel.sort(key=lambda t: (t[1]["bbox"][1]))
        w = max(p["img"].shape[1] for _, p in sel)
        stack = np.vstack([cv2.copyMakeBorder(p["img"], 0, 0, 0, w - p["img"].shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for _, p in sel])
        self.set_busy(True, "Eserler birleştiriliyor…"); QApplication.processEvents()
        try:
            t0 = time.perf_counter(); res = analyze_image(stack, keep_ctx=True); res["ms"] = round((time.perf_counter() - t0) * 1000, 1)
        finally: self.set_busy(False)
        name = " + ".join(p["name"] for _, p in sel)[:40]
        for i in sorted([i for i, _ in sel], reverse=True):
            p = self._piece_of(self.lst.item(i)); k = self.pieces.index(p); self.pieces.remove(p); self.lst.takeItem(i); self.piece_combo.removeItem(k)
        p = dict(bbox=sel[0][1]["bbox"], img=stack, result=res, hash=dhash(stack), name=name, saved=False, hist=ED.History())
        self.pieces.append(p); self.add_item(p); self.lst.setCurrentRow(self.lst.count() - 1); self.say("Eserler tek eserde birleştirildi.", "ok")

    # ================================================================ kaydet
    def choose_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Kayıt klasörü", self.out_dir)
        if d: self.out_dir = d; self.lbl_dir.setText(d)

    def save_one(self, p, name):
        fm = tuple(k for k, cb in self.fmt.items() if cb.isChecked())
        if not fm: self.banner.show_msg("Kaydetmek için en az bir biçim seç (Kaydet sekmesi).", "error"); self.tabs.setCurrentIndex(1); return []
        try:
            files = save_piece(p["img"], p["result"], self.out_dir, name, fm, self.bpm.value(), self.instrument())
        except Exception as ex:
            self.banner.show_msg(f"Kaydedilemedi: {ex}. Klasöre yazma izni olduğundan emin ol.", "error", "Klasör seç…", self.choose_dir); self.say(f"Kayıt hatası: {ex}", "error"); return []
        p["saved"] = True; p["dirty"] = False
        self.save_note.setText(f"Son kayıt: {name} ({', '.join(os.path.splitext(f)[1][1:] for f in files)})")
        self.say(f"Kaydedildi: {name} → {self.out_dir}", "ok")
        it = self._item_of(p)
        if it: self.refresh_item(it)
        if p is self.cur: self.refresh(rebuild=False)
        return files

    def save_current(self):
        if not self.cur: return
        p = self.cur; stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        files = self.save_one(p, f"{p['name'].replace(' ', '_').lower()}_{stamp}")
        if files: self.banner.show_msg(f"«{p['name']}» kaydedildi: {len(files)} dosya, {self.out_dir}", "ok", "Klasörü aç",
                                       lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(self.out_dir)))

    def save(self, everything):
        ps = list(self.pieces) if everything else self.checked()
        if not ps: self.banner.show_msg("Kaydedilecek eser yok. Soldaki listede kutucukla işaretle ya da «Hepsini kaydet»i kullan.", "error"); return
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S"); n = 0
        for p in ps: n += bool(self.save_one(p, f"{p['name'].replace(' ', '_').lower()}_{stamp}"))
        if n: self.banner.show_msg(f"{n} eser kaydedildi → {self.out_dir}", "ok")

    # ================================================================ dinle
    # Zamanlama: WAV, Timeline'ın vuruş listesinden üretilir (başta sessizlik yok). Görüntüdeki vurgulama, ayrı bir saatle
    # değil, ses oynatıcısının gerçek konumuyla (QMediaPlayer.position, ms) seçilir. Oynatıcı konumu kaba aralıklarla
    # güncelleyebildiği için iki güncelleme arası, son bildirilen konumdan bu yana geçen süreyle doldurulur.
    def instrument(self):
        return self.instr.currentData() or "piyano"

    def _update_time(self):
        if not self.cur: return
        sec = total_beats(sequence(self.cur["result"])) * 60 / self.bpm.value()
        self.total_sec = sec
        if not self._playing_or_paused(): self.ptime.setText(f"0:00 / {int(sec // 60)}:{int(sec % 60):02d}")

    def _playing_or_paused(self):
        if not self.player: return False
        from PySide6.QtMultimedia import QMediaPlayer
        return self.player.playbackState() != QMediaPlayer.StoppedState

    def _ensure_player(self):
        if self.player: return True
        try:
            from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput
        except Exception:
            return False
        self.player = QMediaPlayer(self); self.audio_out = QAudioOutput(self); self.audio_out.setVolume(0.9)
        self.player.setAudioOutput(self.audio_out)
        self.player.positionChanged.connect(self._pos_changed)
        self.player.playbackStateChanged.connect(self._state_changed)
        self.player.mediaStatusChanged.connect(self._media_status)
        self.player.errorOccurred.connect(lambda *_: self.banner.show_msg("Ses çalınamadı: " + self.player.errorString(), "error"))
        return True

    def _render_current(self):
        """Şu anki eser, tempo ve enstrümanla WAV üretir; Timeline aynı sıradan kurulur."""
        p = self.cur; R = p["result"]; seq = sequence(R)
        self.timeline = Timeline(R, self.bpm.value(), seq)
        path = os.path.join(self.tmp, f"cal_{int(time.time() * 1000)}.wav")
        QApplication.setOverrideCursor(Qt.BusyCursor)
        try: write_wav(R, path, self.bpm.value(), self.instrument(), seq=seq)
        finally: QApplication.restoreOverrideCursor()
        return path

    def toggle_play(self):
        if not self.cur: return
        if self._ensure_player():
            from PySide6.QtMultimedia import QMediaPlayer
            st = self.player.playbackState()
            if st == QMediaPlayer.PlayingState: self.player.pause(); return
            if st == QMediaPlayer.PausedState: self.player.play(); return
        self.play_current()

    def play_current(self, start_beat=0.0):
        p = self.cur
        if not p: return
        if not self._ensure_player():
            path = os.path.join(self.tmp, f"cal_{int(time.time() * 1000)}.wav"); write_wav(p["result"], path, self.bpm.value(), self.instrument())
            QDesktopServices.openUrl(QUrl.fromLocalFile(path))
            self.banner.show_msg("Uygulama içi çalma için ses modülü kurulu değil (pip install PySide6). Ses dosyası sistem oynatıcısında açıldı.", "error")
            return
        path = self._render_current()
        self.player.stop(); self.player.setSource(QUrl.fromLocalFile(path))
        start_ms = int(self.timeline.ms_at(start_beat)) if start_beat else 0
        # setSource eşzamansız yüklenir; yüklenmeden verilen konum yok sayılır. Konum, ortam yüklenince verilir (_media_status).
        self._pending_seek = start_ms or None
        self._anchor = (start_ms, 0); self.play_clock.start()
        self.player.play(); self.play_timer.start()
        self.say(f"{p['name']} çalınıyor · {SND.LABEL.get(self.instrument())} · {self.bpm.value()} vpd")

    def _media_status(self, st):
        from PySide6.QtMultimedia import QMediaPlayer
        if getattr(self, "_pending_seek", None) and st in (QMediaPlayer.LoadedMedia, QMediaPlayer.BufferedMedia):
            ms = self._pending_seek; self._pending_seek = None
            self.player.setPosition(ms); self._anchor = (ms, self.play_clock.elapsed())

    def _pos_changed(self, ms):
        self._anchor = (ms, self.play_clock.elapsed())

    def _state_changed(self, st):
        from PySide6.QtMultimedia import QMediaPlayer
        playing = st == QMediaPlayer.PlayingState; paused = st == QMediaPlayer.PausedState
        self.b_play.setText("Duraklat" if playing else "Devam et" if paused else "Çal")
        self.b_stop.setEnabled(playing or paused)
        if playing:
            self._anchor = (self.player.position(), self.play_clock.elapsed()); self.play_timer.start()
        else:
            self.play_timer.stop(); self._play_tick(force=True)
        if st == QMediaPlayer.StoppedState:
            self.view.set_playing([]); self._update_time()

    def position_ms(self):
        """Oynatıcının şu anki konumu: son bildirilen konum + o andan beri geçen süre (yalnız çalarken)."""
        if not self.player: return 0
        from PySide6.QtMultimedia import QMediaPlayer
        pos, at = self._anchor
        if self.player.playbackState() == QMediaPlayer.PlayingState:
            pos += min(self.play_clock.elapsed() - at, 250)       # en çok 250 ms ileri tahmin; sonra oynatıcıyı bekle
        return pos

    def _play_tick(self, force=False):
        if not self.timeline or not self.player: return
        ms = self.position_ms()
        self.view.set_playing(self.timeline.active(ms))
        t = ms / 1000
        self.ptime.setText(f"{int(t // 60)}:{int(t % 60):02d} / {int(self.timeline.seconds // 60)}:{int(self.timeline.seconds % 60):02d}")
        if ms > self.timeline.ms_at(self.timeline.beats) + 300: self.stop_play()

    def stop_play(self):
        if self.player: self.player.stop()
        self.play_timer.stop(); self.view.set_playing([]); self.b_play.setText("Çal"); self.b_stop.setEnabled(False); self._update_time()

    def rewind(self):
        if self.player and self._playing_or_paused():
            self.player.setPosition(0); self._anchor = (0, self.play_clock.elapsed()); self._play_tick(force=True)
        else:
            self.play_current()

    def _settings_changed(self):
        """Tempo veya enstrüman değişti: çalıyorsa aynı vuruştan yeni ayarla sürdür (ses ve görüntü birlikte)."""
        self._update_time()
        if not (self.player and self._playing_or_paused() and self.timeline): return
        from PySide6.QtMultimedia import QMediaPlayer
        was_paused = self.player.playbackState() == QMediaPlayer.PausedState
        beat = self.timeline.beat_at(self.position_ms())
        self.play_current(start_beat=beat)
        if was_paused: self.player.pause()

    def play_from_measure(self, m):
        """Ölçü şeridinden tıklanınca: çalıyorsa o ölçüye atla."""
        if not (self.player and self._playing_or_paused() and self.timeline): return False
        ids = [e["id"] for e in self.cur["result"]["staves"][m["staff"]]["events"]
               if "id" in e and e["type"] in ("note", "rest") and m["start_x"] is not None and m["start_x"] <= e["x"] <= (m.get("end_x") or 1e9)]
        b = self.timeline.first_beat_of(ids)
        if b is None: return False
        ms = int(self.timeline.ms_at(b)); self.player.setPosition(ms); self._anchor = (ms, self.play_clock.elapsed()); self._play_tick(force=True)
        return True

    def preview_instrument(self):
        """Seçili enstrümanı kısa bir C majör arpejle dinlet (eserden bağımsız)."""
        if not self._ensure_player(): return
        seq = [dict(s=i * 0.5, dur=0.5 if i < 4 else 2.0, midis=[m] if i < 4 else [60, 64, 67, 72], hand="R", legato=i >= 4)
               for i, m in enumerate((60, 64, 67, 72, 0))]
        from backend.sound import render, write_wav as ww
        buf, sr = render(seq, 120, self.instrument(), tail=1.0)
        path = os.path.join(self.tmp, f"dinle_{self.instrument()}.wav"); ww(buf, sr, path)
        from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput
        if not self.blip_player:
            self.blip_player = QMediaPlayer(self); self.blip_out = QAudioOutput(self); self.blip_out.setVolume(0.8); self.blip_player.setAudioOutput(self.blip_out)
        self.blip_player.stop(); self.blip_player.setSource(QUrl.fromLocalFile(path)); self.blip_player.play()
        self.say(f"Önizleme: {SND.LABEL.get(self.instrument())} · {SND.status()['detail']}")

    def _beep(self, e):
        """Düzeltilen notayı kısaca, seçili enstrümanla duyur (perde doğru mu kulakla da kontrol)."""
        try:
            if not self._ensure_player(): return
            from backend.sound import render, write_wav as ww
            from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput
            path = os.path.join(self.tmp, f"nota_{self.instrument()}_{e['midi']}.wav")
            if not os.path.exists(path):
                buf, sr = render([dict(s=0.0, dur=0.6, midis=[e["midi"]], hand="R", legato=True)], 100, self.instrument(), tail=0.6); ww(buf, sr, path)
            if not self.blip_player:
                self.blip_player = QMediaPlayer(self); self.blip_out = QAudioOutput(self); self.blip_out.setVolume(0.6); self.blip_player.setAudioOutput(self.blip_out)
            self.blip_player.stop(); self.blip_player.setSource(QUrl.fromLocalFile(path)); self.blip_player.play()
        except Exception:
            pass

    # ================================================================ dar pencere
    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        w = self.width(); mode = "narrow" if w < 900 else "medium" if w < 1200 else "wide"
        if mode == self.compact: return
        self.compact = mode
        self.side.setVisible(mode == "wide"); self.piece_combo.setVisible(mode != "wide" and self.piece_combo.count() > 0)
        self.review.lead.setVisible(mode != "narrow")
        self.split.setOrientation(Qt.Vertical if mode == "narrow" else Qt.Horizontal)
        self.right.setMaximumWidth(16777215 if mode == "narrow" else 460)
        self.sp_int.setVisible(mode != "narrow"); self.crumb.setVisible(mode == "wide")
        self.b_open.setText("Aç…" if mode == "narrow" else "Görsel aç…"); self.b_clip.setVisible(mode != "narrow")
        self.b_undo.setVisible(mode != "narrow"); self.b_redo.setVisible(mode != "narrow")
        if mode == "narrow": self.split.setSizes([0, int(self.height() * 0.45), int(self.height() * 0.55)])
        elif mode == "medium": self.split.setSizes([0, w - 350, 350])
        else: self.split.setSizes([270, w - 270 - 370, 370])


def run():
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    app = QApplication(sys.argv); app.setApplicationName("NotaOku")
    T.load_fonts(); app.setFont(T.ui_font(14)); app.setPalette(T.palette()); app.setStyleSheet(T.QSS)
    w = MainWindow(); w.show(); sys.exit(app.exec())
