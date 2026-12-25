"""Sağ sütun ve alt şerit bileşenleri: inceleme listesi, seçili sembol, güven dağılımı, ölçü şeridi."""
from PySide6.QtCore import Qt, Signal, QRectF, QSize
from PySide6.QtGui import QPainter, QColor, QPen, QFont, QBrush
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QToolButton, QListWidget, QListWidgetItem, QSlider,
                               QFrame, QSizePolicy, QButtonGroup, QPushButton, QGridLayout)

from backend import editing as ED
from . import theme as T


def label(text="", obj=None, wrap=False):
    l = QLabel(text)
    if obj: l.setObjectName(obj)
    l.setWordWrap(wrap); return l


def section(text):
    return label(text.upper(), "sectionTitle")


# ---------------------------------------------------------------- güven dağılımı
class ConfidenceHistogram(QWidget):
    """Sembollerin güven dağılımı (10 dilim) ve eşik çizgisi. Eşiğin solundakiler inceleme listesine düşer."""
    def __init__(self):
        super().__init__(); self.values = []; self.threshold = 0.6
        self.setMinimumHeight(46); self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setAccessibleName("Güven dağılımı")

    def set_data(self, values, threshold):
        self.values = values; self.threshold = threshold
        below = sum(v < threshold for v in values)
        self.setToolTip(f"{len(values)} sembol · {below} tanesi %{int(threshold * 100)} eşiğinin altında")
        self.update()

    def sizeHint(self): return QSize(240, 46)

    def paintEvent(self, ev):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height() - 12
        bins = [0] * 10
        for v in self.values: bins[min(9, int(v * 10))] += 1
        mx = max(bins) or 1; bw = w / 10
        for i, c in enumerate(bins):
            bh = 0 if c == 0 else max(2, (h - 2) * c / mx)
            below = (i + 1) / 10 <= self.threshold + 1e-6
            p.fillRect(QRectF(i * bw + 1, h - bh, bw - 2, bh), QColor(T.RED if below and c else T.BAR_IDLE))
        x = self.threshold * w
        p.setPen(QPen(QColor(T.INK), 1.5)); p.drawLine(int(x), 0, int(x), h + 2)
        p.setPen(QColor(T.MUTED)); p.setFont(T.ui_font(11))
        p.drawText(0, h + 12, "%0"); p.drawText(w - 26, h + 12, "%100")
        p.end()


# ---------------------------------------------------------------- inceleme listesi
class ReviewRow(QWidget):
    """İki satır: üstte güven ve sembol, altta yeri ve eylemler (Göster · Onayla · Sil)."""
    show_ = Signal(object); confirm = Signal(int); delete = Signal(int)

    def __init__(self, item, result):
        super().__init__(); self.item = item
        v = QVBoxLayout(self); v.setContentsMargins(6, 6, 4, 6); v.setSpacing(2)
        l1 = QHBoxLayout(); l1.setSpacing(8); l2 = QHBoxLayout(); l2.setSpacing(6)
        lead = QLabel(); lead.setFixedWidth(40); lead.setStyleSheet(f"color:{T.RED};font-weight:700;font-size:15px")
        title = QLabel(); title.setStyleSheet("font-weight:600;font-size:14px")
        sub = label("", "hint")
        l1.addWidget(lead); l1.addWidget(title, 1); l1.addWidget(sub)
        l2.addSpacing(48); l2.addStretch(1)
        def btn(t, obj, tip, fn):
            b = QToolButton(); b.setText(t); b.setObjectName(obj); b.setToolTip(tip); b.clicked.connect(fn); l2.addWidget(b); return b
        if item["kind"] == "symbol":
            e = item["event"]
            lead.setText(f"%{int(round(item['conf'] * 100))}")
            lead.setToolTip("Otomatik güven: baş şekli × perdenin netliği × ölçü tutarlılığı")
            what = ED.solfej(e["name"]) if e["type"] == "note" else "Sus"
            title.setText(f"{what}  <span style='color:{T.MUTED};font-weight:400'>{ED.dur_name(e['dur'])}</span>")
            sub.setText(f"ölçü {item['measure'] or '–'}"); sub.setToolTip(f"Ölçü {item['measure']} · {e['staff'] + 1}. porte")
            for b in (btn("Göster", "rowbtn", "Sayfada vurgula ve oraya git (G)", lambda: self.show_.emit(self.item)),
                      btn("Onayla", "rowbtn", "Doğru okunmuş; listeden çıkar (Enter)", lambda: self.confirm.emit(e["id"])),
                      btn("Sil", "rowbtnDanger", "Yanlış algılama; sayfadan sil (Delete)", lambda: self.delete.emit(e["id"]))):
                b.setAccessibleName(f"{b.text()}: {what}, ölçü {item['measure']}")
        else:
            lead.setText("ölçü"); lead.setStyleSheet(f"color:{T.RED};font-weight:700;font-size:12px")
            if item["status"] == "empty": msg = "hiçbir sembol okunmadı"
            else:
                diff = item["total"] - item["beats"]
                msg = f"{item['total']:g} / {item['beats']:g} vuruş, {abs(diff):g} {'fazla' if diff > 0 else 'eksik'}"
            title.setText(f"Ölçü {item['measure']}  <span style='color:{T.MUTED};font-weight:400'>{msg}</span>")
            sub.setText(f"{item['staff'] + 1}. porte")
            tip = label("eksik notayı N ile ekle" if item["status"] in ("short", "empty") else "fazla sembolü sil", "hint"); l2.insertWidget(1, tip)
            btn("Göster", "rowbtn", "Ölçüye git ve vurgula", lambda: self.show_.emit(self.item))
        v.addLayout(l1); v.addLayout(l2)


class ReviewPanel(QWidget):
    showItem = Signal(object); confirmId = Signal(int); deleteId = Signal(int); confirmAll = Signal(); thresholdChanged = Signal(float)

    def __init__(self):
        super().__init__()
        v = QVBoxLayout(self); v.setContentsMargins(14, 12, 14, 8); v.setSpacing(8)
        head = QHBoxLayout(); self.title = label("Gözden geçirilecekler"); self.title.setFont(T.ui_font(16, QFont.Bold))
        self.count = label("", "count"); head.addWidget(self.title); head.addStretch(); head.addWidget(self.count); v.addLayout(head)
        self.lead = label("Otomatik okumanın emin olmadığı semboller ve vuruşu tutmayan ölçüler. Her birini sayfada gör, doğruysa onayla, yanlışsa sil.", "hint", True)
        v.addWidget(self.lead)
        th = QHBoxLayout(); self.th_lab = label("Güven eşiği", "hint"); th.addWidget(self.th_lab); self.sl = QSlider(Qt.Horizontal); self.sl.setRange(30, 95); self.sl.setSingleStep(5); self.sl.setValue(60)
        self.sl.setAccessibleName("Güven eşiği"); self.sl.setToolTip("Bu değerin altındaki semboller incelemeye düşer")
        self.thv = label("%60"); self.thv.setFixedWidth(36); self.thv.setFont(T.ui_font(13, QFont.Bold))
        th.addWidget(self.sl, 1); th.addWidget(self.thv); v.addLayout(th)
        self.hist = ConfidenceHistogram(); v.addWidget(self.hist)
        self.sl.valueChanged.connect(self._th)
        self.lst = QListWidget(); self.lst.setObjectName("reviewList"); self.lst.setAccessibleName("İnceleme listesi"); self.lst.setVerticalScrollMode(QListWidget.ScrollPerPixel)
        self.lst.itemActivated.connect(lambda it: self.showItem.emit(it.data(Qt.UserRole)))
        self.lst.setMinimumHeight(132); v.addWidget(self.lst, 1)
        self.empty = label("", "hint", True); self.empty.setAlignment(Qt.AlignTop | Qt.AlignLeft); self.empty.hide(); v.addWidget(self.empty, 1)
        foot = QHBoxLayout(); self.b_all = QPushButton("Kalan sembollerin hepsini onayla"); self.b_all.setObjectName("quiet")
        self.b_all.clicked.connect(self.confirmAll.emit); foot.addWidget(self.b_all); foot.addStretch(); v.addLayout(foot)
        self.items = []

    def _th_row(self, on):
        for w in (self.th_lab, self.sl, self.thv): w.setVisible(on)

    def _th(self, v):
        self.thv.setText(f"%{v}"); self.thresholdChanged.emit(v / 100)

    def threshold(self): return self.sl.value() / 100

    def set_items(self, items, confs, measures_total):
        keep = self.lst.currentRow()
        self.items = items; self.lst.clear()
        self.hist.show(); self._th_row(True); self.hist.set_data(confs, self.threshold())
        sym = [i for i in items if i["kind"] == "symbol"]; mea = [i for i in items if i["kind"] == "measure"]
        self.count.setText(f"{len(sym)} sembol · {len(mea)} ölçü" if items else "")
        self.b_all.setVisible(bool(sym))
        if not items:
            self.lst.hide(); self.empty.show()
            self.empty.setText(f"<b style='color:{T.GREEN}'>Bakılacak bir şey kalmadı.</b><br>Bütün semboller %{int(self.threshold() * 100)} eşiğinin üstünde "
                               f"ve {measures_total} ölçünün hepsi vuruşu tutuyor. Dinleyip kaydedebilirsin.")
            return
        self.empty.hide(); self.lst.show()
        for it in items:
            row = ReviewRow(it, None)
            row.show_.connect(self.showItem.emit); row.confirm.connect(self.confirmId.emit); row.delete.connect(self.deleteId.emit)
            li = QListWidgetItem(); li.setData(Qt.UserRole, it); li.setSizeHint(QSize(10, 62))
            self.lst.addItem(li); self.lst.setItemWidget(li, row)
        if keep >= 0: self.lst.setCurrentRow(min(keep, self.lst.count() - 1))

    def current(self):
        li = self.lst.currentItem(); return li.data(Qt.UserRole) if li else None

    def step(self, k):
        if not self.lst.count(): return None
        r = (self.lst.currentRow() + k) % self.lst.count(); self.lst.setCurrentRow(r)
        return self.lst.item(r).data(Qt.UserRole)

    def set_empty_state(self, text):
        self.lst.hide(); self.b_all.hide(); self.count.setText(""); self.hist.hide(); self._th_row(False)
        self.empty.setText(text); self.empty.show()


# ---------------------------------------------------------------- seçili sembol
class Inspector(QFrame):
    """Seçili notanın düzeltme denetimleri. Klavye: ↑/↓ perde, Enter onayla, Delete sil, Esc bırak."""
    move = Signal(int); accidental = Signal(object); duration = Signal(float); confirm = Signal(); delete = Signal(); close = Signal()
    DURS = ((0.25, "1/16"), (0.5, "1/8"), (1.0, "1/4"), (2.0, "1/2"), (4.0, "1"))

    def __init__(self):
        super().__init__(); self.setObjectName("inspectBox")
        v = QVBoxLayout(self); v.setContentsMargins(14, 10, 14, 12); v.setSpacing(8)
        top = QHBoxLayout(); top.addWidget(section("Seçili sembol")); top.addStretch()
        x = QToolButton(); x.setText("Bırak"); x.setObjectName("quiet"); x.setToolTip("Seçimi kaldır (Esc)"); x.clicked.connect(self.close.emit); top.addWidget(x); v.addLayout(top)
        row = QHBoxLayout(); self.name = label(""); self.name.setFont(T.serif_font(30)); row.addWidget(self.name)
        col = QVBoxLayout(); col.setSpacing(0); self.sub = label("", "hint"); self.sub2 = label("", "hint"); col.addStretch(); col.addWidget(self.sub); col.addWidget(self.sub2)
        row.addSpacing(6); row.addLayout(col, 1); v.addLayout(row)
        g = QGridLayout(); g.setHorizontalSpacing(8); g.setVerticalSpacing(6)
        g.addWidget(label("Perde", "hint"), 0, 0)
        pr = QHBoxLayout(); pr.setSpacing(0)
        self.up = QToolButton(); self.up.setText("▲ yukarı"); self.up.setObjectName("segL"); self.up.setToolTip("Yarım aralık yukarı (↑)")
        self.dn = QToolButton(); self.dn.setText("▼ aşağı"); self.dn.setObjectName("segR"); self.dn.setToolTip("Yarım aralık aşağı (↓)")
        self.up.clicked.connect(lambda: self.move.emit(1)); self.dn.clicked.connect(lambda: self.move.emit(-1)); pr.addWidget(self.up); pr.addWidget(self.dn); pr.addStretch()
        g.addLayout(pr, 0, 1)
        g.addWidget(label("İşaret", "hint"), 1, 0)
        ar = QHBoxLayout(); ar.setSpacing(0); self.acc_btns = {}; self.acc_group = QButtonGroup(self); self.acc_group.setExclusive(True)
        for i, (val, t, tip) in enumerate(((None, "donanım", "Anahtar donanımına göre"), (1, "♯", "Diyez"), (-1, "♭", "Bemol"), (0, "♮", "Natürel"))):
            b = QToolButton(); b.setText(t); b.setCheckable(True); b.setToolTip(tip); b.setObjectName("segL" if i == 0 else "segR" if i == 3 else "seg")
            b.clicked.connect(lambda _=False, v_=val: self.accidental.emit(v_)); self.acc_group.addButton(b); self.acc_btns[val] = b; ar.addWidget(b)
        ar.addStretch(); g.addLayout(ar, 1, 1)
        g.addWidget(label("Süre", "hint"), 2, 0)
        dr = QHBoxLayout(); dr.setSpacing(0); self.dur_btns = {}; self.dur_group = QButtonGroup(self); self.dur_group.setExclusive(True)
        for i, (val, t) in enumerate(self.DURS):
            b = QToolButton(); b.setText(t); b.setCheckable(True); b.setToolTip(ED.dur_name(val)); b.setObjectName("segL" if i == 0 else "segR" if i == len(self.DURS) - 1 else "seg")
            b.clicked.connect(lambda _=False, v_=val: self.duration.emit(v_ * (1.5 if self.dot.isChecked() else 1))); self.dur_group.addButton(b); self.dur_btns[val] = b; dr.addWidget(b)
        dr.addSpacing(8); self.dot = QToolButton(); self.dot.setText("noktalı"); self.dot.setCheckable(True); self.dot.setToolTip("Süreyi 1,5 katına çıkar")
        self.dot.clicked.connect(self._dot); dr.addWidget(self.dot); dr.addStretch(); g.addLayout(dr, 2, 1)
        v.addLayout(g)
        act = QHBoxLayout(); self.b_ok = QPushButton("Doğru, onayla"); self.b_ok.setToolTip("Enter"); self.b_ok.clicked.connect(self.confirm.emit)
        self.b_del = QPushButton("Sil"); self.b_del.setObjectName("danger"); self.b_del.setToolTip("Delete / Backspace"); self.b_del.clicked.connect(self.delete.emit)
        act.addWidget(self.b_ok, 1); act.addWidget(self.b_del); v.addLayout(act)
        self.base = 1.0
        self.setMinimumHeight(self.sizeHint().height())     # dar pencerede ezilmesin; yer yoksa üstteki liste küçülür
        self.hide()

    def _dot(self):
        b = self.dur_group.checkedButton()
        base = next((k for k, bb in self.dur_btns.items() if bb is b), self.base)
        self.duration.emit(base * (1.5 if self.dot.isChecked() else 1))

    def show_event(self, e, result):
        if e is None: self.hide(); return
        is_note = e["type"] == "note"
        self.name.setText(ED.solfej(e["name"]) if is_note else "Sus")
        m = ED.measure_of(result, e)
        self.sub.setText(f"{e['name'] + ' · ' if is_note else ''}{ED.dur_name(e['dur'])}{' · akor' if e.get('chord') else ''}")
        state = ("elle eklendi" if e.get("added") else "düzeltildi" if e.get("edited") else
                 f"onaylandı (otomatik %{int(round(e.get('conf_auto', e['conf']) * 100))})" if e.get("reviewed") else f"otomatik güven %{int(round(e['conf'] * 100))}")
        self.sub2.setText(f"Ölçü {m['index'] if m else '–'} · {e['staff'] + 1}. porte · {state}")
        for w in (self.up, self.dn): w.setEnabled(is_note)
        for b in self.acc_btns.values(): b.setEnabled(is_note)
        dot = e["dur"] in (3.0, 1.5, 0.75, 0.375)
        base = e["dur"] / 1.5 if dot else e["dur"]; self.base = base
        self.dot.setChecked(dot)
        for k, b in self.dur_btns.items(): b.setChecked(abs(k - base) < 1e-6)
        if is_note:
            st = result["staves"][e["staff"]]
            from backend.rowreader import key_alter
            keyacc = key_alter(st.get("key", 0)).get(e["name"][0], 0)
            acc = e.get("acc", 0)
            sel = None if acc == keyacc and not e.get("edited") else acc
            (self.acc_btns.get(sel) or self.acc_btns[None]).setChecked(True)
        self.b_ok.setEnabled(not e.get("reviewed"))
        self.b_ok.setText("Onaylandı" if e.get("reviewed") else "Doğru, onayla")
        self.show()


# ---------------------------------------------------------------- ölçü şeridi
class MeasureStrip(QWidget):
    """Tüm ölçüler tek satırda: tutanlar sakin, tutmayanlar kırmızı. Tıklayınca ölçüye gidilir."""
    clicked = Signal(object)

    def __init__(self):
        super().__init__(); self.measures = []; self.beats = 4.0; self.hover = -1
        self.setMouseTracking(True); self.setFixedHeight(34); self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setAccessibleName("Ölçü şeridi"); self.setFocusPolicy(Qt.NoFocus)

    def set_data(self, measures, beats):
        self.measures = measures; self.beats = beats; self.update()

    def _cell(self):
        n = max(1, len(self.measures)); return max(4.0, min(26.0, (self.width() - 4) / n))

    def _idx(self, x):
        i = int((x - 2) // self._cell()); return i if 0 <= i < len(self.measures) else -1

    def mouseMoveEvent(self, ev):
        i = self._idx(ev.position().x())
        if i != self.hover:
            self.hover = i; self.update()
            if i >= 0:
                m = self.measures[i]
                if m["status"] in ("ok", "pickup"): tip = f"Ölçü {m['index']} · {m['total']:g} vuruş · tamam"
                elif m["status"] == "empty": tip = f"Ölçü {m['index']} · boş: sembol okunmadı"
                else:
                    df = m["total"] - self.beats; tip = f"Ölçü {m['index']} · {m['total']:g}/{self.beats:g} vuruş · {abs(df):g} {'fazla' if df > 0 else 'eksik'}"
                self.setToolTip(tip)
            self.setCursor(Qt.PointingHandCursor if i >= 0 else Qt.ArrowCursor)

    def leaveEvent(self, ev): self.hover = -1; self.update()

    def mousePressEvent(self, ev):
        i = self._idx(ev.position().x())
        if i >= 0: self.clicked.emit(self.measures[i])

    def paintEvent(self, ev):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing)
        c = self._cell(); h = self.height()
        last_staff = None
        for i, m in enumerate(self.measures):
            x = 2 + i * c
            bad = m["status"] not in ("ok", "pickup")
            if m["staff"] != last_staff and i:
                p.setPen(QPen(QColor(T.FAINT), 1)); p.drawLine(int(x), 4, int(x), h - 4)
            last_staff = m["staff"]
            r = QRectF(x + 1.5, 8, c - 3, h - 16)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(T.RED) if bad else QColor(T.DOT_IDLE if i != self.hover else T.INK_2))
            p.drawRect(r)
            if i == self.hover: p.setPen(QPen(QColor(T.INK), 1.5)); p.setBrush(Qt.NoBrush); p.drawRect(r.adjusted(-1, -1, 1, 1))
        p.end()
