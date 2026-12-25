"""Nota sayfası tuvali: görüntü + üzerinde canlı çizilen algılama katmanı.

Çizimler hazır bir resim değildir; her nota, sus, ölçü çizgisi ayrı bir sahne öğesidir ve sonuç sözlüğündeki
olaya kimliğiyle (id) bağlıdır. Düzeltme yapıldığında yalnız katman yeniden kurulur; görüntü yerinde kalır,
yakınlık ve kaydırma konumu korunur.

Araçlar:  Seç (V) · Nota ekle (N) · Sil (D)
Fare:     tıkla = seç / ekle / sil · boş alanda sürükle = kaydır · Ctrl/⌘ + tekerlek = yakınlaştır
"""
import cv2
from PySide6.QtCore import Qt, Signal, QRectF, QPointF, QVariantAnimation, QEasingCurve, QTimer
from PySide6.QtGui import QPixmap, QImage, QPen, QBrush, QColor, QPainter, QFont, QCursor, QPainterPath
from PySide6.QtWidgets import (QGraphicsView, QGraphicsScene, QGraphicsEllipseItem, QGraphicsRectItem, QGraphicsLineItem,
                               QGraphicsSimpleTextItem, QGraphicsPathItem, QGraphicsItem)

from backend import editing as ED
from . import theme as T


def bgr_to_pixmap(img):
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB); h, w = rgb.shape[:2]
    return QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy())


def pen(color, width=1.5, alpha=255, style=Qt.SolidLine):
    p = QPen(T.qc(color, alpha)); p.setWidthF(width); p.setStyle(style); p.setCosmetic(True); return p


class ScoreView(QGraphicsView):
    selected = Signal(object)            # olay id'si ya da None
    addRequested = Signal(int, float, float)
    deleteRequested = Signal(int)
    zoomChanged = Signal(float)
    hoverText = Signal(str)

    LAYERS = (("notes", "Notalar"), ("names", "Nota adları"), ("rests", "Suslar"), ("bars", "Ölçü çizgileri"),
              ("acc", "♯ ♭ ♮ işaretleri"), ("groups", "Kiriş grupları ve bağlar"), ("measures", "Tutmayan ölçüler"),
              ("yolo", "YOLO kutuları (sınıf, güven)"))

    def __init__(self, parent=None):
        super().__init__(parent)
        self.scene_ = QGraphicsScene(self); self.setScene(self.scene_)
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform | QPainter.TextAntialiasing)
        self.setBackgroundBrush(QBrush(QColor(T.DESK)))
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setFrameShape(QGraphicsView.NoFrame)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName("Nota sayfası")
        self.result = None; self.pix = None
        self.overlay = []; self.by_id = {}
        self.tool = "select"; self.add_dur = 1.0; self.threshold = 0.6
        self.layers = {k: True for k, _ in self.LAYERS}
        self.sel = None; self.halo = None; self.playing = set(); self.play_items = []
        self.ghost = None; self.ghost_txt = None
        self._anim = None
        self.label_font = T.ui_font(11, QFont.DemiBold)

    # ------------------------------------------------------------ içerik
    def set_content(self, img, result, keep_view=False):
        from backend.detect import align_to_result
        img = align_to_result(img, result)            # ölçek + porte eğim düzeltmesi: çizimler sonucun koordinatlarındadır
        h, w = int(result["height"]), int(result["width"])
        self.scene_.clear(); self.overlay = []; self.by_id = {}; self.halo = None; self.ghost = None; self.ghost_txt = None; self.play_items = []
        self.result = result
        self.pix = self.scene_.addPixmap(bgr_to_pixmap(img)); self.pix.setZValue(0)
        # sayfanın kenarı: masanın üstünde duran kâğıt (gölge yerine ince kenar)
        edge = self.scene_.addRect(QRectF(-0.5, -0.5, w + 1, h + 1), pen(T.HAIR, 1)); edge.setZValue(-1)
        self.scene_.setSceneRect(QRectF(-40, -40, w + 80, h + 80))
        self.sel = None
        self.rebuild()
        if not keep_view: QTimer.singleShot(0, self.fit_width)

    def clear(self):
        self.scene_.clear(); self.result = None; self.overlay = []; self.by_id = {}; self.sel = None; self.halo = None
        self.ghost = None; self.ghost_txt = None; self.play_items = []

    def _add(self, item, z=10):
        item.setZValue(z); self.scene_.addItem(item); self.overlay.append(item); return item

    def rebuild(self):
        """Katmanı sonuç sözlüğünden yeniden kurar (her düzeltmeden sonra çağrılır)."""
        for it in self.overlay:
            if it.scene() is self.scene_: self.scene_.removeItem(it)
        self.overlay = []; self.by_id = {}; self.halo = None; self.play_items = []; self.name_items = []
        if not self.result: return
        R = self.result
        for si, s in enumerate(R["staves"]):
            top, bot, d = ED.staff_geom(R, si)
            if self.layers["measures"]:
                for m in R.get("measures", []):
                    if m["staff"] != si or m["status"] in ("ok", "pickup"): continue
                    x0 = m["start_x"] if m["start_x"] is not None else s.get("x0", 0)
                    x1 = m.get("end_x") or s.get("x1", R["width"])
                    band = QGraphicsRectItem(QRectF(x0 + 2, top - 1.9 * d, max(4, x1 - x0 - 4), 0.45 * d))
                    band.setPen(QPen(Qt.NoPen)); band.setBrush(QBrush(T.qc(T.RED, 150)))
                    band.setToolTip(self._measure_tip(m, R)); self._add(band, 4)
            if self.layers["acc"]:
                for a in s.get("accidentals", []):
                    r = QGraphicsRectItem(QRectF(a["x0"] - 2, a["y0"] - 2, a["x1"] - a["x0"] + 4, a["y1"] - a["y0"] + 4))
                    r.setPen(pen(T.OCHRE, 1.2, 200)); r.setToolTip({"sharp": "diyez ♯", "flat": "bemol ♭", "natural": "natürel ♮"}.get(a["kind"], a["kind"]))
                    self._add(r, 6)
            notes = [e for e in s["events"] if e["type"] == "note"]
            if self.layers["groups"]:
                gy = bot + 0.75 * d
                for g in sorted({e.get("group", 0) for e in notes} - {0}):
                    xs = [e["x"] for e in notes if e.get("group") == g and not e.get("chord")]
                    if len(xs) < 2: continue
                    path = QPainterPath(QPointF(min(xs), gy - 0.3 * d)); path.lineTo(min(xs), gy); path.lineTo(max(xs), gy); path.lineTo(max(xs), gy - 0.3 * d)
                    it = QGraphicsPathItem(path); it.setPen(pen(T.SLATE, 1.4, 190)); it.setToolTip("Aynı kirişe bağlı nota grubu"); self._add(it, 5)
                srt = sorted([e for e in notes if not e.get("chord")], key=lambda e: e["x"])
                for i, e in enumerate(srt):
                    if not e.get("tie"): continue
                    nx = next((n for n in srt[i + 1:] if n.get("tied")), None)
                    if nx is None: continue
                    y = min(e["y"], nx["y"]) - 0.9 * d
                    path = QPainterPath(QPointF(e["x"], y + 0.4 * d)); path.quadTo((e["x"] + nx["x"]) / 2, y - 0.3 * d, nx["x"], y + 0.4 * d)
                    it = QGraphicsPathItem(path); it.setPen(pen(T.COBALT, 1.6, 200)); it.setToolTip("Bağ: iki nota tek ses olarak çalınır"); self._add(it, 5)
            for e in s["events"]:
                if e["type"] == "bar":
                    if not self.layers["bars"]: continue
                    ln = QGraphicsLineItem(e["x"], top - 0.5 * d, e["x"], bot + 0.5 * d)
                    ln.setPen(pen(T.SLATE, 1.6 if e.get("kind", "bar") == "bar" else 2.4, 170)); self._add(ln, 7)
                elif e["type"] == "rest":
                    if not self.layers["rests"]: continue
                    col, w_ = self._state_color(e, T.PLUM)
                    r = QGraphicsRectItem(QRectF(e["x"] - 0.75 * d, e["y"] - 1.3 * d, 1.5 * d, 2.6 * d))
                    r.setPen(pen(col, w_, 220)); r.setData(0, e["id"]); r.setToolTip(self._tip(e)); self._add(r, 9)
                    self.by_id[e["id"]] = (r, e)
                elif e["type"] == "note":
                    if not self.layers["notes"]: continue
                    col, w_ = self._state_color(e, T.GREEN)
                    rx, ry = 0.78 * d, 0.62 * d
                    el = QGraphicsEllipseItem(QRectF(e["x"] - rx, e["y"] - ry, 2 * rx, 2 * ry))
                    el.setPen(pen(col, w_, 235))
                    if col == T.RED: el.setBrush(QBrush(T.qc(T.RED, 45)))
                    el.setData(0, e["id"]); el.setToolTip(self._tip(e)); self._add(el, 10)
                    self.by_id[e["id"]] = (el, e)
                    if self.layers["names"]:
                        t = QGraphicsSimpleTextItem(ED.solfej(e["name"]))
                        t.setFont(self.label_font); t.setBrush(QBrush(T.qc(col if col != T.GREEN else T.INK_2, 235)))
                        t.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)
                        # ad, sapın ters tarafına yazılır: sap yukarıysa porte altına, değilse porte üstüne
                        ly = bot + 1.3 * d if e.get("stem") == "up" else top - 2.6 * d - (0.9 * d if e.get("chord") else 0)
                        t.setPos(e["x"] - 0.7 * d, ly); self._add(t, 8); self.name_items.append(t)
                        t.setVisible(self._names_readable())
        # YOLO tespit kutuları: sınıf adı ve güven; okuma bu kutulardan yapıldıysa gösterilir
        if self.layers.get("yolo") and R.get("engine") == "yolo":
            f = T.ui_font(9)
            for det in R.get("symbols") or []:
                x0, y0, x1, y1 = det["box"]
                r = QGraphicsRectItem(QRectF(x0, y0, x1 - x0, y1 - y0)); r.setPen(pen(T.YOLO_BOX, 1.0, 200)); self._add(r, 12)
                t = QGraphicsSimpleTextItem(f"{det['cls'].replace('notehead_', '').replace('rest_', 'sus_')} {det['conf']:.2f}")
                t.setFont(f); t.setBrush(QBrush(QColor(T.YOLO_TEXT))); t.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)
                t.setPos(x0, y0 - 1); t.setVisible(self._names_readable()); self._add(t, 12); self.name_items.append(t)
        if self.sel is not None and self.sel in self.by_id: self._draw_halo(self.sel, animate=False)
        elif self.sel is not None: self.sel = None

    def _state_color(self, e, base):
        if e.get("added") or e.get("edited"): return T.COBALT, 2.0
        if e.get("conf", 1) < self.threshold and not e.get("reviewed"): return T.RED, 2.2
        return base, 1.5

    def _tip(self, e):
        if e["type"] == "note":
            m = ED.measure_of(self.result, e)
            src = "elle eklendi" if e.get("added") else "düzeltildi" if e.get("edited") else "onaylandı" if e.get("reviewed") else f"güven %{int(round(e['conf'] * 100))}"
            return f"{ED.solfej(e['name'])}  ({e['name']})\n{ED.dur_name(e['dur'])}{' · akor' if e.get('chord') else ''}\nÖlçü {m['index'] if m else '–'} · {e['staff'] + 1}. porte · {src}"
        return f"Sus · {ED.dur_name(e['dur'])}\n{'güven %' + str(int(round(e['conf'] * 100))) if not e.get('reviewed') else 'onaylandı'}"

    def _measure_tip(self, m, R):
        b = R.get("beats", 4.0)
        if m["status"] == "empty": return f"Ölçü {m['index']}: hiçbir sembol okunmadı"
        diff = m["total"] - b
        return f"Ölçü {m['index']}: {m['total']:g} / {b:g} vuruş ({'+' if diff > 0 else '−'}{abs(diff):g} {'fazla' if diff > 0 else 'eksik'})"

    # ------------------------------------------------------------ seçim ve "Göster"
    def select(self, eid, show=False):
        self.sel = eid
        if self.halo is not None and self.halo.scene() is self.scene_: self.scene_.removeItem(self.halo)
        self.halo = None
        if eid is None or eid not in self.by_id: return
        self._draw_halo(eid, animate=show)
        if show: self.reveal(eid)

    def _draw_halo(self, eid, animate):
        item, e = self.by_id[eid]
        r = item.rect() if hasattr(item, "rect") else item.boundingRect()
        pad = max(r.width(), r.height()) * 0.55
        halo = QGraphicsEllipseItem(r.adjusted(-pad, -pad, pad, pad)) if e["type"] == "note" else QGraphicsRectItem(r.adjusted(-pad / 2, -pad / 2, pad / 2, pad / 2))
        halo.setBrush(QBrush(T.qc(T.HILITE, 110))); halo.setPen(pen(T.HILITE_LINE, 2.0)); halo.setZValue(3)
        self.scene_.addItem(halo); self.halo = halo; self.overlay.append(halo)
        if animate:
            if self._anim: self._anim.stop()
            a = QVariantAnimation(self); a.setStartValue(0.0); a.setEndValue(1.0); a.setDuration(1100); a.setEasingCurve(QEasingCurve.OutCubic)
            def step(v, h=halo):
                if h.scene() is None: return
                import math
                h.setOpacity(0.45 + 0.55 * abs(math.cos(v * math.pi * 3)))
            a.valueChanged.connect(step); a.finished.connect(lambda h=halo: h.scene() and h.setOpacity(1.0)); a.start(); self._anim = a

    def reveal(self, eid):
        item, e = self.by_id[eid]
        if self.transform().m11() < 1.4: self.zoom_to(1.6)
        self.centerOn(item)

    def reveal_measure(self, m):
        R = self.result
        if not R: return
        top, bot, d = ED.staff_geom(R, m["staff"])
        x0 = m["start_x"] if m["start_x"] is not None else R["staves"][m["staff"]].get("x0", 0)
        x1 = m.get("end_x") or R["staves"][m["staff"]].get("x1", R["width"])
        if self.transform().m11() < 1.2: self.zoom_to(1.4)
        self.centerOn(QPointF((x0 + x1) / 2, (top + bot) / 2))
        flash = QGraphicsRectItem(QRectF(x0, top - 2.2 * d, x1 - x0, bot - top + 4.4 * d))
        flash.setBrush(QBrush(T.qc(T.HILITE, 70))); flash.setPen(pen(T.HILITE_LINE, 1.5)); flash.setZValue(2)
        self.scene_.addItem(flash); self.overlay.append(flash)
        QTimer.singleShot(1400, lambda f=flash: f.scene() and self.scene_.removeItem(f))

    # ------------------------------------------------------------ çalarken takip
    def set_playing(self, ids):
        ids = set(ids)
        if ids == self.playing: return
        for it in self.play_items:
            if it.scene() is self.scene_: self.scene_.removeItem(it)
        self.play_items = []; self.playing = ids
        for i in ids:
            if i not in self.by_id: continue
            item, e = self.by_id[i]
            r = item.rect()
            p = QGraphicsEllipseItem(r.adjusted(-2, -2, 2, 2)); p.setBrush(QBrush(T.qc(T.COBALT, 150))); p.setPen(QPen(Qt.NoPen)); p.setZValue(11)
            self.scene_.addItem(p); self.play_items.append(p)
        if ids:
            first = next((self.by_id[i][0] for i in ids if i in self.by_id), None)
            if first is not None and not self.viewport().rect().contains(self.mapFromScene(first.sceneBoundingRect().center())):
                self.centerOn(first)

    # ------------------------------------------------------------ araçlar
    def set_tool(self, tool):
        self.tool = tool
        self.setDragMode(QGraphicsView.ScrollHandDrag if tool == "select" else QGraphicsView.NoDrag)
        self.viewport().setCursor(Qt.CrossCursor if tool == "add" else Qt.ArrowCursor if tool == "delete" else Qt.OpenHandCursor)
        self._hide_ghost()

    def hit(self, pos):
        if not self.result: return None
        k = self.transform().m11() or 1.0
        best = None
        for eid, (item, e) in self.by_id.items():
            _, _, d = ED.staff_geom(self.result, e["staff"])
            tol = max(0.95 * d, 9 / k)
            dx, dy = pos.x() - e["x"], pos.y() - e["y"]
            if e["type"] == "rest": dy = 0 if abs(dy) < 1.3 * d else dy
            dist = (dx * dx + dy * dy) ** 0.5
            if dist <= tol and (best is None or dist < best[0]): best = (dist, eid)
        return None if best is None else best[1]

    def mousePressEvent(self, ev):
        if ev.button() != Qt.LeftButton or not self.result: return super().mousePressEvent(ev)
        pos = self.mapToScene(ev.position().toPoint())
        if self.tool == "add":
            si = ED.staff_at(self.result, pos.y())
            if si is not None: self.addRequested.emit(si, pos.x(), pos.y())
            return
        h = self.hit(pos)
        if self.tool == "delete":
            if h is not None: self.deleteRequested.emit(h)
            return
        if h is not None:
            self.selected.emit(h); return
        self.selected.emit(None)
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        super().mouseMoveEvent(ev)
        if not self.result: return
        pos = self.mapToScene(ev.position().toPoint())
        if self.tool == "add":
            self._show_ghost(pos); return
        h = self.hit(pos)
        if self.tool == "select" and not (ev.buttons() & Qt.LeftButton):
            self.viewport().setCursor(Qt.PointingHandCursor if h is not None else Qt.OpenHandCursor)
        elif self.tool == "delete":
            self.viewport().setCursor(Qt.PointingHandCursor if h is not None else Qt.ArrowCursor)

    def leaveEvent(self, ev):
        self._hide_ghost(); super().leaveEvent(ev)

    def _show_ghost(self, pos):
        si = ED.staff_at(self.result, pos.y())
        if si is None: self._hide_ghost(); self.hoverText.emit(""); return
        step, ys = ED.snap(self.result, si, pos.y())
        _, _, d = ED.staff_geom(self.result, si)
        st = self.result["staves"][si]
        from backend.rowreader import pitch_of
        name = pitch_of(step, st.get("clef", "G"), st.get("key", 0))[0]
        r = QRectF(pos.x() - 0.78 * d, ys - 0.62 * d, 1.56 * d, 1.24 * d)
        if self.ghost is None or self.ghost.scene() is None:
            self.ghost = QGraphicsEllipseItem(r); self.ghost.setPen(pen(T.COBALT, 1.6)); self.ghost.setBrush(QBrush(T.qc(T.COBALT, 70))); self.ghost.setZValue(20)
            self.scene_.addItem(self.ghost)
            self.ghost_txt = QGraphicsSimpleTextItem(""); self.ghost_txt.setFont(T.ui_font(12, QFont.Bold)); self.ghost_txt.setBrush(QBrush(QColor(T.COBALT)))
            self.ghost_txt.setFlag(QGraphicsItem.ItemIgnoresTransformations, True); self.ghost_txt.setZValue(21); self.scene_.addItem(self.ghost_txt)
        self.ghost.setRect(r)
        self.ghost_txt.setText(f"{ED.solfej(name)} · {ED.dur_name(self.add_dur)}")
        self.ghost_txt.setPos(pos.x() + d, ys - 1.6 * d)
        self.hoverText.emit(f"Tıkla: {si + 1}. porteye {ED.solfej(name)} ({ED.dur_name(self.add_dur)}) ekle")

    def _hide_ghost(self):
        for g in (self.ghost, self.ghost_txt):
            if g is not None and g.scene() is self.scene_: self.scene_.removeItem(g)
        self.ghost = None; self.ghost_txt = None

    # ------------------------------------------------------------ yakınlık
    def wheelEvent(self, ev):
        if ev.modifiers() & (Qt.ControlModifier | Qt.MetaModifier):
            f = 1.15 if ev.angleDelta().y() > 0 else 1 / 1.15
            self.zoom_to(self.transform().m11() * f); return
        super().wheelEvent(ev)

    def _names_readable(self):
        # etiketler ekranda sabit boyutta çizilir; sayfa küçüldükçe üst üste biner. Okunamayacak ölçekte gizlenir.
        return self.transform().m11() >= 0.95

    def zoom_to(self, k):
        k = max(0.15, min(6.0, k))
        self.resetTransform(); self.scale(k, k); self.zoomChanged.emit(k)
        vis = self._names_readable()
        for t in getattr(self, "name_items", []): t.setVisible(vis)

    def zoom_step(self, up):
        self.setTransformationAnchor(QGraphicsView.AnchorViewCenter)
        self.zoom_to(self.transform().m11() * (1.2 if up else 1 / 1.2))
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)

    def fit_width(self):
        if not self.result: return
        w = self.result["width"] + 40
        self.zoom_to(max(0.15, (self.viewport().width() - 8) / w))
        self.centerOn(QPointF(self.result["width"] / 2, 0)); self.verticalScrollBar().setValue(self.verticalScrollBar().minimum())
