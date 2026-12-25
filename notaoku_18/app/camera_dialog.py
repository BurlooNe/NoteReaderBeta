"""Kamera penceresi: canlı önizleme, kamera seçimi, kareyi al.

Qt Multimedia (QCamera + QMediaCaptureSession + QVideoWidget + QImageCapture) kullanır; PySide6 ile gelir, ek paket yok.
Çekilen kare isteğe bağlı olarak backend/camera.rectify_page ile düzleştirilir (sayfa köşeleri -> perspektif dönüşümü).
macOS'te ilk açılışta kamera izni istenir (uygulamayı başlatan Terminal için)."""
import cv2
import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QDialog, QVBoxLayout, QHBoxLayout, QPushButton, QComboBox, QLabel, QCheckBox

from . import theme as T


def qimage_to_bgr(im):
    im = im.convertToFormat(QImage.Format_RGB888); w, h = im.width(), im.height()
    arr = np.frombuffer(im.constBits(), np.uint8).reshape(h, im.bytesPerLine())[:, :w * 3].reshape(h, w, 3)
    return cv2.cvtColor(arr.copy(), cv2.COLOR_RGB2BGR)


class CameraDialog(QDialog):
    captured = Signal(object, bool)          # BGR görüntü, düzleştirilsin mi

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Kamera ile tara"); self.resize(900, 680)
        self.cam = None; self.session = None; self.capture = None
        v = QVBoxLayout(self); v.setContentsMargins(14, 12, 14, 12); v.setSpacing(8)
        top = QHBoxLayout(); top.addWidget(QLabel("Kamera"))
        self.cb = QComboBox(); self.cb.setAccessibleName("Kamera seçimi"); top.addWidget(self.cb, 1); v.addLayout(top)
        self.msg = QLabel(""); self.msg.setWordWrap(True); self.msg.setObjectName("hint"); v.addWidget(self.msg)
        try:
            from PySide6.QtMultimediaWidgets import QVideoWidget
            self.view = QVideoWidget(); self.view.setMinimumSize(640, 420)
            v.addWidget(self.view, 1)
        except Exception as ex:
            self.view = None; self.msg.setText(f"Kamera modülü yüklenemedi: {ex}")
        v.addWidget(QLabel("<span style='color:%s'>Sayfayı düz tut, iyi aydınlat, sayfa kadrajı olabildiğince doldursun. "
                           "Kamera fotoğrafı ekran görüntüsünden daha zayıf okunur.</span>" % T.MUTED))
        bot = QHBoxLayout()
        self.chk = QCheckBox("Sayfa kenarlarını bul ve düzleştir"); self.chk.setChecked(True)
        self.chk.setToolTip("Eğik/perspektifli çekimde sayfanın dört köşesini bulup görüntüyü dikdörtgene açar")
        bot.addWidget(self.chk); bot.addStretch()
        self.b_close = QPushButton("Kapat"); self.b_close.clicked.connect(self.reject)
        self.b_snap = QPushButton("Kareyi al ve oku"); self.b_snap.setObjectName("primary"); self.b_snap.clicked.connect(self.snap)
        self.b_snap.setShortcut("Space"); self.b_snap.setEnabled(False)
        bot.addWidget(self.b_close); bot.addWidget(self.b_snap); v.addLayout(bot)
        self.cb.currentIndexChanged.connect(self._start)
        self._ask_permission()

    # ---------------------------------------------------------------- izin ve aygıtlar
    def _ask_permission(self):
        """Qt 6.5+: kamera izni. İzin verilmediyse ne yapılacağını yazar."""
        try:
            from PySide6.QtCore import QCameraPermission
            from PySide6.QtWidgets import QApplication
            app = QApplication.instance(); perm = QCameraPermission(); st = app.checkPermission(perm)
            if st == Qt.PermissionStatus.Undetermined:
                app.requestPermission(perm, self, lambda p: self._ask_permission()); self.msg.setText("Kamera izni bekleniyor…"); return
            if st == Qt.PermissionStatus.Denied:
                self.msg.setText("<span style='color:%s'>Kamera izni verilmemiş.</span> macOS: Sistem Ayarları › Gizlilik ve Güvenlik › Kamera "
                                 "bölümünde uygulamayı başlattığın Terminal'i aç, sonra NotaOku'yu yeniden başlat. "
                                 "Windows: Ayarlar › Gizlilik › Kamera › masaüstü uygulamalarına izin ver." % T.RED); return
        except Exception:
            pass                                  # eski Qt: izin API'si yok, doğrudan dene
        self._list()

    def _list(self):
        from PySide6.QtMultimedia import QMediaDevices
        self.devices = list(QMediaDevices.videoInputs())
        self.cb.blockSignals(True); self.cb.clear()
        for d in self.devices: self.cb.addItem(d.description())
        self.cb.blockSignals(False)
        if not self.devices:
            self.msg.setText("<span style='color:%s'>Kamera bulunamadı.</span> Bilgisayara bağlı bir kamera yok ya da başka bir uygulama kullanıyor." % T.RED)
            return
        default = QMediaDevices.defaultVideoInput()
        i = next((k for k, d in enumerate(self.devices) if d.id() == default.id()), 0)
        self.cb.setCurrentIndex(i); self._start(i)

    def _start(self, i):
        if self.view is None or not getattr(self, "devices", None) or i < 0: return
        from PySide6.QtMultimedia import QCamera, QMediaCaptureSession, QImageCapture
        self._stop()
        self.cam = QCamera(self.devices[i]); self.session = QMediaCaptureSession(); self.capture = QImageCapture()
        self.session.setCamera(self.cam); self.session.setImageCapture(self.capture); self.session.setVideoOutput(self.view)
        self.capture.imageCaptured.connect(self._got)
        self.capture.errorOccurred.connect(lambda _id, _e, s: self.msg.setText(f"<span style='color:{T.RED}'>Kare alınamadı:</span> {s}"))
        self.cam.errorOccurred.connect(lambda _e, s: self.msg.setText(f"<span style='color:{T.RED}'>Kamera hatası:</span> {s}"))
        self.capture.readyForCaptureChanged.connect(self.b_snap.setEnabled)
        self.cam.start(); self.msg.setText(f"Canlı önizleme: {self.devices[i].description()} · Boşluk tuşu ya da «Kareyi al ve oku»")

    def _stop(self):
        if self.cam: self.cam.stop()
        self.cam = None

    # ---------------------------------------------------------------- çekim
    def snap(self):
        if self.capture and self.capture.isReadyForCapture():
            self.b_snap.setEnabled(False); self.capture.capture()

    def _got(self, _id, qimg):
        img = qimage_to_bgr(qimg)
        self._stop(); self.captured.emit(img, self.chk.isChecked()); self.accept()

    def done(self, r):
        self._stop(); super().done(r)
