"""Görsel dil: kum renkli masa, parşömen panel, sepya mürekkep ve düzeltmen kalemi.

Nota sayfaları beyaz kâğıt, siyah mürekkep. Arayüz de açık, sıcak bir kâğıt tonunda kalır ki sayfa ile
çevresi arasında göz yoran bir zıtlık olmasın. Renkler yalnız anlam taşır:
  mürekkep   — metin, birincil eylem
  kırmızı    — düzeltmen kalemi: bakılması gereken (düşük güven, tutmayan ölçü, silme)
  yeşil      — okundu / onaylandı
  kobalt     — kullanıcının kendi düzelttiği ya da eklediği
  fosforlu sarı — "Göster": şu an üzerinde durulan sembol (vurgu kalemi)
"""
import os
from PySide6.QtGui import QFontDatabase, QFont, QColor

# ---------------------------------------------------------------------------------------------------------------
# PALET: arayüzün BÜTÜN renkleri burada. Başka dosyada onaltılık renk yazılmaz (tests/test_no_gray.py denetler).
# Kural: gri / nötr ton yok. Her rengin HSV doygunluğu en az 0,12'dir; açık yüzeyler kum/parşömen ailesinden,
# metin ve birincil eylem koyu sepya mürekkepten gelir. Metin ve zemin aynı sıcak renk ailesinde olduğu için yazı
# kenarlarındaki yumuşatma (antialias) pikselleri de griye kaçmaz (lacivert + kum karışımı gri verirdi). Önceki palete göre yüzeyler birkaç ton koyu, göz yormayan sıcak.
# ---------------------------------------------------------------------------------------------------------------
INK = "#3A2416"          # koyu kahve (sepya) mürekkep: metin, birincil eylem
INK_2 = "#573722"        # ikincil metin
INK_HOVER = "#4E3220"    # birincil düğme üzeri
MUTED = "#6A4527"        # ipucu, bölüm başlığı (kum zeminde ≥ 4,5:1)
FAINT = "#8A7650"        # devre dışı metin (haki)
PAPER = "#E7D9BD"        # pencere zemini (kum)
SHEET = "#F1E6CE"        # panel yüzeyi (parşömen)
SHEET_2 = "#EADCBF"      # iç kutu (seçili notanın denetçisi)
DESK = "#CBB78F"         # sayfanın oturduğu masa
HAIR = "#D3BF97"         # ince ayırıcı
BORDER = "#BFA678"       # düğme / alan kenarı
BORDER_2 = "#A88E5C"     # onay kutusu kenarı, kaydırma çubuğu tutamağı
HOVER = "#E6D4AF"
SELECT = "#DCC596"
DISABLED_BG = "#A6916A"  # devre dışı birincil düğme
SCROLL = "#C2AB7E"

RED = "#A3301E"          # bakılmalı (terakota)
RED_BG = "#F2D3C2"
RED_LINE = "#DDA58F"
RED_TEXT = "#6E1E10"
GREEN = "#2A6A43"        # tamam
GREEN_BG = "#D6E6C9"
GREEN_LINE = "#A8C995"
GREEN_TEXT = "#1B4A2C"
COBALT = "#2346A8"       # elle düzeltilmiş / eklenmiş; odak halkası
HILITE = "#E5AE1C"       # "Göster" vurgu kalemi
HILITE_LINE = "#B98710"
HILITE_BG = "#F3DE9E"    # inceleme listesinde seçili satır
PLUM = "#6C3B82"         # sus
OCHRE = "#94600F"        # ♯ ♭ ♮
TEAL = "#2C6A70"         # ölçü çizgisi, kiriş grubu
SLATE = TEAL             # eski ad (geri uyum)
YOLO_BOX = "#9A6512"     # YOLO kutusu çizgisi
YOLO_TEXT = "#6E4609"
BAR_IDLE = "#B39A6B"     # ölçü şeridinde tutan ölçü
DOT_IDLE = "#B9A276"     # sayfa göstergesi noktası

UI_FAMILY = "Source Sans 3"
SERIF_FAMILY = "Crimson Text"


def load_fonts():
    """Paketlenmiş OFL yazı tiplerini yükler; yoksa sistem yazı tipine düşer."""
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
    fams = set()
    for f in ("SourceSans3.ttf", "CrimsonText-Regular.ttf", "CrimsonText-SemiBold.ttf"):
        p = os.path.join(here, f)
        if os.path.exists(p):
            i = QFontDatabase.addApplicationFont(p)
            if i >= 0: fams.update(QFontDatabase.applicationFontFamilies(i))
    return fams


def ui_font(px=14, weight=QFont.Normal):
    f = QFont(UI_FAMILY); f.setPixelSize(px); f.setWeight(weight); return f


def serif_font(px=20, weight=QFont.DemiBold):
    f = QFont(SERIF_FAMILY); f.setPixelSize(px); f.setWeight(weight); return f


def palette():
    """Qt'nin sistem paletini (gri varsayılanlar: menü, iletişim kutusu, kaydırma alanı) bu paletle değiştirir."""
    from PySide6.QtGui import QPalette
    P = QPalette()
    for role, c in ((QPalette.Window, PAPER), (QPalette.WindowText, INK), (QPalette.Base, SHEET), (QPalette.AlternateBase, SHEET_2),
                    (QPalette.Text, INK), (QPalette.Button, SHEET), (QPalette.ButtonText, INK), (QPalette.Highlight, SELECT),
                    (QPalette.HighlightedText, INK), (QPalette.ToolTipBase, INK), (QPalette.ToolTipText, SHEET), (QPalette.PlaceholderText, MUTED),
                    (QPalette.Light, SHEET), (QPalette.Midlight, HAIR), (QPalette.Mid, BORDER), (QPalette.Dark, BORDER_2), (QPalette.Shadow, INK_2),
                    (QPalette.BrightText, RED), (QPalette.Link, COBALT)):
        P.setColor(role, QColor(c))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        P.setColor(QPalette.Disabled, role, QColor(FAINT))
    return P


def qc(hexs, alpha=255):
    c = QColor(hexs); c.setAlpha(alpha); return c


def _arrow_file():
    """Açılır liste oku: paletin renginde küçük bir SVG (QSS üçgen kenarlık hilesini desteklemiyor)."""
    import tempfile
    p = os.path.join(tempfile.gettempdir(), "notaoku_ok.svg")
    try:
        with open(p, "w") as fh:
            fh.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="10" height="6" viewBox="0 0 10 6"><path d="M0 0 L10 0 L5 6 Z" fill="{INK_2}"/></svg>')
    except OSError:
        return ""
    return p.replace(os.sep, "/")


ARROW = _arrow_file()

QSS = f"""
QWidget {{ color: {INK}; }}
QMainWindow, #root {{ background: {PAPER}; }}
QToolTip {{ background: {INK}; color: {SHEET}; border: none; padding: 5px 8px; font-size: 13px; }}

/* üst çubuk */
#topbar {{ background: {SHEET}; border-bottom: 1px solid {HAIR}; }}
#wordmark {{ font-size: 18px; font-weight: 700; }}
#crumb {{ color: {MUTED}; font-size: 14px; }}
#sep {{ background: {HAIR}; }}

/* düğmeler */
QPushButton, QToolButton {{ background: transparent; border: 1px solid {BORDER}; border-radius: 6px; padding: 6px 12px; }}
QPushButton:hover, QToolButton:hover {{ background: {HOVER}; }}
QPushButton:pressed, QToolButton:pressed {{ background: {SELECT}; }}
QPushButton:focus, QToolButton:focus {{ border: 2px solid {COBALT}; padding: 5px 11px; }}
QPushButton:disabled, QToolButton:disabled {{ color: {FAINT}; border-color: {HAIR}; }}
QPushButton#primary {{ background: {INK}; color: {SHEET}; border: 1px solid {INK}; font-weight: 600; }}
QPushButton#primary:hover {{ background: {INK_HOVER}; }}
QPushButton#primary:disabled {{ background: {DISABLED_BG}; border-color: {DISABLED_BG}; color: {SHEET}; }}
QPushButton#quiet, QToolButton#quiet {{ border-color: transparent; color: {INK_2}; }}
QPushButton#quiet:hover, QToolButton#quiet:hover {{ background: {HOVER}; }}
QToolButton#tool {{ border: 1px solid transparent; padding: 5px 10px; color: {INK_2}; }}
QToolButton#tool:checked {{ background: {INK}; color: {SHEET}; border-color: {INK}; }}
QToolButton#seg {{ border-radius: 0; border-right-width: 0; padding: 4px 9px; min-width: 22px; }}
QToolButton#segL {{ border-top-right-radius: 0; border-bottom-right-radius: 0; border-right-width: 0; padding: 4px 9px; }}
QToolButton#segR {{ border-top-left-radius: 0; border-bottom-left-radius: 0; padding: 4px 9px; }}
QToolButton#seg:checked, QToolButton#segL:checked, QToolButton#segR:checked {{ background: {INK}; color: {SHEET}; border-color: {INK}; }}
QToolButton#rowbtn {{ padding: 3px 8px; font-size: 13px; border-color: {BORDER}; }}
QToolButton#rowbtnDanger {{ padding: 3px 8px; font-size: 13px; border-color: {BORDER}; color: {RED}; }}
QToolButton#rowbtnDanger:hover {{ background: {RED_BG}; }}
QPushButton#danger {{ color: {RED}; }}
QPushButton#danger:hover {{ background: {RED_BG}; border-color: {RED}; }}
QPushButton#watch:checked {{ background: {GREEN_BG}; border-color: {GREEN}; color: {GREEN}; font-weight: 600; }}

/* sütunlar */
#side {{ background: {SHEET}; border-right: 1px solid {HAIR}; }}
#inspect {{ background: {SHEET}; border-left: 1px solid {HAIR}; }}
#sectionTitle {{ font-size: 12px; font-weight: 700; color: {MUTED}; letter-spacing: 0.8px; }}
#hint {{ color: {MUTED}; font-size: 13px; }}
#count {{ color: {MUTED}; font-size: 13px; }}

QListWidget {{ background: transparent; border: none; outline: 0; }}
QListWidget::item {{ border-bottom: 1px solid {HAIR}; padding: 6px 4px; }}
QListWidget::item:selected {{ background: {SELECT}; color: {INK}; }}
QListWidget::item:hover:!selected {{ background: {HOVER}; }}
QListWidget:focus {{ border: 1px solid {COBALT}; }}
QListWidget#reviewList::item:selected {{ background: {HILITE_BG}; border-left: 3px solid {HILITE}; }}
QListWidget::item:selected:!active {{ background: {SELECT}; color: {INK}; }}
QListWidget#reviewList::item:selected:!active {{ background: {HILITE_BG}; }}
QListWidget::indicator {{ width: 15px; height: 15px; border: 1px solid {BORDER_2}; border-radius: 3px; background: {SHEET}; }}
QListWidget::indicator:checked {{ background: {INK}; border-color: {INK}; }}
#toolbar, #footbar {{ background: {SHEET}; }}
#toolbar {{ border-bottom: 1px solid {HAIR}; }}
#footbar {{ border-top: 1px solid {HAIR}; }}
#emptyPage {{ background: {PAPER}; }}
#reviewPage {{ background: {SHEET}; }}
QScrollArea {{ background: {SHEET}; border: none; }}
#inspectBox {{ background: {SHEET_2}; border-top: 1px solid {HAIR}; }}
QStatusBar QLabel#msg {{ padding-left: 10px; }}

QTabWidget::pane {{ border: none; border-top: 1px solid {HAIR}; }}
QTabBar::tab {{ background: transparent; padding: 9px 14px 8px; color: {MUTED}; border: none; border-bottom: 2px solid transparent; font-weight: 600; }}
QTabBar::tab:selected {{ color: {INK}; border-bottom: 2px solid {INK}; }}
QTabBar::tab:hover:!selected {{ color: {INK_2}; }}

QSpinBox, QComboBox {{ background: {SHEET}; border: 1px solid {BORDER}; border-radius: 6px; padding: 4px 6px; }}
QSpinBox:focus, QComboBox:focus {{ border: 2px solid {COBALT}; }}
QComboBox {{ padding-right: 22px; }}
QComboBox::drop-down {{ subcontrol-origin: padding; subcontrol-position: center right; width: 20px; border: none; border-left: 1px solid {HAIR}; }}
QComboBox::down-arrow {{ image: url({ARROW}); width: 10px; height: 6px; }}
QSpinBox::up-button, QSpinBox::down-button {{ width: 0; border: none; }}
QCheckBox {{ spacing: 8px; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border: 1px solid {BORDER_2}; border-radius: 3px; background: {SHEET}; }}
QCheckBox::indicator:checked {{ background: {INK}; border-color: {INK}; image: none; }}
QCheckBox:focus {{ color: {COBALT}; }}
QSlider::groove:horizontal {{ height: 3px; background: {HAIR}; }}
QSlider::sub-page:horizontal {{ height: 3px; background: {INK_2}; }}
QSlider::handle:horizontal {{ background: {INK}; width: 12px; height: 16px; margin: -7px 0; border-radius: 2px; }}
QSlider:focus {{ border: 1px dotted {COBALT}; }}
QScrollBar:vertical {{ width: 10px; background: transparent; }} QScrollBar::handle:vertical {{ background: {SCROLL}; border-radius: 4px; min-height: 30px; }}
QScrollBar:horizontal {{ height: 10px; background: transparent; }} QScrollBar::handle:horizontal {{ background: {SCROLL}; border-radius: 4px; min-width: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QProgressBar {{ border: none; background: {HAIR}; height: 3px; }} QProgressBar::chunk {{ background: {INK}; }}

#banner {{ background: {RED_BG}; border-bottom: 1px solid {RED_LINE}; }}
#bannerText {{ color: {RED_TEXT}; }}
#bannerOk {{ background: {GREEN_BG}; border-bottom: 1px solid {GREEN_LINE}; }}
#bannerOkText {{ color: {GREEN_TEXT}; }}
QStatusBar {{ background: {SHEET}; border-top: 1px solid {HAIR}; color: {MUTED}; }}
QStatusBar QLabel {{ color: {MUTED}; font-size: 13px; }}
QSplitter::handle {{ background: {HAIR}; }}
QMenu {{ background: {SHEET}; border: 1px solid {BORDER}; padding: 4px; }}
QMenu::item {{ padding: 5px 18px 5px 22px; color: {INK}; }}
QMenu::item:selected {{ background: {SELECT}; }}
QMenu::item:disabled {{ color: {FAINT}; }}
QMenu::separator {{ height: 1px; background: {HAIR}; margin: 4px 6px; }}
QMenu::indicator {{ width: 13px; height: 13px; }}
QComboBox QAbstractItemView {{ background: {SHEET}; color: {INK}; selection-background-color: {SELECT}; selection-color: {INK}; border: 1px solid {BORDER}; }}
QSpinBox:disabled, QComboBox:disabled, QCheckBox:disabled, QLabel:disabled {{ color: {FAINT}; }}
QPlainTextEdit {{ background: {SHEET}; border: 1px solid {HAIR}; font-family: 'DejaVu Sans Mono', Menlo, Consolas, monospace; font-size: 12px; color: {INK_2}; }}
"""
