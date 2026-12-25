#!/usr/bin/env python3
"""NotaOku başlatıcı: masaüstü uygulamasını açar (tarayıcı gerekmez).

Kullanım
  macOS   : NotaOku.command dosyasına çift tıkla   (ya da Terminal'de: python3 NotaOku.py)
  Windows : NotaOku.bat dosyasına çift tıkla       (ya da: py NotaOku.py)
  Linux   : python3 NotaOku.py

İlk çalıştırmada proje klasöründe .venv adlı ayrı bir Python ortamı kurar ve requirements-app.txt içindeki
paketleri yükler (birkaç dakika sürebilir, internet gerekir). Sonraki açılışlarda doğrudan uygulamayı açar.
requirements-app.txt değişirse paketler kendiliğinden güncellenir.

Seçenekler
  --kur      paketleri yeniden kur
  --yolo     YOLO motoru için ultralytics'i (PyTorch dahil, ~1 GB) .venv'e kurar; models/omr.pt ile birlikte gerekir
  --sistem   .venv kullanma, şu anki Python'daki paketlerle çalıştır
"""
import hashlib
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
VENV = os.path.join(ROOT, ".venv")
REQ = os.path.join(ROOT, "requirements-app.txt")
STAMP = os.path.join(VENV, ".notaoku_paketler")


def say(msg):
    print(f"[NotaOku] {msg}", flush=True)


def fail(msg):
    say("HATA: " + msg)
    sys.exit(1)


def venv_python():
    if os.name == "nt":
        return os.path.join(VENV, "Scripts", "python.exe")
    return os.path.join(VENV, "bin", "python")


def req_hash():
    with open(REQ, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def run_app_here():
    """Uygulamayı bu Python sürecinde açar."""
    sys.path.insert(0, ROOT)
    os.chdir(ROOT)
    from app.main import run
    run()


def ensure_venv(force=False):
    py = venv_python()
    if not os.path.exists(py):
        say("İlk kurulum: proje klasöründe ayrı bir Python ortamı (.venv) oluşturuluyor…")
        import venv
        try:
            venv.EnvBuilder(with_pip=True).create(VENV)
        except Exception as ex:
            fail(f".venv oluşturulamadı ({ex}). macOS/Linux'ta python3-venv kurulu olmalı.")
    try:
        stamp = open(STAMP).read().strip()
    except OSError:
        stamp = ""
    if force or stamp != req_hash():
        say("Gerekli paketler yükleniyor (PySide6, OpenCV, NumPy, mss). İlk seferde birkaç dakika sürebilir…")
        subprocess.call([py, "-m", "pip", "install", "--upgrade", "pip", "-q"])
        code = subprocess.call([py, "-m", "pip", "install", "-r", REQ])
        if code != 0:
            fail("Paketler yüklenemedi. İnternet bağlantısını kontrol et. Python sürümün çok yeniyse "
                 "(ör. 3.14) PySide6 henüz desteklemiyor olabilir: python.org'dan Python 3.12 ya da 3.13 kurup tekrar dene.")
        # Gerçek enstrüman sesi için SoundFont çalıcısı (isteğe bağlı). --no-deps: tinysoundfont pyaudio'yu ister ama
        # NotaOku onu kullanmaz (ses dosyaya üretilir). Hazır paketi Python 3.12'ye kadar var; kurulamazsa yerleşik çalıcı kullanılır.
        if subprocess.call([py, "-m", "pip", "install", "--no-deps", "--only-binary=:all:", "-q", "tinysoundfont"]) != 0:
            say("tinysoundfont bu Python sürümü için hazır değil; sesler yerleşik SoundFont çalıcısıyla üretilecek.")
        with open(STAMP, "w") as fh:
            fh.write(req_hash())
        say("Kurulum tamam.")
    return py


def main():
    args = sys.argv[1:]
    if sys.version_info < (3, 9):
        fail(f"Python {sys.version.split()[0]} çok eski. Python 3.12 ya da 3.13 kur (python.org).")
    if not os.path.exists(os.path.join(ROOT, "app", "main.py")):
        fail("Bu dosya NotaOku proje klasörünün içinde olmalı (yanında app/ ve backend/ klasörleri).")

    if "--sistem" in args or os.path.abspath(sys.prefix) == os.path.abspath(VENV):
        say("Uygulama açılıyor…")
        run_app_here()
        return

    py = ensure_venv(force="--kur" in args)
    if "--yolo" in args:
        say("YOLO motoru için ultralytics kuruluyor (PyTorch dahil, birkaç dakika sürebilir)…")
        if subprocess.call([py, "-m", "pip", "install", "ultralytics"]) != 0:
            say("ultralytics kurulamadı; uygulama kural tabanlı motorla açılacak.")
    code = subprocess.call([py, os.path.abspath(__file__)], cwd=ROOT)   # .venv içindeki Python ile yeniden başlat
    sys.exit(code)


if __name__ == "__main__":
    main()
