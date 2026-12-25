#!/bin/bash
# macOS: bu dosyaya çift tıkla -> NotaOku masaüstü uygulaması açılır.
cd "$(dirname "$0")" || exit 1
PY=""
for c in python3.13 python3.12 python3.11 python3; do
  if command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
done
if [ -z "$PY" ]; then
  echo "[NotaOku] Python 3 bulunamadı. https://www.python.org/downloads/ adresinden Python 3.12 veya 3.13 kur."
  read -r -p "Kapatmak için Enter'a bas…"; exit 1
fi
"$PY" NotaOku.py "$@"
status=$?
if [ $status -ne 0 ]; then read -r -p "Bir hata oluştu. Kapatmak için Enter'a bas…"; fi
exit $status
