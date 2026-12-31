#!/bin/sh
# Confere se este Linux consegue compilar o app com o xtool. Ver LINUX.md.
ok=1
bad() { echo "FALTA: $1"; ok=0; }
for c in swift xtool wine zip unzip git curl gcc; do
    command -v "$c" >/dev/null 2>&1 || bad "$c"
done
if command -v swift >/dev/null 2>&1; then
    swift --version 2>/dev/null | head -1
    swift --version 2>/dev/null | grep -Eq 'Swift version (6\.([4-9]|[1-9][0-9])|[7-9]\.)' || bad "Swift 6.4 ou mais novo"
fi
if command -v xtool >/dev/null 2>&1; then
    xtool xcode status || bad "Xcode no xtool (xtool xcode install /caminho/Xcode.xip)"
    xtool metal-toolchain status | tee /tmp/metal-status.$$
    grep -q 'status: installed' /tmp/metal-status.$$ || bad "Metal toolchain (xtool metal-toolchain install instalador.exe)"
    rm -f /tmp/metal-status.$$
fi
[ "$ok" = 1 ] && echo "Tudo certo para compilar." || exit 1
