#!/bin/bash
# Build ALVR's client library for iOS on Linux and pack it as ALVRClientCore.xcframework,
# using the iPhoneOS SDK from the Xcode that xtool installed. Mac: build_and_repack.sh.
set -euo pipefail
cd "$(dirname "$0")"
APP=$PWD
CACHE=${XDG_CACHE_HOME:-$HOME/.cache}/myphonevision

./fetch_alvr.sh

DEV=$(xtool xcode status | sed -n 's/^Path: //p')
SDK=$(ls -d "$DEV"/Platforms/iPhoneOS.platform/Developer/SDKs/iPhoneOS*.sdk | sort -V | tail -1)

# clang: from the Swift toolchain, else from the system.
find_tool() {
    local swiftdir
    swiftdir=$(dirname "$(readlink -f "$(command -v swift)")")
    for p in "$swiftdir/$1" "/usr/lib/swift/bin/$1" "$(command -v "$1" || true)"; do
        [ -n "$p" ] && [ -x "$p" ] && { echo "$p"; return; }
    done
    echo "FALTA: $1 (sudo pacman -S clang)" >&2
    exit 1
}
CLANG=$(find_tool clang)
# The linker must know the new SDK: use the one xtool ships, not the system's.
xtool darwin-toolchain install
LD64=${DEV%/xcode/*}/darwin-toolchain/bin/ld64.lld
[ -x "$LD64" ] || { echo "FALTA: $LD64" >&2; exit 1; }
"$LD64" --version

export PATH="$HOME/.cargo/bin:$PATH"
if ! command -v rustup > /dev/null; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs |
        RUSTUP_INIT_SKIP_PATH_CHECK=yes sh -s -- -y --profile minimal
fi
command -v cbindgen > /dev/null || cargo install --locked cbindgen

mkdir -p "$CACHE"
LINKER=$CACHE/ios-clang
# -mlinker-version: without it clang assumes an old linker and omits -platform_version.
printf '#!/bin/sh\nexec "%s" -target arm64-apple-ios17.0 -isysroot "%s" --ld-path="%s" -mlinker-version=1000 "$@"\n' \
    "$CLANG" "$SDK" "$LD64" > "$LINKER"
chmod +x "$LINKER"

export SDKROOT="$SDK" IPHONEOS_DEPLOYMENT_TARGET=17.0
export CARGO_TARGET_AARCH64_APPLE_IOS_LINKER="$LINKER"
export CARGO_TARGET_AARCH64_APPLE_IOS_RUSTFLAGS="-Clink-arg=-Wl,-install_name,@rpath/libalvr_client_core.dylib"
export CARGO_PROFILE_DISTRIBUTION_STRIP=none       # there is no Apple strip here
export CARGO_TARGET_DIR="$CACHE/alvr-target"       # outside the checkout, so rebuilds are fast

cd ALVR      # ALVR pins its Rust version in rust-toolchain.toml
rustup target add aarch64-apple-ios
cargo build --target=aarch64-apple-ios -p alvr_client_core --profile distribution
(cd alvr/client_core && cbindgen --config cbindgen.toml --crate alvr_client_core --output ../../alvr_client_core.h)
cd "$APP"

OUT=ALVRClientCore.xcframework
rm -rf "$OUT"
mkdir -p "$OUT/ios-arm64/Headers"
cp "$CARGO_TARGET_DIR/aarch64-apple-ios/distribution/libalvr_client_core.dylib" "$OUT/ios-arm64/"
cp ALVR/alvr_client_core.h "$OUT/ios-arm64/Headers/"
cat > "$OUT/Info.plist" <<'P'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>AvailableLibraries</key>
    <array>
        <dict>
            <key>BinaryPath</key><string>libalvr_client_core.dylib</string>
            <key>HeadersPath</key><string>Headers</string>
            <key>LibraryIdentifier</key><string>ios-arm64</string>
            <key>LibraryPath</key><string>libalvr_client_core.dylib</string>
            <key>SupportedArchitectures</key><array><string>arm64</string></array>
            <key>SupportedPlatform</key><string>ios</string>
        </dict>
    </array>
    <key>CFBundlePackageType</key><string>XFWK</string>
    <key>XCFrameworkFormatVersion</key><string>1.0</string>
</dict>
</plist>
P
echo "Pronto: $OUT"
