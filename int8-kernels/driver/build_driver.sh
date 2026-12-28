#!/usr/bin/env bash
# Builds Mesa 26.2.6 + Borchev's Viola patch + the patch in this folder into $DRIVER_DIR.
# It does not touch the system driver. Needs: git, meson, ninja, gcc, python3-mako, glslang, libdrm headers
# and the other Mesa build packages. Mesa 26.2.6 wants meson 1.4 and libdrm 2.4.133 or newer.
# On Bazzite, run it inside a distrobox.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); . "$here/../../config.sh"
mkdir -p "$DRIVER_DIR"; cd "$DRIVER_DIR"
[ ! -e mesa ] || { echo "STOP: $DRIVER_DIR/mesa already exists"; exit 1; }
git clone -q --depth 1 -b mesa-26.2.6 https://gitlab.freedesktop.org/mesa/mesa.git mesa
git clone -q https://github.com/Borchev/mesa_viola_support.git borchev
git -C borchev checkout -q 7da6e50
patch -d mesa -Np1 -i "$DRIVER_DIR/borchev/radv-viola-ml.patch"
patch -d mesa -Np1 -i "$here/viola_llm.patch"
meson setup build mesa --prefix="$DRIVER_DIR/install" --buildtype=release -Dvulkan-drivers=amd -Dgallium-drivers= \
  -Dllvm=disabled -Dplatforms=x11,wayland -Dopengl=false -Dglx=disabled -Degl=disabled -Dgbm=disabled -Dgles1=disabled \
  -Dgles2=disabled -Dglvnd=disabled -Dvulkan-layers= -Dbuild-tests=false
ninja -C build install
echo "driver ready: $DRIVER_DIR/install"
