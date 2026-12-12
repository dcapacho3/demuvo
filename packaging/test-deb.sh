#!/usr/bin/env bash
# Install the .deb files in clean containers, as a new user would, and run demuvo.
#
#   packaging/test-deb.sh [DEB_FOLDER]      (default: dist-deb/ beside packaging/)
#
# It runs twice: on Debian 13, which built the packages, and on Ubuntu 24.04, which
# has an older Python and numpy, so it shows whether the package depends on more
# than it says. Each run starts from an image with nothing of demuvo in it.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
debs=${1:-$(dirname "$here")/dist-deb}

for image in debian:trixie ubuntu:24.04; do
  echo "=== $image"
  docker run --rm -v "$debs":/debs:ro "$image" bash -euxc '
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
# The Ubuntu image tells dpkg to skip man pages and docs, so lift that, or the
# checks below would fail on a package that is right.
rm -f /etc/dpkg/dpkg.cfg.d/excludes
# apt resolves the Depends of both files, and installs the Recommends too.
apt-get install -y -qq /debs/python3-robomath_*.deb /debs/demuvo_*.deb >/dev/null

demuvo --version
test -f /usr/share/man/man1/demuvo.1.gz
test -f /usr/share/applications/demuvo.desktop
test -f /usr/share/icons/hicolor/64x64/apps/demuvo.png

# The examples sit under /usr/share/doc, where nobody can write, so work on a copy.
cp -r /usr/share/doc/demuvo/examples /tmp/examples
cd /tmp
demuvo --check examples/worlds/astar.toml
demuvo --seeds 2 --limit 60 examples/worlds/astar.toml
demuvo --verify-determinism --limit 20 examples/worlds/astar.toml
demuvo trace examples/worlds/astar.toml --out run.npz
demuvo bench examples/benchmarks/planners.toml --jobs 2

# A plug-in in C++: apt installs the compiler, since the package only suggests it.
apt-get install -y -qq g++ >/dev/null
g++ -O2 -shared -fPIC -o examples/native/libbfs.so examples/native/bfs.cpp
demuvo --seeds 1 --limit 60 examples/native/native.toml

# The window, on a virtual screen with software drawing.
apt-get install -y -qq xvfb libgl1-mesa-dri >/dev/null
xvfb-run -a demuvo --seconds 3 examples/worlds/astar.toml
echo PASSED
'
done
