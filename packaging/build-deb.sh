#!/usr/bin/env bash
# Build robomath and demuvo as .deb files, inside a clean Debian container, so the
# result does not depend on what this machine has installed.
#
#   packaging/build-deb.sh [OUTPUT_FOLDER]      (default: dist-deb/ beside packaging/)
#
# The whole log goes to OUTPUT_FOLDER/build.log.
#
# The steps, which are the same ones you would run on any Debian machine:
#   1. copy the committed files of each project, and add its debian/ folder;
#   2. install what its Build-Depends line asks for;
#   3. dpkg-buildpackage - run debian/rules and write the .deb;
#   4. lintian - check the .deb against Debian's rules.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
demuvo=$(dirname "$here")
robomath=$(dirname "$demuvo")/robomath
out=${1:-$demuvo/dist-deb}
mkdir -p "$out"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

# `git ls-files` lists the committed files only, so caches, build folders and
# unsaved work stay out, and the .deb matches a commit.
for name in robomath demuvo; do
  source=$demuvo
  [ "$name" = robomath ] && source=$robomath
  mkdir -p "$work/$name"
  git -C "$source" ls-files -z | tar -C "$source" --null -T - -cf - | tar -C "$work/$name" -xf -
  cp -r "$here/$name/debian" "$work/$name/debian"
done

docker run --rm -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" \
  -v "$work":/work -v "$out":/out debian:trixie bash -euc '
export DEBIAN_FRONTEND=noninteractive
# The build runs as root, so give the files back to the user when it ends.
trap "chown -R $HOST_UID:$HOST_GID /work /out" EXIT
apt-get update -qq
# devscripts and equivs give mk-build-deps, which installs a Build-Depends line.
apt-get install -y -qq --no-install-recommends build-essential fakeroot devscripts equivs lintian >/dev/null

build() {
  cd "/work/$1"
  mk-build-deps --install --remove --root-cmd "" \
    --tool "apt-get -y -qq --no-install-recommends" debian/control >/dev/null
  dpkg-buildpackage --unsigned-source --unsigned-changes --build=binary
}

build robomath
# demuvo asks for python3-robomath to build, so install the one just made.
apt-get install -y -qq /work/python3-robomath_*.deb >/dev/null
build demuvo

cd /work
lintian --display-info --pedantic ./*.deb || true
cp ./*.deb /out/
' 2>&1 | tee "$out/build.log"
ls -l "$out"
