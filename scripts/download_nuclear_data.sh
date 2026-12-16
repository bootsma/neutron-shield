#!/usr/bin/env bash
# Download nuclear data libraries used by xsgen.
#
# Usage:
#   scripts/download_nuclear_data.sh [DEST_DIR] [--keep-archive]
#
# DEST_DIR defaults to $NUCLEAR_DATA_DIR, then a nuclear_data folder next to the repository
# (outside it, so the ~13 GB library never ends up in git).
# Interrupted downloads resume when the script is re-run.
#
# Libraries:
#   endfb-viii.0-hdf5   ENDF/B-VIII.0, OpenMC HDF5 format (NJOY 2016.68), from https://openmc.org/data/
#                       Incident neutron (250, 293.6, 600, 900, 1200, 2500 K), thermal scattering,
#                       photoatomic and atomic relaxation data. ~3.4 GB download.
#   JENDL-HE-2007       JENDL/HE-2007 (20 MeV - 3 GeV), ENDF-6 only. NOT downloaded here: the JAEA
#                       server blocks scripted downloads. Fetch
#                       https://wwwndc.jaea.go.jp/ftpnd/ftp/JENDL/jendl-he2007n.tar.gz in a browser,
#                       extract it into DEST_DIR, then build jendl-he2007-hdf5/ with
#                       python -I scripts/process_jendl_he.py   (needs njoy2016 from conda-forge)
set -euo pipefail

KEEP_ARCHIVE=0
DEST=""
for arg in "$@"; do
  case "$arg" in
    --keep-archive) KEEP_ARCHIVE=1 ;;
    -h|--help) sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) echo "Unknown option: $arg" >&2; exit 2 ;;
    *) DEST="$arg" ;;
  esac
done
REPO_PARENT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEST="${DEST:-${NUCLEAR_DATA_DIR:-$REPO_PARENT/nuclear_data}}"

for tool in curl tar xz sha256sum; do
  command -v "$tool" >/dev/null || { echo "Missing required tool: $tool" >&2; exit 1; }
done

# name | url | archive file | size (bytes) | sha256
LIBRARIES=(
  "endfb-viii.0-hdf5|https://anl.box.com/shared/static/uhbxlrx7hvxqw27psymfbhi7bx7s6u6a.xz|endfb80.tar.xz|3383607420|200cc6b97aa8cacc3f70ebc169bb91cf39381875fc80fb91ec5d84292da9b970"
)

mkdir -p "$DEST"

for entry in "${LIBRARIES[@]}"; do
  IFS='|' read -r name url archive size sha <<<"$entry"
  libdir="$DEST/$name"

  if [[ -f "$libdir/cross_sections.xml" ]]; then
    echo "[$name] already installed at $libdir"
    continue
  fi

  path="$DEST/$archive"
  if [[ ! -f "$path" ]]; then
    echo "[$name] downloading $(numfmt --to=iec "$size") from $url"
    curl -fL --retry 5 --retry-delay 10 -C - -o "$path.part" "$url"
    mv "$path.part" "$path"
  fi

  actual_size=$(stat -c %s "$path")
  if [[ "$actual_size" != "$size" ]]; then
    echo "[$name] size mismatch: expected $size, got $actual_size. Delete $path and re-run." >&2
    exit 1
  fi
  echo "[$name] verifying SHA-256"
  actual_sha=$(sha256sum "$path" | cut -d' ' -f1)
  if [[ "$actual_sha" != "$sha" ]]; then
    echo "[$name] checksum mismatch: expected $sha, got $actual_sha. Delete $path and re-run." >&2
    exit 1
  fi

  echo "[$name] extracting"
  staging="$DEST/.extract-$name"
  rm -rf "$staging"
  mkdir -p "$staging"
  tar -xJf "$path" -C "$staging"
  xml=$(find "$staging" -maxdepth 2 -name cross_sections.xml | head -n1)
  if [[ -z "$xml" ]]; then
    echo "[$name] no cross_sections.xml found in archive" >&2
    exit 1
  fi
  mv "$(dirname "$xml")" "$libdir"
  rm -rf "$staging"
  [[ "$KEEP_ARCHIVE" == 1 ]] || rm -f "$path"
  echo "[$name] installed at $libdir"
done

cat <<EOF

Done. To use ENDF/B-VIII.0 with OpenMC, add to your shell profile:
  export OPENMC_CROSS_SECTIONS=$DEST/endfb-viii.0-hdf5/cross_sections.xml
EOF
