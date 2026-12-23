#!/usr/bin/env bash
# One studio pass for a piece: draft (if missing) -> Blender build -> numbers -> contact sheet.
# usage: studio/run_pass.sh <piece> <pass-name> [--preview] [--cams hero,side]
# env: BPY_PY = python with the bpy package (default ~/studio/.venv/bin/python)
set -euo pipefail
piece=$1; pass=$2; shift 2
here=$(cd "$(dirname "$0")" && pwd)
py=${BPY_PY:-$HOME/studio/.venv/bin/python}
out=$here/out/$piece
mkdir -p "$out"
if [ ! -f "$out/draft/hero.png" ]; then
  node "$here/preprod/render_draft.mjs" "$piece" "$out/draft"
fi
"$py" "$here/pieces/$piece/build.py" "$out/$pass" "$@" 2>&1 | grep -E "MESH|rendered|Traceback|Error:" || true
shots=$(ls "$out/$pass"/*.png | grep -v sheet)
"$py" "$here/tools/render_stats.py" $shots > "$out/$pass/render_stats.json"
cat "$out/$pass/render_stats.json"
args=()
for f in $shots; do args+=("$(basename "$f" .png)=$f"); done
"$py" "$here/tools/contact_sheet.py" "$out/$pass/sheet.png" --cols 3 --long 768 --title "$piece $pass" "${args[@]}"
