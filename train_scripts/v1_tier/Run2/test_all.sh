#!/usr/bin/env bash
# test_all.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
[[ ${APPROVED:-0} == 1 ]] || { echo 'Test only after freeze approval' >&2; exit 2; }
python - "$MANIFEST" "$D" <<'PY'
import json, subprocess, sys
m=json.load(open(sys.argv[1],encoding='utf-8'))
assert m['status']=='frozen' and m['protocol']=='strict' and m['round']=='Run2'
for x in m['checkpoints']:
    subprocess.run(['bash',sys.argv[2]+'/test_one.sh',x['run'],x['dataset_key'],
                    x['checkpoint'],x['checkpoint_sha256']],check=True)
PY
