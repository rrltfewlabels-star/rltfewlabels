"""Build the self-contained Colab notebook for the replication.

Packs the files the run needs (the original scripts, unchanged, placed where their drivers expect
them; the published reference results used by the checks; and the replication scripts) into a small
zip, embeds it in the notebook as base64 text, and writes ``replica_autocontenida.ipynb``. The
notebook then needs no separate upload: open it in Colab and run all cells.

Usage: python build_notebook.py   (run from anywhere; paths are relative to this file)
"""
import base64
import hashlib
import io
import json
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OWN = HERE.parent
REPO = OWN.parent / "bc-rag-cohen-repro-pakdd2027"
TD = "results/ecir/trecdl19"
PROV = REPO / TD / "provenance"

files = {}
for f in sorted(PROV.glob("*.py")) + sorted(PROV.glob("*.sh")):                    # original scripts, at the root
    files[f.name] = f
files["n15_bm25_pool_md5.txt"] = PROV / "logs_n15" / "bm25_pool_md5.txt"
for f in sorted((REPO / "experiments").glob("*.py")):
    files[f"experiments/{f.name}"] = f
for d in ("crossenc-l4-T150", "cohen-bert-l2-B-vs-D", "cohen-bert-l2-B-self", "cohen-bert-l4-B-vs-D", "cohen-bert-l4-B-self",
          "n16_training", "bm25_pool"):
    for f in sorted((REPO / TD / d).rglob("*")):
        if f.is_file():
            files[f"{TD}/{d}/{f.relative_to(REPO / TD / d)}"] = f
files[f"{TD}/n16_msmarco_dev.json"] = REPO / TD / "n16_msmarco_dev.json"
files[f"{TD}/provenance/logs_n16/colab_script_md5.txt"] = PROV / "logs_n16" / "colab_script_md5.txt"
for f in [*sorted(HERE.glob("*.py")), OWN / "local" / "extras_after_replica.py", OWN / "p1_erce_holm.py", OWN / "p2_sigma_information.py"]:
    if f.name != "build_notebook.py":
        files[f.name] = f                                                           # replication scripts

buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for name, src in sorted(files.items()):
        info = zipfile.ZipInfo(f"bc-rag-app/{name}", date_time=(2026, 11, 25, 0, 0, 0)); info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = 0o644 << 16
        z.writestr(info, src.read_bytes())
payload = buf.getvalue(); digest = hashlib.md5(payload).hexdigest()
b64 = base64.b64encode(payload).decode()
lines = "\n".join(b64[i:i + 120] for i in range(0, len(b64), 120))

nb = json.load(open(HERE / "replica_l2.ipynb"))
out = []
for c in nb["cells"]:
    s = "".join(c["source"])
    if s.startswith("## 1. The code package"):
        s = ("## 1. The code\nThe next cell carries the code inside the notebook (a small zip written as text): the original scripts, unchanged, "
             "the published reference files used by the checks, and the replication scripts. Nothing has to be uploaded.")
    elif "zip taken from" in s:
        s = ("#@title Code package (embedded)\nimport base64, hashlib, io, zipfile, shutil, os\nPAYLOAD_MD5 = '" + digest + "'\nPAYLOAD = '''\n" + lines + "\n'''\n"
             "raw = base64.b64decode(PAYLOAD.replace('\\n', ''))\nassert hashlib.md5(raw).hexdigest() == PAYLOAD_MD5, 'embedded package is corrupted'\n"
             "shutil.rmtree('/content/bc-rag-app', ignore_errors=True)\nzipfile.ZipFile(io.BytesIO(raw)).extractall('/content')\nos.environ['REPLICA_CODE_MD5'] = PAYLOAD_MD5      # recorded in every run report\n"
             "print('code unpacked to /content/bc-rag-app | md5', PAYLOAD_MD5, '|', len(os.listdir('/content/bc-rag-app')), 'entries')")
    elif s.startswith("# Independent replication"):
        s = s.replace("Put `colab_replica_l2.zip` in Drive at `MyDrive/replica_cohen/` and use *Runtime > Run all*: the only thing it asks for is the Drive permission. (Without the zip in Drive, run the cells of steps 0 and 1 by hand and then *Run cell and below* from step 2.)",
                      "Use *Runtime > Run all*: the only thing it asks for is the Drive permission. The code travels inside this notebook.")
    s = s.replace("!SAVE_EVERY=5000 REPLICA_KEYS=", "!DETERMINISTIC=1 SAVE_EVERY=5000 REPLICA_KEYS=")
    c = dict(c); c["source"] = s.splitlines(keepends=True); out.append(c)
nb["cells"] = out
json.dump(nb, open(HERE / "replica_autocontenida.ipynb", "w"), indent=1)

# Second notebook: same steps, but the code is cloned from the private repository instead of travelling inside the notebook.
GH = "OWNER/REPOSITORY"
clone = ("#@title Code from the private repository\n"
         "import base64, os, subprocess\n"
         "from google.colab import userdata\n"
         f"GH_REPO, GIT_REF = '{GH}', 'main'      # set GIT_REF to a commit hash to pin the code\n"
         "env = {**os.environ, 'GIT_TERMINAL_PROMPT': '0'}\n"
         "try:                                      # private repository: Colab secret, passed in a header, never written to disk or printed\n"
         "    token = userdata.get('GITHUB_TOKEN')\n"
         "    auth = base64.b64encode(f'x-access-token:{token}'.encode()).decode()\n"
         "    env.update({'GIT_CONFIG_COUNT': '1', 'GIT_CONFIG_KEY_0': 'http.https://github.com/.extraheader',\n"
         "                'GIT_CONFIG_VALUE_0': f'AUTHORIZATION: basic {auth}'})\n"
         "except Exception:                         # no secret: works only while the repository is public\n"
         "    print('no GITHUB_TOKEN secret; cloning without credentials')\n"
         "subprocess.run('rm -rf /content/repo', shell=True)\n"
         "r = subprocess.run(['git', 'clone', '-q', f'https://github.com/{GH_REPO}.git', '/content/repo'], env=env, capture_output=True, text=True)\n"
         "assert r.returncode == 0, 'clone failed: the repository is private and there is no valid GITHUB_TOKEN secret'\n"
         "subprocess.run(['git', '-C', '/content/repo', 'checkout', '-q', GIT_REF], check=True)\n"
         "commit = subprocess.run(['git', '-C', '/content/repo', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()\n"
         "os.environ['REPLICA_CODE_MD5'] = f'git {commit}'      # recorded in every run report\n"
         "print('code at commit', commit)\n"
         "!bash /content/repo/analisis_propio/colab/prepare_app.sh /content/repo /content/bc-rag-app")
nb2 = json.load(open(HERE / "replica_autocontenida.ipynb"))
for c in nb2["cells"]:
    s = "".join(c["source"])
    if s.startswith("#@title Code package (embedded)"):
        c["source"] = clone.splitlines(keepends=True)
    elif s.startswith("## 1. The code"):
        c["source"] = ("## 1. The code\nCloned from the private repository `" + GH + "`. It needs a Colab secret named `GITHUB_TOKEN` "
                       "(key icon in the left bar, with notebook access enabled) holding a GitHub token that can read that repository; without the secret the clone only works while the repository is public. "
                       "The commit that ran is written into every run report.").splitlines(keepends=True)
    elif s.startswith("# Independent replication"):
        c["source"] = s.replace("The code travels inside this notebook.", "The code is cloned from the private repository.").splitlines(keepends=True)
json.dump(nb2, open(HERE / "replica_desde_repo.ipynb", "w"), indent=1)
print(f"{len(files)} files | zip {len(payload) / 1e6:.2f} MB | md5 {digest} | notebook {(HERE / 'replica_autocontenida.ipynb').stat().st_size / 1e6:.2f} MB")
