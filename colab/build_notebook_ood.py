"""Write ``fuera_de_dominio.ipynb``: a Colab notebook for the out-of-domain evaluation.

The notebook clones the private repository, fetches the BERT-L2 checkpoints of the local replication
from the branch ``checkpoints-l2``, builds BM25 pools for the BEIR collections with Pyserini in a
separate environment (``beir_pools.py``) and runs ``p14_out_of_domain.py``.  Nothing is trained.
Pools, per-passage scores, summaries and logs are written to ``<Drive>/replica_cohen/ood/``;
running the notebook again skips what is finished.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
clone = "".join(json.load(open(HERE / "replica_desde_repo.ipynb"))["cells"][5]["source"])
assert "GITHUB_TOKEN" in clone and "prepare_app.sh" in clone


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}


cells = [
    md("# Out-of-domain evaluation (exploratory)\n\nRuntime: GPU (**T4** is enough, L4 is faster). Use *Runtime > Run all*. It needs the Colab secret "
       "`GITHUB_TOKEN` (same as the replication notebook). Nothing is trained: the models of the local replication score five BEIR collections.\n\n"
       "Everything is saved in `Drive/replica_cohen/ood/`; running the notebook again resumes."),
    code("!nvidia-smi --query-gpu=name,memory.total --format=csv\n!nproc"),
    md("## 1. Drive"),
    code("import os, time\nfrom google.colab import drive\ndrive.mount('/content/drive')\nOUT = '/content/drive/MyDrive/replica_cohen/ood'\n"
         "for d in ('pools', 'out', 'env'): os.makedirs(f'{OUT}/{d}', exist_ok=True)\nSESSION = time.strftime('%Y%m%d-%H%M')\n"
         "!(date -u; nvidia-smi; nproc; free -g; python -c \"import torch, transformers, numpy, pandas, scipy; print('torch', torch.__version__, 'transformers', transformers.__version__, 'numpy', numpy.__version__, 'pandas', pandas.__version__, 'scipy', scipy.__version__)\") > \"{OUT}/env/{SESSION}_environment.txt\" 2>&1\n"
         "!pip freeze > \"{OUT}/env/{SESSION}_pip_freeze.txt\"\n!tail -1 \"{OUT}/env/{SESSION}_environment.txt\"\nprint('saving to', OUT)"),
    md("## 2. Code and trained models"),
    code(clone),
    code("!git -C /content/repo rev-parse HEAD > \"{OUT}/env/{SESSION}_code_commit.txt\"\n"
         "r = subprocess.run(['git', '-C', '/content/repo', 'fetch', '-q', 'origin', 'checkpoints-l2'], env=env, capture_output=True, text=True)\n"
         "assert r.returncode == 0, r.stderr[-500:]\n"
         "!mkdir -p /content/ckpt_l2 && git -C /content/repo archive FETCH_HEAD | tar -x -C /content/ckpt_l2\n"
         "!cd /content/ckpt_l2 && md5sum -c MD5SUMS"),
    md("## 3. BM25 pools (Pyserini, separate environment)\nAbout 10 to 20 minutes the first time (Java, Pyserini and the indexes are downloaded). "
       "To use fewer collections, list them after the output directory."),
    code("%%bash -s \"$OUT\"\nset -u\nexport JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64; export PATH=$JAVA_HOME/bin:$PATH; export JAVA_TOOL_OPTIONS=\"-Xlog:disable\"\n"
         "if ! /content/pyenv/bin/python -c 'import pyserini' 2>/dev/null; then\n"
         "  apt-get -qq update > /content/apt.log 2>&1; apt-get -qq install -y openjdk-21-jdk-headless >> /content/apt.log 2>&1; echo \"apt exit=$?\"\n"
         "  python -m pip -q install uv > /content/uv.log 2>&1\n"
         "  uv venv -q /content/pyenv --python /usr/bin/python3 >> /content/uv.log 2>&1\n"
         "  env -u UV_SYSTEM_PYTHON uv pip install -q --python /content/pyenv/bin/python pyserini >> /content/uv.log 2>&1; echo \"pyserini install exit=$?\"\n"
         "fi\n"
         "/content/pyenv/bin/python -u /content/repo/analisis_propio/colab/beir_pools.py \"$1/pools\" 2>&1 | grep -v -E 'WARNING|^$' | tee -a \"$1/log_pools.txt\"\n"
         "ls \"$1/pools\""),
    md("## 4. Scoring, analysis and list truncation\n`SEEDS` chooses the models. One line `ANALYSIS ...` per collection and seed, then the truncation comparison. "
       "The final table is also in `ood/out/ood_summary.csv` and `ood_truncation.json`."),
    code("SEEDS = '1'      # screening with one seed; set to '1,2,3,4,5' to confirm (finished pieces are skipped)\n"
         "cmd = (f'cd /content/repo/analisis_propio && REPO_DIR=/content/bc-rag-app REPO=/content/bc-rag-app CKPT=/content/ckpt_l2 TOKENIZERS_PARALLELISM=false '\n"
         "       f'python -u p14_out_of_domain.py --pools \"{OUT}/pools\" --ckpt /content/ckpt_l2 --out \"{OUT}/out\" --seeds {SEEDS} '\n"
         "       f'2>&1 | grep --line-buffered -v -E \"UNEXPECTED|Loading weights|^-----|^Key |LOAD REPORT|^Notes|^$\" | tee -a \"{OUT}/log_p14.txt\"')\n"
         "!{cmd}\n"
         "with open(f'{OUT}/status.txt', 'a') as f: f.write(f'{time.strftime(\"%d %H:%M:%S\")} END\\n')"),
    md("## 5. Release the GPU\nDisconnects the runtime once Drive has been flushed. Set `AUTO_SHUTDOWN = False` to keep it."),
    code("AUTO_SHUTDOWN = True\nimport glob\nprint(sorted(os.path.basename(p) for p in glob.glob(f'{OUT}/out/*'))[:60])\n"
         "if AUTO_SHUTDOWN and os.path.exists(f'{OUT}/out/ood_truncation.json'):\n    drive.flush_and_unmount(); time.sleep(20)\n"
         "    from google.colab import runtime\n    runtime.unassign()"),
]
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"}},
      "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open(HERE / "fuera_de_dominio.ipynb", "w"), indent=1)
print("wrote", HERE / "fuera_de_dominio.ipynb", (HERE / "fuera_de_dominio.ipynb").stat().st_size, "bytes")
