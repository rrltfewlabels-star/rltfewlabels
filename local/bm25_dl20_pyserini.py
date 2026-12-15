"""N15, etapa 1 - primeira etapa BM25 para o TREC DL 2019 (passage), com Pyserini.

Roda no ambiente virtual /content/pyenv (Pyserini + Java 21), separado do Python do
Colab, para nao trocar a versao do transformers usada pelos cross-encoders.

Por que nao as `scoreddocs` do ir_datasets: em ir_datasets
(datasets/msmarco_passage.py) o top-1000 do TREC DL 2019 passa por ExtractQidPid,
que guarda so qid e pid; TrecScoredDocs entao grava score 0 para todos. Nao ha
ordem de BM25 nesse arquivo.

Primeira etapa usada: o run BM25 padrao do Pyserini (k1 = 0,9, b = 0,4) no indice
pre-construido msmarco-v1-passage, com o mesmo comando da pagina de
reprodutibilidade (2CR) do Pyserini para o DL19. Gate: AP (-l 2), nDCG@10 e
R@1K (-l 2) iguais aos da 2CR (0.2856 / 0.4796 / 0.7863) com 4 casas.

Saidas em results/ecir/trecdl20/bm25_pool/:
  run.msmarco-v1-passage.bm25-default.dl20.txt  (top-1000, formato TREC)
  trec_eval_bm25.txt, dl20_queries.json, dl20_qrels.csv,
  dl20_pool_top<DEPTH>.jsonl (query_id, rank, pid, score, texto), bm25_meta.json
"""
import json, os, subprocess, sys, time
from pathlib import Path

REPO = Path(os.environ.get('REPO_DIR', '/content/bc-rag-app'))
OUT = REPO / 'results' / 'ecir' / 'trecdl20' / 'bm25_pool'; OUT.mkdir(parents=True, exist_ok=True)
DEPTH = int(os.environ.get('DEPTH', 200))
RUN = OUT / 'run.msmarco-v1-passage.bm25-default.dl20.txt'
GATE = {'map': 0.2856, 'ndcg_cut_10': 0.4796, 'recall_1000': 0.7863}   # Pyserini 2CR, DL20, BM25 (k1=0,9, b=0,4)
t0 = time.time()

cmd = [sys.executable, '-m', 'pyserini.search.lucene', '--threads', '8', '--batch-size', '128',
       '--index', 'msmarco-v1-passage', '--topics', 'dl20-passage', '--output', str(RUN),
       '--bm25', '--k1', '0.9', '--b', '0.4']
print(' '.join(cmd), flush=True)
subprocess.run(cmd, check=True)

ev_txt, got = [], {}
for args, key in [(['-c', '-l', '2', '-m', 'map'], 'map'), (['-c', '-m', 'ndcg_cut.10'], 'ndcg_cut_10'),
                  (['-c', '-l', '2', '-m', 'recall.1000'], 'recall_1000')]:
    for attempt in (1, 2):   # stderr registrado se falhar (ver JAVA_TOOL_OPTIONS em run_stage_n15.sh)
        p = subprocess.run([sys.executable, '-m', 'pyserini.eval.trec_eval', *args, 'dl20-passage', str(RUN)],
                           capture_output=True, text=True)
        if p.returncode == 0:
            break
        print(f'trec_eval {args} falhou (tentativa {attempt}):', p.stderr[-1500:], flush=True)
    assert p.returncode == 0, 'trec_eval falhou duas vezes'
    ev_txt.append(' '.join(args) + '\n' + p.stdout)
    for line in p.stdout.splitlines():
        f = line.split()
        if len(f) == 3 and f[0] == key and f[1] == 'all':
            got[key] = float(f[2])
(OUT / 'trec_eval_bm25.txt').write_text('\n'.join(ev_txt))
print('trec_eval BM25:', got, '| 2CR:', GATE, flush=True)
assert all(round(got[k], 4) == v for k, v in GATE.items()), ('gate BM25 falhou', got)

from pyserini.search import get_topics, get_qrels
from pyserini.search.lucene import LuceneSearcher
topics = {str(q): v['title'] for q, v in get_topics('dl20-passage').items()}
qrels = {str(q): {str(d): int(r) for d, r in v.items()} for q, v in get_qrels('dl20-passage').items()}
run = {}
for line in RUN.read_text().splitlines():
    q, _, d, rank, score, _ = line.split()
    run.setdefault(q, []).append((int(rank), d, float(score)))
qids = sorted(set(topics) & set(qrels) & set(run), key=int)
assert len(qids) == 54, len(qids)          # TREC DL 2020 passage: 54 judged queries
searcher = LuceneSearcher.from_prebuilt_index('msmarco-v1-passage')
n_miss, rows = 0, []
for q in qids:
    lst = sorted(run[q])                   # pelo rank do arquivo (1, 2, ...)
    assert [r for r, _, _ in lst[:DEPTH]] == list(range(1, min(DEPTH, len(lst)) + 1)), q
    for rank, d, sc in lst[:DEPTH]:
        doc = searcher.doc(d)
        text = None
        if doc is not None:
            raw = doc.raw()
            if raw:
                try:
                    text = json.loads(raw)['contents']
                except (ValueError, KeyError):
                    text = raw
            if not text:
                text = doc.contents()
        n_miss += text is None
        rows.append({'query_id': q, 'rank': rank, 'pid': d, 'score': sc, 'text': text})
with open(OUT / f'dl20_pool_top{DEPTH}.jsonl', 'w') as f:
    for r in rows:
        f.write(json.dumps(r) + '\n')
json.dump({q: topics[q] for q in qids}, open(OUT / 'dl20_queries.json', 'w'), indent=1)
with open(OUT / 'dl20_qrels.csv', 'w') as f:
    f.write('query_id,doc_name,rel\n')
    for q in qids:
        for d, r in qrels[q].items():
            f.write(f'{q},{d},{r}\n')
import pyserini
meta = {'pyserini_version': getattr(pyserini, '__version__', 'n/d'), 'index': 'msmarco-v1-passage',
        'topics': 'dl20-passage', 'bm25': {'k1': 0.9, 'b': 0.4}, 'command': ' '.join(cmd[1:]),
        'trec_eval': got, 'gate_2cr': GATE, 'n_queries': len(qids), 'depth': DEPTH,
        'pairs': len(rows), 'missing_text': n_miss, 'qrels_total': sum(len(qrels[q]) for q in qids),
        'minutes': round((time.time() - t0) / 60, 2)}
json.dump(meta, open(OUT / 'bm25_meta.json', 'w'), indent=2)
print(json.dumps(meta, indent=1), flush=True)
assert n_miss == 0, 'passagens sem texto'
