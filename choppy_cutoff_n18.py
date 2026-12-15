#!/usr/bin/env python3
"""N18 - C4 de Cohen et al. (SIGIR 2021, sec. 5.4 e Tabela 5): corte da lista com Choppy no TREC DL 2019.

Cohen: "Using the Choppy cutoff predictor from Bahri et al. [3], we compare the cutoff performance
between the information contained in a deterministic model ... and our Bayesian model's score
distribution", reportando F1_Choppy / F1_Oracle (%) no top-200; BERT-L2: D 77,3% -> B 80,6%*,
BERT-L4: D 73,6% -> B 79,9%* (t test). O PDF nao descreve treino, folds nem features exatas alem de
"the variance, entropy, and skew values".

Choppy (Bahri et al., SIGIR 2020, arXiv 2004.13012), como descrito no artigo:
  entrada = concat(scores, embedding posicional aprendido de dimensao d - n_feat), so na 1a camada;
  3 camadas Transformer, 8 cabecas, d = 128; atencao + residual + LayerNorm; rFF = uma camada linear
  com ReLU; saida o = softmax(O W_o) sobre as posicoes de corte; perda L = -sum_i o_i C_i (C_i = F1 do
  corte apos a posicao i); Adam, lr 1e-3; no teste, corte no argmax. Dropout e numero de epocas nao
  sao informados: aqui dropout 0 e EPOCHS fixo (escolha nossa, declarada).

Escolhas nossas (o PDF de Cohen nao informa):
  - lista: top-200 do BM25 reordenado pelo score do modelo (D: determinístico; B: media mu das 150
    amostras), desempate pela posicao no BM25 (mesmo criterio do analyze_n15_trecdl.py);
  - relevante = grau >= 2 (mesmo indicador do ERCE); sensibilidade com grau >= 1;
  - F1@k: P = rel(top-k)/k, R = rel(top-k)/R_q, R_q = numero de passagens com grau >= limiar no qrels;
  - features: D = [score]; B-mu = [mu]; B = [mu, variancia, assimetria, entropia diferencial (Vasicek)]
    das 150 amostras; padronizadas com media/desvio do treino de cada fold;
  - avaliacao: validacao cruzada 5-fold por query, REPS repeticoes (folds e inicializacao sorteados com a
    semente da repeticao; os mesmos folds para D, B-mu e B); F1 de cada query = media das repeticoes;
  - metrica principal: 100 * media(F1_Choppy) / media(F1_Oracle), so queries com F1_Oracle > 0 (ao menos
    uma passagem relevante no top-200; o conjunto e o mesmo para D, B-mu e B);
    teste t pareado por query (Cohen usa t test) e IC95% bootstrap sobre queries (B = 2000, seed 42).

Pastas: cohen-bert-l2-B-vs-D[-s2..s5] (D da seed n x B da seed n) e cohen-bert-l4-B-vs-D. As amostras
(.npy) vem de n16_full.zip / n16b_full.zip; o caminho e dado por --samples-root.

Uso: python experiments/choppy_cutoff_n18.py --samples-root <dir> [--reps 10] [--epochs 300] [--rel 2]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import differential_entropy, skew, ttest_rel

REPO = Path(__file__).resolve().parents[1]
TREC = REPO / "results" / "ecir" / "trecdl19"
SETUPS = {"L2-s1": "cohen-bert-l2-B-vs-D", "L2-s2": "cohen-bert-l2-B-vs-D-s2", "L2-s3": "cohen-bert-l2-B-vs-D-s3",
          "L2-s4": "cohen-bert-l2-B-vs-D-s4", "L2-s5": "cohen-bert-l2-B-vs-D-s5", "L4-s1": "cohen-bert-l4-B-vs-D"}
VARIANTS = ["D", "B-mu", "B"]
N = 200
torch.set_num_threads(1)


class Choppy(torch.nn.Module):
    def __init__(self, n_feat, n=N, d=128, h=8, layers=3):
        super().__init__()
        self.pos = torch.nn.Parameter(torch.randn(n, d - n_feat) * 0.02)
        self.att = torch.nn.ModuleList([torch.nn.MultiheadAttention(d, h, batch_first=True) for _ in range(layers)])
        self.ff = torch.nn.ModuleList([torch.nn.Linear(d, d) for _ in range(layers)])
        self.ln1 = torch.nn.ModuleList([torch.nn.LayerNorm(d) for _ in range(layers)])
        self.ln2 = torch.nn.ModuleList([torch.nn.LayerNorm(d) for _ in range(layers)])
        self.out = torch.nn.Linear(d, 1)

    def forward(self, x):                              # x: (batch, n, n_feat)
        z = torch.cat([x, self.pos.expand(x.shape[0], -1, -1)], -1)
        for att, ff, l1, l2 in zip(self.att, self.ff, self.ln1, self.ln2):
            z = l1(z + att(z, z, z, need_weights=False)[0])
            z = l2(z + torch.relu(ff(z)))
        return torch.softmax(self.out(z).squeeze(-1), -1)  # o_i = P(cortar apos a posicao i)


def f1_curve(rels, R):
    """F1 do corte apos cada posicao k = 1..n."""
    hits = np.cumsum(rels)
    k = np.arange(1, len(rels) + 1)
    P, Rc = hits / k, hits / R
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where(hits > 0, 2 * P * Rc / (P + Rc), 0.0)
    return f


def build(setup_dir, samples_root, rel_thr):
    cand = pd.read_csv(TREC / setup_dir / "trecdl19_crossenc_candidates.csv",
                       dtype={"query_id": str, "doc_name": str}).reset_index(drop=True)
    npy = list(Path(samples_root).rglob(f"{setup_dir}/trecdl19_crossenc_samples_T150.npy"))
    assert len(npy) == 1, (setup_dir, npy)
    S = np.load(npy[0]).astype(np.float64)
    assert S.shape == (150, len(cand))
    assert np.allclose(S.mean(0), cand["ce_mu"], atol=1e-4) and np.allclose(S.std(0, ddof=1), cand["ce_sigma"], atol=1e-4)
    qr = pd.read_csv(TREC / "trecdl19_qrels.csv", dtype={"query_id": str, "doc_name": str})
    Rq = qr[qr["rel"] >= rel_thr].groupby("query_id").size()
    feats = {"D": cand[["ce_deterministic"]].to_numpy(float),
             "B-mu": cand[["ce_mu"]].to_numpy(float),
             "B": np.column_stack([cand["ce_mu"], S.var(0, ddof=1), skew(S, axis=0), differential_entropy(S, axis=0)])}
    order_by = {"D": cand["ce_deterministic"].to_numpy(float), "B-mu": cand["ce_mu"].to_numpy(float),
                "B": cand["ce_mu"].to_numpy(float)}
    qids = sorted(cand["query_id"].unique(), key=int)
    X = {v: [] for v in VARIANTS}; C = {v: [] for v in VARIANTS}; keep = []
    for q in qids:
        idx = np.flatnonzero(cand["query_id"].to_numpy() == q)
        assert len(idx) == N
        R = int(Rq.get(q, 0))
        for v in VARIANTS:
            o = np.lexsort((cand["cand_rank_bm25"].to_numpy()[idx], -order_by[v][idx]))
            rels = (cand["rel"].to_numpy()[idx][o] >= rel_thr).astype(float)
            X[v].append(feats[v][idx][o]); C[v].append(f1_curve(rels, R) if R > 0 else np.zeros(N))
        keep.append(R > 0 and C['D'][-1].max() > 0)   # oraculo > 0: ha relevante no top-200
    keep = np.array(keep)
    X = {v: np.stack(X[v])[keep] for v in VARIANTS}; C = {v: np.stack(C[v])[keep] for v in VARIANTS}
    return np.array(qids)[keep], X, C


DEVICE = "cpu"


def train_predict(Xtr, Ctr, Xte, seed, epochs):
    mu, sd = Xtr.reshape(-1, Xtr.shape[-1]).mean(0), Xtr.reshape(-1, Xtr.shape[-1]).std(0) + 1e-8
    xtr = torch.tensor((Xtr - mu) / sd, dtype=torch.float32, device=DEVICE)
    ctr = torch.tensor(Ctr, dtype=torch.float32, device=DEVICE)
    xte = torch.tensor((Xte - mu) / sd, dtype=torch.float32, device=DEVICE)
    torch.manual_seed(seed)
    m = Choppy(Xtr.shape[-1]).to(DEVICE); opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    for _ in range(epochs):
        opt.zero_grad(); loss = -(m(xtr) * ctr).sum(-1).mean(); loss.backward(); opt.step()
    with torch.no_grad():
        return m(xte).argmax(-1).cpu().numpy(), float(loss)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples-root", required=True)
    ap.add_argument("--setups", nargs="*", default=list(SETUPS))
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--rel", type=int, default=2)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cpu", help="cpu ou cuda (o modelo e pequeno; na GPU cada treino leva segundos)")
    a = ap.parse_args()
    global DEVICE
    DEVICE = a.device
    out = Path(a.out) if a.out else TREC / f"n18_choppy_rel{a.rel}_e{a.epochs}.csv"
    t0 = time.time(); rows, perq_rows = [], []
    for st in a.setups:
        qids, X, C = build(SETUPS[st], a.samples_root, a.rel)
        nq = len(qids)
        f1 = {v: np.zeros((a.reps, nq)) for v in VARIANTS}; losses = []
        for r in range(a.reps):
            fold = np.random.RandomState(r).permutation(nq) % a.folds
            for k in range(a.folds):
                tr, te = fold != k, fold == k
                for v in VARIANTS:
                    cut, ls = train_predict(X[v][tr], C[v][tr], X[v][te], seed=1000 * r + k, epochs=a.epochs)
                    f1[v][r, te] = C[v][te][np.arange(te.sum()), cut]
                    losses.append(ls)
            print(f"{st} rep {r + 1}/{a.reps} ({time.time() - t0:.0f} s)", flush=True)
        oracle = {v: C[v].max(1) for v in VARIANTS}
        fq = {v: f1[v].mean(0) for v in VARIANTS}
        rng = np.random.default_rng(42)
        bidx = rng.integers(0, nq, (2000, nq))
        res = {"setup": st, "folder": SETUPS[st], "device": a.device, "rel_thr": a.rel, "n_queries": nq, "reps": a.reps,
               "folds": a.folds, "epochs": a.epochs, "train_loss_mean": float(np.mean(losses))}
        for v in VARIANTS:
            res[f"F1_choppy_{v}"] = float(fq[v].mean()); res[f"F1_oracle_{v}"] = float(oracle[v].mean())
            res[f"pct_oracle_{v}"] = 100 * fq[v].mean() / oracle[v].mean()
            res[f"pct_oracle_perquery_{v}"] = 100 * float(np.mean(fq[v] / oracle[v]))
            res[f"pct_oracle_rep_sd_{v}"] = float(np.std(100 * f1[v].mean(1) / oracle[v].mean(), ddof=1))
        for a_, b_ in [("B", "D"), ("B-mu", "D"), ("B", "B-mu")]:
            dq = fq[a_] - fq[b_]
            res[f"dF1_{a_}_vs_{b_}"] = float(dq.mean())
            res[f"ttest_p_{a_}_vs_{b_}"] = float(ttest_rel(fq[a_], fq[b_]).pvalue)
            ratio = lambda i: 100 * (fq[a_][i].mean() / oracle[a_][i].mean() - fq[b_][i].mean() / oracle[b_][i].mean())
            bs = np.array([ratio(i) for i in bidx])
            res[f"dpct_{a_}_vs_{b_}"] = ratio(np.arange(nq))
            res[f"dpct_ci_low_{a_}_vs_{b_}"], res[f"dpct_ci_high_{a_}_vs_{b_}"] = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
        rows.append(res)
        for i, q in enumerate(qids):
            perq_rows.append({"setup": st, "query_id": q, **{f"F1_{v}": fq[v][i] for v in VARIANTS},
                              **{f"oracle_{v}": oracle[v][i] for v in VARIANTS}})
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}), flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    pd.DataFrame(perq_rows).to_csv(out.with_name(out.stem + "_perquery.csv"), index=False)
    print(f"FIM {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
