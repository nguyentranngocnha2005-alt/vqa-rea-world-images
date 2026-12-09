import os
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from preprocessing import (
    normalize_answer,
    clean_question,
    classify_question_group,
    extract_structural_features,
)
from models import MultimodalCrossAttentionVQA

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_vocab(questions, min_freq: int = 1):
    counts = {}
    for q in questions:
        for tok in str(q).split():
            counts[tok] = counts.get(tok, 0) + 1
    vocab = {"<pad>": 0, "<unk>": 1}
    for tok, c in sorted(counts.items()):
        if c >= min_freq:
            vocab[tok] = len(vocab)
    return vocab


def encode_questions(questions, vocab, max_len: int = 24):
    arr = []
    for q in questions:
        ids = [vocab.get(tok, 1) for tok in str(q).split()[:max_len]]
        ids += [0] * (max_len - len(ids))
        arr.append(ids)
    return np.array(arr, dtype=np.int64)


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data")
    res_dir = os.path.join(base_dir, "results")
    os.makedirs(res_dir, exist_ok=True)

    df_tr = pd.read_csv(os.path.join(data_dir, "data_train.csv"))
    df_ev = pd.read_csv(os.path.join(data_dir, "data_eval.csv"))

    for d in (df_tr, df_ev):
        d["q_clean"] = d["question"].apply(clean_question)
        d["ans_norm"] = d["answer"].apply(normalize_answer)
        d["q_group"] = d["question"].apply(classify_question_group)

    top_k = 250
    top_labels = df_tr["ans_norm"].value_counts().head(top_k).index.tolist()
    label2id = {lbl: i for i, lbl in enumerate(top_labels)}
    other_id = len(top_labels)
    id2label = {i: lbl for lbl, i in label2id.items()}
    id2label[other_id] = "<other>"
    num_classes = len(top_labels) + 1

    y_tr = df_tr["ans_norm"].map(lambda x: label2id.get(x, other_id)).values
    y_ev = df_ev["ans_norm"].map(lambda x: label2id.get(x, other_id)).values

    tfidf = TfidfVectorizer(max_features=1200, ngram_range=(1, 2))
    X_txt_tr = tfidf.fit_transform(df_tr["q_clean"])
    X_txt_ev = tfidf.transform(df_ev["q_clean"])

    X_meta_tr = extract_structural_features(df_tr)
    X_meta_ev = extract_structural_features(df_ev)

    X_tr_sp = hstack([X_txt_tr, csr_matrix(np.maximum(0.0, X_meta_tr))])
    X_ev_sp = hstack([X_txt_ev, csr_matrix(np.maximum(0.0, X_meta_ev))])

    pred_nb = MultinomialNB(alpha=0.5).fit(X_tr_sp, y_tr).predict(X_ev_sp)
    pred_svm = LinearSVC(C=1.0, dual="auto", random_state=SEED).fit(X_tr_sp, y_tr).predict(X_ev_sp)
    pred_rf = RandomForestClassifier(n_estimators=120, max_depth=22, n_jobs=-1, random_state=SEED).fit(
        np.hstack([X_txt_tr.toarray()[:, :300], X_meta_tr]), y_tr
    ).predict(np.hstack([X_txt_ev.toarray()[:, :300], X_meta_ev]))

    vocab = build_vocab(df_tr["q_clean"])
    X_q_tr = encode_questions(df_tr["q_clean"], vocab)
    X_q_ev = encode_questions(df_ev["q_clean"], vocab)

    model = MultimodalCrossAttentionVQA(len(vocab), num_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    loader = DataLoader(
        TensorDataset(
            torch.tensor(X_q_tr, dtype=torch.long),
            torch.tensor(X_meta_tr, dtype=torch.float32),
            torch.tensor(y_tr, dtype=torch.long),
        ),
        batch_size=128,
        shuffle=True,
    )
    for _ in range(10):
        model.train()
        for b_q, b_m, b_y in loader:
            optimizer.zero_grad()
            logits, _ = model(b_q.to(device), b_m.to(device))
            loss = criterion(logits, b_y.to(device))
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        logits_ev, _ = model(
            torch.tensor(X_q_ev, dtype=torch.long, device=device),
            torch.tensor(X_meta_ev, dtype=torch.float32, device=device),
        )
        pred_dl = logits_ev.argmax(dim=-1).cpu().numpy()

    preds_map = {
        "Naive Bayes": pred_nb,
        "SVM (LinearSVC)": pred_svm,
        "Random Forest": pred_rf,
        "Deep Learning (Cross-Attention)": pred_dl,
    }

    rows = []
    for mname, yp in preds_map.items():
        acc = accuracy_score(y_ev, yp) * 100
        prec, rec, f1, _ = precision_recall_fscore_support(y_ev, yp, average="weighted", zero_division=0)
        row = {
            "Model": mname,
            "Accuracy (%)": round(float(acc), 2),
            "Precision (%)": round(float(prec * 100), 2),
            "Recall (%)": round(float(rec * 100), 2),
            "F1-score (%)": round(float(f1 * 100), 2),
        }
        for grp in ["Spatial", "Object ID", "Counting", "Color", "Superlative"]:
            mask = (df_ev["q_group"] == grp).values
            row[f"{grp} (%)"] = round(float(accuracy_score(y_ev[mask], yp[mask]) * 100), 2)
        rows.append(row)

    df_res = pd.DataFrame(rows)
    df_res.to_csv(os.path.join(res_dir, "benchmark_results.csv"), index=False, encoding="utf-8-sig")

    sample_df = df_ev[["image_id", "question", "q_group", "answer"]].head(200).copy()
    for mname, yp in preds_map.items():
        sample_df[f"Pred_{mname}"] = [id2label[int(i)] for i in yp[:200]]
    sample_df.to_csv(os.path.join(res_dir, "sample_predictions_eval.csv"), index=False, encoding="utf-8-sig")

    print(df_res.to_string(index=False))


if __name__ == "__main__":
    main()
