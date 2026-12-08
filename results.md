# Results

Una riga per esperimento. Validation: balanced accuracy e AUC sul validation set (cutoff 10 Nov, horizon 10 giorni). Kaggle: score pubblico.

Dal 2026-12-04 la validation tiene solo gli utenti con almeno un evento nel periodo di label, come il test (vedi il Kaggle check in `01_baseline`). Le righe segnate (v1) usano tutti gli utenti e non sono confrontabili con le altre.

| Data | Notebook | Autore | Feature | Modello | Balanced acc. validation | AUC validation | Kaggle pubblico |
|---|---|---|---|---|---|---|---|
| 2026-12-01 | 01_baseline | OsaIoT | nessuna | sempre 0 | 0.500 | – | |
| 2026-12-01 | 01_baseline | OsaIoT | n_thumbs_down | regola: più di 5 Thumbs Down in 30 giorni (v1) | 0.653 | – | 0.604 |
| 2026-12-04 | 01_baseline | OsaIoT | n_thumbs_down | regola: più di 5 Thumbs Down in 30 giorni | 0.616 | – | 0.604 (stessa submission) |
| 2026-12-08 | 02_logistic | TUO_USERNAME | 23 feature base (conteggi 30 giorni) | StandardScaler + LogisticRegression (class_weight balanced), soglia 0.45 | 0.649 | 0.690 | 0.663 |
| 2026-12-08 | 02_logistic | TUO_USERNAME | 24 rate features (per giorno, tutta la storia), snapshot impilati | StandardScaler + LogisticRegression (class_weight balanced), soglia CV 0.49 | 0.661 ± 0.002 (CV 2/6/10 Nov; 0.659 al 10 Nov) | 0.708 (CV) | 0.671 |