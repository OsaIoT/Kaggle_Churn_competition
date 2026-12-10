# Results

Una riga per esperimento. Validation: balanced accuracy e AUC sul validation set (cutoff 10 Nov, horizon 10 giorni). Kaggle: score pubblico.

Dal 2026-12-04 la validation tiene solo gli utenti con almeno un evento nel periodo di label, come il test (vedi il Kaggle check in `01_baseline`). Le righe segnate (v1) usano tutti gli utenti e non sono confrontabili con le altre.

Le righe segnate (CV) sono la media sulle 3 date della cross-validation (2, 6 e 10 Nov, con gli utenti di train e validation separati): la balanced accuracy è alla soglia 0.5. Nelle righe con la validazione singola (10 Nov) la balanced accuracy è alla soglia scelta da `validate`, indicata tra parentesi.

| Data | Notebook | Autore | Feature | Modello | Balanced acc. validation | AUC validation | Kaggle pubblico |
|---|---|---|---|---|---|---|---|
| 2026-12-01 | 01_baseline | OsaIoT | nessuna | sempre 0 | 0.500 | – | |
| 2026-12-01 | 01_baseline | OsaIoT | n_thumbs_down | regola: più di 5 Thumbs Down in 30 giorni (v1) | 0.653 | – | 0.604 |
| 2026-12-04 | 01_baseline | OsaIoT | n_thumbs_down | regola: più di 5 Thumbs Down in 30 giorni | 0.616 | – | 0.604 (stessa submission) |
| 2026-12-08 | 02_logistic | riccardo-rinaudo | 23 feature base (conteggi 30 giorni) | StandardScaler + LogisticRegression (class_weight balanced), soglia 0.45 | 0.649 | 0.690 | 0.663 |
| 2026-12-08 | 02_logistic | riccardo-rinaudo | 24 rate features (per giorno, tutta la storia), snapshot impilati | StandardScaler + LogisticRegression (class_weight balanced), soglia CV 0.49 | 0.661 ± 0.002 (CV 2/6/10 Nov; 0.659 al 10 Nov) | 0.708 (CV) | 0.671 |
| 2026-12-08 | 02_logistic | OsaIoT | conteggi negli ultimi 30 giorni, cutoff 31 ott | scaler + LR balanced | 0.6486 (soglia 0.45) | 0.6896 | – |
| 2026-12-08 | 02_logistic | OsaIoT | conteggi negli ultimi 30 giorni, cutoff 31 ott | log1p + scaler + LR balanced | 0.6463 (soglia 0.46) | 0.6910 | – |
| 2026-12-08 | 02_logistic | OsaIoT | tassi al giorno (24), cutoff 31 ott | log1p + scaler + LR balanced | 0.6529 (soglia 0.46) | 0.7055 | – |
| 2026-12-08 | 02_logistic | OsaIoT | tassi al giorno (24), 5 snapshot 15–31 ott | log1p + scaler + LR balanced | 0.6556 (soglia 0.49) | 0.7059 | – |
| 2026-12-08 | 02_logistic | OsaIoT | tassi al giorno (24) | scaler + LR balanced, senza log (CV) | 0.6593 | 0.7080 | – |
| 2026-12-08 | 02_logistic | OsaIoT | tassi al giorno (24) | log1p + scaler + LR balanced (CV) | 0.6586 | 0.7136 | – |
| 2026-12-08 | 03_trees | riccardo-rinaudo | tassi al giorno (24), 5 snapshot 15–31 ott | HGB lr 0.05 × 200 | 0.6637 (soglia 0.50) | 0.7109 | – |
| 2026-12-08 | 03_trees | riccardo-rinaudo | tassi al giorno (24), 5 snapshot 15–31 ott | HGB regolarizzato (lr 0.05 × 300, 15 foglie, foglia min 100, l2 1) | 0.6684 (soglia 0.44) | 0.7158 | – |
| 2026-12-08 | 03_trees | riccardo-rinaudo | tassi al giorno (24) | HGB lr 0.05 × 200 (CV) | 0.6429 | 0.7015 | – |
| 2026-12-08 | 03_trees | riccardo-rinaudo | tassi al giorno (24) | HGB regolarizzato (CV) | 0.6512 | 0.7081 | – |
| 2026-12-08 | 03_trees | riccardo-rinaudo | tassi al giorno (24) | HGB default, early stopping (CV) | 0.6530 | 0.7086 | – |
| 2026-12-08 | 03_trees | riccardo-rinaudo | tassi al giorno (24) | HGB scelto (lr 0.02 × 300, 15 foglie, foglia min 300, l2 1, max_features 0.5) (CV) | 0.6621 | 0.7159 | – |
| 2026-12-08 | 03_trees | riccardo-rinaudo | tassi al giorno (24) | ExtraTrees, 300 alberi, foglia min 30, max_features 0.5 (CV) | 0.6435 (0.6622 a soglia 0.41) | 0.7131 | – |
| 2026-12-08 | 04_trend | OsaIoT | tassi + tassi degli ultimi 7 giorni (30) | log1p + scaler + LR balanced (CV) | 0.6555 | 0.7123 | – |
| 2026-12-08 | 04_trend | OsaIoT | tassi + tassi degli ultimi 7 giorni (30) | HGB scelto in 03_trees (CV) | 0.6638 | 0.7145 | – |
| 2026-12-08 | 04_trend | OsaIoT | tassi + quote di pagina (41) | log1p + scaler + LR balanced (CV) | 0.6608 | 0.7178 | – |
| 2026-12-08 | 04_trend | OsaIoT | tassi + quote di pagina (41) | HGB scelto in 03_trees (CV) | 0.6666 | 0.7277 | – |
| 2026-12-08 | 04_trend | OsaIoT | tassi + quote di pagina shrunk, b = 30 (41) | log1p + scaler + LR balanced (CV) | 0.6622 | 0.7243 | – |
| 2026-12-08 | 04_trend | OsaIoT | tassi + quote di pagina shrunk, b = 30 (41) | HGB scelto in 03_trees (CV) | 0.6698 | 0.7278 | – |
| 2026-12-08 | 04_trend | OsaIoT | 7 feature di attività + 17 quote shrunk (24) | log1p + scaler + LR balanced (CV) | 0.6655 | 0.7243 | – |
| 2026-12-08 | 04_trend | OsaIoT | 7 feature di attività + 17 quote shrunk (24) | HGB scelto in 03_trees (CV) | 0.6701 | 0.7275 | – |
| 2026-12-10 | 05_final | OsaIoT | 7 feature di attività + 17 quote shrunk (24) | media delle probabilità di LR e HGB, soglia 0.5 (CV); il modello finale è allenato sui 7 snapshot 17 ott – 10 nov | 0.6734 | 0.7328 | 0.693 (submission del 4 dic) |
