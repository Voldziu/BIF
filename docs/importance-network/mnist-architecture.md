# Architektura sieci ważności MNIST 3 vs 8

Plik generowany przez `uv run bif-importance-network --report` z `outputs/importance-network/results.jsonl`; nie edytować ręcznie.

- Commit(y): `9e1e635-dirty`
- Środowisko: `Darwin-arm64-Apple M5 Pro-torch2.14.1-threads2`
- Wątki torch na przebieg: 2

Learning rate każdego kandydata wybrany z siatki 0.001, 0.003, 0.01 na podziale walidacyjnym (20% części treningowej), seedy 0 i 1, po średnim accuracy post hoc po seedach i k = 1..5; przy remisie mniejszy. Accuracy ± std (ddof=1) pochodzi z przebiegów z wybranym learning rate na pełnej części treningowej i zbiorze testowym, seedy 0..4.

Status liczony istniejącym kryterium reprodukcji ze strojonym `mlp-paper` w miejscu wartości papera: tolerancja = max(2·σ referencji, 0.01); **ZGODNE**: |średnia − referencja| ≤ tolerancja; **LEPSZE**: powyżej; **ROZNICA**: poniżej; **BRAK**: brak kompletu wyników kandydata albo referencji. Kryterium spełnia kandydat ze statusem ZGODNE albo LEPSZE dla każdego k. Wyciek: suma po łatkach różnicy częstości wyboru łatki między klasami na zbiorze testowym, średnia po seedach (0: te same łatki w obu klasach, 2k: zupełnie różne); nie wpływa na status ani wybór zwycięzcy. Mnożenia-dodawania na jedno wyjaśnienie, liczone analitycznie z kształtów warstw. Czas uczenia sieci ważności to miara pomocnicza zależna od maszyny.

## Kandydaci (posortowani po mnożeniach-dodawaniach)

| Kandydat | Parametry | Mnożenia-dodawania | lr | k = 1 | k = 2 | k = 3 | k = 4 | k = 5 | Status (k = 1..5) | Kryterium | Wyciek (k = 1..5) | Czas uczenia |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `global` | 49 | 0 | 0.01 | 0.752 ± 0.000 | 0.717 ± 0.107 | 0.830 ± 0.135 | 0.856 ± 0.000 | 0.862 ± 0.056 | ZGODNE / ROZNICA / ROZNICA / ROZNICA / ROZNICA | nie | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 | 1.2 s |
| `mlp-3` | 2 551 | 2 499 | 0.003 | 0.736 ± 0.114 | 0.786 ± 0.095 | 0.838 ± 0.070 | 0.868 ± 0.089 | 0.881 ± 0.104 | ZGODNE / ROZNICA / ROZNICA / ROZNICA / ROZNICA | nie | 1.86 / 2.84 / 3.91 / 5.00 / 5.87 | 1.4 s |
| `cnn-local-half` | 73 | 3 332 | 0.003 | 0.648 ± 0.004 | 0.715 ± 0.011 | 0.785 ± 0.010 | 0.835 ± 0.005 | 0.867 ± 0.014 | **ROZNICA** | nie | 1.13 / 1.82 / 2.36 / 2.81 / 3.18 | 3.9 s |
| `cnn-local` | 145 | 6 664 | 0.01 | 0.666 ± 0.009 | 0.739 ± 0.011 | 0.804 ± 0.015 | 0.851 ± 0.013 | 0.883 ± 0.013 | **ROZNICA** | nie | 1.24 / 2.12 / 2.66 / 3.15 / 3.52 | 3.9 s |
| `mlp-10` | 8 389 | 8 330 | 0.01 | 0.797 ± 0.038 | 0.858 ± 0.100 | 0.869 ± 0.118 | 0.867 ± 0.137 | 0.865 ± 0.143 | ZGODNE / ROZNICA / ROZNICA / ROZNICA / ROZNICA | nie | 1.91 / 3.44 / 4.84 / 6.35 / 7.70 | 1.4 s |
| `mlp-30` | 25 069 | 24 990 | 0.01 | 0.803 ± 0.030 | 0.874 ± 0.057 | 0.904 ± 0.048 | 0.906 ± 0.043 | 0.914 ± 0.037 | ZGODNE / ROZNICA / ROZNICA / ROZNICA / ROZNICA | nie | 1.93 / 3.46 / 4.76 / 5.81 / 6.88 | 1.4 s |
| `cnn-neigh-half` | 569 | 53 704 | 0.01 | 0.669 ± 0.091 | 0.751 ± 0.137 | 0.788 ± 0.159 | 0.819 ± 0.175 | 0.831 ± 0.182 | **ROZNICA** | nie | 1.26 / 2.07 / 2.51 / 2.80 / 3.04 | 7.5 s |
| `cnn-wide-half` | 1 153 | 81 928 | 0.01 | 0.626 ± 0.161 | 0.646 ± 0.194 | 0.652 ± 0.205 | 0.662 ± 0.215 | 0.667 ± 0.219 | **ROZNICA** | nie | 0.75 / 1.29 / 1.60 / 1.84 / 2.07 | 9.2 s |
| `mlp-100` | 83 449 | 83 300 | 0.003 | 0.805 ± 0.036 | 0.826 ± 0.090 | 0.871 ± 0.059 | 0.900 ± 0.032 | 0.926 ± 0.026 | ZGODNE / ROZNICA / ROZNICA / ROZNICA / ROZNICA | nie | 1.93 / 3.16 / 4.31 / 5.39 / 6.39 | 1.6 s |
| `cnn-neigh` | 2 161 | 157 584 | 0.001 | 0.707 ± 0.012 | 0.804 ± 0.024 | 0.846 ± 0.036 | 0.880 ± 0.030 | 0.902 ± 0.022 | **ROZNICA** | nie | 1.56 / 2.55 / 3.09 / 3.51 / 3.88 | 10.0 s |
| `mlp-300` | 250 249 | 249 900 | 0.003 | 0.802 ± 0.042 | 0.842 ± 0.077 | 0.883 ± 0.059 | 0.898 ± 0.056 | 0.921 ± 0.041 | ZGODNE / ROZNICA / ROZNICA / ROZNICA / ROZNICA | nie | 1.94 / 3.41 / 4.86 / 6.10 / 7.22 | 1.8 s |
| `cnn-wide` | 4 481 | 270 480 | 0.001 | 0.792 ± 0.022 | 0.848 ± 0.036 | 0.904 ± 0.022 | 0.919 ± 0.008 | 0.926 ± 0.006 | ZGODNE / ROZNICA / ROZNICA / ROZNICA / ROZNICA | nie | 1.86 / 3.10 / 3.86 / 4.36 / 4.85 | 13.0 s |
| `mlp-paper` | 341 749 | 339 900 | 0.003 | 0.805 ± 0.035 | 0.941 ± 0.026 | 0.972 ± 0.016 | 0.981 ± 0.007 | 0.985 ± 0.003 | **ZGODNE** | referencja | 1.95 / 3.82 / 5.67 / 7.43 / 9.06 | 2.5 s |

## Wiersz papera i referencja

Wiersz papera to `mlp-paper` z learning rate 0.003 ścieżką `bif-mnist` (powiązanie z Tab. 4); nie jest kandydatem. Referencja kryterium to strojony `mlp-paper` z etapu 2.

| Wiersz | lr | n | k = 1 | k = 2 | k = 3 | k = 4 | k = 5 | Wyciek (k = 1..5) | Czas uczenia |
|---|---|---|---|---|---|---|---|---|---|
| Wiersz papera (`mlp-paper`, bez strojenia) | 0.003 | 5 | 0.802 ± 0.029 | 0.937 ± 0.024 | 0.975 ± 0.006 | 0.984 ± 0.004 | 0.986 ± 0.003 | – | 3.8 s |
| Referencja (strojony `mlp-paper`) | 0.003 | 5/5 | 0.805 ± 0.035 | 0.941 ± 0.026 | 0.972 ± 0.016 | 0.981 ± 0.007 | 0.985 ± 0.003 | 1.95 / 3.82 / 5.67 / 7.43 / 9.06 | 2.5 s |
| Tolerancja = max(2·σ referencji, 0.01) | | | 0.070 | 0.053 | 0.031 | 0.015 | 0.010 | | |

## Zwycięzca

Spośród kandydatów spełniających kryterium (bez referencji) wygrywa ten z najmniejszą liczbą mnożeń-dodawań; przy remisie mniejsza liczba parametrów.

Zwycięzcy nie ma: żaden kandydat poza referencją nie spełnia kryterium jakości. Zmiana o rozmiarze łatki użyje `mlp-paper`.

## Accuracy względem kosztu

![Accuracy względem kosztu](mnist-architecture.png)
