# Reprodukcja wyników BIF (arXiv:2010.13872v2, rozdz. 5)

Plik generowany przez `uv run bif-reproduce --report` z `outputs/reproduction/results.jsonl`; nie edytować ręcznie.

- Commit(y): `22ba62c-dirty`, `3336d16-dirty`, `e626ea5-dirty`
- Środowisko: `Darwin-arm64-Apple M5 Pro-torch2.14.1-threads2`
- Wątki torch na przebieg: 2; seedy: 0, 1, 2, 3, 4
- Ostatni przebieg: 2026-11-15T09:11:23+00:00

Status: tolerancja = max(2·σ papera, próg); próg 0.02 dla MCC, 0.01 dla accuracy. **ZGODNE**: |średnia − paper| ≤ tolerancja; **LEPSZE**: powyżej; **ROZNICA**: poniżej; **BRAK**: niepełna seria seedów; **NIEUDANE**: choć jeden seed dał nieskończone przełączniki S (NaN/inf), kolumna n podaje ich liczbę, a średnia i std są tylko z udanych seedów. Warianty spoza `params.yml` używają hiperparametrów bazowych datasetu; „po strojeniu” to najlepsza konfiguracja siatki lr × alpha × epochs wybrana na seedzie 0 **na zbiorze testowym** (wynik optymistyczny).

## Tabela 1 – dane syntetyczne (MCC; σ z Tab. 3)

| Dataset | Wariant | Hiperparametry | Nasze (średnia ± std) | n | Paper (± σ) | Tolerancja | Status |
|---|---|---|---|---|---|---|---|
| Syn1 (xor) | global (pe, bez KL) | bazowe | 1.000 ± 0.000 | 5/5 | 1.000 ± 0.000 | 0.020 | **ZGODNE** |
| Syn1 (xor) | inst, samp | bazowe | 0.727 ± 0.360 | 5/5 | 1.000 ± 0.000 | 0.020 | **ROZNICA** |
| Syn1 (xor) | inst, samp | po strojeniu (lr=0.001, alpha=0.1, epochs=10) | 0.968 ± 0.006 | 5/5 | 1.000 ± 0.000 | 0.020 | **ROZNICA** |
| Syn1 (xor) | inst, pe | bazowe | 0.616 ± 0.279 | 5/5 | 1.000 ± 0.000 | 0.020 | **ROZNICA** |
| Syn1 (xor) | inst, pe | po strojeniu (lr=0.05, alpha=0.01, epochs=5) | 0.982 ± 0.027 | 5/5 | 1.000 ± 0.000 | 0.020 | **ZGODNE** |
| Syn2 (orange_skin) | global (pe, bez KL) | bazowe | 1.000 ± 0.000 | 5/5 | 1.000 ± 0.000 | 0.020 | **ZGODNE** |
| Syn2 (orange_skin) | inst, samp | bazowe | 0.044 ± 0.017 | 5/5 | 1.000 ± 0.000 | 0.020 | **ROZNICA** |
| Syn2 (orange_skin) | inst, samp | po strojeniu (lr=0.05, alpha=0.01, epochs=5) | 0.915 ± 0.156 | 5/5 | 1.000 ± 0.000 | 0.020 | **ROZNICA** |
| Syn2 (orange_skin) | inst, pe | bazowe | 0.556 ± 0.031 | 5/5 | 1.000 ± 0.000 | 0.020 | **ROZNICA** |
| Syn2 (orange_skin) | inst, pe | po strojeniu (lr=0.05, alpha=0.01, epochs=10) | 0.784 ± 0.283 | 5/5 | 1.000 ± 0.000 | 0.020 | **ROZNICA** |
| Syn3 (nonlinear_additive) | global (pe, bez KL) | bazowe | 1.000 ± 0.000 | 5/5 | 0.850 ± 0.201 | 0.402 | **ZGODNE** |
| Syn3 (nonlinear_additive) | inst, samp | bazowe | 0.681 ± 0.145 | 5/5 | 0.936 ± 0.107 | 0.214 | **ROZNICA** |
| Syn3 (nonlinear_additive) | inst, samp | po strojeniu (lr=0.05, alpha=0.01, epochs=10) | 0.525 ± 0.315 | 5/5 | 0.936 ± 0.107 | 0.214 | **ROZNICA** |
| Syn3 (nonlinear_additive) | inst, pe | bazowe | 0.556 ± 0.078 | 5/5 | 0.829 ± 0.201 | 0.402 | **ZGODNE** |
| Syn4 (syn4) | inst, samp | bazowe | 0.856 ± 0.042 | 5/5 | 0.819 ± 0.019 | 0.038 | **ZGODNE** |
| Syn4 (syn4) | inst, pe | bazowe | 0.645 ± 0.088 | 5/5 | 0.840 ± 0.015 | 0.030 | **ROZNICA** |
| Syn4 (syn4) | inst, pe | po strojeniu (lr=0.05, alpha=0.01, epochs=10) | 0.645 ± 0.088 | 5/5 | 0.840 ± 0.015 | 0.030 | **ROZNICA** |
| Syn5 (syn5) | inst, samp | bazowe | 0.844 ± 0.048 | 5/5 | 0.860 ± 0.010 | 0.020 | **ZGODNE** |
| Syn5 (syn5) | inst, pe | bazowe | 0.748 ± 0.025 | 5/5 | 0.790 ± 0.061 | 0.122 | **ZGODNE** |
| Syn6 (syn6) | inst, samp | bazowe | 0.639 ± 0.204 | 5/5 | 0.852 ± 0.025 | 0.050 | **ROZNICA** |
| Syn6 (syn6) | inst, samp | po strojeniu (lr=0.01, alpha=0.1, epochs=10) | 0.680 ± 0.021 | 5/5 | 0.852 ± 0.025 | 0.050 | **ROZNICA** |
| Syn6 (syn6) | inst, pe | bazowe | 0.818 ± 0.027 | 5/5 | 0.856 ± 0.093 | 0.186 | **ZGODNE** |

## Tabela 2 – dane rzeczywiste (accuracy na top-k cechach; σ z Tab. 5)

Oba warianty local porównujemy z tym samym wierszem „Local” papera.

| Dataset | Wariant | k | Hiperparametry | Nasze (średnia ± std) | n | Paper (± σ) | Tolerancja | Status |
|---|---|---|---|---|---|---|---|---|
| Adult | local, params.yml (samp + KL) | 1 | bazowe | 0.817 ± 0.011 | 5/5 | 0.800 ± 0.015 | 0.031 | **ZGODNE** |
| Adult | local, params.yml (samp + KL) | 3 | bazowe | 0.837 ± 0.001 | 5/5 | 0.818 ± 0.006 | 0.012 | **LEPSZE** |
| Adult | local, params.yml (samp + KL) | 5 | bazowe | 0.837 ± 0.002 | 5/5 | 0.823 ± 0.007 | 0.013 | **LEPSZE** |
| Adult | local, wg B.1 (pe, bez KL) | 1 | bazowe | 0.790 ± 0.017 | 5/5 | 0.800 ± 0.015 | 0.031 | **ZGODNE** |
| Adult | local, wg B.1 (pe, bez KL) | 3 | bazowe | 0.827 ± 0.007 | 5/5 | 0.818 ± 0.006 | 0.012 | **ZGODNE** |
| Adult | local, wg B.1 (pe, bez KL) | 5 | bazowe | 0.824 ± 0.011 | 5/5 | 0.823 ± 0.007 | 0.013 | **ZGODNE** |
| Adult | global (pe, bez KL) | 1 | bazowe | 0.645 ± 0.000 | 5/5 | 0.782 ± 0.012 | 0.024 | **ROZNICA** |
| Adult | global (pe, bez KL) | 1 | po strojeniu (lr=0.05, alpha=0.01, epochs=5) | 0.645 ± 0.000 | 5/5 | 0.782 ± 0.012 | 0.024 | **ROZNICA** |
| Adult | global (pe, bez KL) | 3 | bazowe | 0.647 ± 0.000 | 5/5 | 0.765 ± 0.059 | 0.118 | **ROZNICA** |
| Adult | global (pe, bez KL) | 3 | po strojeniu (lr=0.05, alpha=0.01, epochs=5) | 0.737 ± 0.000 | 5/5 | 0.765 ± 0.059 | 0.118 | **ZGODNE** |
| Adult | global (pe, bez KL) | 5 | bazowe | 0.757 ± 0.000 | 5/5 | 0.824 ± 0.000 | 0.010 | **ROZNICA** |
| Adult | global (pe, bez KL) | 5 | po strojeniu (lr=0.05, alpha=0.01, epochs=5) | 0.794 ± 0.000 | 5/5 | 0.824 ± 0.000 | 0.010 | **ROZNICA** |
| Credit | local, params.yml (samp + KL) | 1 | bazowe | 0.913 ± 0.019 | 5/5 | 0.905 ± 0.038 | 0.076 | **ZGODNE** |
| Credit | local, params.yml (samp + KL) | 3 | bazowe | 0.940 ± 0.013 | 5/5 | 0.929 ± 0.012 | 0.024 | **ZGODNE** |
| Credit | local, params.yml (samp + KL) | 5 | bazowe | 0.949 ± 0.010 | 5/5 | 0.941 ± 0.027 | 0.055 | **ZGODNE** |
| Credit | local, wg B.1 (pe, bez KL) | 1 | bazowe | 0.738 ± 0.140 | 5/5 | 0.905 ± 0.038 | 0.076 | **ROZNICA** |
| Credit | local, wg B.1 (pe, bez KL) | 1 | po strojeniu (lr=0.01, alpha=0.01, epochs=5) | 0.868 ± 0.027 | 5/5 | 0.905 ± 0.038 | 0.076 | **ZGODNE** |
| Credit | local, wg B.1 (pe, bez KL) | 3 | bazowe | 0.772 ± 0.133 | 5/5 | 0.929 ± 0.012 | 0.024 | **ROZNICA** |
| Credit | local, wg B.1 (pe, bez KL) | 3 | po strojeniu (lr=0.01, alpha=0.01, epochs=5) | 0.838 ± 0.117 | 5/5 | 0.929 ± 0.012 | 0.024 | **ROZNICA** |
| Credit | local, wg B.1 (pe, bez KL) | 5 | bazowe | 0.775 ± 0.083 | 5/5 | 0.941 ± 0.027 | 0.055 | **ROZNICA** |
| Credit | local, wg B.1 (pe, bez KL) | 5 | po strojeniu (lr=0.01, alpha=0.01, epochs=5) | 0.818 ± 0.144 | 5/5 | 0.941 ± 0.027 | 0.055 | **ROZNICA** |
| Credit | global (pe, bez KL) | 1 | bazowe | 0.832 ± 0.000 | 5/5 | 0.961 ± 0.016 | 0.032 | **ROZNICA** |
| Credit | global (pe, bez KL) | 1 | po strojeniu (lr=0.05, alpha=0.01, epochs=5) | 0.945 ± 0.000 | 5/5 | 0.961 ± 0.016 | 0.032 | **ZGODNE** |
| Credit | global (pe, bez KL) | 3 | bazowe | 0.856 ± 0.000 | 5/5 | 0.949 ± 0.008 | 0.017 | **ROZNICA** |
| Credit | global (pe, bez KL) | 3 | po strojeniu (lr=0.05, alpha=0.01, epochs=5) | 0.954 ± 0.000 | 5/5 | 0.949 ± 0.008 | 0.017 | **ZGODNE** |
| Credit | global (pe, bez KL) | 5 | bazowe | 0.912 ± 0.000 | 5/5 | 0.949 ± 0.002 | 0.010 | **ROZNICA** |
| Credit | global (pe, bez KL) | 5 | po strojeniu (lr=0.05, alpha=0.01, epochs=5) | 0.949 ± 0.000 | 5/5 | 0.949 ± 0.002 | 0.010 | **ZGODNE** |

## Tab. 2 – górna granica global (informacyjnie)

Najlepsze accuracy osiągalne przez dowolny zbiór k cech w protokole ewaluacji `bif` (cechy spoza zbioru zastąpione średnią ze zbioru testowego, model g w trybie train). Gdy paper przekracza granicę, żaden ranking cech nie da jego wyniku w tym protokole. Statusy w Tab. 2 bez zmian.

| Dataset | k | Granica | Najlepsze cechy | Paper | Nasze global (bazowe / po strojeniu) | Uwaga |
|---|---|---|---|---|---|---|
| Adult | 1 | 0.776 | 10 | 0.782 | 0.645 / 0.645 | paper > granica (nieosiągalne w protokole kodu) |
| Adult | 3 | 0.829 | 4, 5, 10 | 0.765 | 0.647 / 0.737 |  |
| Adult | 5 | 0.838 | 4, 5, 10, 11, 12 | 0.824 | 0.757 / 0.794 |  |
| Credit | 1 | 0.945 | 13 | 0.961 | 0.832 / 0.945 | paper > granica (nieosiągalne w protokole kodu) |
| Credit | 3 | 0.963 | 1, 9, 13 | 0.949 | 0.856 / 0.954 |  |
| Credit | 5 | 0.967 | 1, 4, 9, 13, 16 | 0.949 | 0.912 / 0.949 |  |

## Tabela 4 / Rys. 3 – MNIST 3 vs 8 (post-hoc accuracy)

| Dataset | Wariant | k | Hiperparametry | Nasze (średnia ± std) | n | Paper (± σ) | Tolerancja | Status |
|---|---|---|---|---|---|---|---|---|
| MNIST 3 vs 8 | local | 1 | bazowe | 0.802 ± 0.029 | 5/5 | 0.788 ± 0.038 | 0.076 | **ZGODNE** |
| MNIST 3 vs 8 | local | 2 | bazowe | 0.937 ± 0.024 | 5/5 | 0.937 ± 0.039 | 0.078 | **ZGODNE** |
| MNIST 3 vs 8 | local | 3 | bazowe | 0.975 ± 0.006 | 5/5 | 0.973 ± 0.008 | 0.016 | **ZGODNE** |
| MNIST 3 vs 8 | local | 4 | bazowe | 0.984 ± 0.004 | 5/5 | 0.980 ± 0.005 | 0.010 | **ZGODNE** |
| MNIST 3 vs 8 | local | 5 | bazowe | 0.986 ± 0.003 | 5/5 | 0.981 ± 0.004 | 0.010 | **ZGODNE** |

## Rys. 2 / Appendix C – rozkład wag globalnych (informacyjnie)

Średnia i suma odchyleń rozkładu Dirichleta wariantu global (bez kryterium zgodności).

| Dataset | Średnie wagi (po seedach) | Σσ (nasze) | Paper |
|---|---|---|---|
| Syn1 (xor) | 0.1931, 0.1895, 0.0656, 0.0685, 0.0582, 0.0594, 0.0743, 0.0772, 0.0741, 0.0677, 0.0724 | 1.164 | wagi 0.4986, 0.5015 |
| Syn2 (orange_skin) | 0.1251, 0.1207, 0.1222, 0.1223, 0.0743, 0.0691, 0.0861, 0.0679, 0.0842, 0.0660, 0.0619 | 1.165 | wagi 0.2585, 0.2490, 0.2451, 0.2449 |
| Syn3 (nonlinear_additive) | 0.2532, 0.1326, 0.0815, 0.1717, 0.0463, 0.0449, 0.0597, 0.0540, 0.0628, 0.0509, 0.0424 | 1.193 |  |

Teza papera (Syn3 ma większą niepewność niż Syn2, Σσ 0.49 vs 0.25): **potwierdzona** (nasze Σσ: Syn3 = 1.193, Syn2 = 1.165).
