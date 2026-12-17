# Odporna ocena sieci ważności MNIST 3 vs 8

Plik generowany przez `uv run bif-importance-network --robust --report` z `outputs/importance-network/results.jsonl` i `outputs/importance-network/robust.jsonl`; nie edytować ręcznie.

- Commit(y): `73888e9-dirty`
- Środowisko: `Darwin-arm64-Apple M5 Pro-torch2.14.1-threads2`
- Wątki torch na przebieg: 2
- Epoki klasyfikatora oceniającego: 30

Te same sieci ważności co w etapie 2 eksperymentu architektury: ten sam model g, seed i learning rate, zbiór testowy, seedy 0..4; wartość ± std (ddof=1) po seedach.

- **Wystarczalność treści**: accuracy klasyfikatora oceniającego względem prawdziwej etykiety na obrazach testowych z zachowanymi k łatkami o najwyższej ważności. Klasyfikator oceniający dostaje piksele i maskę łatek; był uczony na części treningowej z maskami losowanymi niezależnie od obrazu (1..5 łatek), więc nie może odczytać klasy z samego położenia łatek. Wyniki liczy klasyfikator z seedem 0.
- **Wierność względem g**: po wyzerowaniu k wskazanych łatek mierzona jest zmiana odpowiedzi g względem jego odpowiedzi na pełnym obrazie (nie prawdziwej etykiety): spadek pewności to średni spadek prawdopodobieństwa klasy przewidzianej przez g, zmiana klasy to odsetek obrazów, w których g zmienia klasę.
- Poziomy odniesienia: `random` to k łatek losowanych jednostajnie, `random-ink` to k łatek losowanych spośród łatek z tuszem (ostrzejszy dla wierności, bo usunięcie tła niczego nie zmienia).

Kryterium odporne: dla każdego k średnia kandydata nie niższa od średniej `mlp-paper` o więcej niż max(2·σ `mlp-paper`, 0.01), osobno dla wystarczalności treści i spadku pewności g (dla spadku pewności 0.01 to jednostki prawdopodobieństwa). Statusy jak w raporcie architektury: **ZGODNE**, **LEPSZE** (powyżej tolerancji), **ROZNICA** (poniżej), **BRAK** (brak kompletu wyników).

Learning rate każdego kandydata wybrano w etapie 1 starą miarą (accuracy post hoc), która nagradza wyciek; ustawienia sprzyjające wyciekowi mogą więc być faworyzowane. Usunięcie łatek daje obrazy spoza rozkładu uczenia g; g nie był douczany.

## Wystarczalność treści

| Wiersz | Mnożenia-dodawania | k = 1 | k = 2 | k = 3 | k = 4 | k = 5 | Status (k = 1..5) | Kryterium |
|---|---|---|---|---|---|---|---|---|
| poziom odniesienia `random` | – | 0.628 ± 0.005 | 0.709 ± 0.006 | 0.766 ± 0.009 | 0.798 ± 0.007 | 0.831 ± 0.007 | | |
| `global` | 0 | 0.928 ± 0.000 | 0.951 ± 0.015 | 0.964 ± 0.002 | 0.975 ± 0.000 | 0.972 ± 0.004 | **LEPSZE** | tak |
| `mlp-3` | 2 499 | 0.832 ± 0.009 | 0.910 ± 0.024 | 0.934 ± 0.016 | 0.948 ± 0.016 | 0.954 ± 0.007 | ROZNICA / ZGODNE / ZGODNE / ZGODNE / ZGODNE | nie |
| `cnn-local-half` | 3 332 | 0.834 ± 0.007 | 0.889 ± 0.007 | 0.918 ± 0.005 | 0.936 ± 0.004 | 0.942 ± 0.002 | ROZNICA / ZGODNE / ZGODNE / ZGODNE / ZGODNE | nie |
| `cnn-local` | 6 664 | 0.839 ± 0.008 | 0.891 ± 0.007 | 0.915 ± 0.011 | 0.926 ± 0.010 | 0.934 ± 0.010 | ROZNICA / ZGODNE / ZGODNE / ZGODNE / ZGODNE | nie |
| `mlp-10` | 8 330 | 0.863 ± 0.017 | 0.899 ± 0.023 | 0.920 ± 0.010 | 0.932 ± 0.012 | 0.942 ± 0.011 | **ZGODNE** | tak |
| `mlp-30` | 24 990 | 0.874 ± 0.011 | 0.901 ± 0.024 | 0.919 ± 0.026 | 0.932 ± 0.022 | 0.941 ± 0.019 | **ZGODNE** | tak |
| `cnn-neigh-half` † | 53 704 | 0.790 ± 0.167 | 0.812 ± 0.179 | 0.833 ± 0.182 | 0.842 ± 0.187 | 0.851 ± 0.191 | **ROZNICA** | nie |
| `cnn-wide-half` † | 81 928 | 0.645 ± 0.211 | 0.652 ± 0.219 | 0.665 ± 0.216 | 0.668 ± 0.221 | 0.672 ± 0.225 | **ROZNICA** | nie |
| `mlp-100` | 83 300 | 0.876 ± 0.010 | 0.905 ± 0.019 | 0.920 ± 0.020 | 0.938 ± 0.015 | 0.944 ± 0.018 | **ZGODNE** | tak |
| `cnn-neigh` | 157 584 | 0.867 ± 0.006 | 0.897 ± 0.004 | 0.915 ± 0.009 | 0.926 ± 0.006 | 0.935 ± 0.008 | **ZGODNE** | tak |
| `mlp-300` | 249 900 | 0.879 ± 0.013 | 0.900 ± 0.023 | 0.917 ± 0.017 | 0.930 ± 0.011 | 0.937 ± 0.009 | **ZGODNE** | tak |
| `cnn-wide` | 270 480 | 0.888 ± 0.010 | 0.905 ± 0.004 | 0.919 ± 0.009 | 0.929 ± 0.010 | 0.936 ± 0.010 | **ZGODNE** | tak |
| `mlp-paper` | 339 900 | 0.883 ± 0.013 | 0.903 ± 0.022 | 0.916 ± 0.023 | 0.928 ± 0.014 | 0.935 ± 0.013 | **ZGODNE** | referencja |
| Tolerancja = max(2·σ `mlp-paper`, 0.01) | | 0.025 | 0.045 | 0.045 | 0.028 | 0.026 | | |

## Wierność względem g: spadek pewności

| Wiersz | Mnożenia-dodawania | k = 1 | k = 2 | k = 3 | k = 4 | k = 5 | Status (k = 1..5) | Kryterium |
|---|---|---|---|---|---|---|---|---|
| poziom odniesienia `random` | – | 0.006 ± 0.002 | 0.010 ± 0.001 | 0.013 ± 0.003 | 0.021 ± 0.004 | 0.026 ± 0.006 | | |
| poziom odniesienia `random-ink` | – | 0.012 ± 0.001 | 0.025 ± 0.004 | 0.042 ± 0.005 | 0.058 ± 0.005 | 0.074 ± 0.004 | | |
| `global` | 0 | 0.085 ± 0.016 | 0.140 ± 0.100 | 0.261 ± 0.137 | 0.292 ± 0.032 | 0.289 ± 0.036 | ZGODNE / ROZNICA / ROZNICA / ROZNICA / ROZNICA | nie |
| `mlp-3` | 2 499 | 0.080 ± 0.012 | 0.157 ± 0.027 | 0.238 ± 0.068 | 0.294 ± 0.098 | 0.310 ± 0.120 | ZGODNE / ROZNICA / ROZNICA / ROZNICA / ROZNICA | nie |
| `cnn-local-half` | 3 332 | 0.059 ± 0.013 | 0.103 ± 0.016 | 0.143 ± 0.017 | 0.169 ± 0.016 | 0.190 ± 0.014 | **ROZNICA** | nie |
| `cnn-local` | 6 664 | 0.064 ± 0.012 | 0.120 ± 0.017 | 0.163 ± 0.019 | 0.197 ± 0.020 | 0.222 ± 0.020 | **ROZNICA** | nie |
| `mlp-10` | 8 330 | 0.109 ± 0.023 | 0.176 ± 0.064 | 0.245 ± 0.109 | 0.285 ± 0.125 | 0.319 ± 0.131 | ZGODNE / ROZNICA / ROZNICA / ROZNICA / ROZNICA | nie |
| `mlp-30` | 24 990 | 0.120 ± 0.021 | 0.219 ± 0.045 | 0.294 ± 0.051 | 0.315 ± 0.046 | 0.342 ± 0.042 | ZGODNE / ROZNICA / ROZNICA / ROZNICA / ROZNICA | nie |
| `cnn-neigh-half` † | 53 704 | 0.072 ± 0.043 | 0.143 ± 0.082 | 0.178 ± 0.102 | 0.202 ± 0.115 | 0.219 ± 0.124 | **ROZNICA** | nie |
| `cnn-wide-half` † | 81 928 | 0.041 ± 0.057 | 0.074 ± 0.104 | 0.093 ± 0.130 | 0.104 ± 0.146 | 0.115 ± 0.160 | **ROZNICA** | nie |
| `mlp-100` | 83 300 | 0.120 ± 0.022 | 0.200 ± 0.060 | 0.276 ± 0.053 | 0.320 ± 0.055 | 0.361 ± 0.061 | ZGODNE / ROZNICA / ROZNICA / ROZNICA / ROZNICA | nie |
| `cnn-neigh` | 157 584 | 0.085 ± 0.016 | 0.170 ± 0.021 | 0.215 ± 0.021 | 0.247 ± 0.019 | 0.272 ± 0.020 | ZGODNE / ROZNICA / ROZNICA / ROZNICA / ROZNICA | nie |
| `mlp-300` | 249 900 | 0.118 ± 0.026 | 0.209 ± 0.056 | 0.295 ± 0.059 | 0.341 ± 0.059 | 0.391 ± 0.053 | ZGODNE / ROZNICA / ROZNICA / ZGODNE / ZGODNE | nie |
| `cnn-wide` | 270 480 | 0.114 ± 0.020 | 0.212 ± 0.029 | 0.277 ± 0.034 | 0.307 ± 0.035 | 0.330 ± 0.036 | ZGODNE / ROZNICA / ROZNICA / ROZNICA / ROZNICA | nie |
| `mlp-paper` | 339 900 | 0.120 ± 0.023 | 0.280 ± 0.030 | 0.384 ± 0.038 | 0.446 ± 0.055 | 0.497 ± 0.059 | **ZGODNE** | referencja |
| Tolerancja = max(2·σ `mlp-paper`, 0.01) | | 0.046 | 0.061 | 0.076 | 0.110 | 0.118 | | |

## Wierność względem g: zmiana klasy

| Wiersz | k = 1 | k = 2 | k = 3 | k = 4 | k = 5 |
|---|---|---|---|---|---|
| poziom odniesienia `random` | 0.005 ± 0.002 | 0.009 ± 0.001 | 0.013 ± 0.003 | 0.021 ± 0.005 | 0.026 ± 0.006 |
| poziom odniesienia `random-ink` | 0.013 ± 0.003 | 0.024 ± 0.005 | 0.040 ± 0.008 | 0.053 ± 0.008 | 0.068 ± 0.004 |
| `global` | 0.084 ± 0.018 | 0.141 ± 0.108 | 0.270 ± 0.156 | 0.316 ± 0.041 | 0.311 ± 0.042 |
| `mlp-3` | 0.073 ± 0.014 | 0.152 ± 0.036 | 0.244 ± 0.068 | 0.303 ± 0.097 | 0.317 ± 0.115 |
| `cnn-local-half` | 0.055 ± 0.015 | 0.101 ± 0.018 | 0.140 ± 0.020 | 0.164 ± 0.022 | 0.182 ± 0.019 |
| `cnn-local` | 0.059 ± 0.015 | 0.117 ± 0.019 | 0.161 ± 0.021 | 0.194 ± 0.027 | 0.216 ± 0.025 |
| `mlp-10` | 0.102 ± 0.024 | 0.169 ± 0.078 | 0.241 ± 0.134 | 0.277 ± 0.148 | 0.306 ± 0.155 |
| `mlp-30` | 0.112 ± 0.024 | 0.217 ± 0.059 | 0.299 ± 0.065 | 0.316 ± 0.061 | 0.346 ± 0.053 |
| `cnn-neigh-half` † | 0.066 ± 0.041 | 0.144 ± 0.084 | 0.181 ± 0.105 | 0.204 ± 0.118 | 0.223 ± 0.128 |
| `cnn-wide-half` † | 0.037 ± 0.051 | 0.072 ± 0.102 | 0.095 ± 0.134 | 0.106 ± 0.149 | 0.119 ± 0.166 |
| `mlp-100` | 0.113 ± 0.025 | 0.196 ± 0.075 | 0.280 ± 0.067 | 0.326 ± 0.055 | 0.370 ± 0.058 |
| `cnn-neigh` | 0.078 ± 0.019 | 0.170 ± 0.025 | 0.215 ± 0.027 | 0.251 ± 0.025 | 0.274 ± 0.026 |
| `mlp-300` | 0.110 ± 0.028 | 0.204 ± 0.072 | 0.295 ± 0.074 | 0.341 ± 0.073 | 0.392 ± 0.064 |
| `cnn-wide` | 0.107 ± 0.022 | 0.214 ± 0.040 | 0.285 ± 0.041 | 0.318 ± 0.041 | 0.342 ± 0.042 |
| `mlp-paper` | 0.114 ± 0.026 | 0.287 ± 0.039 | 0.391 ± 0.037 | 0.452 ± 0.049 | 0.502 ± 0.054 |

## Accuracy post hoc (eksperyment architektury, dla porównania)

| Wiersz | k = 1 | k = 2 | k = 3 | k = 4 | k = 5 | Kryterium (accuracy post hoc) |
|---|---|---|---|---|---|---|
| poziom odniesienia `random` | 0.517 ± 0.003 | 0.526 ± 0.001 | 0.536 ± 0.004 | 0.554 ± 0.007 | 0.566 ± 0.004 | |
| `global` | 0.752 ± 0.000 | 0.717 ± 0.107 | 0.830 ± 0.135 | 0.856 ± 0.000 | 0.862 ± 0.056 | nie |
| `mlp-3` | 0.736 ± 0.114 | 0.786 ± 0.095 | 0.838 ± 0.070 | 0.868 ± 0.089 | 0.881 ± 0.104 | nie |
| `cnn-local-half` | 0.648 ± 0.004 | 0.715 ± 0.011 | 0.785 ± 0.010 | 0.835 ± 0.005 | 0.867 ± 0.014 | nie |
| `cnn-local` | 0.666 ± 0.009 | 0.739 ± 0.011 | 0.804 ± 0.015 | 0.851 ± 0.013 | 0.883 ± 0.013 | nie |
| `mlp-10` | 0.797 ± 0.038 | 0.858 ± 0.100 | 0.869 ± 0.118 | 0.867 ± 0.137 | 0.865 ± 0.143 | nie |
| `mlp-30` | 0.803 ± 0.030 | 0.874 ± 0.057 | 0.904 ± 0.048 | 0.906 ± 0.043 | 0.914 ± 0.037 | nie |
| `cnn-neigh-half` † | 0.669 ± 0.091 | 0.751 ± 0.137 | 0.788 ± 0.159 | 0.819 ± 0.175 | 0.831 ± 0.182 | nie |
| `cnn-wide-half` † | 0.626 ± 0.161 | 0.646 ± 0.194 | 0.652 ± 0.205 | 0.662 ± 0.215 | 0.667 ± 0.219 | nie |
| `mlp-100` | 0.805 ± 0.036 | 0.826 ± 0.090 | 0.871 ± 0.059 | 0.900 ± 0.032 | 0.926 ± 0.026 | nie |
| `cnn-neigh` | 0.707 ± 0.012 | 0.804 ± 0.024 | 0.846 ± 0.036 | 0.880 ± 0.030 | 0.902 ± 0.022 | nie |
| `mlp-300` | 0.802 ± 0.042 | 0.842 ± 0.077 | 0.883 ± 0.059 | 0.898 ± 0.056 | 0.921 ± 0.041 | nie |
| `cnn-wide` | 0.792 ± 0.022 | 0.848 ± 0.036 | 0.904 ± 0.022 | 0.919 ± 0.008 | 0.926 ± 0.006 | nie |
| `mlp-paper` | 0.805 ± 0.035 | 0.941 ± 0.026 | 0.972 ± 0.016 | 0.981 ± 0.007 | 0.985 ± 0.003 | referencja |

## Kryterium odporne i zwycięzca

| Kandydat | Wystarczalność treści | Spadek pewności g | Oba |
|---|---|---|---|
| `global` | tak | nie | nie |
| `mlp-3` | nie | nie | nie |
| `cnn-local-half` | nie | nie | nie |
| `cnn-local` | nie | nie | nie |
| `mlp-10` | tak | nie | nie |
| `mlp-30` | tak | nie | nie |
| `cnn-neigh-half` | nie | nie | nie |
| `cnn-wide-half` | nie | nie | nie |
| `mlp-100` | tak | nie | nie |
| `cnn-neigh` | tak | nie | nie |
| `mlp-300` | tak | nie | nie |
| `cnn-wide` | tak | nie | nie |
| `mlp-paper` | referencja | referencja | referencja |

Spośród kandydatów spełniających oba kryteria (bez referencji) wygrywa ten z najmniejszą liczbą mnożeń-dodawań; przy remisie mniejsza liczba parametrów.

Zwycięzcy odpornego nie ma: żaden kandydat poza referencją nie spełnia obu kryteriów odpornych.

## Diagnostyka miary

Średnie po seedach dla k = 1..5. Klasa z samych łatek: regresja logistyczna widzi tylko, które łatki wybrano (bez pikseli), uczona na części treningowej. Koder etykiety wybiera łatki wyłącznie na podstawie prawdziwej klasy (trójki: łatki o parzystym indeksie, ósemki: o nieparzystym). Odporna miara powinna dać mu wynik bliski poziomowi losowemu, a zamiana łatek z obrazem przeciwnej klasy nie powinna spychać wystarczalności wyraźnie poniżej 0.5. Diagnostyka nie wpływa na statusy.

| Wiersz | Klasa z samych łatek | Accuracy post hoc | Wystarczalność treści | Wystarczalność po zamianie z przeciwną klasą |
|---|---|---|---|---|
| koder etykiety `label-coder` | 1.000 / 1.000 / 1.000 / 1.000 / 1.000 | 0.502 / 0.502 / 0.506 / 0.503 / 0.514 | 0.620 / 0.700 / 0.761 / 0.803 / 0.824 | – |
| poziom odniesienia `random` | – | 0.517 / 0.526 / 0.536 / 0.554 / 0.566 | 0.628 / 0.709 / 0.766 / 0.798 / 0.831 | – |
| `global` | 0.509 / 0.509 / 0.509 / 0.509 / 0.509 | 0.752 / 0.717 / 0.830 / 0.856 / 0.862 | 0.928 / 0.951 / 0.964 / 0.975 / 0.972 | 0.928 / 0.951 / 0.964 / 0.975 / 0.972 |
| `mlp-3` | 0.966 / 0.927 / 0.914 / 0.926 / 0.946 | 0.736 / 0.786 / 0.838 / 0.868 / 0.881 | 0.832 / 0.910 / 0.934 / 0.948 / 0.954 | 0.848 / 0.891 / 0.913 / 0.930 / 0.946 |
| `cnn-local-half` | 0.776 / 0.829 / 0.845 / 0.844 / 0.849 | 0.648 / 0.715 / 0.785 / 0.835 / 0.867 | 0.834 / 0.889 / 0.918 / 0.936 / 0.942 | 0.811 / 0.859 / 0.897 / 0.920 / 0.934 |
| `cnn-local` | 0.806 / 0.861 / 0.883 / 0.893 / 0.891 | 0.666 / 0.739 / 0.804 / 0.851 / 0.883 | 0.839 / 0.891 / 0.915 / 0.926 / 0.934 | 0.806 / 0.853 / 0.886 / 0.912 / 0.929 |
| `mlp-10` | 0.977 / 0.969 / 0.964 / 0.965 / 0.970 | 0.797 / 0.858 / 0.869 / 0.867 / 0.865 | 0.863 / 0.899 / 0.920 / 0.932 / 0.942 | 0.857 / 0.872 / 0.892 / 0.907 / 0.918 |
| `mlp-30` | 0.981 / 0.962 / 0.960 / 0.966 / 0.965 | 0.803 / 0.874 / 0.904 / 0.906 / 0.914 | 0.874 / 0.901 / 0.919 / 0.932 / 0.941 | 0.857 / 0.872 / 0.887 / 0.900 / 0.914 |
| `cnn-neigh-half` † | 0.816 / 0.828 / 0.834 / 0.841 / 0.839 | 0.669 / 0.751 / 0.788 / 0.819 / 0.831 | 0.790 / 0.812 / 0.833 / 0.842 / 0.851 | 0.758 / 0.793 / 0.821 / 0.836 / 0.847 |
| `cnn-wide-half` † | 0.691 / 0.686 / 0.682 / 0.683 / 0.684 | 0.626 / 0.646 / 0.652 / 0.662 / 0.667 | 0.645 / 0.652 / 0.665 / 0.668 / 0.672 | 0.636 / 0.641 / 0.657 / 0.661 / 0.666 |
| `mlp-100` | 0.983 / 0.946 / 0.948 / 0.948 / 0.958 | 0.805 / 0.826 / 0.871 / 0.900 / 0.926 | 0.876 / 0.905 / 0.920 / 0.938 / 0.944 | 0.855 / 0.872 / 0.894 / 0.912 / 0.929 |
| `cnn-neigh` | 0.890 / 0.913 / 0.918 / 0.928 / 0.923 | 0.707 / 0.804 / 0.846 / 0.880 / 0.902 | 0.867 / 0.897 / 0.915 / 0.926 / 0.935 | 0.822 / 0.859 / 0.893 / 0.913 / 0.930 |
| `mlp-300` | 0.985 / 0.970 / 0.963 / 0.960 / 0.961 | 0.802 / 0.842 / 0.883 / 0.898 / 0.921 | 0.879 / 0.900 / 0.917 / 0.930 / 0.937 | 0.855 / 0.872 / 0.883 / 0.900 / 0.908 |
| `cnn-wide` | 0.962 / 0.948 / 0.943 / 0.934 / 0.935 | 0.792 / 0.848 / 0.904 / 0.919 / 0.926 | 0.888 / 0.905 / 0.919 / 0.929 / 0.936 | 0.851 / 0.871 / 0.891 / 0.906 / 0.914 |
| `mlp-paper` | 0.987 / 0.985 / 0.986 / 0.985 / 0.986 | 0.805 / 0.941 / 0.972 / 0.981 / 0.985 | 0.883 / 0.903 / 0.916 / 0.928 / 0.935 | 0.858 / 0.862 / 0.884 / 0.897 / 0.913 |

## Stabilność miary

Największa różnica średniej wystarczalności treści między klasyfikatorami oceniającymi z seedem 0 i 1: **0.018** (`label-coder`, k = 1).

## Przebiegi z NaN

† Przebiegi z NaN w stracie uczenia albo w wynikach: `cnn-neigh-half` seed 4, `cnn-wide-half` seed 0, `cnn-wide-half` seed 1, `cnn-wide-half` seed 4. Wybór łatek takiej sieci jest bezwartościowy; jej wyniki wchodzą do średnich po seedach, tak jak w raporcie architektury, i zaniżają je.
