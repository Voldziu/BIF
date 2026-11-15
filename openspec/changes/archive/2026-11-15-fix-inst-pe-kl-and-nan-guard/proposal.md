# Proposal

## Why

Wariant inst-pe w `bif-reproduce` bierze `kl_term` z `params.yml`, czyli dla xor, nonlinear_additive i syn4–6 `kl_term=1`. Paper liczy point estimate bez KL (Appendix B.1). Gałąź pe-local z KL w kodzie papera mnoży KL przez `annealing_rate = 0` w epoce 0. Gdy φ spada do zera, gradient KL rośnie do inf, a 0·inf daje NaN w wagach sieci ważności.

Ewaluacja nie zauważa NaN. `np.argsort` stawia NaN na końcu, więc każda instancja „wybiera” ostatnie k cech. Wychodzą liczby, które wyglądają na wynik, a są artefaktem: MCC −0.571 (Syn3), −0.180 (Syn4) i 0.610 (Syn5), identyczne na wszystkich 5 seedach.

Zweryfikowano na Syn3, seed 0, bazowe hiperparametry inst-pe: strata jest NaN od 6. iteracji, a całe S na zbiorze testowym to NaN. Z `kl_term=0` trening przebiega normalnie. Dopóki to nie jest naprawione, wiersze inst-pe Tab. 1 i strojenie tych komórek nie mówią nic o BIF.

## What Changes

- Wariant `inst-pe` w `bif-reproduce` ustawia `kl_term=0` (point estimate bez KL, Appendix B.1), zamiast brać `kl_term` z `params.yml`. Hiperparametry inst-pe zmieniają się dla xor, nonlinear_additive, syn4, syn5 i syn6, więc zmienia się `hp_hash` tych komórek (bazowych i z siatki). orange_skin miał już `kl_term=0`, więc jego hash i rekordy zostają.
- Strażnik nieskończonych przełączników w `bif`: gdy S (lokalne lub globalne) zawiera NaN albo ±inf, przebieg kończy się jawnym błędem `NonFiniteSwitchesError`. Nie liczy już MCC ani accuracy z takiego S. Dla skończonego S wynik się nie zmienia.
- `bif-reproduce` zapisuje taki przebieg w pliku wyników jako nieudany: rekord z `value: null` i powodem. Przebieg nie jest powtarzany bez `--force`.
  - Komórka z choć jednym nieudanym seedem dostaje nowy status **NIEUDANE**.
  - `--tune` stroi komórki NIEUDANE tak jak ROZNICA.
  - Konfiguracja siatki nieudana na seedzie strojenia przegrywa z każdą udaną i nie blokuje wyboru zwycięzcy.
- Wpis do REFACTOR_PROBLEMS.md (bez naprawy) o trzech błędach z kodu papera, które razem dają opisany artefakt:
  - KL pe-local liczony wzorem globalnym po całym batchu (`featimp.loss_function`);
  - `annealing_rate` liczony z numeru epoki przy `annealing_steps = 8000·epochs` (`featimp.train_switches`), czyli 0 w epoce 0 i najwyżej 1/8000 później;
  - `create_rank` nadpisuje permutację, która miała łamać remisy (`evaluation_metrics.create_rank`).
- Ponowne przeliczenie komórek inst-pe Tab. 1 (baza i `--tune`) oraz regeneracja raportu `docs/reproduction/bif-paper-results.md`.

Poza zakresem: naprawa wzoru KL i annealingu (paper nie używał KL w pe), checkpoint orange_skin, seedowanie numpy, BatchNorm modelu g.

**Wpływ na wyniki eksperymentów:** zmienia wyniki **Tab. 1 papera, wiersze BIF inst-pe dla Syn1 (xor), Syn3, Syn4, Syn5 i Syn6**, bazowe i po strojeniu. Na seedach 0–4 przy 2 wątkach, bazowe hiperparametry, `kl_term=0`:
- xor: 0.626 → ok. 0.615;
- Syn3: −0.571 → ok. 0.556;
- Syn4: −0.180 → ok. 0.645;
- Syn6: 0.078 → ok. 0.83 (seedy 0–2);
- Syn5: dotąd 0.610 (artefakt NaN), nowa wartość jeszcze niepoliczona.

Dla przebiegów bez NaN nie zmieniają się: Syn2 inst-pe, wszystkie wiersze global i inst-samp Tab. 1, Tab. 2 (warianty `params`, `paper-b1` i global), Tab. 4 (MNIST) i Rys. 2. Referencja xor (`bif --seed 0`, wariant z `params.yml`) zostaje bez zmian. `bif` dla przebiegu z NaN w S kończy się teraz błędem zamiast logować MCC.

## Capabilities

### New Capabilities

Brak.

### Modified Capabilities

- `paper-reproduction`: wariant inst-pe bez KL; rekord nieudanego przebiegu i wznawianie; status NIEUDANE w kryterium zgodności i raporcie; strojenie komórek NIEUDANE i konfiguracji nieudanych na seedzie strojenia.
- `paper-experiments`: `bif` odrzuca nieskończone przełączniki jawnym błędem zamiast liczyć metrykę.

## Impact

- Kod:
  - `src/bif/reproduce/cells.py`: `VARIANTS["inst-pe"]`;
  - `src/bif/run.py`: sprawdzenie S w `compute_switches` i nowy wyjątek;
  - `src/bif/reproduce/runner.py`: rekord nieudanego przebiegu;
  - `src/bif/reproduce/store.py`, `results.py`, `criterion.py`, `report.py`: wartość `null`, status NIEUDANE, wybór zwycięzcy siatki.
- Testy: `tests/test_reproduce_runner.py` (hiperparametry inst-pe), nowe testy strażnika i rekordu nieudanego; referencja xor bez zmian.
- Dokumentacja: REFACTOR_PROBLEMS.md; regenerowany `docs/reproduction/bif-paper-results.md`.
- Dane: `outputs/reproduction/results.jsonl` zachowuje stare rekordy inst-pe (inny `hp_hash`, raport ich nie używa); nowe rekordy są dopisywane.
- Aktywny change `optimize-reproduce-runtime`: brak konfliktu merytorycznego. Oba zmieniają `runner.py`, więc kolejność wdrożenia trzeba uwzględnić przy scalaniu.
