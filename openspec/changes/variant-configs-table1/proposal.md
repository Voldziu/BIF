# Proposal

## Why

W naszej reprodukcji point estimate (pe) jest daleko od samplingu (samp), czasem w przeciwnych kierunkach (Syn2 +51 pp, Syn4 −21 pp, Syn6 +18 pp). Paper w Tab. 1 pokazuje oba warianty blisko siebie. Eksploracja (4 agentów, 2026-11-19) pokazała, że przyczyną nie jest estymator, tylko to, jak liczymy oba warianty:

- **Jedna konfiguracja na dataset.** `params.yml` powstał 2023-03-10, po papierze. Ma jedną konfigurację na dataset i każdy lokalny wpis to samp z KL, a wpis Syn2 to konfiguracja globalna. Nasz wariant inst-pe tylko przełącza na niej flagi.
- **Autorzy liczyli warianty osobno, oba bez KL.** W 2020 wyniki szły do folderów `sampling_nokl` i `point_nokl`, a każdy wariant miał własną siatkę (`parameters.txt` w historii gita).
- **pe z ustawieniami autorów zbliża się do papera.** Przy batch 110, lr 0.1 i 10 epokach pe daje Syn1 0.981, Syn2 0.879, Syn4 0.805 i Syn5 0.792; paper podaje 1.00, 1.00, 0.840 i 0.790.
- **Samp bez KL wywraca się na obecnym torch.** Gdy φ spada do 0, rozkład Gamma zgłasza błąd walidacji argumentów, której nie było w torch 1.4 autorów.
- **Mechanizm za niestabilnością: wyciek etykiety.** Sieć ważności może zakodować etykietę w samej masce S i to ona tłumaczy niestabilność wyników obu wariantów. Raport tego nie pokazuje.

Bez osobnych konfiguracji wariantów nie da się więc rzetelnie odpowiedzieć, czy teza papera „sampling i point estimate dają podobne wyniki” się potwierdza.

## What Changes

- **Strojenie wariantów lokalnych na walidacji (nowe źródło hiperparametrów `val`).** Dotyczy komórek inst-samp i inst-pe Syn1–6.
  - Każdy wariant dostaje własną siatkę z przebiegów autorów z 2020. Oba warianty liczą się bez KL.
    - samp: lr {0.1, 0.01} × epochs {5, 10, 20, 50} × num_Dir_samples {20, 50, 100}, batch 110;
    - pe: lr {0.01, 0.05, 0.1} × epochs {3, 5, 10, 20, 50} × batch {10, 50, 110, 200}.
  - Wybór na zbiorze walidacyjnym wydzielonym z części treningowej (średnie MCC z seedów 0 i 1). Zbiór testowy zostaje ten sam co dotąd.
  - Zwycięska konfiguracja jest trenowana na pełnym zbiorze treningowym i raportowana na teście dla seedów 0–4.
  - Nowa opcja `bif-reproduce --tune-val`.
  - Konfiguracja bazowa (`params.yml`) i strojenie na zbiorze testowym (`--tune`) zostają bez zmian.
- **Sampling bez KL nie przerywa przebiegu.**
  - Rozkład Gamma w sieci ważności liczy się bez walidacji argumentów, jak w torch 1.4 autorów.
  - Instancja, której wszystkie φ spadną do 0, daje nieskończone przełączniki. Taki przebieg jest zapisywany jako nieudany (status NIEUDANE), zamiast przerywać serię.
- **Wskaźnik wycieku etykiety.**
  - Rekord każdego lokalnego przebiegu Syn1–6 dostaje `leak`: różnicę częstości wyboru cech między klasami. Dostaje też `leak_truth`: tę samą wielkość dla prawdziwych cech, które dla Syn1–3 są takie same w obu klasach.
  - Raport pokazuje oba pola przy komórkach lokalnych. Statusów to nie zmienia.
  - Bazowe komórki lokalne zostaną przeliczone, żeby dostały te pola; wartości metryk muszą wyjść identyczne.
- **Raport.** Tab. 1 pokazuje źródło `val` obok wyniku bazowego i wyniku po strojeniu na teście, a bilans dostaje osobną linię dla `val`.
- **Dokumentacja.**
  - README: `--tune-val`.
  - `docs/reproduction/wnioski.md`: sekcja o pe vs samp.
  - REFACTOR_PROBLEMS.md: różnice kodu i papera znalezione w eksploracji:
    - `params.yml` z 2023;
    - waga KL 1/batch zamiast 1;
    - Syn1–3 mają 11 cech zamiast 10;
    - wzór Syn3;
    - szerokość sieci ważności 200 zamiast 20;
    - etykiety Syn1–3 z argmax zamiast z losowania.
  - Slajd o pe vs samp w prezentacji.

**Wpływ na wyniki eksperymentów:**
- Istniejące wyniki i rekordy MUST pozostać bit w bit te same: wyniki bazowe, po strojeniu na teście, Tab. 2, Tab. 4, Rys. 2. Sprawdzają to referencja xor `--seed 0` i `tests/test_recompute_saved.py`.
- Dochodzą nowe wyniki: kolumna `val` dla wierszy lokalnych Tab. 1 (inst-samp i inst-pe, Syn1–6) i informacyjny wskaźnik wycieku.
- Tab. 2, Tab. 4 i Rys. 2 się nie zmieniają.

**Poza zakresem:**
- Syn1–3 z 10 cechami jak w paperze: wymaga nowych danych i nowych modeli g.
- Sieć ważności o szerokości 20.
- Etykiety Syn1–3 losowane z Bernoulliego.
- Strojenie wariantów lokalnych Tab. 2.
- Pozyskanie od autorów plików z konfiguracjami użytymi w Tab. 1. Warto o nie poprosić równolegle, ale to nie jest praca w kodzie.

## Capabilities

### New Capabilities
<!-- brak -->

### Modified Capabilities
- `paper-reproduction`: nowe wymagania „Strojenie wariantów lokalnych na walidacji”, „Sampling bez KL” i „Wskaźnik wycieku etykiety”. Change `optimize-reproduce-runtime` też dodaje wymagania do tej capability, więc ten change MUST zostać zarchiwizowany po nim.

## Impact

- **Kod:**
  - `src/bif/models/switch_MLP.py`: Gamma bez walidacji argumentów, przełączniki NaN zamiast `assert` przy sumie próbek równej 0;
  - `src/bif/train_network.py` (`get_data`) i `src/bif/run.py`: podział walidacyjny włączany flagą w hiperparametrach;
  - `src/bif/reproduce/`:
    - `results.py`: siatki wariantów, wybór zwycięzcy na walidacji;
    - `cli.py`: `--tune-val`;
    - `runner.py`: wskaźnik wycieku w rekordach;
    - `report.py`: kolumna `val` i wyciek;
    - ewentualnie nowy moduł z wyliczeniem wycieku.
- **Testy:**
  - jednostkowe dla podziału walidacyjnego, wyboru zwycięzcy, wycieku i zabezpieczenia φ → 0;
  - bit-identyczność istniejących wyników.
- **Obliczenia:**
  - ok. 1000 krótkich przebiegów walidacyjnych i 60 końcowych, rzędu godziny na M5 Pro;
  - przeliczenie bazowych komórek lokalnych (55 przebiegów, kilka minut).
- **Zależności:** bez nowych.
- **Kolejność archiwizacji:** po `optimize-reproduce-runtime`.
