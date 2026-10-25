# Refactor problems

Znane problemy celowo pozostawione bez rozwiązania podczas refaktoru.

## `feature_hyperparam.py` – przeszukiwanie siatki hiperparametrów

[src/bif/feature_hyperparam.py](src/bif/feature_hyperparam.py) (uruchamiany jako `uv run python -m bif.feature_hyperparam`; nie jest entry pointem) po refaktorze tylko importuje się poprawnie i loguje przez `bif.utils.logger`; **nadal nie działa** poza oryginalną maszyną autorów:

- uruchamia zahardkodowany interpreter `/home/kadamczewski/miniconda3/bin/python`,
- wywołuje skrypt `/home/kadamczewski/Dropbox_from/.../publish_qfit/code/featimp_test.py` spoza repo,
- `featimp_test.py` został usunięty z repo (stara kopia `featimp.py`), więc nie ma lokalnego odpowiednika,
- siatka przekazuje `--mini_batch_size`, a obecny entry point (`bif.run`) przyjmuje `--batch`,
- `bif.run` domyślnie ma `--load_params 1`, więc `src/bif/utils/params.yml` nadpisałby `lr`, `epochs` i `batch` z siatki – wywołanie musiałoby dodać `--load_params 0`,
- `subprocess.call` ignoruje kod wyjścia, więc błąd wywołania nie przerywa pętli (przy nieistniejącym interpreterze `subprocess.call` rzuca `FileNotFoundError`).

Nierozstrzygnięte: czy skrypt przepiąć na `sys.executable -m bif.run` (z `--batch`, `--load_params 0`), przenieść do `experiments/`, czy usunąć.

## Inne zachowania zostawione bez zmian (kod z papera)

- `--runs_num` w `bif.run` jest parsowany, ale nie używany (pętla po przebiegach istniała tylko w `featimp.py`).
- `--seed` jest zaimplementowany w `bif` i `bif-train` (domyślnie `None`, czyli torch nieseedowany – wynik pojedynczego przebiegu się waha, xor: mcc 0.30–1.0; z `--seed 0` xor daje mcc 0.3476388888888889). Wyjątek: `bif-mnist` miał już `--seed` z domyślną wartością 5 i ją zachowuje (żeby nie zmieniać dotychczasowej powtarzalności).
- `train_network.py --mode test` wcześniej zawsze padał; po naprawie `Xtst_means` liczone jest z przekazanego `Xtst`, co dla datasetów rzeczywistych różni się od starego `global`.
- `sdgym_like` pobiera `intrusion` z `http://sdgym.s3.amazonaws.com/datasets/` – dostępność URL niezweryfikowana.
- `train_network.get_data`: warunek `os.path.isfile(f"'{DATA_DIR}/synthetic/...")` ma zbłąkany apostrof (był też w oryginale: `"'../data/synthetic/..."`), więc jest zawsze fałszywy i syntetyczne datasety są za każdym razem generowane od nowa. Naprawa zmieniłaby zużycie RNG, więc zostawiona.
- `experiments/`: poza tabelą mapowania ścieżek skrypty nadal używają ścieżek względnych do swojego katalogu (`ranks/`, `../../code/Trade_offs/...`, `../../code/plots/patch_plots`, `adult.p` w `trade_offs/`); są wykluczone z ruff, a importy `publish_bif_tab.*` zmieniono na `bif.*` bez dalszego refaktoru (TF1/keras/backpack).
- Katalogi `experiments/comparison_methods/<M>/ranks` nie są w repo (generowane przez skrypty metod); `bif-train --mode test` dla `--met 1..4` wymaga ich wcześniejszego wygenerowania.

## Narzędzia (odłożone)

- **mypy strict**: docelowo `strict = true`, ale w tym refaktorze nie zmieniano konfiguracji mypy ani nie typowano kodu. Hook `mypy` w `.pre-commit-config.yaml` obecnie **kończy się błędem** (zweryfikowane `uv run pre-commit run --all-files`): brak stubów (`sklearn`, `torchvision`, `pandas`, `seaborn`, `tensorflow`) i niedostępne moduły (`keras`, `IPython`, `sdgym`) – mypy nie ma osobnej konfiguracji ani wykluczenia `experiments/`, więc sprawdza też te skrypty. Hooki ruff przechodzą. Konfiguracja mypy i typowanie to osobny etap.
- Hooki ruff używają `--force-exclude`: pre-commit przekazuje ścieżki plików jawnie, a bez tej flagi ruff ignorowałby `extend-exclude = ["experiments"]` i lintował/formatował `experiments/`.

## Pozostałości po starym układzie

- Nieśledzony katalog `publish_bif_tab/` zawiera już tylko stare, ignorowane przez git wyjścia (`results/*.csv`, `rankings/global/*.pt`, `checkpoints_bif/*.pt`), które kolidują nazwami z plikami w `outputs/` – nie usuwano ich ani nie nadpisywano; można je skasować ręcznie po sprawdzeniu.
