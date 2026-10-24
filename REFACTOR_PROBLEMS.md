# Refactor problems

Znane problemy celowo pozostawione bez rozwiązania podczas refaktoru.

## `feature_hyperparam.py` – przeszukiwanie siatki hiperparametrów

[publish_bif_tab/code/feature_hyperparam.py](publish_bif_tab/code/feature_hyperparam.py) nie działa poza oryginalną maszyną autorów:

- uruchamia zahardkodowany interpreter `/home/kadamczewski/miniconda3/bin/python`,
- wywołuje skrypt `/home/kadamczewski/Dropbox_from/.../publish_qfit/code/featimp_test.py` spoza repo,
- `featimp_test.py` został usunięty z repo (stara kopia `featimp.py`), więc nie ma lokalnego odpowiednika,
- siatka przekazuje `--mini_batch_size`, a obecny entry point (`bif.py` / przyszłe `bif.run`) używa `--batch`,
- `bif.py` domyślnie ma `--load_params 1`, więc `utils/params.yml` nadpisałby `lr`, `epochs` i `batch` z siatki – wywołanie musiałoby dodać `--load_params 0`.

Nierozstrzygnięte: czy skrypt przepiąć na `sys.executable -m bif.run`, przenieść do `experiments/`, czy usunąć.

## Inne zachowania zostawione bez zmian (kod z papera)

- `--runs_num` w `bif.py` nie jest używany (pętla po przebiegach istnieje tylko w `featimp.py`).
- Torch nie jest seedowany – wynik pojedynczego przebiegu się waha (xor: mcc 0.30–1.0). Planowane: `--seed` (domyślnie `None`).
- `train_network.py --mode test` wcześniej zawsze padał; po naprawie `Xtst_means` liczone jest z przekazanego `Xtst`, co dla datasetów rzeczywistych różni się od starego `global`.
- `sdgym_like` pobiera `intrusion` z `http://sdgym.s3.amazonaws.com/datasets/` – dostępność URL niezweryfikowana.
