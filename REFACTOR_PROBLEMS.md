# Refactor problems

Znane problemy celowo pozostawione bez rozwiązania podczas refaktoru.

## `experiments/feature_hyperparam.py` – przeszukiwanie siatki hiperparametrów

Skrypt przeniesiony z `src/bif/` do `experiments/` (to launcher, nie część pakietu) i naprawiony: zamiast zahardkodowanego interpretera i nieistniejącego `featimp_test.py` woła `sys.executable -m bif.run --load_params 0` z flagami z siatki (`--batch` zamiast dawnego `--mini_batch_size`). Uruchamianie: `uv run python experiments/feature_hyperparam.py --dataset adult_short`.

- Siatka (48 kombinacji `lr × epochs × batch`) pochodzi z oryginału; nie wiadomo, czy `src/bif/utils/params.yml` został z niej dobrany.
- `subprocess.call` ignoruje kod wyjścia, więc nieudany przebieg nie przerywa pętli.
- Nie przeprowadzono pełnego przeszukiwania; tylko zweryfikowano, że wywołanie pojedynczej kombinacji działa.

## Inne zachowania zostawione bez zmian (kod z papera)

- `--runs_num` w `bif.run` jest teraz używany (pętla po seedach s..s+N-1, domyślnie 1). `featimp.py` jako skrypt zachowuje własne `--runs_num` (domyślnie 2).
- `--seed` jest zaimplementowany w `bif` i `bif-train` (domyślnie `None`, czyli torch nieseedowany – wynik pojedynczego przebiegu się waha, xor: mcc 0.30–1.0; z `--seed 0` xor daje mcc 0.3476388888888889). Wyjątek: `bif-mnist` miał już `--seed` z domyślną wartością 5 i ją zachowuje (żeby nie zmieniać dotychczasowej powtarzalności).
- `train_network.py --mode test` wcześniej zawsze padał; po naprawie `Xtst_means` liczone jest z przekazanego `Xtst`, co dla datasetów rzeczywistych różni się od starego `global`.
- `sdgym_like` pobiera `intrusion` z `http://sdgym.s3.amazonaws.com/datasets/` – dostępność URL niezweryfikowana.
- `train_network.get_data`: warunek `os.path.isfile(f"'{DATA_DIR}/synthetic/...")` ma zbłąkany apostrof (był też w oryginale: `"'../data/synthetic/..."`), więc jest zawsze fałszywy i syntetyczne datasety są za każdym razem generowane od nowa. Naprawa zmieniłaby zużycie RNG, więc zostawiona.
- `experiments/`: poza tabelą mapowania ścieżek skrypty nadal używają ścieżek względnych do swojego katalogu (`ranks/`, `../../code/Trade_offs/...`, `../../code/plots/patch_plots`, `adult.p` w `trade_offs/`); są wykluczone z ruff, a importy `publish_bif_tab.*` zmieniono na `bif.*` bez dalszego refaktoru (TF1/keras/backpack).
- Katalogi `experiments/comparison_methods/<M>/ranks` nie są w repo (generowane przez skrypty metod); `bif-train --mode test` dla `--met 1..4` wymaga ich wcześniejszego wygenerowania.

## Znalezione podczas typowania (niezmienione, kod z papera)

- `evaluation_metrics.binary_classification_metrics`: gałąź `dataset == "alternating"` nie definiuje `onehots_arr` / `onehots_arr_gt`, więc wywołanie `matthews_corrcoef(...)` na końcu rzuca `UnboundLocalError`; to samo dla datasetu spoza gałęzi xor/orange_skin/nonlinear_additive/subtract/syn. Ponadto `tpr, fdr` są zawsze `0, 0` (obliczenie `get_tpr` jest zakomentowane), a parametr `instancewise` jest nieużywany.
- `evaluation_metrics.create_rank`: wynik losowej permutacji (`rank = permutated_rank[...]`) jest od razu nadpisywany przez `rank = np.argsort(score)[::-1]`; permutacja tylko zużywa RNG. Gałąź `type(rank).__module__ == "torch"` jest martwa (`rank` to zawsze `np.ndarray`).
- `evaluation_metrics.compute_median_rank`: dla nieobsługiwanego datasetu zwraca `-1` (int) zamiast tablicy, więc typ zwracany to `np.ndarray | int`.
- `models/switch_MLP.py`: w `Modelnn.forward` `Sstack` jest niezdefiniowane, gdy `torch.sum(gamma_samps, 0) == 0` (potem `NameError`); w `ThreeNet.forward` przy `point_estimate` fałszywym `S` i `output` nie są zdefiniowane (`UnboundLocalError`); w `Model_switchlearning.forward` gałąź `compute_loop` (zawsze `False`) ma ten sam problem z `Sstack`.
- `models/nn_3hidden.FC_net`: dla `which_norm` spoza `batch_norm`/`weight_norm`/`spectral_norm` atrybut `self.which_norm` nie istnieje (`AttributeError` w `forward`).
- Typy `point_estimate` to `int` (argparse `type=int`), nie `bool`; `datatype_val` i `ranks` w `evaluation_metrics` są `Any` (zależnie od datasetu mogą to być `None`/`str` sentinel/`np.ndarray`).
- `featimp.py` `__main__`: `main()` zwraca tylko `[accuracy]` (lub `None`, gdy `args.test` jest fałszywe – brak `return` w gałęzi `else`), więc gałąź `len(vals) == 3` (`tpr, fdr, S`) jest martwa i `S.mean(...)` na `float` nigdy by nie zadziałało. Po pętli `len(vals)` rzuca `TypeError`, gdy ostatni przebieg zwrócił `None` (np. `--test 0`), a `NameError`, gdy `--runs_num 0`.
- `featimp.test_pruned_syn`: dla datasetu spoza `synthetic` przy `switch_nn == 0` zmienna `mcc` nie jest zdefiniowana (`UnboundLocalError` przy `return mcc`); wywołujący (`run`, `featimp.main`) wołają tę funkcję tylko dla datasetów syntetycznych, więc ścieżka jest nieosiągalna. Argumenty `X_test`, `ytst`, `datatypes_tst` są nieużywane.
- `featimp.loss_function`: argumenty `alpha_0` i `hidden_dim` są nadpisywane tensorami (stąd typ `float | Tensor`), `method` jest nieużywany, a `BCE + +annealing_rate * ...` w gałęzi globalnej ma zbędny unarny plus.
- `featimp.test_get_switches`: `training_local` i `y_test` są nieużywane; `torch.mean(S, axis=2)` (wołane też w `run`) używa numpy-owego aliasu `axis`, który torch akceptuje w runtime, ale nie ma go w sygnaturze.
- `mnist/switch_model_wrapper.SwitchWrapper.forward`: używa `self.classifier`, które nie jest nigdzie ustawiane (konstruktor zapisuje `self.trained_model`), więc wywołanie rzuca `AttributeError`; klasa nie jest nigdzie używana.
- `mnist/mnist_utils.test_classifier_epoch`: `test_loss = ... .item()` nadpisuje wartość w każdej iteracji zamiast ją sumować (`+=`), więc logowany `Test Loss` to strata tylko ostatniego batcha (sumowana przez `reduction="sum"`), dzielona przez rozmiar całego zbioru.
- `mnist/switch_model_wrapper`: `MnistGlobalPatches.__init__` ignoruje `d_hid`; `loss_function` nadpisuje `alpha_0` tensorem (stąd typ `float | Tensor`); `Net.bn1`/`bn2` mają typ `BatchNorm1d | None` (`None` przy `use_bn=False`, wtedy nie są wołane).
- `mnist/switch_mnist_featimp.parse_args`: `--big-classifier` i `--big-selector` to `store_true` z `default=True`, więc zawsze są prawdziwe i gałęzie `BinarizedMnistNet` / `MnistPatchSelector` w `do_featimp_exp` są nieosiągalne z CLI. `local_switch_eval` dla `select_k == "mode"` nic nie robi (`pass`), a zebrane `accs` są tylko logowane, nie zwracane; `train_selector` wypełnia `training_loss_per_epoch`, ale nigdzie go nie używa.
- `mnist/mnist_posthoc_accuracy_eval.BinarizedTestClassifier.__init__`: `label_a`/`label_b` są `int | None` (ładowanie wag tylko gdy oba podane), a `load_stored_weights` zakłada `int` i porównuje je bez sprawdzenia `None`; wołane wyłącznie z `__init__` po sprawdzeniu, więc w praktyce bezpieczne.

## Niezgodności ze współczesnym numpy/torch (naprawione minimalnie)

- syn4/syn5: `featimp.test_get_switches` budowało `np.array(relevant_features).squeeze(1)` z listy 1-krotek tablic indeksów o różnych długościach (2 lub 4 istotne cechy zależnie od próbki). Stare numpy (<1.24) robiło z tego tablicę obiektów (z ostrzeżeniem), numpy 2.x rzuca `ValueError: ... inhomogeneous shape`. syn6 jest jednorodne (zawsze 5 istotnych cech), więc tam wynik ma być zwykłą tablicą liczbową (jak dawniej). Zmiana: helper `evaluation_metrics.ragged_array` zwraca tablicę liczbową dla danych jednorodnych, a tablicę obiektów (`dtype=object`, 1-wymiarową, jak dawniej) tylko gdy `np.array` rzuci `ValueError` (dane nierówne); użyty w `featimp.test_get_switches` oraz w `evaluation_metrics.binary_classification_metrics` (gałąź `"syn"`: `switch_gtfeatures_positions` i `gtfeatures_positions`). Testy: `tests/test_smoke.py::test_syn_local_switches_run[syn4|syn6]`, `tests/test_ragged_array.py`.
- `bif-mnist` na maszynie bez CUDA: dostarczony klasyfikator `data/checkpoints/bin_mnist_classifiers/bin_classifier_a3_b8.pt` został zapisany na CUDA, więc `torch.load` w `BinarizedTestClassifier.load_stored_weights` rzucał `RuntimeError: Attempting to deserialize object on a CUDA device`. Zmiana: `pt.load(load_file, map_location="cpu")` (`load_state_dict` kopiuje wagi na urządzenie modułu, więc na maszynach z CUDA zachowanie bez zmian). Inne wywołania `torch.load` bez zmian (ładują pliki zapisane przez ten sam kod). Domyślne `--seed 5` i obsługa cuda w `bif-mnist` niezmienione. Test: `tests/test_smoke.py::test_bif_mnist_runs_on_cpu` (pomijany bez `data/MNIST/raw`).
- `data/synthetic/nonlinear_additive/dataset_nonlinear_additive.npy` jest jedynym śledzonym plikiem w `data/synthetic/` i każdy przebieg `nonlinear_additive` go nadpisuje (przez wspomniany wyżej zbłąkany apostrof `get_data` zawsze generuje dane od nowa i woła `save_dataset`). Zawartość jest praktycznie ta sama: generator sam ustawia `np.random.seed(0)`, `y` jest identyczne, a `x` różni się tylko szumem zmiennoprzecinkowym (maks. różnica ~8e-15, 15202 z 110000 elementów różni się na ostatnich bitach; numpy 2.5.4 vs środowisko, w którym plik powstał). Git widzi więc zmianę binarną bez zmiany danych; po uruchomieniu należy zrobić `git checkout -- data/synthetic/nonlinear_additive/`. Niezmienione.

## Narzędzia

- **mypy strict**: egzekwowany globalnie (`src/bif` i `tests/`; wprowadzony stopniowo wg `docs/superpowers/specs/2026-10-26-bif-typing-design.md`); hook mypy w pre-commit przechodzi (konfiguracja w `pyproject.toml`; wszystkie moduły są otypowane, tymczasowa lista wyjątków została usunięta, zostały tylko `ignore_missing_imports` dla `sklearn.*` / `torchvision.*`). Pakiet dostarcza `py.typed`.
- Hooki ruff używają `--force-exclude`: pre-commit przekazuje ścieżki plików jawnie, a bez tej flagi ruff ignorowałby `extend-exclude = ["experiments"]` i lintował/formatował `experiments/`.
