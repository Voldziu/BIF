# Spec Delta

## ADDED Requirements

### Requirement: Budżet pamięci
Przy `--jobs N > 1` komenda `bif-reproduce` SHALL uruchamiać grupy przebiegów tylko wtedy, gdy suma szacowanego szczytowego RAM uruchomionych grup mieści się w budżecie `--mem-budget` (w GB). Domyślny budżet to 70% fizycznego RAM. Liczba jednoczesnych grup MUST NOT przekraczać N. Grupa, której szacunek przekracza budżet, MUST zostać uruchomiona sama, a nie pominięta.

#### Scenario: Ciężkie grupy ograniczone budżetem
- **WHEN** w kolejce są grupy nonlinear_additive z szacunkiem 5 GB każda, budżet wynosi 16 GB, a `--jobs 9`
- **THEN** jednocześnie biegną co najwyżej 3 takie grupy

#### Scenario: Lekkie grupy szeroko
- **WHEN** w kolejce są tylko grupy xor z szacunkiem poniżej 1 GB, budżet wynosi 16 GB, a `--jobs 9`
- **THEN** jednocześnie biegnie 9 grup

#### Scenario: Grupa większa niż budżet
- **WHEN** szacunek grupy przekracza `--mem-budget`
- **THEN** grupa rusza, gdy nic innego nie biegnie, a log ostrzega o przekroczeniu budżetu

### Requirement: Kolejność od najcięższych grup
Grupy przebiegów SHALL być uruchamiane w kolejności malejącego szacowanego kosztu (wiersze sieci g × epoki × liczba przebiegów w grupie), z deterministycznym rozstrzyganiem remisów. Kolejność MUST NOT wpływać na wartości metryk.

#### Scenario: Najpierw najcięższe
- **WHEN** w kolejce są grupy credit (20 epok, 500 próbek) i xor (5 epok, 200 próbek)
- **THEN** grupy credit są uruchamiane przed grupami xor

### Requirement: Pomiar czasu i pamięci grupy
Każdy rekord w pliku wyników SHALL zawierać czas trwania jego grupy w sekundach i szczytowy RSS procesu grupy w MB. Każda grupa MUST biec w świeżym procesie, żeby pomiar RSS dotyczył tylko jej. Pomiar MUST NOT wchodzić do klucza wznowienia.

#### Scenario: Rekord z pomiarem
- **WHEN** grupa xor dla seeda 0 zakończyła się przy `--jobs 2`
- **THEN** jej rekordy mają pola `group_seconds` > 0 i `group_max_rss_mb` > 0

### Requirement: Optymalizacje bez zmiany wyników
Optymalizacje czasu i pamięci SHALL dawać bit w bit te same wartości metryk co przed zmianą, przy tym samym seedzie i liczbie wątków torch. Weryfikacją są referencja xor `--seed 0` dla bieżącej maszyny oraz ponowne przeliczenie zapisanych przebiegów: co najmniej jednego rekordu z każdego wariantu (global, inst-samp, inst-pe, local-params, local-paper-b1) i jednego z MNIST.

#### Scenario: Przeliczenie zapisanego przebiegu
- **WHEN** przebieg z `outputs/reproduction/results.jsonl` jest liczony ponownie po zmianie z tymi samymi hiperparametrami, seedem i liczbą wątków
- **THEN** nowa wartość metryki jest identyczna z zapisaną
