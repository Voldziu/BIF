# Spec Delta

## MODIFIED Requirements

### Requirement: Pretrenowane i własne modele g
Pretrenowane modele g dla datasetów syntetycznych i rzeczywistych SHALL być dostarczone w `data/checkpoints/`; użytkownik MUST móc wytrenować własny przez `--train_model 1` lub `bif-train --mode train`. Każdy dataset z dostarczonym modelem MUST mieć przypisany dokładnie jeden plik, niezależnie od kolejności plików w katalogu; dla orange_skin jest to `orange_skin_nn_LR_model0_epochs_500_acc_0.96.npy`. Przypisany model MUST osiągać na wygenerowanym zbiorze testowym datasetu syntetycznego accuracy zgodne z nazwą pliku (±0.05).

#### Scenario: Własny model
- **WHEN** użytkownik uruchamia `uv run bif-train --dataset xor --mode train --train_epochs 500`
- **THEN** powstaje nowy checkpoint modelu g dla xor

#### Scenario: Model g dla orange_skin
- **WHEN** użytkownik uruchamia `uv run bif --dataset orange_skin`
- **THEN** przebieg ładuje `orange_skin_nn_LR_model0_epochs_500_acc_0.96.npy`, a nie `..._acc_1.00.npy` (trenowany na `orange_skin_mean5`)

#### Scenario: Model pasuje do danych
- **WHEN** dla xor, orange_skin, nonlinear_additive, syn4, syn5 i syn6 przypisany model g ocenia wygenerowany zbiór testowy
- **THEN** accuracy różni się od wartości w nazwie pliku najwyżej o 0.05
