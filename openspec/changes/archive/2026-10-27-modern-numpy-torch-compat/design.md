# Design

## Context

numpy < 1.24 robiło z listy tablic o różnych długościach tablicę obiektów (z ostrzeżeniem); numpy 2.x rzuca `ValueError: ... inhomogeneous shape`. Klasyfikator `data/checkpoints/bin_mnist_classifiers/bin_classifier_a3_b8.pt` zapisano na CUDA, więc `torch.load` bez `map_location` rzuca `RuntimeError` na maszynie bez GPU.

## Goals / Non-Goals

**Goals:**
- Minimalne poprawki przywracające działanie, bez zmiany wyników tam, gdzie kod już działał.

**Non-Goals:**
- Naprawa pozostałych błędów z kodu papera (np. zbłąkany apostrof w `get_data`, gałąź `alternating` w metrykach) – zostają w `REFACTOR_PROBLEMS.md`.
- Zmiana pozostałych wywołań `torch.load` (ładują pliki zapisane przez ten sam kod) i obsługi CUDA w `bif-mnist`.

## Decisions

- **`ragged_array`**: najpierw `np.array(...)`; tylko przy `ValueError` budowa 1-wymiarowej tablicy `dtype=object`. Dzięki temu syn6 zachowuje liczbową tablicę (jak dawniej), a syn4/syn5 dostają to, co dawało stare numpy. Pierwsza wersja (`bce27de`) zawsze tworzyła tablicę obiektów; `ebcb5fa` przywróciła tablicę liczbową dla danych jednorodnych.
- **`map_location="cpu"`** tylko przy wczytywaniu dostarczonego klasyfikatora; `load_state_dict` przenosi wagi na urządzenie modułu.

## Risks / Trade-offs

- Test MNIST jest pomijany, gdy `data/MNIST/raw` nie istnieje, więc w czystym środowisku CI nie wykona się.
