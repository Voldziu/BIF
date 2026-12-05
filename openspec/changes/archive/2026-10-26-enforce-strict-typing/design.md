# Design

## Context

Stan wyjściowy (`aebfa94`): `mypy src/bif` – 6 błędów (brak stubów), `mypy --strict` – 297 błędów (107 `no-untyped-def`, 118 `no-untyped-call`, 43 `arg-type`). `strict` nie da się włączyć w override per moduł.

## Goals / Non-Goals

**Goals:**
- `mypy --strict` czyste w `src/bif` i `tests/`, blokujące commity.

**Non-Goals:**
- Typowanie `experiments/`.
- Dataclass zamiast `argparse.Namespace`, typy tablic z kształtami (`NDArray[...]`, `jaxtyping`).
- Naprawa błędów ujawnionych przez typy.

## Decisions

- **Strategia odwrócona**: `strict = true` globalnie od początku, a moduły jeszcze nieotypowane dostają tymczasowe poluzowanie w `[[tool.mypy.overrides]]`; w każdym kroku (od liści do rdzenia: `paths`, `utils`, `evaluation_metrics`, `models`, `data`, `mnist`, `train_network`, `run`, `featimp`, `local_to_global`, `tests`) moduł znika z listy; na końcu lista usunięta.
- **`# type: ignore[kod]`** tylko z kodem błędu i jednozdaniowym powodem.
- **Hook mypy z `pass_filenames: false`**, żeby obowiązywały `files`/`exclude` z konfiguracji.
- **Weryfikacja „tylko adnotacje”**: `ast.unparse` zmienionych plików po zdjęciu adnotacji identyczne ze stanem sprzed kroku; plus smoke test xor.

## Risks / Trade-offs

- `point_estimate` itp. pozostają `int` (z argparse), nie `bool` – zgodność z kodem papera kosztem czytelności typów.
- Część wartości (`datatype_val`, `ranks`) to `Any`, bo zależnie od datasetu przyjmują różne typy sentinel.
