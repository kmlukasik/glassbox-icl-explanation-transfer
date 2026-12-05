# Specyfikacja eksperymentów perturbacji jednowymiarowych

### Hipotezy

- H1 (kierunek): TabPFN zmienia wynik w tę samą stronę co EBM przy perturbacji cechy ważnej.
- H2a (wielkość i kształt): im większa zmiana według EBM, tym większa zmiana w TabPFN, a profil TabPFN wzdłuż wartości cechy przypomina funkcję kształtu.
- H3 (kontrola): perturbacja cechy płaskiej nie zmienia wyniku TabPFN ponad poziom szumu.

### Zakres

- Zbiory: credit-g, adult, magic.
- Modele: EBM (interactions=0), TabPFN, XGBoost do kontroli ROC-AUC.
- Ziarna (seed-y): 5 (0-4). Sterują podziałem train/test, EBM i TabPFN.
- Próbki: ewaluacja na całym zbiorze testowym, kontekst TabPFN to cały zbiór treningowy. Dla adult można ograniczyć liczbę próbek ewaluacyjnych (eval_max_rows), jeśli pomiar na GPU wykaże zbyt długi czas.
- Dane: kanoniczne z load_split. Kwantyle, siatki i progi liczymy na zbiorze treningowym danego seeda.
- Dobrze obsadzone wartości: wartości docelowe wybieramy tylko z przedziałów i poziomów, w których jest co najmniej max(20, 1% próbek treningowych) próbek treningowych. Rzadkie przedziały mają zaszumione wkłady.
- Kontrola poprawności: jeśli ROC-AUC EBM lub TabPFN na teście < 0,65, zbiór jest pomijany.

### Wybór cech
Zestaw cech wyznaczamy raz na zbiór, na modelu EBM z seeda 0, i jest stały dla wszystkich seedów.

- Pula: termy 1D z extract_shape_functions, w adult bez education (education oraz education-num oznaczają to samo, zostawiamy tylko education-num).
- Cechy ważne: top-3 numeryczne i top-3 kategoryczne według importance (jeśli któregoś typu jest mniej, bierzemy wszystkie).
- Cecha płaska: jedna na zbiór, o najniższym importance, nie większym niż 5% importance cechy top-1. Jeśli żadna nie spełnia warunku, bierzemy najmniej ważną i zapisujemy flat_ok = False.

### Strategie perturbacji (zakres i kroki)

|Strategia|Cechy numeryczne|Cechy kategoryczne|
|----|----|----|
|Sweep|11 punktów równomiernie w kwantylach treningowych 5–95% (bez duplikatów)| wszystkie dobrze obsadzone poziomy|
|Shape-guided| wartość o największym ("w górę") i najmniejszym ("w dół") wkładzie, wśród dobrze obsadzonych przedziałów; wartość = mediana treningowych wartości w tym przedziale | poziom o największym i najmniejszym wkładzie wśród dobrze obsadzonych (bez not-specified)|
|Shift|±0,5 i ±1 std, przycięte do [q05, q95], zaokrąglone dla cech całkowitych|nie dotyczy|

Perturbujemy jedną cechę naraz. Wiersze, w których wartość się nie zmieniła, są oznaczone changed = False i nie wchodzą do metryk. Po perturbacji schemat danych (nazwy, typy, kategorie) musi być identyczny z oryginałem.

### Kontrole

- C0 -- szum modelu: powtórne predykcje TabPFN na niezmienionych danych z innym seedem TabPFN. Pokazują, jak bardzo wynik zmienia się bez żadnej perturbacji.
- C1 -- cecha płaska: te same strategie na cecze płaskiej.

### Skala porównania

Zmiany liczymy na logitach: ΔEBM wprost z funkcji kształtu (ShapeFunction.delta), ΔTabPFN jako logit(p_pert) − logit(p_base), gdzie p jest przycięte do [1e-4, 1−1e-4]. Prawdopodobieństwa zapisujemy dodatkowo.

### Metryki

| Poziom | Metryka |
| -------- | ------- |
| Kierunek (H1) | zgodność znaku ΔEBM i ΔTabPFN, liczona tylko tam, gdzie perturbacja coś zmieniła i \|ΔEBM\| > 0,05; razem z odsetkiem próbek, które przeszły ten filtr; przedział ufności z bootstrapu |
| Wielkość (H2) | korelacja Spearmana ΔEBM vs ΔTabPFN oraz średnie |Δ| obu modeli |
| Kształt (H2) | korelacja rangowa średniego profilu TabPFN z funkcją kształtu w punktach siatki (oba wycentrowane) |
| Decyzje | odsetek próbek, w których zmienia się decyzja (próg 0,5), dla EBM i TabPFN |
| Kontrola (H3) | średnie \|ΔTabPFN\| dla cechy płaskiej w porównaniu z cechami ważnymi i z szumem C0 |
| Jakość bazowa | ROC-AUC obu modeli |

Metryki liczymy osobno dla każdego seeda, a raportujemy średnią i odchylenie standardowe po 5 seedach. Metrykę raportujemy tylko wtedy, gdy zostaje co najmniej 30 próbek, w przeciwnym razie NA. Gdy Δ jest stałe (zwykle cecha płaska), Spearman jest niezdefiniowany, więc patrzymy na średnie |Δ|.

### Interpretacja:

- H1 wspierana, gdy zgodność znaku jest wyraźnie powyżej 0,5 (dolna granica przedziału ufności > 0,5) dla większości cech ważnych.
- H2 wspierana, gdy Spearman jest dodatni i stabilny między seedami.
- H3 wspierana, gdy średnie |ΔTabPFN| cechy płaskiej jest na poziomie szumu C0 (lub poniżej 20% wartości dla cech ważnych) i wyraźnie mniejsze niż dla cech ważnych.

### Zapisywane dane

- Tabela długa (jeden wiersz na próbkę × cechę × strategię × wariant × seed): dataset, seed, feature, kind, role, strategy, variant, sample_idx, y_true, value_old, value_new, changed oraz prawdopodobieństwa i logity obu modeli przed i po.
- Tabele pomocnicze: ranking cech z rolami, funkcje kształtu (shapes_to_frame), wyniki C0, ROC-AUC, tabela zagregowanych metryk.
- Metadane: kopia configu, nazwa checkpointu TabPFN.

Metryki liczymy osobno z tabeli długiej.

### Wymagania wobec generatora

Generator ma być niezależny od modeli: przyjmuje dane, funkcje kształtu, statystyki treningowe i parametry strategii, a zwraca tabelę zmienionych wierszy (feature, kind, role, strategy, variant, sample_idx, value_old, value_new, changed). Odpytywanie modeli i liczenie metryk to osobne kroki.

Walidacje w przebiegu:
- verify_shape_functions < 1e-8 dla każdego uruchomienia, a przekroczenie przerywa przebieg.
- ShapeFunction.delta zgodne z różnicą decision_function EBM na perturbowanych danych (test jednostkowy).
- Schemat danych po perturbacji identyczny z oryginałem.
- Shape-guided "w górę" i "w dół" daje przeciwne znaki ΔEBM.

### Szkic configu

```yaml
datasets: [credit-g, adult, magic]
seeds: [0, 1, 2, 3, 4]
exclude_features: {adult: [education]}

tabpfn:
  device: auto

features:
  top_k_numeric: 3
  top_k_categorical: 3
  selection_seed: 0
  flat_max_rel_importance: 0.05
  min_support: {abs: 20, frac: 0.01}

perturbation:
  strategies: [sweep, shape_guided, shift]
  value_range: {q_min: 0.05, q_max: 0.95}
  grid: {n_points: 11}
  shift_std: [-1.0, -0.5, 0.5, 1.0]

metrics:
  sign_eps: 0.05
  min_samples: 30
  bootstrap: {n_resamples: 1000}
  min_auc: 0.65
```