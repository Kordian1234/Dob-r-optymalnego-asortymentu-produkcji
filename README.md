# Dobór optymalnego asortymentu produkcji — ILP (metoda Gomory’ego)

## Opis projektu

Aplikacja desktopowa napisana w Pythonie służąca do wyznaczania optymalnego planu produkcji przy wykorzystaniu programowania liniowego (LP) oraz programowania całkowitoliczbowego (ILP).

Projekt umożliwia:
- definiowanie produktów oraz ich zysków jednostkowych,
- dodawanie ograniczeń produkcyjnych,
- określanie dostępnych zasobów,
- ustawianie limitów minimalnych i maksymalnych produkcji,
- porównanie rozwiązania liniowego (LP) z rozwiązaniem całkowitoliczbowym (ILP),
- analizę kosztu całkowitości,
- wizualizację wykorzystania zasobów.

Do rozwiązania problemu zastosowano:
- metodę simpleks (`scipy.optimize.linprog`) dla relaksacji LP,
- iteracyjne cięcia Gomory’ego dla uzyskania rozwiązania całkowitoliczbowego ILP.

---

# Technologie

Projekt wykorzystuje:
- Python 3
- Tkinter (GUI)
- NumPy
- SciPy
- Matplotlib

---

# Funkcjonalności

## Kreator krokowy GUI

Aplikacja działa w formie kreatora krok po kroku:

1. Wprowadzenie liczby produktów
2. Definicja produktów i zysków
3. Określenie typów ograniczeń
4. Ograniczenia materiałowo-surowcowe
5. Ograniczenia infrastrukturalne
6. Ograniczenia zasobów ludzkich
7. Limity minimalnej i maksymalnej produkcji
8. Obliczenie rozwiązania

---

# Obsługiwane ograniczenia

Program pozwala definiować:

- ograniczenia materiałowe,
- ograniczenia infrastrukturalne,
- ograniczenia zasobów ludzkich,
- limity minimalnej produkcji,
- limity maksymalnej produkcji.

Model matematyczny:

Maksymalizacja funkcji celu:

$$
\max \sum_{i=1}^{n} c_i x_i
$$

przy ograniczeniach:

$$
Ax \leq b
$$

oraz:

$$
x_i \in \mathbb{Z}_{\ge 0}
$$

---

# Metoda rozwiązania

## Etap 1 — Relaksacja LP

Najpierw problem rozwiązywany jest jako klasyczny problem programowania liniowego przy użyciu metody simpleks.

## Etap 2 — Cięcia Gomory’ego

Jeżeli rozwiązanie zawiera wartości niecałkowite:
- wybierana jest zmienna o największej części ułamkowej,
- dodawane jest nowe ograniczenie (cięcie),
- problem rozwiązywany jest ponownie,
- proces trwa aż do uzyskania rozwiązania całkowitego lub osiągnięcia limitu iteracji.

---

# Analiza wyników

Program prezentuje:

- rozwiązanie LP,
- rozwiązanie ILP,
- wartość funkcji celu,
- koszt całkowitości:

$$
\text{Koszt całkowitości} = z_{LP} - z_{ILP}
$$

- procentowe wykorzystanie zasobów,
- wykres dostępności i zużycia zasobów.

---

# Eksport danych

Aplikacja umożliwia zapis scenariusza do pliku CSV, zawierającego:
- dane produktów,
- ograniczenia,
- rozwiązanie LP,
- rozwiązanie ILP,
- analizę zasobów.

---

# Uruchomienie programu

```bash
python main.py
```

---

# Przykładowe zastosowania

Projekt może być wykorzystany do:
- planowania produkcji,
- optymalizacji wykorzystania zasobów,
- wspomagania decyzji produkcyjnych,
- analizy problemów ILP,
- celów edukacyjnych związanych z programowaniem liniowym i całkowitoliczbowym.

---

# Autor

Kordian Czernecki

Projekt inżynierski — optymalizacja doboru asortymentu produkcji z wykorzystaniem programowania całkowitoliczbowego i metody Gomory’ego.
