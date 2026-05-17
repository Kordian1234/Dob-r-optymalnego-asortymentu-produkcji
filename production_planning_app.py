import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np
import matplotlib.pyplot as plt

from gomory_simplex import gomory_ilp_linprog
from scipy.optimize import linprog


# Walidatory
def make_float_nonneg_validator(root):
    def _valid(proposed: str) -> bool:
        if proposed == "":
            return True
        txt = proposed.replace(",", ".")
        try:
            return float(txt) >= 0
        except ValueError:
            return False
    return (root.register(_valid), "%P")


def make_int_nonneg_validator(root):
    def _valid(proposed: str) -> bool:
        if proposed == "":
            return True
        return proposed.isdigit()
    return (root.register(_valid), "%P")


def _parse_float(s: str, default=0.0):
    s = (s or "").strip().replace(",", ".")
    if s == "":
        return default
    return float(s)


def _parse_int(s: str, default=0):
    s = (s or "").strip()
    if s == "":
        return default
    return int(s)


# Model danych aplikacji
class AppState:
    def __init__(self):
        self.reset()

    def reset(self):
        self.n_products = 0
        self.product_names = []
        self.profits = []

        self.categories = [
            ("material", "Ograniczenia materiałowo-surowcowe"),
            ("infra", "Zasoby infrastrukturalne"),
            ("human", "Zasoby ludzkie"),
            ("qty", "Ograniczenia ilościowe (limity sprzedaży)"),
        ]
        self.cat_counts = {key: 0 for key, _ in self.categories}
        self.cat_desc = {key: "" for key, _ in self.categories}
        self.cat_names = {key: [] for key, _ in self.categories}

        self.A_cat = {}
        self.b_cat = {}

        self.L = []
        self.U = []

        self.last_x = None
        self.last_obj = None

        self.last_lp_x = None
        self.last_lp_obj = None

        self.last_usage = None


# Bazowa ramka kroku
class StepFrame(ttk.Frame):
    def __init__(self, master, app, state: AppState):
        super().__init__(master)
        self.app = app
        self.state = state

    def on_show(self):
        pass

    def validate_and_store(self) -> bool:
        return True


def _make_navbar(parent, left_btn=None, right_btn=None):
    nav = ttk.Frame(parent)
    nav.pack(side="bottom", fill="x", pady=12)

    nav.grid_columnconfigure(0, weight=1)
    nav.grid_columnconfigure(1, weight=1)
    nav.grid_columnconfigure(2, weight=1)

    if left_btn:
        ttk.Button(nav, text=left_btn[0], command=left_btn[1]).grid(row=0, column=0, sticky="w")
    if right_btn:
        ttk.Button(nav, text=right_btn[0], command=right_btn[1]).grid(row=0, column=2, sticky="e")

    return nav


# Krok 1
class StepProductsCount(StepFrame):
    def __init__(self, master, app, state):
        super().__init__(master, app, state)

        ttk.Label(self, text="Krok 1/6: Liczba produktów", font=("Segoe UI", 12, "bold")).pack(anchor="w", pady=(0, 10))

        frm = ttk.Frame(self)
        frm.pack(anchor="w")
        ttk.Label(frm, text="Podaj liczbę produktów (n):").grid(row=0, column=0, sticky="w")
        self.n_var = tk.StringVar(value="")
        ttk.Entry(frm, textvariable=self.n_var, width=8).grid(row=0, column=1, padx=8)

        _make_navbar(self, left_btn=None, right_btn=("Dalej →", self.app.next_step))

    def validate_and_store(self) -> bool:
        try:
            n = int(self.n_var.get())
            if n <= 0:
                raise ValueError
        except Exception:
            messagebox.showerror("Błąd", "Podaj dodatnią liczbę całkowitą produktów.")
            return False

        self.state.n_products = n
        self.state.product_names = [f"Produkt {i + 1}" for i in range(n)]
        self.state.profits = [0.0 for _ in range(n)]
        self.state.L = [0 for _ in range(n)]
        self.state.U = [None for _ in range(n)]
        return True


# Krok 2
class StepProductsAndProfit(StepFrame):
    def __init__(self, master, app, state):
        super().__init__(master, app, state)
        self.val_float = make_float_nonneg_validator(app)

        ttk.Label(self, text="Krok 2/6: Produkty oraz zysk/przychód", font=("Segoe UI", 12, "bold")).pack(anchor="w", pady=(0, 10))

        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True)

        self.tab_names = ttk.Frame(self.nb)
        self.tab_profit = ttk.Frame(self.nb)
        self.nb.add(self.tab_names, text="Produkty")
        self.nb.add(self.tab_profit, text="Zysk/Przychód")

        self.name_entries = []
        self.profit_entries = []

        _make_navbar(self, left_btn=("← Wstecz", self.app.prev_step), right_btn=("Dalej →", self.app.next_step))

    def on_show(self):
        for w in self.tab_names.winfo_children():
            w.destroy()
        for w in self.tab_profit.winfo_children():
            w.destroy()
        self.name_entries.clear()
        self.profit_entries.clear()

        n = self.state.n_products

        ttk.Label(self.tab_names, text="Wpisz nazwy produktów:").grid(row=0, column=0, sticky="w", pady=(0, 8))
        for i in range(n):
            ttk.Label(self.tab_names, text=f"{i + 1}.").grid(row=i + 1, column=0, sticky="e", padx=(0, 6), pady=2)
            e = ttk.Entry(self.tab_names, width=40)
            e.grid(row=i + 1, column=1, sticky="w", pady=2)
            e.insert(0, self.state.product_names[i])
            self.name_entries.append(e)

        ttk.Label(self.tab_profit, text="Wpisz zysk/przychód jednostkowy (≥0):").grid(row=0, column=0, sticky="w", pady=(0, 8))
        for i in range(n):
            ttk.Label(self.tab_profit, text=self.state.product_names[i]).grid(row=i + 1, column=0, sticky="w", padx=(0, 10), pady=2)
            e = ttk.Entry(self.tab_profit, width=14, justify="right")
            funcid, fmt = self.val_float
            e.configure(validate="key", validatecommand=(funcid, fmt))
            e.grid(row=i + 1, column=1, sticky="w", pady=2)
            e.insert(0, str(self.state.profits[i]))
            self.profit_entries.append(e)

    def validate_and_store(self) -> bool:
        names = [e.get().strip() for e in self.name_entries]
        if any(nm == "" for nm in names):
            messagebox.showerror("Błąd", "Wszystkie produkty muszą mieć nazwę.")
            return False
        self.state.product_names = names

        try:
            self.state.profits = [_parse_float(e.get(), 0.0) for e in self.profit_entries]
        except Exception:
            messagebox.showerror("Błąd", "Nieprawidłowa wartość zysku/przychodu.")
            return False
        return True


# Krok 3
class StepConstraintKinds(StepFrame):
    def __init__(self, master, app, state):
        super().__init__(master, app, state)
        self.val_int = make_int_nonneg_validator(app)

        ttk.Label(self, text="Krok 3/6: Typy ograniczeń", font=("Segoe UI", 12, "bold")).pack(anchor="w", pady=(0, 10))
        ttk.Label(
            self,
            text=(
                "Wpisz liczbę ograniczeń w każdej kategorii.\n"
                "Nazwy zasobów wpisuj po przecinku (np. Mąka, Woda, Drożdże). Opis jest dowolny i nie wpływa na obliczenia.\n"
                "Uwaga: dla materiał/infra/human w kolejnych krokach wpiszesz też dostępności b."
            ),
            wraplength=900,
        ).pack(anchor="w", pady=(0, 10))

        self.grid_frame = ttk.Frame(self)
        self.grid_frame.pack(fill="x")

        headers = ["Rodzaj ograniczeń", "Liczba", "Nazwy (po przecinku)", "Opis (opcjonalnie)"]
        for j, h in enumerate(headers):
            ttk.Label(self.grid_frame, text=h, font=("Segoe UI", 10, "bold")).grid(row=0, column=j, sticky="w", padx=6, pady=(0, 6))

        self.count_vars = {}
        self.names_vars = {}
        self.desc_vars = {}

        for i, (key, label) in enumerate(self.state.categories):
            ttk.Label(self.grid_frame, text=label).grid(row=i + 1, column=0, sticky="w", padx=6, pady=4)

            v = tk.StringVar(value=str(self.state.cat_counts.get(key, 0)))
            e = ttk.Entry(self.grid_frame, textvariable=v, width=8)
            funcid, fmt = self.val_int
            e.configure(validate="key", validatecommand=(funcid, fmt))
            e.grid(row=i + 1, column=1, sticky="w", padx=6)
            self.count_vars[key] = v

            names_default = ",".join(self.state.cat_names.get(key, [])) if self.state.cat_names.get(key) else ""
            nv = tk.StringVar(value=names_default)
            ttk.Entry(self.grid_frame, textvariable=nv, width=35).grid(row=i + 1, column=2, sticky="w", padx=6)
            self.names_vars[key] = nv

            dv = tk.StringVar(value=self.state.cat_desc.get(key, ""))
            ttk.Entry(self.grid_frame, textvariable=dv, width=45).grid(row=i + 1, column=3, sticky="w", padx=6)
            self.desc_vars[key] = dv

        _make_navbar(self, left_btn=("← Wstecz", self.app.prev_step), right_btn=("Dalej →", self.app.next_step))

    def on_show(self):
        for key, _ in self.state.categories:
            self.count_vars[key].set(str(self.state.cat_counts.get(key, 0)))
            self.names_vars[key].set(",".join(self.state.cat_names.get(key, [])))
            self.desc_vars[key].set(self.state.cat_desc.get(key, ""))

    def validate_and_store(self) -> bool:
        for key, _ in self.state.categories:
            cnt = _parse_int(self.count_vars[key].get(), 0)
            if cnt < 0:
                messagebox.showerror("Błąd", "Liczby ograniczeń muszą być nieujemne.")
                return False
            self.state.cat_counts[key] = cnt

            self.state.cat_desc[key] = self.desc_vars[key].get().strip()

            if key != "qty":
                raw_names = self.names_vars[key].get().strip()
                names = [x.strip() for x in raw_names.split(",") if x.strip()] if raw_names else []
                if len(names) < cnt:
                    base = {"material": "Zasób", "infra": "Zasób", "human": "Zasób"}.get(key, "Zasób")
                    for i in range(len(names), cnt):
                        names.append(f"{base}{i + 1}")
                self.state.cat_names[key] = names[:cnt]
            else:
                self.state.cat_names[key] = []
        return True


class StepCategoryMatrix(StepFrame):
    def __init__(self, master, app, state, cat_key: str, step_title: str):
        super().__init__(master, app, state)
        self.cat_key = cat_key
        self.step_title = step_title
        self.val_float = make_float_nonneg_validator(app)

        self.lbl = ttk.Label(self, text="", font=("Segoe UI", 12, "bold"))
        self.lbl.pack(anchor="w", pady=(0, 10))

        self.table_frame = ttk.Frame(self)
        self.table_frame.pack(fill="both", expand=True)

        self.entries = []
        self._built_for = (None, None)

        _make_navbar(self, left_btn=("← Wstecz", self.app.prev_step), right_btn=("Dalej →", self.app.next_step))

    def on_show(self):
        n = self.state.n_products
        mcat = self.state.cat_counts.get(self.cat_key, 0)
        self.lbl.configure(text=f"{self.step_title} (liczba ograniczeń: {mcat})")

        if (n, mcat) == self._built_for:
            return

        for w in self.table_frame.winfo_children():
            w.destroy()
        self.entries.clear()

        if mcat == 0:
            ttk.Label(self.table_frame, text="Brak ograniczeń w tej kategorii — krok będzie pominięty.").pack(anchor="w")
            self._built_for = (n, mcat)
            return

        names = self.state.cat_names[self.cat_key]
        ttk.Label(self.table_frame, text="Produkty", font=("Segoe UI", 10, "bold")).grid(row=0, column=0, sticky="w", padx=6, pady=(0, 6))
        for j in range(mcat):
            ttk.Label(self.table_frame, text=names[j], font=("Segoe UI", 10, "bold")).grid(row=0, column=j + 1, sticky="w", padx=6, pady=(0, 6))

        for i in range(n):
            ttk.Label(self.table_frame, text=self.state.product_names[i]).grid(row=i + 1, column=0, sticky="w", padx=6, pady=2)
            row_entries = []
            for j in range(mcat):
                e = ttk.Entry(self.table_frame, width=10, justify="right")
                funcid, fmt = self.val_float
                e.configure(validate="key", validatecommand=(funcid, fmt))
                e.grid(row=i + 1, column=j + 1, padx=3, pady=2)
                row_entries.append(e)
            self.entries.append(row_entries)

        ttk.Separator(self.table_frame, orient="horizontal").grid(row=n + 1, column=0, columnspan=mcat + 1, sticky="ew", pady=6)

        ttk.Label(self.table_frame, text="Dostępność (b)", font=("Segoe UI", 10, "bold")).grid(row=n + 2, column=0, sticky="w", padx=6, pady=2)
        b_entries = []
        for j in range(mcat):
            e = ttk.Entry(self.table_frame, width=10, justify="right")
            funcid, fmt = self.val_float
            e.configure(validate="key", validatecommand=(funcid, fmt))
            e.grid(row=n + 2, column=j + 1, padx=3, pady=2)
            b_entries.append(e)
        self.entries.append(b_entries)

        if self.cat_key in self.state.A_cat and self.cat_key in self.state.b_cat:
            A_prev = self.state.A_cat[self.cat_key]
            b_prev = self.state.b_cat[self.cat_key]
            for i in range(n):
                for j in range(mcat):
                    self.entries[i][j].delete(0, tk.END)
                    self.entries[i][j].insert(0, str(A_prev[j, i]))
            for j in range(mcat):
                self.entries[n][j].delete(0, tk.END)
                self.entries[n][j].insert(0, str(b_prev[j]))

        self._built_for = (n, mcat)

    def validate_and_store(self) -> bool:
        n = self.state.n_products
        mcat = self.state.cat_counts.get(self.cat_key, 0)
        if mcat == 0:
            return True

        try:
            A_use = np.zeros((n, mcat), dtype=float)
            for i in range(n):
                for j in range(mcat):
                    A_use[i, j] = _parse_float(self.entries[i][j].get(), 0.0)
            b = np.zeros((mcat,), dtype=float)
            for j in range(mcat):
                b[j] = _parse_float(self.entries[n][j].get(), 0.0)
        except Exception:
            messagebox.showerror("Błąd", "Wprowadź poprawne liczby (≥0).")
            return False

        self.state.A_cat[self.cat_key] = A_use.T
        self.state.b_cat[self.cat_key] = b
        return True


# Limity min/max
class StepQuantityBounds(StepFrame):
    def __init__(self, master, app, state):
        super().__init__(master, app, state)
        self.val_int = make_int_nonneg_validator(app)

        ttk.Label(self, text="Krok 6/6: Limity ilościowe (min/max)", font=("Segoe UI", 12, "bold")).pack(anchor="w", pady=(0, 10))
        ttk.Label(self, text="Puste pole: min=0, max=brak limitu.", wraplength=900).pack(anchor="w", pady=(0, 10))

        self.grid_frame = ttk.Frame(self)
        self.grid_frame.pack(fill="both", expand=True)

        self.min_entries = []
        self.max_entries = []

        _make_navbar(self, left_btn=("← Wstecz", self.app.prev_step), right_btn=("Rozwiąż", self.app.solve_and_show_results))

    def on_show(self):
        for w in self.grid_frame.winfo_children():
            w.destroy()
        self.min_entries.clear()
        self.max_entries.clear()

        headers = ["Min ilość", "Produkt", "Max ilość"]
        for j, h in enumerate(headers):
            ttk.Label(self.grid_frame, text=h, font=("Segoe UI", 10, "bold")).grid(row=0, column=j, sticky="w", padx=6, pady=(0, 6))

        n = self.state.n_products
        funcid, fmt = self.val_int
        for i in range(n):
            e_min = ttk.Entry(self.grid_frame, width=10, justify="right")
            e_min.configure(validate="key", validatecommand=(funcid, fmt))
            e_min.grid(row=i + 1, column=0, padx=6, pady=2)

            ttk.Label(self.grid_frame, text=self.state.product_names[i]).grid(row=i + 1, column=1, sticky="w", padx=6, pady=2)

            e_max = ttk.Entry(self.grid_frame, width=10, justify="right")
            e_max.configure(validate="key", validatecommand=(funcid, fmt))
            e_max.grid(row=i + 1, column=2, padx=6, pady=2)

            e_min.insert(0, str(self.state.L[i]) if i < len(self.state.L) else "0")
            if i < len(self.state.U) and self.state.U[i] is not None:
                e_max.insert(0, str(self.state.U[i]))

            self.min_entries.append(e_min)
            self.max_entries.append(e_max)

    def validate_and_store(self) -> bool:
        n = self.state.n_products
        L, U = [], []
        try:
            for i in range(n):
                l = _parse_int(self.min_entries[i].get(), 0)
                mx_raw = (self.max_entries[i].get() or "").strip()
                u = None if mx_raw == "" else int(mx_raw)
                if u is not None and u < l:
                    raise ValueError(f"Max < Min dla {self.state.product_names[i]}")
                L.append(l)
                U.append(u)
        except Exception as e:
            messagebox.showerror("Błąd", f"Nieprawidłowe limity min/max.\n{e}")
            return False
        self.state.L, self.state.U = L, U
        return True


# Wyniki
class ResultsFrame(StepFrame):
    def __init__(self, master, app, state):
        super().__init__(master, app, state)

        ttk.Label(self, text="Wyniki:", font=("Segoe UI", 12, "bold")).pack(anchor="w", pady=(0, 10))

        # Górny panel: lewa ILP, prawa LP + koszt całkowitości
        self.top = ttk.Frame(self)
        self.top.pack(fill="x", pady=(0, 10))
        self.top.grid_columnconfigure(0, weight=1)
        self.top.grid_columnconfigure(1, weight=1)

        self.left_ilp = ttk.Frame(self.top)
        self.left_ilp.grid(row=0, column=0, sticky="nw", padx=(0, 12))

        self.right_lp = ttk.Frame(self.top)
        self.right_lp.grid(row=0, column=1, sticky="ne")

        ttk.Label(self.left_ilp, text="Rozwiązanie ILP (całkowite):", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self.ilp_tbl = ttk.Frame(self.left_ilp)
        self.ilp_tbl.pack(anchor="w", pady=(6, 0))

        self.ilp_obj_lbl = ttk.Label(self.left_ilp, text="")
        self.ilp_obj_lbl.pack(anchor="w", pady=(6, 0))

        ttk.Label(self.right_lp, text="Rozwiązanie LP (bez całkowitości):", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self.lp_tbl = ttk.Frame(self.right_lp)
        self.lp_tbl.pack(anchor="w", pady=(6, 0))

        self.lp_obj_lbl = ttk.Label(self.right_lp, text="")
        self.lp_obj_lbl.pack(anchor="w", pady=(6, 0))

        self.gap_lbl = ttk.Label(self.right_lp, text="", font=("Segoe UI", 10, "bold"))
        self.gap_lbl.pack(anchor="w", pady=(10, 0))

        # tabela wykorzystania zasobów (%)
        ttk.Label(self, text="Wykorzystanie zasobów (dla ILP):", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0, 6))
        self.usage_tbl = ttk.Treeview(self, columns=("res", "b", "u", "p"), show="headings", height=8)
        self.usage_tbl.heading("res", text="Zasób")
        self.usage_tbl.heading("b", text="Dostępność")
        self.usage_tbl.heading("u", text="Zużycie")
        self.usage_tbl.heading("p", text="Wykorzystanie [%]")
        self.usage_tbl.column("res", width=260, anchor="w")
        self.usage_tbl.column("b", width=120, anchor="e")
        self.usage_tbl.column("u", width=120, anchor="e")
        self.usage_tbl.column("p", width=140, anchor="e")
        self.usage_tbl.pack(anchor="w", pady=(0, 10), fill="x")

        btns = ttk.Frame(self)
        btns.pack(side="bottom", fill="x", pady=12)
        btns.grid_columnconfigure(0, weight=1)
        btns.grid_columnconfigure(1, weight=1)
        btns.grid_columnconfigure(2, weight=1)

        ttk.Button(btns, text="Zapis scenariusza (CSV)", command=self.save_scenario).grid(row=0, column=0, sticky="w")
        ttk.Button(btns, text="Reset", command=self.reset_app).grid(row=0, column=0, sticky="w", padx=(170, 0))
        ttk.Button(btns, text="Koniec", command=self.app.destroy).grid(row=0, column=2, sticky="e")
        ttk.Button(btns, text="Wykres zasobów", command=self.show_usage_plot).grid(row=0, column=2, sticky="e", padx=(0, 120))

    def _fill_solution_table(self, container: ttk.Frame, x_vals, is_lp: bool):
        for w in container.winfo_children():
            w.destroy()

        ttk.Label(container, text="Produkt", font=("Segoe UI", 9, "bold")).grid(row=0, column=0, sticky="w", padx=6, pady=(0, 6))
        ttk.Label(container, text="Ilość", font=("Segoe UI", 9, "bold")).grid(row=0, column=1, sticky="w", padx=6, pady=(0, 6))

        if x_vals is None:
            ttk.Label(container, text="Brak").grid(row=1, column=0, sticky="w", padx=6)
            return

        for i, name in enumerate(self.state.product_names):
            ttk.Label(container, text=name).grid(row=i + 1, column=0, sticky="w", padx=6, pady=2)
            if is_lp:
                ttk.Label(container, text=f"{float(x_vals[i]):.3f}").grid(row=i + 1, column=1, sticky="w", padx=6, pady=2)
            else:
                ttk.Label(container, text=str(int(x_vals[i]))).grid(row=i + 1, column=1, sticky="w", padx=6, pady=2)

    def on_show(self):
        self._fill_solution_table(self.ilp_tbl, self.state.last_x, is_lp=False)

        self._fill_solution_table(self.lp_tbl, self.state.last_lp_x, is_lp=True)

        if self.state.last_obj is None:
            self.ilp_obj_lbl.configure(text="")
        else:
            self.ilp_obj_lbl.configure(text=f"Wartość celu ILP: {self.state.last_obj:.6g}")

        if self.state.last_lp_obj is None:
            self.lp_obj_lbl.configure(text="")
            self.gap_lbl.configure(text="")
        else:
            self.lp_obj_lbl.configure(text=f"Wartość celu LP:  {self.state.last_lp_obj:.6g}")
            if self.state.last_obj is not None:
                gap = float(self.state.last_lp_obj) - float(self.state.last_obj)
                if gap < 0 and abs(gap) < 1e-9:
                    gap = 0.0
                self.gap_lbl.configure(text=f"Koszt całkowitości (LP − ILP): {gap:.6g}")
            else:
                self.gap_lbl.configure(text="")

        for row in self.usage_tbl.get_children():
            self.usage_tbl.delete(row)

        if self.state.last_usage is not None:
            A, b, usage, labels = self.state.last_usage
            rows = []
            for lab, bi, ui in zip(labels, b, usage):
                pct = (ui / bi * 100.0) if bi > 0 else 0.0
                rows.append((pct, lab, bi, ui))
            rows.sort(reverse=True, key=lambda t: t[0])

            for pct, lab, bi, ui in rows:
                self.usage_tbl.insert("", "end", values=(lab, f"{bi:.4g}", f"{ui:.4g}", f"{pct:.1f}%"))

    def reset_app(self):
        self.state.reset()
        self.app.hard_reset_ui()
        self.app.go_to_step(0)

    def save_scenario(self):
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if not path:
            return

        try:
            with open(path, "w", encoding="utf-8") as f:
                def w(row):
                    f.write(";".join("" if v is None else str(v) for v in row) + "\n")

                w(["PODSTAWOWE DANE"])
                w(["Liczba produktów", self.state.n_products])
                w([])

                w(["PRODUKTY"])
                w(["Produkt", "Zysk / przychód jednostkowy", "Minimum", "Maksimum"])
                for i in range(self.state.n_products):
                    nazwa = self.state.product_names[i]
                    zysk = self.state.profits[i]
                    mn = self.state.L[i]
                    mx = "" if self.state.U[i] is None else self.state.U[i]
                    w([nazwa, zysk, mn, mx])
                w([])

                cat_title = {
                    "material": "OGRANICZENIA MATERIAŁOWO-SUROWCOWE",
                    "infra": "ZASOBY INFRASTRUKTURALNE",
                    "human": "ZASOBY LUDZKIE",
                }

                for cat_key in ["material", "infra", "human"]:
                    m = self.state.cat_counts.get(cat_key, 0)
                    if m <= 0:
                        continue

                    w([cat_title.get(cat_key, cat_key)])
                    desc = (self.state.cat_desc.get(cat_key, "") or "").strip()
                    if desc:
                        w(["Opis", desc])

                    names = self.state.cat_names.get(cat_key, [])
                    w(["Produkt"] + names)

                    A = self.state.A_cat.get(cat_key, None)
                    b = self.state.b_cat.get(cat_key, None)

                    if A is None or b is None:
                        for i in range(self.state.n_products):
                            w([self.state.product_names[i]] + [""] * m)
                        w(["Dostępność"] + [""] * m)
                        w([])
                        continue

                    for i in range(self.state.n_products):
                        row = [self.state.product_names[i]] + [A[j, i] for j in range(m)]
                        w(row)

                    w(["Dostępność"] + [b[j] for j in range(m)])
                    w([])

                w(["WYNIKI"])
                w(["Rozwiązanie całkowite (metoda Gomory’ego)"])
                w(["Produkt", "Ilość"])
                if self.state.last_x is not None:
                    for i in range(self.state.n_products):
                        w([self.state.product_names[i], int(self.state.last_x[i])])
                else:
                    w(["Brak danych", ""])
                if self.state.last_obj is not None:
                    w(["Wartość celu (ILP)", float(self.state.last_obj)])
                w([])

                w(["Rozwiązanie liniowe (metoda simpleks)"])
                w(["Produkt", "Ilość"])
                if self.state.last_lp_x is not None:
                    for i in range(self.state.n_products):
                        w([self.state.product_names[i], float(self.state.last_lp_x[i])])
                else:
                    w(["Brak danych", ""])
                if self.state.last_lp_obj is not None:
                    w(["Wartość celu (LP)", float(self.state.last_lp_obj)])
                w([])

                if self.state.last_lp_obj is not None and self.state.last_obj is not None:
                    koszt = float(self.state.last_lp_obj) - float(self.state.last_obj)
                    if koszt < 0 and abs(koszt) < 1e-9:
                        koszt = 0.0
                    w(["Koszt całkowitości (LP - ILP)", koszt])
                w([])

                w(["WYKORZYSTANIE ZASOBÓW (dla rozwiązania całkowitego)"])
                w(["Zasób", "Dostępność", "Zużycie", "Wykorzystanie [%]"])
                if self.state.last_usage is not None:
                    _, b_ub, usage, labels = self.state.last_usage
                    rows = []
                    for lab, bi, ui in zip(labels, b_ub, usage):
                        pct = (ui / bi * 100.0) if bi > 0 else 0.0
                        rows.append((pct, lab, bi, ui))
                    rows.sort(reverse=True, key=lambda t: t[0])

                    for pct, lab, bi, ui in rows:
                        w([lab, float(bi), float(ui), round(float(pct), 1)])
                else:
                    w(["Brak danych", "", "", ""])

            messagebox.showinfo("Zapisano", "Zapisano scenariusz.")
        except Exception as e:
            messagebox.showerror("Błąd", f"Nie udało się zapisać CSV.\n{e}")



    def show_usage_plot(self):
        if self.state.last_usage is None:
            messagebox.showinfo("Info", "Brak danych do wykresu.")
            return
        A, b, usage, labels = self.state.last_usage

        fig = plt.figure()
        ax = fig.add_subplot(111)

        idx = np.arange(len(b))
        ax.bar(idx - 0.2, b, width=0.4, label="Dostępność")
        ax.bar(idx + 0.2, usage, width=0.4, label="Zużycie")

        ax.set_xticks(idx)
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.legend()
        ax.set_ylabel("Jednostki zasobu")
        ax.set_title("Dostępność vs zużycie zasobów (ILP)")
        plt.tight_layout()
        plt.show()


# Kontroler
class WizardApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Dobór asortymentu produkcji — ILP (Gomory)")

        self.geometry("900x520")
        self.minsize(820, 480)

        self.state = AppState()
        self.container = ttk.Frame(self)
        self.container.pack(fill="both", expand=True, padx=12, pady=12)

        self.steps = []
        self.current = 0

        self.steps.append(StepProductsCount(self.container, self, self.state))
        self.steps.append(StepProductsAndProfit(self.container, self, self.state))
        self.steps.append(StepConstraintKinds(self.container, self, self.state))
        self.steps.append(StepCategoryMatrix(self.container, self, self.state, "material", "Krok 4/6: Ograniczenia materiałowo-surowcowe"))
        self.steps.append(StepCategoryMatrix(self.container, self, self.state, "infra", "Krok 5/6: Zasoby infrastrukturalne"))
        self.steps.append(StepCategoryMatrix(self.container, self, self.state, "human", "Krok 6/6: Zasoby ludzkie"))
        self.steps.append(StepQuantityBounds(self.container, self, self.state))
        self.results = ResultsFrame(self.container, self, self.state)

        for st in self.steps + [self.results]:
            st.grid(row=0, column=0, sticky="nsew")

        self.go_to_step(0)

    def _skip_if_needed(self, idx: int, direction: int) -> int:
        while 0 <= idx < len(self.steps):
            st = self.steps[idx]
            if isinstance(st, StepCategoryMatrix):
                if self.state.cat_counts.get(st.cat_key, 0) == 0:
                    idx += direction
                    continue
            break
        return idx

    def go_to_step(self, idx: int):
        idx = self._skip_if_needed(idx, 1 if idx >= self.current else -1)
        idx = max(0, min(idx, len(self.steps) - 1))
        self.current = idx
        self.steps[idx].tkraise()
        self.steps[idx].on_show()

    def next_step(self):
        st = self.steps[self.current]
        if not st.validate_and_store():
            return
        nxt = self._skip_if_needed(self.current + 1, 1)
        if nxt < len(self.steps):
            self.go_to_step(nxt)

    def prev_step(self):
        prv = self._skip_if_needed(self.current - 1, -1)
        if prv >= 0:
            self.go_to_step(prv)

    def _build_solver_matrices(self):
        A_list, b_list, labels = [], [], []
        for key in ["material", "infra", "human"]:
            if key in self.state.A_cat:
                A_list.append(self.state.A_cat[key])
                b_list.append(self.state.b_cat[key])
                labels.extend(self.state.cat_names[key])

        if A_list:
            A_ub = np.vstack(A_list)
            b_ub = np.concatenate(b_list)
        else:
            A_ub = np.zeros((0, self.state.n_products), dtype=float)
            b_ub = np.zeros((0,), dtype=float)

        c = np.array(self.state.profits, dtype=float)

        bounds = []
        for i in range(self.state.n_products):
            l = int(self.state.L[i])
            u = None if self.state.U[i] is None else int(self.state.U[i])
            bounds.append((l, u))

        return A_ub, b_ub, c, bounds, labels

    def hard_reset_ui(self):
        for st in self.steps:
            if isinstance(st, StepCategoryMatrix):
                st._built_for = (None, None)

    def solve_and_show_results(self):
        st = self.steps[self.current]
        if not st.validate_and_store():
            return

        try:
            A_ub, b_ub, c, bounds, labels = self._build_solver_matrices()

            lp = linprog(
                c=-c,
                A_ub=A_ub if A_ub.shape[0] else None,
                b_ub=b_ub if b_ub.shape[0] else None,
                bounds=bounds,
                method="simplex",
            )

            if not lp.success:
                messagebox.showerror("Błąd", f"LP niepowodzenie: {lp.message}")
                return

            self.state.last_lp_x = np.array(lp.x, dtype=float)
            self.state.last_lp_obj = float(-lp.fun)

            x_int, obj, hist = gomory_ilp_linprog(
                A_ub if A_ub.shape[0] else np.zeros((0, len(c))),
                b_ub if b_ub.shape[0] else np.zeros((0,)),
                c,
                L=[b[0] for b in bounds],
                U=[b[1] for b in bounds],
                integer_vars=len(c),
                max_cuts=50,
            )

            if x_int is None:
                messagebox.showerror("Błąd", "Nie udało się znaleźć rozwiązania ILP (sprawdź dane).")
                return

            x_int = np.array(x_int, dtype=float)
            usage = (A_ub @ x_int) if A_ub.shape[0] else np.zeros((0,))

            self.state.last_x = x_int.astype(int)
            self.state.last_obj = float(obj)
            self.state.last_usage = (A_ub, b_ub, usage, labels)

            self.results.tkraise()
            self.results.on_show()

        except Exception as e:
            messagebox.showerror("Błąd", f"Wyjątek podczas rozwiązywania:\n{e}")


if __name__ == "__main__":
    app = WizardApp()
    app.mainloop()
