import numpy as np
import tkinter as tk
from tkinter import ttk, scrolledtext
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure


class GaussMethodGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Метод Гаусса для решения систем линейных уравнений")
        self.root.geometry("1200x800")

        # Создание вкладок
        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill='both', expand=True, padx=10, pady=10)

        # Вкладка с параметрами
        self.setup_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.setup_tab, text="Параметры")

        # Вкладка с результатами
        self.results_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.results_tab, text="Результаты расчёта")

        # Вкладка с графиками
        self.plots_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.plots_tab, text="Графики и анализ")

        self.setup_ui()

    def setup_ui(self):
        # === ВКЛАДКА ПАРАМЕТРОВ ===
        frame_params = ttk.LabelFrame(self.setup_tab, text="Параметры задачи", padding=10)
        frame_params.pack(fill='both', expand=True, padx=10, pady=10)

        # Размерность системы
        ttk.Label(frame_params, text="Размерность n:", font=('Arial', 12)).grid(row=0, column=0, sticky='w', pady=5)
        self.n_var = tk.IntVar(value=4)
        ttk.Spinbox(frame_params, from_=2, to=10, textvariable=self.n_var, width=10, font=('Arial', 12)).grid(row=0,
                                                                                                              column=1,
                                                                                                              pady=5)

        # Выбор главного элемента
        self.pivot_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(frame_params, text="Использовать выбор главного элемента",
                        variable=self.pivot_var, style='TCheckbutton').grid(row=1, column=0, columnspan=2, sticky='w',
                                                                            pady=10)

        # Кнопка решения
        ttk.Button(frame_params, text="Решить систему", command=self.solve_system,
                   style='Accent.TButton').grid(row=2, column=0, columnspan=2, pady=20)

        # Описание задачи
        desc_frame = ttk.LabelFrame(self.setup_tab, text="Описание задачи", padding=10)
        desc_frame.pack(fill='both', expand=True, padx=10, pady=10)

        desc_text = """
Решается система линейных уравнений Ax = f

Матрица Гильберта A:
    aᵢⱼ = 1/(i+j-1), где i,j = 1..n

Вектор свободных членов:
    fᵢ = n/i²

Число обусловленности:
    Cond(A) = ||A|| · ||A⁻¹||

Большое число обусловленности означает плохую обусловленность матрицы.
        """
        ttk.Label(desc_frame, text=desc_text, justify='left', font=('Arial', 10)).pack(anchor='w')

    def create_hilbert_matrix(self, n):
        """Создание матрицы Гильберта"""
        H = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                H[i, j] = 1.0 / (i + j + 1)
        return H

    def gauss_method(self, A, b, pivot=False):
        """Метод Гаусса с записью шагов"""
        n = len(b)
        Ab = np.hstack([A.astype(float), b.reshape(-1, 1).astype(float)])

        steps = []
        steps.append(("Исходная расширенная матрица [A|b]:", Ab.copy()))

        # Прямой ход
        for k in range(n):
            if pivot:
                max_row = k
                for i in range(k + 1, n):
                    if abs(Ab[i, k]) > abs(Ab[max_row, k]):
                        max_row = i

                if max_row != k:
                    Ab[[k, max_row]] = Ab[[max_row, k]]
                    steps.append((f"Перестановка строк {k} и {max_row}:", Ab.copy()))

            if abs(Ab[k, k]) < 1e-10:
                raise ValueError(f"Нулевой диагональный элемент на шаге {k}")

            for i in range(k + 1, n):
                factor = Ab[i, k] / Ab[k, k]
                Ab[i, k:] = Ab[i, k:] - factor * Ab[k, k:]

            steps.append((f"После шага {k + 1} прямого хода:", Ab.copy()))

        # Обратный ход
        x = np.zeros(n)
        for i in range(n - 1, -1, -1):
            x[i] = (Ab[i, -1] - np.dot(Ab[i, i + 1:n], x[i + 1:n])) / Ab[i, i]

        return x, steps

    def solve_system(self):
        n = self.n_var.get()
        pivot = self.pivot_var.get()

        # Создание матрицы Гильберта и вектора правых частей
        A = self.create_hilbert_matrix(n)
        f = np.array([n / (i ** 2) for i in range(1, n + 1)])

        # Решение системы
        try:
            x, steps = self.gauss_method(A.copy(), f.copy(), pivot=pivot)

            # Вычисление числа обусловленности
            cond_number = np.linalg.cond(A)

            # Проверка решения
            residual = np.dot(A, x) - f
            norm_residual = np.linalg.norm(residual)

            # Отображение результатов
            self.display_results(A, f, x, steps, cond_number, residual, norm_residual, pivot)
            self.display_plots(A, f, x, cond_number, n)

            self.notebook.select(1)  # Переключение на вкладку результатов

        except Exception as e:
            tk.messagebox.showerror("Ошибка", str(e))

    def display_results(self, A, f, x, steps, cond_number, residual, norm_residual, pivot):
        # Очистка предыдущих результатов
        for widget in self.results_tab.winfo_children():
            widget.destroy()

        # Создание прокручиваемого текстового поля
        text_frame = ttk.Frame(self.results_tab)
        text_frame.pack(fill='both', expand=True, padx=10, pady=10)

        text_widget = scrolledtext.ScrolledText(text_frame, wrap=tk.WORD, font=('Courier', 10))
        text_widget.pack(fill='both', expand=True)

        # Формирование текста результатов
        output = f"{'=' * 80}\n"
        output += f"РЕЗУЛЬТАТЫ РЕШЕНИЯ СИСТЕМЫ (n={len(f)})\n"
        output += f"{'=' * 80}\n\n"

        output += f"Метод: {'С выбором главного элемента' if pivot else 'Без выбора главного элемента'}\n\n"

        output += "Матрица Гильберта A:\n"
        output += np.array2string(A, precision=6, suppress_small=True, separator=', ') + "\n\n"

        output += "Вектор правых частей f (fᵢ = n/i²):\n"
        output += np.array2string(f, precision=6, suppress_small=True, separator=', ') + "\n\n"

        output += f"Число обусловленности: Cond(A) = {cond_number:.4e}\n"
        output += f"{'ПЛОХО ОБУСЛОВЛЕНА!' if cond_number > 1000 else 'Хорошо обусловлена'}\n\n"

        output += f"\n{'=' * 80}\n"
        output += "ХОД РЕШЕНИЯ\n"
        output += f"{'=' * 80}\n\n"

        for step_desc, matrix in steps:
            output += f"{step_desc}\n"
            output += np.array2string(matrix, precision=6, suppress_small=True, separator=', ') + "\n\n"

        output += f"\n{'=' * 80}\n"
        output += "РЕШЕНИЕ\n"
        output += f"{'=' * 80}\n\n"

        output += "Вектор решения x:\n"
        for i, xi in enumerate(x):
            output += f"x[{i}] = {xi:15.10f}\n"

        output += f"\n\nПроверка решения:\n"
        output += "Невязка (Ax - f):\n"
        output += np.array2string(residual, precision=10, suppress_small=True, separator=', ') + "\n\n"
        output += f"Норма невязки: ||Ax - f|| = {norm_residual:.4e}\n"

        text_widget.insert('1.0', output)
        text_widget.config(state='disabled')

    def display_plots(self, A, f, x, cond_number, n):
        # Очистка предыдущих графиков
        for widget in self.plots_tab.winfo_children():
            widget.destroy()

        # Создание фигуры с подграфиками
        fig = Figure(figsize=(12, 8))

        # График 1: Матрица Гильберта (тепловая карта)
        ax1 = fig.add_subplot(2, 2, 1)
        im1 = ax1.imshow(A, cmap='YlOrRd', aspect='auto')
        ax1.set_title('Матрица Гильберта A', fontsize=12, fontweight='bold')
        ax1.set_xlabel('j')
        ax1.set_ylabel('i')
        fig.colorbar(im1, ax=ax1)

        # График 2: Вектор решения
        ax2 = fig.add_subplot(2, 2, 2)
        ax2.bar(range(len(x)), x, color='steelblue', edgecolor='black')
        ax2.set_title('Вектор решения x', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Индекс i')
        ax2.set_ylabel('x[i]')
        ax2.grid(True, alpha=0.3)

        # График 3: Число обусловленности от размерности
        ax3 = fig.add_subplot(2, 2, 3)
        sizes = range(2, min(n + 3, 12))
        conds = []
        for size in sizes:
            H = self.create_hilbert_matrix(size)
            conds.append(np.linalg.cond(H))

        ax3.semilogy(sizes, conds, 'o-', color='darkred', linewidth=2, markersize=8)
        ax3.semilogy(n, cond_number, 'go', markersize=15, label=f'n={n}')
        ax3.set_title('Число обусловленности от размерности', fontsize=12, fontweight='bold')
        ax3.set_xlabel('Размерность n')
        ax3.set_ylabel('Cond(A)')
        ax3.grid(True, alpha=0.3)
        ax3.legend()

        # График 4: Сравнение f и Ax
        ax4 = fig.add_subplot(2, 2, 4)
        indices = range(len(f))
        Ax = np.dot(A, x)

        ax4.plot(indices, f, 'o-', label='f (правая часть)', linewidth=2, markersize=8)
        ax4.plot(indices, Ax, 's--', label='Ax (вычисленное)', linewidth=2, markersize=8)
        ax4.set_title('Проверка решения: f vs Ax', fontsize=12, fontweight='bold')
        ax4.set_xlabel('Индекс i')
        ax4.set_ylabel('Значение')
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        fig.tight_layout()

        # Встраивание графиков в окно
        canvas = FigureCanvasTkAgg(fig, master=self.plots_tab)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='both', expand=True)


# Создание и запуск приложения
if __name__ == "__main__":
    root = tk.Tk()
    app = GaussMethodGUI(root)
    root.mainloop()