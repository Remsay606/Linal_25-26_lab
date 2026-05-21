import sympy as sp
import sys

def analyze_and_solve_jordan(A):
    """Основная логика с расширенным выводом анализа."""
    n = A.shape[0]
    print("\nВведенная матрица A:")
    # Печать в стиле списков, как ты просил
    for i in range(n):
        print(list(A.row(i)))

    char_poly = A.charpoly()
    eigen_roots = char_poly.all_roots()
    unique_lambdas = sorted(list(set(eigen_roots)), key=lambda x: sp.re(x))

    print("\n--- Анализ ---")
    full_basis = []
    jordan_blocks = []

    for lam in unique_lambdas:
        mult = eigen_roots.count(lam)
        
        kernels = []
        k = 1
        prev_dim = 0
        
        # Сначала соберем информацию о ядрах для вывода
        while True:
            M_k = (A - lam * sp.eye(n))**k
            curr_ker = M_k.nullspace()
            curr_dim = len(curr_ker)
            
            if k == 1:
                print(f"Собственные значения: λ = {lam} (кратность {mult})")
                print(f"Размерность Ker(A - {lam}I): {curr_dim}  => (Значит, будет {curr_dim} жордановы клетки)")
            else:
                print(f"Размерность Ker(A - {lam}I)^{k}: {curr_dim}", end="")
                if curr_dim == mult:
                    print(" => (Все векторы найдены)")
                else:
                    print("")

            kernels.append(curr_ker)
            if curr_dim == mult or curr_dim == prev_dim:
                break
            prev_dim = curr_dim
            k += 1

        # Построение цепочек
        nullities = [len(ker) for ker in kernels]
        diffs = [nullities[0]] + [nullities[i] - nullities[i-1] for i in range(1, len(nullities))]
        counts = [diffs[i] - (diffs[i+1] if i+1 < len(diffs) else 0) for i in range(len(diffs))]

        for size_idx, count in enumerate(counts):
            k_size = size_idx + 1
            for _ in range(count):
                M_k = (A - lam * sp.eye(n))**k_size
                M_prev = (A - lam * sp.eye(n))**(k_size - 1)
                basis_k = M_k.nullspace()
                
                v = None
                # Ищем вектор в Ker(M^k) \ Ker(M^{k-1})
                for b_vec in basis_k:
                    if k_size == 1 or M_prev * b_vec != sp.Matrix.zeros(n, 1):
                        v = b_vec
                        break
                
                chain = []
                curr_v = v
                for i in range(k_size):
                    chain.append(curr_v)
                    curr_v = (A - lam * sp.eye(n)) * curr_v
                full_basis.extend(reversed(chain))
                jordan_blocks.append((lam, k_size))

    # Формирование итоговых матриц
    P = sp.Matrix.hstack(*full_basis)
    J = sp.diag(*[sp.jordan_cell(l, s) for l, s in jordan_blocks])

    print("\n--- Результат ---")
    print("Матрица перехода P:")
    for i in range(n):
        print(list(P.row(i)))

    print("\nЖорданова форма J:")
    for i in range(n):
        print(list(J.row(i)))

    # Проверка
    try:
        check = (P * J * P.inv()) == A
        status = "✅ ИСТИНА" if check else "❌ ЛОЖЬ"
    except:
        status = "❌ ОШИБКА ПРИ ИНВЕРТИРОВАНИИ P"
        
    print(f"\nПроверка (P * J * inv(P) == A): {status}")

if __name__ == "__main__":
    print("=== Программа вычисления ЖНФ (Символьные вычисления) ===")
    print("Для выхода введите размерность 0")
    
    while True:
        print("\n" + "="*40)
        try:
            line = input("Введите размер квадратной матрицы (n): ").strip()
            if not line: continue
            n = int(line)
            
            if n == 0:
                print("Завершение работы. Удачи в ИТМО!")
                break
            
            if n < 0:
                print("Размерность не может быть отрицательной.")
                continue

            print(f"Введите элементы матрицы по строкам (через пробел):")
            rows = []
            for i in range(n):
                row_input = input(f"Строка {i+1}: ").split()
                if len(row_input) != n:
                    raise ValueError(f"Нужно {n} элементов, а введено {len(row_input)}")
                row_data = [sp.S(x) for x in row_input]
                rows.append(row_data)
            
            A = sp.Matrix(rows)
            analyze_and_solve_jordan(A)
            
        except ValueError as e:
            print(f"Ошибка ввода: {e}")
        except Exception as e:
            print(f"Произошла ошибка: {e}")
