import numpy as np
import pandas as pd
from tabulate import tabulate
import warnings
warnings.filterwarnings('ignore')

def f1(x, y): return x**2 + x*y - 10
def f2(x, y): return y + 3*x*y**2 - 57

def df1_dx(x, y): return 2*x + y
def df1_dy(x, y): return x
def df2_dx(x, y): return 3*y**2
def df2_dy(x, y): return 1 + 6*x*y

def g1A(x, y):
    if abs(y) < 1e-12: raise ValueError("Pembagi y mendekati nol")
    return (10 - x**2) / y

def g1B(x, y):
    value = 10 - x*y
    if value < 0: raise ValueError("Nilai dalam akar negatif (g1B)")
    return np.sqrt(value)

def g2A(x, y): return 57 - 3*x*y**2

def g2B(x, y):
    if abs(x) < 1e-12: raise ValueError("Pembagi x mendekati nol (g2B)")
    value = (57 - y) / (3*x)
    if value < 0: raise ValueError("Nilai dalam akar negatif (g2B)")
    return np.sqrt(value)

def metode_jacobi(x0, y0, epsilon, g1_func, g2_func, func_name, max_iter=1000):
    print(f"\nJACOBI ({func_name}) — x0={x0}, y0={y0}, eps={epsilon}")
    iterations = []
    x, y = x0, y0
    for i in range(max_iter):
        try:
            x_new = g1_func(x, y)
            y_new = g2_func(x, y)
            error = max(abs(x_new - x), abs(y_new - y))
            iterations.append((i+1, x_new, y_new, f1(x_new,y_new), f2(x_new,y_new), error))
            if error < epsilon:
                print(f"KONVERGEN pada iterasi {i+1}: x={x_new:.10f}, y={y_new:.10f}")
                return True, iterations, x_new, y_new
            x, y = x_new, y_new
        except Exception as e:
            print(f"ERROR pada iterasi {i+1}: {e}")
            return False, iterations, None, None
    return False, iterations, None, None

def metode_seidel(x0, y0, epsilon, g1_func, g2_func, func_name, max_iter=1000):
    print(f"\nGAUSS-SEIDEL ({func_name}) — x0={x0}, y0={y0}, eps={epsilon}")
    iterations = []
    x, y = x0, y0
    for i in range(max_iter):
        try:
            x_new = g1_func(x, y)
            y_new = g2_func(x_new, y)
            error = max(abs(x_new - x), abs(y_new - y))
            iterations.append((i+1, x_new, y_new, f1(x_new,y_new), f2(x_new,y_new), error))
            if error < epsilon:
                print(f"KONVERGEN pada iterasi {i+1}: x={x_new:.10f}, y={y_new:.10f}")
                return True, iterations, x_new, y_new
            x, y = x_new, y_new
        except Exception as e:
            print(f"ERROR pada iterasi {i+1}: {e}")
            return False, iterations, None, None
    return False, iterations, None, None

def metode_newton_raphson(x0, y0, epsilon, max_iter=1000):
    print(f"\nNEWTON-RAPHSON — x0={x0}, y0={y0}, eps={epsilon}")
    iterations = []
    x, y = x0, y0
    for i in range(max_iter):
        J11, J12 = df1_dx(x, y), df1_dy(x, y)
        J21, J22 = df2_dx(x, y), df2_dy(x, y)
        det = J11 * J22 - J12 * J21
        if abs(det) < 1e-12: return False, iterations, None, None
        F1, F2 = f1(x, y), f2(x, y)
        dx = (J22 * F1 - J12 * F2) / det
        dy = (J11 * F2 - J21 * F1) / det
        x_new, y_new = x - dx, y - dy
        error = max(abs(dx), abs(dy))
        iterations.append((i+1, x_new, y_new, f1(x_new,y_new), f2(x_new,y_new), error))
        if error < epsilon:
            print(f"KONVERGEN pada iterasi {i+1}: x={x_new:.12f}, y={y_new:.12f}")
            return True, iterations, x_new, y_new
        x, y = x_new, y_new
    return False, iterations, None, None

def metode_secant(x0, y0, epsilon, max_iter=1000):
    print(f"\nSECANT — x0={x0}, y0={y0}, eps={epsilon}")
    iterations = []
    x_prev, y_prev = x0, y0
    x, y = x0 + 0.01, y0 + 0.01
    for i in range(max_iter):
        f1_curr, f2_curr = f1(x, y), f2(x, y)
        f1_prev, f2_prev = f1(x_prev, y_prev), f2(x_prev, y_prev)
        dx, dy = x - x_prev, y - y_prev
        if abs(dx) < 1e-12 or abs(dy) < 1e-12: return False, iterations, None, None
        df1_dx_approx = (f1_curr - f1_prev) / dx
        df2_dy_approx = (f2_curr - f2_prev) / dy
        x_new = x - f1_curr / df1_dx_approx
        y_new = y - f2_curr / df2_dy_approx
        error = max(abs(x_new - x), abs(y_new - y))
        iterations.append((i+1, x_new, y_new, f1(x_new,y_new), f2(x_new,y_new), error))
        if error < epsilon:
            print(f"KONVERGEN pada iterasi {i+1}: x={x_new:.10f}, y={y_new:.10f}")
            return True, iterations, x_new, y_new
        x_prev, y_prev = x, y
        x, y = x_new, y_new
    return False, iterations, None, None

def print_iterations_table(iters, last_n=5):
    if not iters:
        print("(tidak ada iterasi)")
        return
    df = pd.DataFrame(iters, columns=['Iterasi','x','y','f1(x,y)','f2(x,y)','Error'])
    print(tabulate(df.tail(last_n), headers='keys', tablefmt='grid', floatfmt='.10f', showindex=False))

def main():
    NIM = 15
    NIMx = NIM % 4
    print(f"NIM = {NIM}, NIMx = {NIMx}\n")

    combos = {
        0: (g1A, g2A, "g1A + g2A"),
        1: (g1A, g2B, "g1A + g2B"),
        2: (g1B, g2A, "g1B + g2A"),
        3: (g1B, g2B, "g1B + g2B")
    }
    g1_func, g2_func, combo_name = combos[NIMx]
    print("Kombinasi fungsi iterasi terpilih:", combo_name)

    x0, y0, epsilon = 1.5, 3.5, 1e-6
    results = {}

    success, iters, x_sol, y_sol = metode_jacobi(x0, y0, epsilon, g1_func, g2_func, combo_name)
    print_iterations_table(iters, last_n=5)
    results['Jacobi'] = (success, len(iters), x_sol, y_sol)

    success, iters, x_sol, y_sol = metode_seidel(x0, y0, epsilon, g1_func, g2_func, combo_name)
    print_iterations_table(iters, last_n=5)
    results['Seidel'] = (success, len(iters), x_sol, y_sol)

    success, iters, x_sol, y_sol = metode_newton_raphson(x0, y0, epsilon)
    print_iterations_table(iters, last_n=5)
    results['Newton-Raphson'] = (success, len(iters), x_sol, y_sol)

    success, iters, x_sol, y_sol = metode_secant(x0, y0, epsilon)
    print_iterations_table(iters, last_n=5)
    results['Secant'] = (success, len(iters), x_sol, y_sol)

    summary = []
    for method, data in results.items():
        success, niter, x_sol, y_sol = data
        if success:
            summary.append({
                'Metode': method,
                'Status': 'Konvergen',
                'Iterasi': niter,
                'x': f"{x_sol:.10f}",
                'y': f"{y_sol:.10f}",
                'Error f1': f"{f1(x_sol,y_sol):.2e}",
                'Error f2': f"{f2(x_sol,y_sol):.2e}"
            })
        else:
            summary.append({
                'Metode': method,
                'Status': 'Divergen/Error',
                'Iterasi': niter if niter>0 else '-',
                'x': '-','y':'-','Error f1':'-','Error f2':'-'
            })
    print("\nRINGKASAN:")
    print(tabulate(pd.DataFrame(summary), headers='keys', tablefmt='grid', showindex=False))
    print("\nSolusi eksak yang diketahui: x=2, y=3")

if __name__ == "__main__":
    main()