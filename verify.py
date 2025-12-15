import numpy as np
import time

N = 1000           
T_STEPS = 1000    
CX = 0.1          
CY = 0.1         

def init_grid(n):

    u = np.zeros((n, n), dtype=np.float64)
    
    start = n // 3
    end = 2 * n // 3
    
    u[start + 1 : end, start + 1 : end] = 100.0
    
    return u

def solve_heat_reference():
    print(f"Reference Python Start: Grid {N}x{N}, Steps {T_STEPS}")
    
    u = init_grid(N)
    
    t0 = time.time()
    
    for t in range(T_STEPS):

        u_top    = u[0:-2, 1:-1] # i-1
        u_bottom = u[2:  , 1:-1] # i+1
        u_left   = u[1:-1, 0:-2] # j-1
        u_right  = u[1:-1, 2:  ] # j+1
        u_center = u[1:-1, 1:-1] # i, j
        

        delta = (CX * (u_bottom + u_top - 2.0 * u_center) +
                 CY * (u_right + u_left - 2.0 * u_center))
        
        u[1:-1, 1:-1] += delta
        
        # Граничные условия (Dirichlet = 0.0)
        # В данном случае они и так остаются 0.0, но для строгости:
        # u[0, :] = 0.0; u[-1, :] = 0.0; u[:, 0] = 0.0; u[:, -1] = 0.0

    t1 = time.time()
    
    global_max = np.max(u)
    global_sum = np.sum(u)
    
    print(f"Reference Done using NumPy.")
    print(f"Time: {t1 - t0:.4f} s")
    print("-" * 30)
    print(f"Max temperature: {global_max:.6f}")
    print(f"Checksum (Sum):  {global_sum:.12e}")
    print("-" * 30)
    
    return u

if __name__ == "__main__":
    solve_heat_reference()