from mpi4py import MPI
import numpy as np
import time

N_GLOBAL = 1000  
T_STEPS = 1000
CX = 0.1
CY = 0.1

def allocate_local_domain(rank, size):
    base = N_GLOBAL // size
    rem = N_GLOBAL % size
    
    local_rows = base + (1 if rank < rem else 0)
    
    global_row_start = rank * base + (rank if rank < rem else rem)
    
    local_with_halo = local_rows + 2

    grid = np.zeros((local_with_halo, N_GLOBAL), dtype=np.float64)
    new_grid = np.zeros_like(grid)

    return grid, new_grid, global_row_start, local_rows

def initialize_problem(grid, global_row_start, local_rows):
    N_THIRD = N_GLOBAL // 3
    N_TWO_THIRDS = 2 * N_GLOBAL // 3
    
    for i_local in range(1, local_rows + 1):
        i_global = global_row_start + i_local - 1
        
        if (N_THIRD < i_global < N_TWO_THIRDS):
            hot_area_start = N_THIRD
            hot_area_end = N_TWO_THIRDS
            
            grid[i_local, hot_area_start:hot_area_end] = 100.0

def apply_boundary_conditions(grid, local_rows, rank, size):
    
    grid[1:local_rows + 1, 0] = 0.0
    grid[1:local_rows + 1, N_GLOBAL - 1] = 0.0

    if rank == 0:
        grid[1, :] = 0.0
        
    if rank == size - 1:
        grid[local_rows, :] = 0.0


def solve_heat_mpi():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    grid, new_grid, global_row_start, local_rows = allocate_local_domain(rank, size)
    initialize_problem(grid, global_row_start, local_rows)
    apply_boundary_conditions(grid, local_rows, rank, size) 

    top_neighbor = rank - 1 if rank > 0 else MPI.PROC_NULL
    bottom_neighbor = rank + 1 if rank < size - 1 else MPI.PROC_NULL
    
    if rank == 0:
        print(f"MPI world size = {size}")

    comm.Barrier()
    start_time = time.time()

    for t in range(T_STEPS):
        
        req_recv_top = comm.Irecv(grid[0, :], source=top_neighbor, tag=101)
        req_recv_bottom = comm.Irecv(grid[local_rows + 1, :], source=bottom_neighbor, tag=100)
        
        req_send_top = comm.Isend(grid[1, :], dest=top_neighbor, tag=100)
        req_send_bottom = comm.Isend(grid[local_rows, :], dest=bottom_neighbor, tag=101)


        inner_start = 2
        inner_end = local_rows
        
        if local_rows >= 3:
            new_grid[inner_start:inner_end, 1:N_GLOBAL - 1] = (
                grid[inner_start:inner_end, 1:N_GLOBAL - 1]
                + CX * (grid[inner_start + 1:inner_end + 1, 1:N_GLOBAL - 1] +
                        grid[inner_start - 1:inner_end - 1, 1:N_GLOBAL - 1] -
                        2.0 * grid[inner_start:inner_end, 1:N_GLOBAL - 1])
                + CY * (grid[inner_start:inner_end, 2:N_GLOBAL] +
                        grid[inner_start:inner_end, 0:N_GLOBAL - 2] -
                        2.0 * grid[inner_start:inner_end, 1:N_GLOBAL - 1])
            )
            
        
        MPI.Request.Waitall([req_recv_top, req_recv_bottom])
    
        if local_rows >= 1:
            i_local = 1
            new_grid[i_local, 1:N_GLOBAL - 1] = (
                grid[i_local, 1:N_GLOBAL - 1]
                + CX * (grid[i_local + 1, 1:N_GLOBAL - 1] +
                        grid[i_local - 1, 1:N_GLOBAL - 1] -  
                        2.0 * grid[i_local, 1:N_GLOBAL - 1])
                + CY * (grid[i_local, 2:N_GLOBAL] +
                        grid[i_local, 0:N_GLOBAL - 2] -
                        2.0 * grid[i_local, 1:N_GLOBAL - 1])
            )
        
        if local_rows >= 1 and local_rows != 1: 
             i_local = local_rows
             new_grid[i_local, 1:N_GLOBAL - 1] = (
                grid[i_local, 1:N_GLOBAL - 1]
                + CX * (grid[i_local + 1, 1:N_GLOBAL - 1] +  
                        grid[i_local - 1, 1:N_GLOBAL - 1] -
                        2.0 * grid[i_local, 1:N_GLOBAL - 1])
                + CY * (grid[i_local, 2:N_GLOBAL] +
                        grid[i_local, 0:N_GLOBAL - 2] -
                        2.0 * grid[i_local, 1:N_GLOBAL - 1])
            )

        grid, new_grid = new_grid, grid
        
        apply_boundary_conditions(grid, local_rows, rank, size)

        MPI.Request.Waitall([req_send_top, req_send_bottom])


    local_max = np.max(grid[1:local_rows + 1, :])
    global_max = comm.allreduce(local_max, op=MPI.MAX)
    
    local_sum = np.sum(grid[1:local_rows + 1, :])
    global_sum = comm.allreduce(local_sum, op=MPI.SUM)

    end_time = time.time()

    if rank == 0:
        print(f"MPI 2D Done. Grid: {N_GLOBAL}x{N_GLOBAL}, Procs: {size}, Time: {end_time - start_time:.6f} s")
        print(f"Max temperature: {global_max:.6f}")
        print(f"Checksum: {global_sum:.12e}")


if __name__ == "__main__":
    solve_heat_mpi()