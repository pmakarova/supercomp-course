#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

#define N_GLOBAL 1000
#define T_STEPS 1000
#define CX 0.1
#define CY 0.1

double** allocate_grid() {
    double **grid = (double**)malloc(N_GLOBAL * sizeof(double*));
    double *data = (double*)malloc(N_GLOBAL * N_GLOBAL * sizeof(double));
    if (!grid || !data) return NULL;
    for (int i = 0; i < N_GLOBAL; i++) {
        grid[i] = &data[i * N_GLOBAL];
    }
    return grid;
}

void free_grid(double **grid) {
    if (grid) {
        if (grid[0]) free(grid[0]); 
        free(grid);
    }
}

int main(int argc, char *argv[]) {
    double **u, **u_new;
    double start_time, end_time, max_temp = 0.0;
    int num_threads = omp_get_max_threads();
    
    if (argc > 1) {
        num_threads = atoi(argv[1]);
        omp_set_num_threads(num_threads);
    }

    u = allocate_grid();
    u_new = allocate_grid();
    
    if (!u || !u_new) {
        fprintf(stderr, "Memory allocation failed.\n");
        return EXIT_FAILURE;
    }

    start_time = omp_get_wtime();

    #pragma omp parallel
    {
        int i, j, step;
        int n_threads = omp_get_num_threads();
        int thread_id = omp_get_thread_num();
        
        int chunk = N_GLOBAL / n_threads;
        int remainder = N_GLOBAL % n_threads;
        
        int start_row = thread_id * chunk + (thread_id < remainder ? thread_id : remainder);
        int end_row = start_row + chunk + (thread_id < remainder ? 1 : 0);

        for (i = start_row; i < end_row; i++) {
            for (j = 0; j < N_GLOBAL; j++) {
                if (i > N_GLOBAL/3 && i < 2*N_GLOBAL/3 && 
                    j > N_GLOBAL/3 && j < 2*N_GLOBAL/3) {
                    u[i][j] = 100.0;
                } else {
                    u[i][j] = 0.0;
                }
                u_new[i][j] = 0.0; 
            }
        }
        
        double **u_local = u;
        double **u_new_local = u_new;
        
        int calc_start = (start_row == 0) ? 1 : start_row;
        int calc_end = (end_row == N_GLOBAL) ? N_GLOBAL - 1 : end_row;

        #pragma omp barrier

        for (step = 0; step < T_STEPS; step++) {
            
            for (i = calc_start; i < calc_end; i++) {
                double *p_u = u_local[i];
                double *p_u_up = u_local[i-1];
                double *p_u_down = u_local[i+1];
                double *p_new = u_new_local[i];
                
                #pragma omp simd
                for (j = 1; j < N_GLOBAL - 1; j++) {
                    p_new[j] = p_u[j] 
                             + CX * (p_u_down[j] + p_u_up[j] - 2.0 * p_u[j])
                             + CY * (p_u[j+1] + p_u[j-1] - 2.0 * p_u[j]);
                }
            }
            
            for (i = start_row; i < end_row; i++) {
                u_new_local[i][0] = 0.0;
                u_new_local[i][N_GLOBAL-1] = 0.0;
            }
            
            if (thread_id == 0) {
                 for (j = 0; j < N_GLOBAL; j++) u_new_local[0][j] = 0.0;
            }
            if (thread_id == n_threads - 1) { 
                 for (j = 0; j < N_GLOBAL; j++) u_new_local[N_GLOBAL-1][j] = 0.0;
            }

            #pragma omp barrier

            double **temp = u_local;
            u_local = u_new_local;
            u_new_local = temp;
        }
    }

    end_time = omp_get_wtime();

    #pragma omp parallel for reduction(max:max_temp) collapse(2)
    for (int i = 0; i < N_GLOBAL; i++) {
        for (int j = 0; j < N_GLOBAL; j++) {
            if (u[i][j] > max_temp) max_temp = u[i][j];
        }
    }

    printf("OpenMP (%d threads): %.3f sec\n", num_threads, end_time - start_time);
    printf("Max temperature: %f\n", max_temp);

    free_grid(u);
    free_grid(u_new);
    return 0;
}