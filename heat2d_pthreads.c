#include <stdio.h>
#include <stdlib.h>
#include <pthread.h>
#include <time.h>
#include <math.h>

#define N_GLOBAL 1000 
#define T_STEPS 1000  
#define CX 0.1
#define CY 0.1

#define GET_TIME(ts) clock_gettime(CLOCK_MONOTONIC, &ts)
#define TIME_DIFF(start, end) (((end).tv_sec - (start).tv_sec) + ((end).tv_nsec - (start).tv_nsec) * 1e-9)

typedef struct {
    double *u;
    double *u_new;
    int start_row, end_row;
    pthread_barrier_t *barrier;
    int n_global;
} ThreadData;

#define INDEX(i, j, N) ((i) * (N) + (j))

double** allocate_grid(int N) {
    double *data = (double*)malloc(N * N * sizeof(double));
    if (!data) return NULL;
    
    double **grid = (double**)malloc(N * sizeof(double*));
    if (!grid) { free(data); return NULL; }
    
    for (int i = 0; i < N; i++) {
        grid[i] = &data[i * N];
    }
    return grid;
}

void free_grid(double **grid) {
    if (grid) {
        if (grid[0]) free(grid[0]); 
        free(grid); 
    }
}

void* solve_slice_2d(void *arg) {
    ThreadData *data = (ThreadData*)arg;
    int N = data->n_global;
    
    double *u_curr_data = data->u;
    double *u_next_data = data->u_new;
    

    for (int i = data->start_row; i < data->end_row; i++) {
        for (int j = 0; j < N; j++) {
            int idx = INDEX(i, j, N);
            if (i > N/3 && i < 2*N/3 && j > N/3 && j < 2*N/3) {
                u_curr_data[idx] = 100.0;
            } else {
                u_curr_data[idx] = 0.0;
            }
            u_next_data[idx] = u_curr_data[idx];
        }
    }
    
    pthread_barrier_wait(data->barrier); 
    
    int calc_start = (data->start_row == 0) ? 1 : data->start_row;
    int calc_end = (data->end_row == N) ? N - 1 : data->end_row;

    for (int step = 0; step < T_STEPS; step++) {
        
        for (int i = calc_start; i < calc_end; i++) {
            
            for (int j = 1; j < N - 1; j++) {
                int idx = INDEX(i, j, N);
                
                double d2y = u_curr_data[INDEX(i, j+1, N)] + u_curr_data[INDEX(i, j-1, N)] - 2.0 * u_curr_data[idx];
                
                double d2x = u_curr_data[INDEX(i+1, j, N)] + u_curr_data[INDEX(i-1, j, N)] - 2.0 * u_curr_data[idx];
                
                u_next_data[idx] = u_curr_data[idx] + CX * d2x + CY * d2y;
            }
            
            u_next_data[INDEX(i, 0, N)] = 0.0;
            u_next_data[INDEX(i, N-1, N)] = 0.0;
        }
        
        if (data->start_row == 0) {
            for (int j = 0; j < N; j++) u_next_data[INDEX(0, j, N)] = 0.0;
        }
        if (data->end_row == N) { 
            for (int j = 0; j < N; j++) u_next_data[INDEX(N-1, j, N)] = 0.0;
        }

        pthread_barrier_wait(data->barrier);
        
        double *temp_ptr = u_curr_data;
        u_curr_data = u_next_data;
        u_next_data = temp_ptr;
    }
    
    data->u = u_curr_data;
    data->u_new = u_next_data;

    return NULL;
}

int main(int argc, char *argv[]) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <num_threads>\n", argv[0]);
        return 1;
    }
    int num_threads = atoi(argv[1]);
    
    double **grid1_wrapper = allocate_grid(N_GLOBAL);
    double **grid2_wrapper = allocate_grid(N_GLOBAL); 

    double *grid1_data = grid1_wrapper[0];
    double *grid2_data = grid2_wrapper[0];
    
    if (!grid1_wrapper || !grid2_wrapper) {
        fprintf(stderr, "Memory allocation failed.\n");
        return EXIT_FAILURE;
    }
    
    pthread_t threads[num_threads];
    ThreadData data[num_threads];
    pthread_barrier_t barrier;
    pthread_barrier_init(&barrier, NULL, num_threads);
    
    int chunk = N_GLOBAL / num_threads;
    int remainder = N_GLOBAL % num_threads;
    
    struct timespec start, end;
    GET_TIME(start); 
    
    for (int t = 0; t < num_threads; t++) {
        int start_row = t * chunk + (t < remainder ? t : remainder);
        int end_row = start_row + chunk + (t < remainder ? 1 : 0);
        
        data[t].u = grid1_data; 
        data[t].u_new = grid2_data; 
        data[t].barrier = &barrier;
        data[t].start_row = start_row;
        data[t].end_row = end_row;
        data[t].n_global = N_GLOBAL;
        
        pthread_create(&threads[t], NULL, solve_slice_2d, &data[t]);
    }
    
    for (int t = 0; t < num_threads; t++) pthread_join(threads[t], NULL);
    
    GET_TIME(end);
    
    double *result_data = (T_STEPS % 2 == 0) ? grid1_data : grid2_data;
    
    double max_temp = 0.0;
    for (int i = 0; i < N_GLOBAL * N_GLOBAL; i++) {
        if (result_data[i] > max_temp) max_temp = result_data[i];
    }

    printf("Pthreads 2D (%d threads): %.3f sec\n", num_threads, TIME_DIFF(start, end));
    printf("Max temperature: %f\n", max_temp);

    pthread_barrier_destroy(&barrier);
    free_grid(grid1_wrapper); 
    free_grid(grid2_wrapper);
    return 0;
}