#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>

#define N_GLOBAL 1000
#define T_STEPS 1000
#define CX 0.1
#define CY 0.1

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (rank == 0)
    printf("MPI world size = %d\n", size);

    int base = N_GLOBAL / size; // число строк на процесс
    int rem = N_GLOBAL % size; // если нечетно, первые rem процессов получат по одной дополнительной строке
    int local_rows = base + (rank < rem ? 1 : 0); 
    int global_row_start = rank * base + (rank < rem ? rank : rem);

    int local_with_ghost = local_rows + 2; // призрачные строки для данных от соседних процессов

    int top_neighbor = (rank == 0) ? MPI_PROC_NULL : rank - 1;
    int bottom_neighbor = (rank == size - 1) ? MPI_PROC_NULL : rank + 1;

    double *u_local_data = (double*)malloc((size_t)local_with_ghost * (size_t)N_GLOBAL * sizeof(double));
    double *u_new_local_data = (double*)malloc((size_t)local_with_ghost * (size_t)N_GLOBAL * sizeof(double));
    if (!u_local_data || !u_new_local_data) {
        fprintf(stderr, "Rank %d: malloc failed\n", rank);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }
    double **u_local = (double**)malloc((size_t)local_with_ghost * sizeof(double*));
    double **u_new_local = (double**)malloc((size_t)local_with_ghost * sizeof(double*));
    if (!u_local || !u_new_local) {
        fprintf(stderr, "Rank %d: malloc failed (ptr arrays)\n", rank);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }
    for (int i = 0; i < local_with_ghost; ++i) {
        u_local[i] = &u_local_data[(size_t)i * N_GLOBAL];
        u_new_local[i] = &u_new_local_data[(size_t)i * N_GLOBAL];
    }

    for (int i = 0; i < local_with_ghost; ++i) {
        for (int j = 0; j < N_GLOBAL; ++j) {
            u_local[i][j] = 0.0;
            u_new_local[i][j] = 0.0;
        }
    }
    for (int local_i = 1; local_i <= local_rows; ++local_i) {
        int global_i = global_row_start + (local_i - 1); 
        for (int j = 0; j < N_GLOBAL; ++j) {
            if (global_i > N_GLOBAL/3 && global_i < 2*N_GLOBAL/3 && // центральный квадрат: 1/3 до 2/3 по каждой оси
                j > N_GLOBAL/3 && j < 2*N_GLOBAL/3) {
                u_local[local_i][j] = 100.0; // 100 градусов
            } else {
                u_local[local_i][j] = 0.0;
            }
            u_new_local[local_i][j] = u_local[local_i][j];
        }
    }

    // по условию Дирихле: температура 0 на границах
    for (int i = 1; i <= local_rows; ++i) {
        u_local[i][0] = 0.0;
        u_local[i][N_GLOBAL-1] = 0.0;
        u_new_local[i][0] = 0.0;
        u_new_local[i][N_GLOBAL-1] = 0.0;
    }

    if (rank == 0) {
        for (int j = 0; j < N_GLOBAL; ++j) {
            u_local[1][j] = 0.0;
            u_new_local[1][j] = 0.0;
        }
    }
    if (rank == size - 1) {
        for (int j = 0; j < N_GLOBAL; ++j) {
            u_local[local_rows][j] = 0.0;
            u_new_local[local_rows][j] = 0.0;
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();

    for (int t = 0; t < T_STEPS; ++t) {
        // обмен с соседними процессами через MPI_Sendrecv
        MPI_Sendrecv(u_local[1], N_GLOBAL, MPI_DOUBLE, top_neighbor, 100,
                     u_local[0], N_GLOBAL, MPI_DOUBLE, top_neighbor, 101,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        MPI_Sendrecv(u_local[local_rows], N_GLOBAL, MPI_DOUBLE, bottom_neighbor, 101,
                     u_local[local_rows+1], N_GLOBAL, MPI_DOUBLE, bottom_neighbor, 100,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        for (int i = 1; i <= local_rows; ++i) {
            for (int j = 1; j < N_GLOBAL - 1; ++j) {
                u_new_local[i][j] = u_local[i][j]
                    + CX * (u_local[i+1][j] + u_local[i-1][j] - 2.0 * u_local[i][j])
                    + CY * (u_local[i][j+1] + u_local[i][j-1] - 2.0 * u_local[i][j]);
            }
        }

        // смена указателей
        {
            double *tmp_data = u_local_data;
            u_local_data = u_new_local_data;
            u_new_local_data = tmp_data;

            double **tmp_ptrs = u_local;
            u_local = u_new_local;
            u_new_local = tmp_ptrs;
        }

        for (int i = 1; i <= local_rows; ++i) {
            u_local[i][0] = 0.0;
            u_local[i][N_GLOBAL-1] = 0.0;
        }
        if (rank == 0) {
            for (int j = 0; j < N_GLOBAL; ++j) u_local[1][j] = 0.0;
        }
        if (rank == size - 1) {
            for (int j = 0; j < N_GLOBAL; ++j) u_local[local_rows][j] = 0.0;
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t1 = MPI_Wtime();

    double local_max = 0.0;
    for (int i = 1; i <= local_rows; ++i) {
        for (int j = 0; j < N_GLOBAL; ++j) {
            if (u_local[i][j] > local_max) local_max = u_local[i][j];
        }
    }
    double global_max = 0.0;
    // сбор результата
    MPI_Reduce(&local_max, &global_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("MPI 2D Done. Grid: %dx%d, Procs: %d, Time: %f s\n",
               N_GLOBAL, N_GLOBAL, size, t1 - t0);
        printf("Max temperature: %f\n", global_max);
    }

    free(u_local);
    free(u_new_local);
    free(u_local_data);
    free(u_new_local_data);

    MPI_Finalize();
    return 0;
}