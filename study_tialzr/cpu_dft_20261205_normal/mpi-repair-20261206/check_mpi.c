#include <mpi.h>
#include <stdio.h>

int main(int argc, char **argv) {
    int rank, world_size, local_size;
    MPI_Comm local;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local);
    MPI_Comm_size(local, &local_size);
    if (rank == 0)
        printf("MPI world=%d local=%d\n", world_size, local_size);
    MPI_Comm_free(&local);
    MPI_Finalize();
    return (world_size == 16 && local_size == 16) ? 0 : 1;
}
