
// dim3 grid(  (N  + Bc - 1)/Bc, (M  + Br - 1) / Br )
// dim3 block( (Bc + TN - 1)/TN, (Br + TM - 1) / TM )
#define Br 128
#define Bc 128
#define BK 32
#define TM 8
#define TN 8
#define TK 4
#define OFFSET(row,col,ld) ((row) * (ld) + (col))


__global__ void sgemm_tiled_v2(    
    float * __restrict__ A,
    float * __restrict__ B,
    float * __restrict__ C,
    const int M,
    const int K,
    const int N
) {
    int base_row = blockIdx.y * Br;
    int base_col = blockIdx.x * Bc;

    int tr = threadIdx.y;
    int tc = threadIdx.x;

    const int block_r = blockDim.y;
    const int block_c = blockDim.x;
    
    const int CBlockRow = tr * TM;
    const int CBlockCol = tc * TN;

    __shared__ float s_a[Br][BK];
    __shared__ float s_b[BK][Bc];
    
    float r_a[TM][TK] = {0.0f};
    float r_b[TK][TN] = {0.0f};
    float r_c[TM][TN] = {0.0f}; // register
    

    
    for (int block_number  = 0; block_number < (K + BK - 1) / BK; block_number++) {
        
        
        // load block size (Br,BK) from A
        for (int i = tr; i < Br; i += block_r) 
            for (int j = tc; j < BK; j += block_c) {
                int Arow = base_row + i;                            // The row
                int Acol = block_number * BK + j;                   // The column
                bool mask =  (Arow < M) && (Acol < K);              // The mat A mask
                if (mask) { s_a[i][j] = A[OFFSET(Arow, Acol, K)];} else {s_a[i][j] = 0.0f;}
            }
        
        // load block size (BK,Bc) from B
        for (int i = tr; i < BK; i += block_r)
            for (int j = tc; j < Bc; j+= block_c) {
                int Brow  = block_number * BK + i;                  // The row
                int Bcol  = base_col + j;                           // The col
                bool mask = (Brow < K) && (Bcol < N);               // The mat B mask
                if (mask) { s_b[i][j] = B[OFFSET(Brow, Bcol, N)];} else {s_b[i][j] = 0.0f;}
            }
        __syncthreads();
        

        for (int k = 0; k < (BK + TK - 1) / TK; k++) {
            for (int i = 0; i < TM; i++) {
                for (int kk = 0; kk < TK; kk++) {
                    r_a[i][kk] = s_a[CBlockRow + i][kk + k * TK];
                }
            }
            
            
            for (int j = 0; j < TN; j++) {
                for (int kk = 0; kk < TK; kk++) {
                    r_b[kk][j] = s_b[k * TK + kk][CBlockCol + j];
                }
            }
            
            for (int i = 0; i < TM; i++) {
                for (int j =0; j < TN; j++) {
                    for (int kk = 0; kk < TK; kk++) {
                        r_c[i][j] += r_a[i][kk] * r_b[kk][j];
                    }          
                }
            }
        }

        __syncthreads();
    }


    // write back to C
    int row = base_row + CBlockRow;
    int col = base_col + CBlockCol;
    
    for (int i = 0; i < TM; i ++)
        for (int j = 0; j < TN; j++) {
            bool mask = ((row + i) < M) && ((col + j) < N); 
            if (mask) {C[OFFSET(row + i, col + j, N)] += r_c[i][j];}
        }
    __syncthreads();
}



