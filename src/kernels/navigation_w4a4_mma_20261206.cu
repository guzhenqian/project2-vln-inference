using uint32_t = unsigned int;
using int8_t = signed char;
using half_bits = unsigned short;

__device__ __forceinline__ float fp32_from_half(half_bits bits) {
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
    return value;
}

__device__ __forceinline__ half_bits half_from_fp32(float value) {
    half_bits bits;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(value));
    return bits;
}

// Warp fragment positions follow PTX ISA "Matrix Fragments for mma.m16n8k64".
// Two exact dot products cover one asymmetric-weight / symmetric-activation K128 group.
__device__ __forceinline__ void dot64(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.s32.s4.u4.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template<int RM,int CN>
__device__ __forceinline__ void packed_projection(const uint32_t* __restrict__ act, const float* __restrict__ as,
        const int* __restrict__ sums, const uint32_t* __restrict__ weight, const int8_t* __restrict__ zeros,
        const half_bits* __restrict__ scales, half_bits* __restrict__ out, int m, int n, int groups) {
    const int lane=threadIdx.x & 31, warp=threadIdx.x >> 5;
    const int row_base=(blockIdx.y*2+warp/2)*RM*16;
    const int col_base=(blockIdx.x*2+warp%2)*CN*8;
    const int row_slot=lane/4, word_slot=lane%4;
    float acc[RM][CN][4]={};
    for(int g=0;g<groups;++g){
        uint32_t afrag[RM][2][4];
        int sa[RM][2];
        float xs[RM][2];
        #pragma unroll
        for(int r=0;r<RM;++r){
            #pragma unroll
            for(int half_row=0;half_row<2;++half_row){
                const int row=row_base+r*16+row_slot+half_row*8;
                const int idx=row*groups+g;
                sa[r][half_row]=row<m ? sums[idx] : 0;
                xs[r][half_row]=row<m ? as[idx] : 0;
                #pragma unroll
                for(int half_k=0;half_k<2;++half_k){
                    const int off=idx*16+half_k*8+word_slot;
                    afrag[r][half_k][half_row]=row<m ? act[off] : 0;
                    afrag[r][half_k][half_row+2]=row<m ? act[off+4] : 0;
                }
            }
        }
        #pragma unroll
        for(int c=0;c<CN;++c){
            const int col=col_base+c*8;
            const int bcol=col+row_slot;
            uint32_t b[4];
            #pragma unroll
            for(int quarter=0;quarter<4;++quarter){
                b[quarter]=bcol<n ? weight[((g*4+quarter)*n+bcol)*4+word_slot] : 0;
            }
            const int out_col=col+word_slot*2;
            const int meta=g*n+out_col;
            int z[2];
            float wscale[2];
            #pragma unroll
            for(int j=0;j<2;++j){
                z[j]=out_col+j<n ? int(zeros[meta+j]) : 0;
                wscale[j]=out_col+j<n ? fp32_from_half(scales[meta+j]) : 0;
            }
            #pragma unroll
            for(int r=0;r<RM;++r){
                int d[4]={};
                dot64(d,afrag[r][0],b[0],b[1]);
                dot64(d,afrag[r][1],b[2],b[3]);
                #pragma unroll
                for(int j=0;j<4;++j){
                    const int centered=d[j]-sa[r][j/2]*z[j%2];
                    const float weighted=__fmul_rn(float(centered),wscale[j%2]);
                    acc[r][c][j]=__fmaf_rn(weighted,xs[r][j/2],acc[r][c][j]);
                }
            }
        }
    }
    #pragma unroll
    for(int r=0;r<RM;++r){
        #pragma unroll
        for(int c=0;c<CN;++c){
            #pragma unroll
            for(int j=0;j<4;++j){
                const int row=row_base+r*16+row_slot+(j/2)*8;
                const int col=col_base+c*8+word_slot*2+j%2;
                if(row<m && col<n) out[row*n+col]=half_from_fp32(acc[r][c][j]);
            }
        }
    }
}

#define ENTRY(ID, RM, CN) \
extern "C" __global__ void w4a4_mma_##ID(const uint32_t* a,const float* as,const int* sums,const uint32_t* w, \
        const int8_t* zeros,const half_bits* scales,half_bits* out,int m,int n,int groups){ \
    packed_projection<RM,CN>(a,as,sums,w,zeros,scales,out,m,n,groups); \
}
ENTRY(0,1,2)
ENTRY(1,1,4)
ENTRY(2,2,4)
ENTRY(3,2,8)
