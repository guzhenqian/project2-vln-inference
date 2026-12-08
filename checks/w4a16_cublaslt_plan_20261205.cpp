// Long Prefill probe: FP16 matrices, FP32 tensor-core accumulation, FP16 output.
#include <cublasLt.h>
#include <cstddef>
#include <memory>

struct Plan {
    cublasLtHandle_t handle{};
    cublasLtMatmulDesc_t operation{};
    cublasLtMatrixLayout_t w{}, x{}, y{};
    cublasLtMatmulPreference_t pref{};
    cublasLtMatmulHeuristicResult_t choices[24]{};
    int count{};
    ~Plan() {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (y) cublasLtMatrixLayoutDestroy(y);
        if (x) cublasLtMatrixLayoutDestroy(x);
        if (w) cublasLtMatrixLayoutDestroy(w);
        if (operation) cublasLtMatmulDescDestroy(operation);
        if (handle) cublasLtDestroy(handle);
    }
};

#define CHECK(expr) do { auto status = (expr); if (status != CUBLAS_STATUS_SUCCESS) return status; } while (false)

extern "C" int plan_create(Plan** out, int* count, int m, int n, int k, int nk, size_t workspace_size) {
    auto p = std::make_unique<Plan>();
    CHECK(cublasLtCreate(&p->handle));
    CHECK(cublasLtMatmulDescCreate(&p->operation, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    const cublasOperation_t trans = nk ? CUBLAS_OP_T : CUBLAS_OP_N;
    CHECK(cublasLtMatmulDescSetAttribute(p->operation, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
    CHECK(cublasLtMatrixLayoutCreate(&p->w, CUDA_R_16F, nk ? k : n, nk ? n : k, nk ? k : n));
    CHECK(cublasLtMatrixLayoutCreate(&p->x, CUDA_R_16F, k, m, k));
    CHECK(cublasLtMatrixLayoutCreate(&p->y, CUDA_R_16F, n, m, n));
    CHECK(cublasLtMatmulPreferenceCreate(&p->pref));
    CHECK(cublasLtMatmulPreferenceSetAttribute(p->pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                &workspace_size, sizeof(workspace_size)));
    CHECK(cublasLtMatmulAlgoGetHeuristic(p->handle, p->operation, p->w, p->x, p->y, p->y, p->pref,
                                          24, p->choices, &p->count));
    *count = p->count;
    *out = p.release();
    return 0;
}

extern "C" int plan_choice(Plan* p, int i, int* attrs, size_t* workspace) {
    if (i < 0 || i >= p->count) return -1;
    const cublasLtMatmulAlgoConfigAttributes_t keys[] = {
        CUBLASLT_ALGO_CONFIG_ID, CUBLASLT_ALGO_CONFIG_TILE_ID, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
        CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, CUBLASLT_ALGO_CONFIG_STAGES_ID};
    for (int j = 0; j < 5; ++j) {
        CHECK(cublasLtMatmulAlgoConfigGetAttribute(&p->choices[i].algo, keys[j], attrs+j, sizeof(int), nullptr));
    }
    *workspace = p->choices[i].workspaceSize;
    return p->choices[i].state;
}

extern "C" int plan_run(Plan* p, int i, const void* w, const void* x, void* y,
                        void* workspace, size_t bytes, cudaStream_t stream) {
    if (i < 0 || i >= p->count) return -1;
    const float one = 1.f, zero = 0.f;
    return cublasLtMatmul(p->handle, p->operation, &one, w, p->w, x, p->x, &zero, y, p->y, y, p->y,
                          &p->choices[i].algo, workspace, bytes, stream);
}

extern "C" void plan_destroy(Plan* p) { delete p; }
