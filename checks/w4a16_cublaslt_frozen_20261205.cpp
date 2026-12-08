// Reuse one fully specified algorithm from the measured anchor for all qualified M.
// Compiled against the same cuBLASLt runtime loaded by model Python.
#include "w4a16_cublaslt_plan_20261205.cpp"
#include <vector>

struct Layout {
    cublasLtMatrixLayout_t x{}, y{};
    bool qualified{};
    ~Layout() {
        if (y) cublasLtMatrixLayoutDestroy(y);
        if (x) cublasLtMatrixLayoutDestroy(x);
    }
};

struct Frozen {
    std::unique_ptr<Plan> plan;
    int index{}, lower{}, upper{};
    std::vector<Layout> lengths;
};

extern "C" int frozen_create(Frozen** out, int m_low, int m_high, int n, int k, int id, int tile,
                             int stages, int* qualified, int* excluded) {
    auto f = std::make_unique<Frozen>();
    int count{};
    Plan* plan{};
    CHECK(plan_create(&plan, &count, 2815, n, k, 0, 32ull << 20));
    f->plan.reset(plan);
    f->index = -1;
    for (int i = 0; i < count; ++i) {
        int attrs[5]{};
        size_t bytes{};
        if (!plan_choice(plan, i, attrs, &bytes) && attrs[0]==id && attrs[1]==tile && attrs[2]==1
            && attrs[3]==0 && attrs[4]==stages && bytes==0) {
            f->index = i;
            break;
        }
    }
    if (f->index < 0) return -2;
    f->lower=m_low;
    f->upper=m_high;
    f->lengths.resize(m_high-m_low+1);
    *qualified = *excluded = 0;
    for (int m = m_low; m <= m_high; ++m) {
        auto& l = f->lengths[m-m_low];
        CHECK(cublasLtMatrixLayoutCreate(&l.x, CUDA_R_16F, k, m, k));
        CHECK(cublasLtMatrixLayoutCreate(&l.y, CUDA_R_16F, n, m, n));
        cublasLtMatmulHeuristicResult_t check{};
        const auto ec = cublasLtMatmulAlgoCheck(plan->handle, plan->operation, plan->w, l.x, l.y, l.y,
                                                 &plan->choices[f->index].algo, &check);
        l.qualified = ec==0 && check.state==0 && check.workspaceSize==0;
        if (l.qualified) ++*qualified; else ++*excluded;
    }
    *out=f.release();
    return 0;
}

extern "C" int frozen_run(Frozen* f, int m, const void* w, const void* x, void* y, cudaStream_t stream) {
    if (m < f->lower || m > f->upper) return -3;
    const auto& l = f->lengths[m-f->lower];
    if (!l.qualified) return -3;
    const auto& p = *f->plan;
    const float one=1.f, zero=0.f;
    return cublasLtMatmul(p.handle, p.operation, &one, w, p.w, x, l.x, &zero, y, l.y, y, l.y,
                          &p.choices[f->index].algo, nullptr, 0, stream);
}

extern "C" void frozen_destroy(Frozen* f) { delete f; }
