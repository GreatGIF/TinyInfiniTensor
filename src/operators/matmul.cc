#include "operators/matmul.h"

namespace infini
{

    MatmulObj::MatmulObj(GraphObj *graph, Tensor A, Tensor B, Tensor C, bool transA,
                         bool transB)
        : OperatorObj(OpType::MatMul, TensorVec{A, B}, {C}),
          transA(transA), transB(transB)
    {
        IT_ASSERT(checkValid(graph));
    }

    string MatmulObj::toString() const
    {
        std::ostringstream os;
        os << "Matmul([" << (transA ? "A^T" : "A") << "," << (transB ? "B^T" : "B]")
           << ",A=" << inputs[0]->getGuid()
           << ",B=" << inputs[1]->getGuid() << ",C=" << outputs[0]->getGuid()
           << ",mnk=[" << m << "," << n << "," << k << "])";
        return os.str();
    }

    optional<vector<Shape>> MatmulObj::inferShape(const TensorVec &inputs)
    {
        // =================================== 作业 ===================================
        // TODO：返回经过 matmul 操作后的 shape
        // REF: https://github.com/onnx/onnx/blob/main/docs/Operators.md#gemm
        // =================================== 作业 ===================================

        Tensor A = inputs[0];
        Tensor B = inputs[1];
        Shape A_aligned = A->getDims(), B_aligned = B->getDims();
        IT_ASSERT(A_aligned.size() >= 2 && B_aligned.size() >= 2);

        int k_A = 0;
        if (transA) {
            m = A->getDims()[A->getRank() - 1];
            k_A = A->getDims()[A->getRank() - 2];
        } else {
            m = A->getDims()[A->getRank() - 2];
            k_A = A->getDims()[A->getRank() - 1];
        }

        if (transB) {
            k = B->getDims()[B->getRank() - 1];
            n = B->getDims()[B->getRank() - 2];
        } else {
            k = B->getDims()[B->getRank() - 2];
            n = B->getDims()[B->getRank() - 1];
        }


        IT_ASSERT(k_A == k);

        // 双向广播
        while (A_aligned.size() != B_aligned.size()) {
            if (A_aligned.size() > B_aligned.size()) {
                B_aligned.insert(B_aligned.begin(), 1);
            } else {
                A_aligned.insert(A_aligned.begin(), 1);
            }
        }

        for (size_t i = 0; i < A_aligned.size() - 2; i++) {
            if (A_aligned[i] == 1) {
                A_aligned[i] = B_aligned[i];
            } else if (B_aligned[i] == 1) {
                B_aligned[i] = A_aligned[i];
            } else {
                IT_ASSERT(A_aligned[i] == B_aligned[i]);
            }
        }

        Shape C = A_aligned;
        C[C.size() - 2] = m;
        C[C.size() - 1] = n;

        return vector<Shape>{C};
    }

} // namespace infini