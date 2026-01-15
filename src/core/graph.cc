#include "core/graph.h"
#include "operators/transpose.h" // 必须添加：为了使用 TransposeObj
#include "operators/matmul.h"    // 必须添加：为了使用 MatmulObj
#include <algorithm>
#include <numeric>
#include <queue>

namespace infini
{

    void GraphObj::addOperatorAndConnect(const Operator &op)
    {
        sorted = false;
        ops.push_back(op);
        for (auto &input : op->getInputs())
        {
            if (input)
            {
                input->addTarget(op);
                if (auto pred = input->getSource())
                {
                    pred->addSuccessors(op);
                    op->addPredecessors(pred);
                }
            }
        }
        for (auto &output : op->getOutputs())
        {
            if (output)
            {
                output->setSource(op);
                for (auto &succ : output->getTargets())
                {
                    succ->addPredecessors(op);
                    op->addSuccessors(succ);
                }
            }
        }
    }

    string GraphObj::toString() const
    {
        std::ostringstream oss;
        oss << "Graph Tensors:\n";
        for (const auto &tensor : tensors)
            oss << tensor << "\n";

        oss << "Graph operators:\n";
        for (const auto &op : ops)
        {
            vector<UidBaseType> preds, succs;
            for (auto &o : op->getPredecessors())
                preds.emplace_back(o->getGuid());
            for (auto &o : op->getSuccessors())
                succs.emplace_back(o->getGuid());
            oss << "OP " << op->getGuid();
            oss << ", pred " << vecToString(preds);
            oss << ", succ " << vecToString(succs);
            oss << ", " << op << "\n";
        }
        return oss.str();
    }

    bool GraphObj::topo_sort()
    {
        if (this->sorted)
        {
            return true;
        }
        std::vector<Operator> sorted;
        std::unordered_set<OperatorObj *> flags;
        sorted.reserve(ops.size());
        flags.reserve(ops.size());
        while (sorted.size() < ops.size())
        {
            // Any node is move to sorted in this loop.
            auto modified = false;
            for (auto const &op : ops)
            {
                if (auto const &inputs = op->getInputs();
                    flags.find(op.get()) == flags.end() &&
                    std::all_of(inputs.begin(), inputs.end(),
                                [&flags](auto const &input)
                                {
                                    auto ptr = input->getSource().get();
                                    return !ptr || flags.find(ptr) != flags.end();
                                }))
                {
                    modified = true;
                    sorted.emplace_back(op);
                    flags.insert(op.get());
                }
            }
            if (!modified)
            {
                return false;
            }
        }
        this->ops = std::move(sorted);
        return this->sorted = true;
    }

    void GraphObj::optimize()
    {
        // =================================== 作业 ===================================
        // TODO: 设计一个算法来实现指定的图优化规则
        // 图优化规则如下：
        // 1. 去除冗余的算子（例如，两个相邻的算子都是 transpose 算子，且做的是相反的操作，可以将其全部删除）
        // 2. 合并算子（例如，矩阵乘算子中含有属性transA、transB，如果其输入存在transpose，且对最后两个维度做交换，就可以将transpose融入到矩阵乘算子的属性中去）
        // =================================== 作业 ===================================

        bool changed = true;
        while (changed) {
            changed = false; 
            for (auto &op : ops) {
                if (op->getOpType() == OpType::Transpose) {
                    Ref<TransposeObj> transpose0 = std::dynamic_pointer_cast<TransposeObj>(op);
                    vector<int> permute0 = transpose0->getPermute();
                    // printf("transpose: %d\n", transpose0->getGuid());
                    Operator pred = transpose0->getPredecessors().empty() ? nullptr : transpose0->getPredecessors()[0] ; // 因为transpose算子只有一个前驱
                    Tensor transpose0_input = transpose0->getInputs()[0];
                    OpVec succs = transpose0->getSuccessors();
                    for (auto &succ : succs) {
                        if (succ->getOpType() == OpType::Transpose) {
                            vector<int> permute1 = std::dynamic_pointer_cast<TransposeObj>(succ)->getPermute();
                            bool flag = true;
                            for (int i = 0; i < (int)permute0.size(); i++) {
                                if (i != permute1[permute0[i]]) {
                                    flag = false;
                                    break;
                                }
                            }
                            if (flag) {
                                Ref<TransposeObj> transpose1 = std::dynamic_pointer_cast<TransposeObj>(succ);
                                Tensor transpose1_input = transpose1->getInputs()[0];
                                Tensor transpose1_output = transpose1->getOutputs()[0];    
                                for (auto &succ2 : transpose1->getSuccessors()) {
                                    // 算子和tensor之间的连接
                                    transpose1_output->removeTarget(succ2);
                                    if (transpose1_output->getTargets().empty()) {
                                        removeTensor(transpose1_output);
                                    }
                                    transpose0_input->addTarget(succ2);
                                    succ2->replaceInput(transpose1_output, transpose0_input);
                                    // 算子和算子之间的连接
                                    succ2->removePredecessors(transpose1);
                                    transpose1->removeSuccessors(succ2);
                                    if (pred != nullptr) {
                                        succ2->addPredecessors(pred);
                                        pred->addSuccessors(succ2);
                                    }
                                }
                                // 算子和tensor之间的连接
                                transpose1_input->removeTarget(transpose1);
                                if (transpose1_input->getTargets().empty()) {
                                    removeTensor(transpose1_input);
                                }
                                // 算子和算子之间的连接
                                transpose1->removePredecessors(transpose0);
                                transpose0->removeSuccessors(transpose1);
                                // 删除transpose算子
                                if (transpose0->getPredecessors().empty()) {
                                    transpose0_input->removeTarget(transpose0);
                                    if (transpose0_input->getTargets().empty()) {
                                        removeTensor(transpose0_input);
                                    }
                                    removeOperator(transpose0);
                                }
                                removeOperator(transpose1);
                                changed = true;
                                break;
                            }
                        }
                    }
                    if (changed) {
                        this->print();
                        break;
                    }
                }
                if (op->getOpType() == OpType::MatMul) {
                    Ref<MatmulObj> matmul = std::dynamic_pointer_cast<MatmulObj>(op);
                    Operator pred_A = matmul->getInputs()[0]->getSource();
                    Operator pred_B = matmul->getInputs()[1]->getSource();
                    for (int i = 0; i < 2; i++) {
                        auto &input = matmul->getInputs()[i];
                        Operator pred = input->getSource();
                        if (pred != nullptr && pred->getOpType() == OpType::Transpose) {

                            Ref<TransposeObj> transpose = std::dynamic_pointer_cast<TransposeObj>(pred);
                            vector<int> permute = transpose->getPermute();
                            bool flag = false;
                            for (int i = 0; i < (int)permute.size()-1; i++) {
                                if (i == (int)permute.size()-2) {
                                    if (permute[i] == i + 1 && permute[i+1] == i) {
                                        flag = true;
                                        break;
                                    }
                                } else if (permute[i] != i) {
                                    break;
                                }
                            }
                            if (flag) {
                                if (i == 0) {
                                    matmul->setTransA(!matmul->getTransA());
                                } else {
                                    matmul->setTransB(!matmul->getTransB());
                                }
                                // 算子和tensor之间的连接
                                Tensor transpose_input = transpose->getInputs()[0];
                                Tensor transpose_output = transpose->getOutputs()[0];
                                transpose_input->removeTarget(transpose);
                                if (transpose_input->getTargets().empty()) {
                                    removeTensor(transpose_input);
                                }
                                transpose_input->addTarget(matmul);
                                matmul->replaceInput(input, transpose_input);
                                input->removeTarget(matmul);
                                if (input->getTargets().empty()) {
                                    removeTensor(input);
                                }
                                // 算子和算子之间的连接
                                Operator transpose_pred = transpose->getPredecessors().empty() ? nullptr : transpose->getPredecessors()[0];
                                if (transpose_pred != nullptr) {
                                    transpose_pred->removeSuccessors(transpose);
                                    transpose_pred->addSuccessors(matmul);
                                    matmul->addPredecessors(transpose_pred);
                                }
                                transpose->removePredecessors(transpose_pred);
                                matmul->removePredecessors(transpose);
                                // 删除transpose算子
                                removeOperator(transpose);
                                changed = true;
                                break;
                            }
                        }
                    }
                    if (changed) {
                        break;
                    }
                    this->print();

                }
            }
        }
    }

    Tensor GraphObj::getTensor(int fuid) const
    {
        for (auto tensor : tensors)
        {
            if (tensor->getFuid() == fuid)
            {
                return tensor;
            }
        }
        return nullptr;
    }

    void GraphObj::shape_infer()
    {
        for (auto &op : ops)
        {
            auto ans = op->inferShape();
            IT_ASSERT(ans.has_value());
            auto oldOutputs = op->getOutputs();
            IT_ASSERT(ans.value().size() == oldOutputs.size());
            // replace the old outputshape and size with new one
            for (int i = 0; i < (int)ans.value().size(); ++i)
            {
                auto newShape = ans.value()[i];
                auto oldShape = oldOutputs[i]->getDims();
                auto fuid = oldOutputs[i]->getFuid();
                if (newShape != oldShape)
                {
                    auto tensor = this->getTensor(fuid);
                    tensor->setShape(newShape);
                }
            }
        }
    }

    void GraphObj::dataMalloc()
    {
        // topological sorting first
        IT_ASSERT(topo_sort() == true);

        // =================================== 作业 ===================================
        // TODO：利用 allocator 给计算图分配内存
        // HINT: 获取分配好的内存指针后，可以调用 tensor 的 setDataBlob 函数给 tensor 绑定内存
        // =================================== 作业 ===================================
        
        for (auto tensor : tensors) {
            allocator.alloc(tensor->getBytes());
        }

        char *ptr = reinterpret_cast<char *>(allocator.getPtr());
        for (auto tensor : tensors) {
            tensor->setDataBlob(make_ref<BlobObj>(runtime, ptr));
            ptr += tensor->getBytes();
        }

        allocator.info();
    }

    Tensor GraphObj::addTensor(Shape dim, DataType dtype)
    {
        return tensors.emplace_back(make_ref<TensorObj>(dim, dtype, runtime));
    }

    Tensor GraphObj::addTensor(const Tensor &tensor)
    {
        IT_ASSERT(tensor->getRuntime() == runtime,
                  std::string("Tensor runtime mismatch: cannot add a tenosr in ") +
                      tensor->getRuntime()->toString() + " to " +
                      runtime->toString());
        tensors.emplace_back(tensor);
        return tensor;
    }

    TensorVec GraphObj::addTensor(const TensorVec &tensors)
    {
        for (auto &t : tensors)
            addTensor(t);
        return tensors;
    }

    // tensor's "source" and "target" must be in "ops".
    // tensor has no "source" and no "target" must not exist.
    // "inputs" or "outputs" of operators must be in "tensors"
    // "predecessors" and "successors" of an operator of "ops" must be in "ops".
    bool GraphObj::checkValid() const
    {
        for (auto tensor : tensors)
        {
            IT_ASSERT(!(tensor->getTargets().size() == 0 &&
                        nullptr == tensor->getSource()));
            for (auto op : tensor->getTargets())
            {
                IT_ASSERT(std::find(ops.begin(), ops.end(), op) != ops.end());
            }
            auto op = tensor->getSource();
            IT_ASSERT(!(op && std::find(ops.begin(), ops.end(), op) == ops.end()));
        }
        for (auto op : ops)
        {
            for (auto tensor : op->getInputs())
            {
                IT_ASSERT(std::find(tensors.begin(), tensors.end(), tensor) !=
                          tensors.end());
            }
            for (auto tensor : op->getOutputs())
            {
                IT_ASSERT(std::find(tensors.begin(), tensors.end(), tensor) !=
                          tensors.end());
            }
            for (auto pre : op->getPredecessors())
            {
                IT_ASSERT(std::find(ops.begin(), ops.end(), pre) != ops.end());
            }
            for (auto suc : op->getSuccessors())
            {
                IT_ASSERT(std::find(ops.begin(), ops.end(), suc) != ops.end());
            }
        }
        std::set<UidBaseType> s;
        // check whether two tensors with the same FUID exist
        for (auto tensor : tensors)
        {
            int cnt = s.count(tensor->getFuid());
            IT_ASSERT(cnt == 0, std::to_string(tensor->getFuid()));
            s.insert(tensor->getFuid());
        }
        return true;
    }

} // namespace infini