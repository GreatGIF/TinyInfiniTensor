#include "core/allocator.h"
#include <utility>

namespace infini
{
    Allocator::Allocator(Runtime runtime) : runtime(runtime)
    {
        used = 0;
        peak = 0;
        ptr = nullptr;

        // 'alignment' defaults to sizeof(uint64_t), because it is the length of
        // the longest data type currently supported by the DataType field of
        // the tensor
        alignment = sizeof(uint64_t);
    }

    Allocator::~Allocator()
    {
        if (this->ptr != nullptr)
        {
            runtime->dealloc(this->ptr);
        }
    }

    size_t Allocator::alloc(size_t size)
    {
        IT_ASSERT(this->ptr == nullptr);
        // pad the size to the multiple of alignment
        size = this->getAlignedSize(size);

        // =================================== 作业 ===================================
        // TODO: 设计一个算法来分配内存，返回起始地址偏移量
        // =================================== 作业 ===================================
        
        // 1. 如果free_block为空，直接分配
        if (this->free_block.empty()) {
            size_t addr = this->used;
            this->used += size;
            peak = std::max(peak, used);
            this->free_block.insert({addr, size});
            return addr;
        }

        // 2. 如果free_block不为空，遍历free_block寻找合适的block分配
        for (const auto &item : this->free_block) {
            if (item.second >= size) {
                size_t addr = item.first;
                size_t block_size = item.second;
                this->free_block.erase(item.first);

                if (block_size > size) {
                    this->free_block.insert({addr + size, block_size - size});
                }

                used += size;
                peak = std::max(peak, used);
                return addr;
            }
        }

        // 3. 如果free_block中没有合适的block，分配最后一个block并拓展
        auto last = this->free_block.rbegin();
        size_t addr = last->first;
        size_t block_size = last->second;
        last->second = size;

        used += size-block_size;
        peak = std::max(peak, used);
        return addr;
    }

    void Allocator::free(size_t addr, size_t size)
    {
        IT_ASSERT(this->ptr == nullptr);
        size = getAlignedSize(size);
        this->used -= size;

        // =================================== 作业 ===================================
        // TODO: 设计一个算法来回收内存
        // =================================== 作业 ===================================

        // 1. 如果有相邻的block，合并前驱以及后继
        // 前驱
        for (const auto &item : this->free_block) {
            if (item.first + item.second == addr) {
                addr = item.first;
                size += item.second;
                this->free_block.erase(item.first);
                break;
            }
        }
        // 后继
        for (const auto &item : this->free_block) {
            if (addr + size == item.first) {
                size += item.second;
                this->free_block.erase(item.first);
                break;
            }
        }

        // 2. 如果没有相邻的block，直接回收
        this->free_block.insert({addr, size});
    }

    void *Allocator::getPtr()
    {
        if (this->ptr == nullptr)
        {
            this->ptr = runtime->alloc(this->peak);
            printf("Allocator really alloc: %p %lu bytes\n", this->ptr, peak);
        }
        return this->ptr;
    }

    size_t Allocator::getAlignedSize(size_t size)
    {
        return ((size - 1) / this->alignment + 1) * this->alignment;
    }

    void Allocator::info()
    {
        std::cout << "Used memory: " << this->used
                  << ", peak memory: " << this->peak << std::endl;
    }
}
