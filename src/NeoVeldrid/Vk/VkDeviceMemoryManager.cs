using Silk.NET.Vulkan;
using static NeoVeldrid.Vk.VulkanUtil;
using System.Collections.Generic;
using System.Diagnostics;
using System;
using VkBufferHandle = Silk.NET.Vulkan.Buffer;

namespace NeoVeldrid.Vk;

internal unsafe class VkDeviceMemoryManager : IDisposable
{
    private const ulong MinDedicatedAllocationSizeDynamic = 1024 * 1024 * 64;
    private const ulong MinDedicatedAllocationSizeNonDynamic = 1024 * 1024 * 256;
    private readonly Device _device;
    private readonly PhysicalDevice _physicalDevice;
    private readonly ulong _bufferImageGranularity;
    private readonly Silk.NET.Vulkan.Vk _vk;
    private readonly object _lock = new object();
    private ulong _totalAllocatedBytes;
    private readonly Dictionary<uint, ChunkAllocatorSet> _allocatorsByMemoryTypeUnmapped = new Dictionary<uint, ChunkAllocatorSet>();
    private readonly Dictionary<uint, ChunkAllocatorSet> _allocatorsByMemoryType = new Dictionary<uint, ChunkAllocatorSet>();

    private readonly vkGetBufferMemoryRequirements2_t _getBufferMemoryRequirements2;
    private readonly vkGetImageMemoryRequirements2_t _getImageMemoryRequirements2;

    public VkDeviceMemoryManager(
        Silk.NET.Vulkan.Vk vk,
        Device device,
        PhysicalDevice physicalDevice,
        ulong bufferImageGranularity,
        vkGetBufferMemoryRequirements2_t getBufferMemoryRequirements2,
        vkGetImageMemoryRequirements2_t getImageMemoryRequirements2)
    {
        _vk = vk;
        _device = device;
        _physicalDevice = physicalDevice;
        _bufferImageGranularity = bufferImageGranularity;
        _getBufferMemoryRequirements2 = getBufferMemoryRequirements2;
        _getImageMemoryRequirements2 = getImageMemoryRequirements2;
    }

    public VkMemoryBlock Allocate(
        PhysicalDeviceMemoryProperties memProperties,
        uint memoryTypeBits,
        MemoryPropertyFlags flags,
        bool persistentMapped,
        ulong size,
        ulong alignment)
    {
        return Allocate(
            memProperties,
            memoryTypeBits,
            flags,
            persistentMapped,
            size,
            alignment,
            false,
            default,
            default);
    }

    public VkMemoryBlock Allocate(
        PhysicalDeviceMemoryProperties memProperties,
        uint memoryTypeBits,
        MemoryPropertyFlags flags,
        bool persistentMapped,
        ulong size,
        ulong alignment,
        bool dedicated,
        Image dedicatedImage,
        VkBufferHandle dedicatedBuffer)
    {
        if (dedicated)
        {
            if (dedicatedImage.Handle != 0 && _getImageMemoryRequirements2 != null)
            {
                ImageMemoryRequirementsInfo2KHR requirementsInfo = new ImageMemoryRequirementsInfo2KHR
                {
                    SType = StructureType.ImageMemoryRequirementsInfo2
                };
                requirementsInfo.Image = dedicatedImage;
                MemoryRequirements2KHR requirements = new MemoryRequirements2KHR
                {
                    SType = StructureType.MemoryRequirements2
                };
                _getImageMemoryRequirements2(_device, &requirementsInfo, &requirements);
                size = requirements.MemoryRequirements.Size;
            }
            else if (dedicatedBuffer.Handle != 0 && _getBufferMemoryRequirements2 != null)
            {
                BufferMemoryRequirementsInfo2KHR requirementsInfo = new BufferMemoryRequirementsInfo2KHR
                {
                    SType = StructureType.BufferMemoryRequirementsInfo2
                };
                requirementsInfo.Buffer = dedicatedBuffer;
                MemoryRequirements2KHR requirements = new MemoryRequirements2KHR
                {
                    SType = StructureType.MemoryRequirements2
                };
                _getBufferMemoryRequirements2(_device, &requirementsInfo, &requirements);
                size = requirements.MemoryRequirements.Size;
            }
        }
        else
        {
            // Round up to the nearest multiple of bufferImageGranularity.
            size = (size + _bufferImageGranularity - 1) / _bufferImageGranularity * _bufferImageGranularity;
        }
        _totalAllocatedBytes += size;

        lock (_lock)
        {
            if (!TryFindMemoryType(memProperties, memoryTypeBits, flags, out var memoryTypeIndex))
            {
                throw new NeoVeldridException("No suitable memory type.");
            }

            ulong minDedicatedAllocationSize = persistentMapped
                ? MinDedicatedAllocationSizeDynamic
                : MinDedicatedAllocationSizeNonDynamic;

            if (dedicated || size >= minDedicatedAllocationSize)
            {
                MemoryAllocateInfo allocateInfo = new MemoryAllocateInfo
                {
                    SType = StructureType.MemoryAllocateInfo
                };
                allocateInfo.AllocationSize = size;
                allocateInfo.MemoryTypeIndex = memoryTypeIndex;

                MemoryDedicatedAllocateInfoKHR dedicatedAI;
                if (dedicated)
                {
                    dedicatedAI = new MemoryDedicatedAllocateInfoKHR
                    {
                        SType = StructureType.MemoryDedicatedAllocateInfo
                    };
                    dedicatedAI.Buffer = dedicatedBuffer;
                    dedicatedAI.Image = dedicatedImage;
                    allocateInfo.PNext = &dedicatedAI;
                }

                DeviceMemory memory;
                Result allocationResult = _vk.AllocateMemory(_device, in allocateInfo, null, out memory);
                if (allocationResult != Result.Success)
                {
                    throw new NeoVeldridException("Unable to allocate sufficient Vulkan memory.");
                }

                void* mappedPtr = null;
                if (persistentMapped)
                {
                    Result mapResult = _vk.MapMemory(_device, memory, 0, size, 0, &mappedPtr);
                    if (mapResult != Result.Success)
                    {
                        throw new NeoVeldridException("Unable to map newly-allocated Vulkan memory.");
                    }
                }

                return new VkMemoryBlock(memory, 0, size, memoryTypeIndex, mappedPtr, true);
            }
            else
            {
                ChunkAllocatorSet allocator = GetAllocator(memoryTypeIndex, persistentMapped);
                bool result = allocator.Allocate(size, alignment, out VkMemoryBlock ret);
                if (!result)
                {
                    throw new NeoVeldridException("Unable to allocate sufficient Vulkan memory.");
                }

                return ret;
            }
        }
    }

    public void Free(VkMemoryBlock block)
    {
        _totalAllocatedBytes -= block.Size;
        lock (_lock)
        {
            if (block.DedicatedAllocation)
            {
                _vk.FreeMemory(_device, block.DeviceMemory, null);
            }
            else
            {
                GetAllocator(block.MemoryTypeIndex, block.IsPersistentMapped).Free(block);
            }
        }
    }

    private ChunkAllocatorSet GetAllocator(uint memoryTypeIndex, bool persistentMapped)
    {
        ChunkAllocatorSet ret = null;
        if (persistentMapped)
        {
            if (!_allocatorsByMemoryType.TryGetValue(memoryTypeIndex, out ret))
            {
                ret = new ChunkAllocatorSet(_vk, _device, memoryTypeIndex, true);
                _allocatorsByMemoryType.Add(memoryTypeIndex, ret);
            }
        }
        else
        {
            if (!_allocatorsByMemoryTypeUnmapped.TryGetValue(memoryTypeIndex, out ret))
            {
                ret = new ChunkAllocatorSet(_vk, _device, memoryTypeIndex, false);
                _allocatorsByMemoryTypeUnmapped.Add(memoryTypeIndex, ret);
            }
        }

        return ret;
    }

    private class ChunkAllocatorSet : IDisposable
    {
        private const ulong InitialPersistentMappedChunkSize = 1024 * 1024 * 4;
        private const ulong MaxPersistentMappedChunkSize = 1024 * 1024 * 64;
        private const ulong InitialUnmappedChunkSize = 1024 * 1024 * 16;
        private const ulong MaxUnmappedChunkSize = 1024 * 1024 * 256;

        private readonly Silk.NET.Vulkan.Vk _vk;
        private readonly Device _device;
        private readonly uint _memoryTypeIndex;
        private readonly bool _persistentMapped;
        private readonly List<ChunkAllocator> _allocators = new List<ChunkAllocator>();
        private ulong _nextChunkSize;

        public ChunkAllocatorSet(Silk.NET.Vulkan.Vk vk, Device device, uint memoryTypeIndex, bool persistentMapped)
        {
            _vk = vk;
            _device = device;
            _memoryTypeIndex = memoryTypeIndex;
            _persistentMapped = persistentMapped;
            _nextChunkSize = persistentMapped ? InitialPersistentMappedChunkSize : InitialUnmappedChunkSize;
        }

        public bool Allocate(ulong size, ulong alignment, out VkMemoryBlock block)
        {
            foreach (ChunkAllocator allocator in _allocators)
            {
                if (allocator.Allocate(size, alignment, out block))
                {
                    return true;
                }
            }

            ulong maxChunkSize = _persistentMapped ? MaxPersistentMappedChunkSize : MaxUnmappedChunkSize;
            ulong chunkSize = _nextChunkSize;
            while (chunkSize < size + alignment)
            {
                chunkSize *= 2;
            }
            _nextChunkSize = Math.Min(Math.Max(chunkSize * 2, _nextChunkSize), maxChunkSize);

            ChunkAllocator newAllocator = new ChunkAllocator(_vk, _device, _memoryTypeIndex, _persistentMapped, chunkSize);
            _allocators.Add(newAllocator);
            return newAllocator.Allocate(size, alignment, out block);
        }

        public void Free(VkMemoryBlock block)
        {
            for (int i = 0; i < _allocators.Count; i++)
            {
                ChunkAllocator chunk = _allocators[i];
                if (chunk.Memory.Handle == block.DeviceMemory.Handle)
                {
                    chunk.Free(block);

                    if (chunk.IsEmpty && _allocators.Count > 1)
                    {
                        chunk.Dispose();
                        _allocators.RemoveAt(i);
                    }
                    return;
                }
            }
        }

        public void Dispose()
        {
            foreach (ChunkAllocator allocator in _allocators)
            {
                allocator.Dispose();
            }
        }
    }

    private class ChunkAllocator : IDisposable
    {
        private readonly Silk.NET.Vulkan.Vk _vk;
        private readonly Device _device;
        private readonly uint _memoryTypeIndex;
        private readonly List<VkMemoryBlock> _freeBlocks = new List<VkMemoryBlock>(); 
        private readonly DeviceMemory _memory;
        private readonly void* _mappedPtr;

        private readonly ulong _totalMemorySize;
        private ulong _totalAllocatedBytes;

        public DeviceMemory Memory => _memory;

        public bool IsEmpty => _totalAllocatedBytes == 0;

        public ChunkAllocator(Silk.NET.Vulkan.Vk vk, Device device, uint memoryTypeIndex, bool persistentMapped, ulong size)
        {
            _vk = vk;
            _device = device;
            _memoryTypeIndex = memoryTypeIndex;
            _totalMemorySize = size;

            MemoryAllocateInfo memoryAI = new MemoryAllocateInfo
            {
                SType = StructureType.MemoryAllocateInfo
            };
            memoryAI.AllocationSize = _totalMemorySize;
            memoryAI.MemoryTypeIndex = _memoryTypeIndex;
            Result result = _vk.AllocateMemory(_device, in memoryAI, null, out _memory);
            CheckResult(result);

            void* mappedPtr = null;
            if (persistentMapped)
            {
                result = _vk.MapMemory(_device, _memory, 0, _totalMemorySize, 0, &mappedPtr);
                CheckResult(result);
            }
            _mappedPtr = mappedPtr;

            _freeBlocks.Add(NewBlock(0, _totalMemorySize));
        }

        private VkMemoryBlock NewBlock(ulong offset, ulong size)
        {
            return new VkMemoryBlock(_memory, offset, size, _memoryTypeIndex, _mappedPtr, false);
        }

        public bool Allocate(ulong size, ulong alignment, out VkMemoryBlock block)
        {
            checked
            {
                for (int i = 0; i < _freeBlocks.Count; i++)
                {
                    VkMemoryBlock freeBlock = _freeBlocks[i];
                    ulong padding = freeBlock.Offset % alignment == 0 ? 0 : alignment - (freeBlock.Offset % alignment);
                    if (freeBlock.Size < padding + size)
                    {
                        continue;
                    }

                    _freeBlocks.RemoveAt(i);
                    ulong rest = freeBlock.Size - padding - size;
                    if (rest > 0)
                    {
                        _freeBlocks.Insert(i, NewBlock(freeBlock.Offset + padding + size, rest));
                    }
                    if (padding > 0)
                    {
                        _freeBlocks.Insert(i, NewBlock(freeBlock.Offset, padding));
                    }

                    block = NewBlock(freeBlock.Offset + padding, size);
#if DEBUG
                    CheckAllocatedBlock(block);
#endif
                    _totalAllocatedBytes += size;
                    return true;
                }

                block = default(VkMemoryBlock);
                return false;
            }
        }

        public void Free(VkMemoryBlock block)
        {
#if DEBUG
            RemoveAllocatedBlock(block);
#endif
            _totalAllocatedBytes -= block.Size;

            int index = 0;
            while (index < _freeBlocks.Count && _freeBlocks[index].Offset < block.Offset)
            {
                index++;
            }

            ulong offset = block.Offset;
            ulong end = block.End;

            if (index < _freeBlocks.Count && _freeBlocks[index].Offset == end)
            {
                end = _freeBlocks[index].End;
                _freeBlocks.RemoveAt(index);
            }
            if (index > 0 && _freeBlocks[index - 1].End == offset)
            {
                offset = _freeBlocks[index - 1].Offset;
                _freeBlocks.RemoveAt(index - 1);
                index--;
            }

            _freeBlocks.Insert(index, NewBlock(offset, end - offset));
        }

#if DEBUG
        private List<VkMemoryBlock> _allocatedBlocks = new List<VkMemoryBlock>();

        private void CheckAllocatedBlock(VkMemoryBlock block)
        {
            foreach (VkMemoryBlock oldBlock in _allocatedBlocks)
            {
                Debug.Assert(!BlocksOverlap(block, oldBlock), "Allocated blocks have overlapped.");
            }

            _allocatedBlocks.Add(block);
        }

        private bool BlocksOverlap(VkMemoryBlock first, VkMemoryBlock second)
        {
            return first.Offset < second.End && second.Offset < first.End;
        }

        private void RemoveAllocatedBlock(VkMemoryBlock block)
        {
            Debug.Assert(_allocatedBlocks.Remove(block), "Unable to remove a supposedly allocated block.");
        }
#endif

        public void Dispose()
        {
            _vk.FreeMemory(_device, _memory, null);
        }
    }

    public void Dispose()
    {
        foreach (KeyValuePair<uint, ChunkAllocatorSet> kvp in _allocatorsByMemoryType)
        {
            kvp.Value.Dispose();
        }

        foreach (KeyValuePair<uint, ChunkAllocatorSet> kvp in _allocatorsByMemoryTypeUnmapped)
        {
            kvp.Value.Dispose();
        }
    }

    internal IntPtr Map(VkMemoryBlock memoryBlock, out Result result)
    {
        void* ret;
        result = _vk.MapMemory(_device, memoryBlock.DeviceMemory, memoryBlock.Offset, memoryBlock.Size, 0, &ret);
        return (IntPtr)ret;
    }
}

[DebuggerDisplay("[Mem:{DeviceMemory.Handle}] Off:{Offset}, Size:{Size} End:{Offset+Size}")]
internal unsafe struct VkMemoryBlock : IEquatable<VkMemoryBlock>
{
    public readonly uint MemoryTypeIndex;
    public readonly DeviceMemory DeviceMemory;
    public readonly void* BaseMappedPointer;
    public readonly bool DedicatedAllocation;

    public ulong Offset;
    public ulong Size;

    public readonly void* BlockMappedPointer => ((byte*)BaseMappedPointer) + Offset;
    public readonly bool IsPersistentMapped => BaseMappedPointer != null;
    public readonly ulong End => Offset + Size;

    public VkMemoryBlock(
        DeviceMemory memory,
        ulong offset,
        ulong size,
        uint memoryTypeIndex,
        void* mappedPtr,
        bool dedicatedAllocation)
    {
        DeviceMemory = memory;
        Offset = offset;
        Size = size;
        MemoryTypeIndex = memoryTypeIndex;
        BaseMappedPointer = mappedPtr;
        DedicatedAllocation = dedicatedAllocation;
    }

    public readonly bool Equals(VkMemoryBlock other)
    {
        return DeviceMemory.Handle.Equals(other.DeviceMemory.Handle)
            && Offset.Equals(other.Offset)
            && Size.Equals(other.Size);
    }
}
