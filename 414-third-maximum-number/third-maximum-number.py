class Solution:
    def thirdMax(self, nums: List[int]) -> int:
        heap = []
        freq = Counter(nums)
        
        for number, count in freq.items():
            heapq.heappush(heap, (number, count))
            # Keep only the top 3 largest unique numbers in the heap
            if len(heap) > 3:
                heapq.heappop(heap)

        # If fewer than 3 unique numbers exist, return the largest one
        if len(heap) < 3:
            return max(heap)[0]
        else:
            # The root of the size-3 min-heap is the 3rd largest number
            return heap[0][0]
