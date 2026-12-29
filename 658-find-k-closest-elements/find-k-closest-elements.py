import heapq
from typing import List

class Solution:
    def findClosestElements(self, arr: List[int], k: int, x: int) -> List[int]:
        heap = []
        res = []

        for i in range(len(arr)):
            pushh = abs(x - arr[i])
            if len(heap) < k:
                heapq.heappush(heap, (-pushh, -arr[i]))
            else:
                heapq.heappush(heap, (-pushh, -arr[i]))
                heapq.heappop(heap)

        while heap:
            res.append(-heapq.heappop(heap)[1])

        res.sort()
        return res
