import heapq
from typing import List

class Solution:
    def kClosest(self, points: List[List[int]], k: int) -> List[List[int]]:
        def fun(n1):
            return (n1[0] * n1[0]) + (n1[1] * n1[1])

        heap = []
        res = []

        for i in range(len(points)):
            p = fun(points[i])
            if len(heap) < k:
                heapq.heappush(heap, (-p, points[i]))
            else:
                heapq.heappush(heap, (-p, points[i]))
                heapq.heappop(heap)

        while heap:
            res.append(heapq.heappop(heap)[1])

        return res
