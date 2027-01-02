from collections import Counter
import heapq
from typing import List


class Solution:
    def rearrangeBarcodes(self, barcodes: List[int]) -> List[int]:
        freq = Counter(barcodes)
        heap = [(-count, code) for code, count in freq.items()]
        heapq.heapify(heap)

        res = []
        while heap:
            count, code = heapq.heappop(heap)
            if res and res[-1] == code:
                count2, code2 = heapq.heappop(heap)
                heapq.heappush(heap, (count, code))
                res.append(code2)
                count2 += 1
                if count2 < 0:
                    heapq.heappush(heap, (count2, code2))
            else:
                res.append(code)
                count += 1
                if count < 0:
                    heapq.heappush(heap, (count, code))

        return res

