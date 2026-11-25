class Solution:
    def rearrangeBarcodes(self, barcodes: List[int]) -> List[int]:
        freq = Counter(barcodes)
        res = []
        
        heap = [(-count, number) for number, count in freq.items()]
        heapq.heapify(heap)
        
        while heap:
            count, number = heapq.heappop(heap)
            
            if not res or res[-1] != number:
                res.append(number)
                count += 1
                if count < 0:
                    heapq.heappush(heap, (count, number))
            else:
                count2, number2 = heapq.heappop(heap)
                res.append(number2)
                count2 += 1
                if count2 < 0:
                    heapq.heappush(heap, (count2, number2))
                heapq.heappush(heap, (count, number))
                
        return res
