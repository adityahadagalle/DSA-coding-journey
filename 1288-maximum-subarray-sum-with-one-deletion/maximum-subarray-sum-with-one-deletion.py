from typing import List

class Solution:
    def maximumSum(self, arr: List[int]) -> int:
        mx = arr[0]
        final = arr[0]
        one = 0

        for i in range(1, len(arr)):
            v1 = arr[i]
            v2 = arr[i] + mx
            v3 = arr[i] + one
            v4 = mx

            mx = max(v1, v2)
            one = max(v3, v4)
            final = max(final, mx, one)

        return final
