from typing import List

class Solution:
    def maximumCostSubstring(self, s: str, chars: str, vals: List[int]) -> int:

        nums = [ord(char) - ord('a') + 1 for char in s]

        for i, char in enumerate(s):
            if char in chars:
                nums[i] = vals[chars.index(char)]

        best = float('-inf')
        maxx = float('-inf')

        for i in range(len(nums)):
            best = max(best + nums[i], nums[i])
            maxx = max(maxx, best)

        if maxx < 0:
            return 0
        else:
            return maxx