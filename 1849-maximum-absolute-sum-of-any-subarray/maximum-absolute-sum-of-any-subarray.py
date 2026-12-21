from typing import List

class Solution:
    def maxAbsoluteSum(self, nums: List[int]) -> int:
        cur_max = nums[0]
        cur_min = nums[0]
        abss = abs(nums[0])

        for i in range(1, len(nums)):
            maxx = cur_max
            minn = cur_min

            cur_max = max(nums[i] + maxx, nums[i], nums[i] + minn)
            cur_min = min(nums[i] + maxx, nums[i], nums[i] + minn)

            v1 = max(abs(cur_max), abs(cur_min))
            abss = max(abss, v1)

        return abss