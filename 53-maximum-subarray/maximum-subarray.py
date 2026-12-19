class Solution:
    def maxSubArray(self, nums: List[int]) -> int:
        best = float('-inf')
        maxx = float('-inf')

        for i in range(len(nums)):
            best = max(best + nums[i], nums[i])
            maxx = max(maxx, best)

        return maxx