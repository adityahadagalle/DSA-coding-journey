class Solution:
    def smallestDivisor(self, nums: list[int], threshold: int) -> int:
        left = 1
        right = max(nums)
        ans = right

        while left <= right:
            mid = (left + right) // 2
            hours = 0
            for num in nums:
                hours += (num + mid - 1) // mid

            if hours <= threshold :
                ans = mid
                right = mid - 1
            else:
                left = mid + 1

        return ans