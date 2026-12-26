from typing import List

class Solution:
    def nextGreaterElement(self, nums1: List[int], nums2: List[int]) -> List[int]:

        result = [-1] * len(nums2)
        stack = []

        for i in range(len(nums2)):

            while stack and nums2[stack[-1]] < nums2[i]:
                idx = stack.pop()
                result[idx] = nums2[i]

            stack.append(i)

        # Map each element in nums2 to its next greater element
        mp = {}

        for i in range(len(nums2)):
            mp[nums2[i]] = result[i]

        ans = []

        for num in nums1:
            ans.append(mp[num])

        return ans
        