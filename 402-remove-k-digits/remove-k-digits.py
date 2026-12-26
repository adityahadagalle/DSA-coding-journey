class Solution:
    def removeKdigits(self, num: str, k: int) -> str:
        nums = list(num)
        stack = [nums[0]]
        for i in range(1, len(nums)):
            while stack and stack[-1] > nums[i] and k > 0:
                stack.pop()
                k -= 1
            else:
                stack.append(nums[i])

        if k > 0:
            stack = stack[:-k]

        res = "".join(stack).lstrip('0') or '0'
        return res

        