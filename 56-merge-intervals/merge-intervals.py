from typing import List

class Solution:
    def merge(self, intervals: List[List[int]]) -> List[List[int]]:
        intervals.sort()

        first1 = intervals[0][0]
        end1 = intervals[0][1]

        res = []

        for i in range(1, len(intervals)):

            first2 = intervals[i][0]
            end2 = intervals[i][1]

            if end1 >= first2:
                end1 = max(end1, end2)
            else:
                res.append([first1, end1])
                first1 = first2
                end1 = end2

        res.append([first1, end1])

        return res