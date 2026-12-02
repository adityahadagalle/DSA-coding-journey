from typing import List

class Solution:
    def insert(self, intervals: List[List[int]], newInterval: List[int]) -> List[List[int]]:

        first1 = newInterval[0]
        end1 = newInterval[1]

        res = []

        for i in range(len(intervals)):

            first2 = intervals[i][0]
            end2 = intervals[i][1]

            if end2 < first1:
                res.append([first2, end2])

            elif first2 > end1:
                res.append([first1, end1])

                first1 = first2
                end1 = end2

            else:
                first1 = min(first1, first2)
                end1 = max(end1, end2)

        res.append([first1, end1])

        return res