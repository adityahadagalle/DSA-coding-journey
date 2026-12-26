class StockSpanner:
    def __init__(self):
        self.stack = []  # stores (price, index)
        self.i = -1

    def next(self, price: int) -> int:
        self.i += 1
        while self.stack and price >= self.stack[-1][0]:
            self.stack.pop()
        if self.stack:
            res = self.i - self.stack[-1][1]
        else:
            res = self.i + 1
        self.stack.append((price, self.i))
        return res
