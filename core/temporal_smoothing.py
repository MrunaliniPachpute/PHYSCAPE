class TemporalSmoother:
    def __init__(self, length=3):
        self.length = length
        self.history = []

    def update(self, class_name):
        self.history.append(class_name)
        self.history = self.history[-self.length:]
        if len(self.history) < self.length:
            return class_name
        return max(set(self.history), key=self.history.count)
